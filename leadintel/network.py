"""GET-only website transport. Never pass a remote redirect back to Chromium."""

import asyncio
import socket
import time
from collections import defaultdict
from urllib.parse import urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup
from protego import Protego

from .retry import Blocked, Failure, Transient, check_status, retry_after
from .urls import Link, candidate, internal, public_url, rank, resolve

BOT = "LeadIntelAI"
MAX_BYTES = 5_000_000
MAX_HOSTS = 20


class PublicWeb:
    def __init__(self, domain: str):
        self.domain = domain
        self.sessions: dict[str, tuple[str, httpx.AsyncClient]] = {}
        self.policies: dict[str, Protego] = {}
        self.locks = defaultdict(asyncio.Lock)
        self.next_start = defaultdict(float)
        self.slots = asyncio.Semaphore(8)
        self.sitemaps: list[str] = []
        self.assets: dict[str, tuple[str, httpx.Response]] = {}
        self.cache_bytes = 0

    async def close(self) -> None:
        await asyncio.gather(*(client.aclose() for _, client in self.sessions.values()))

    async def _session(self, host: str) -> tuple[str, httpx.AsyncClient]:
        async with self.locks[host]:
            if host not in self.sessions:
                try:
                    address = await resolve(host)
                except socket.gaierror as e:
                    raise Transient("DNS lookup failed") from e
                except ValueError as e:
                    raise Blocked("Unsafe DNS destination") from e
                if len(self.sessions) >= MAX_HOSTS:
                    raise Failure("Host budget exhausted")
                self.sessions[host] = (
                    address,
                    httpx.AsyncClient(
                        trust_env=False,
                        timeout=12,
                        headers={"User-Agent": BOT + "/1.0", "Accept-Encoding": "identity"},
                    ),
                )
            return self.sessions[host]

    async def _get(self, url: str) -> httpx.Response:
        host = urlsplit(url).netloc
        ip, client = await self._session(host)
        # Pin the socket to the checked address while verifying TLS against the real host.
        target = httpx.URL(url).copy_with(host=ip)
        try:
            async with (
                self.slots,
                client.stream(
                    "GET", target, headers={"Host": host}, extensions={"sni_hostname": host}
                ) as response,
            ):
                if response.status_code == 429 or "retry-after" in response.headers:
                    delay = retry_after(response.headers.get("retry-after")) or 5
                    self.next_start[host] = max(self.next_start[host], time.monotonic() + delay)
                body = bytearray()
                async for chunk in response.aiter_bytes(65536):
                    body.extend(chunk)
                    if len(body) > MAX_BYTES:
                        raise Failure("Download exceeds size limit")
                headers = {
                    k: v
                    for k, v in response.headers.items()
                    if k
                    in (
                        "content-type",
                        "location",
                        "retry-after",
                        "content-security-policy",
                        "x-robots-tag",
                    )
                }
                return httpx.Response(response.status_code, headers=headers, content=bytes(body))
        except httpx.HTTPError as e:
            raise Transient(f"Website request failed ({type(e).__name__})") from e

    async def _policy(self, origin: str) -> Protego:
        if origin in self.policies:
            return self.policies[origin]
        url = origin + "/robots.txt"
        for _ in range(5):
            response = await self._get(url)
            if response.is_redirect:
                url = public_url(urljoin(url, response.headers.get("location", "")))
                if not internal(url, self.domain) and not url.startswith(origin + "/"):
                    raise Blocked("Out-of-scope robots redirect")
                continue
            if response.status_code in (404, 410):
                content = ""
            else:
                check_status(response.status_code, response.headers.get("retry-after"))
                content = response.text
                if "<html" in content.lower():
                    raise Blocked("Could not verify robots policy")
            policy = Protego.parse(content)
            self.policies[origin] = policy
            if internal(origin, self.domain):
                self.sitemaps.extend(policy.sitemaps)
            return policy
        raise Blocked("Too many robots redirects")

    async def _permit(self, url: str, asset: bool) -> None:
        host = urlsplit(url).netloc
        async with self.locks["rate:" + host]:
            await asyncio.sleep(max(0, self.next_start[host] - time.monotonic()))
            policy = await self._policy(urlsplit(url).scheme + "://" + host)
            if not policy.can_fetch(url, BOT):
                raise Blocked("Disallowed by robots.txt")
            rate = policy.request_rate(BOT)
            wait = max(
                0.06 if asset else 0.6,
                policy.crawl_delay(BOT) or 0,
                rate.seconds / max(rate.requests, 1) if rate else 0,
            )
            self.next_start[host] = time.monotonic() + wait

    async def get(self, url: str, *, asset: bool = False) -> tuple[str, httpx.Response]:
        if not asset:
            return await self._follow(url, False)
        async with self.locks["asset:" + url]:
            if url in self.assets:
                return self.assets[url]
            final, res = await self._follow(url, True)
            if self.cache_bytes + len(res.content) <= 20_000_000:
                self.assets[url] = (final, res)
                self.cache_bytes += len(res.content)
            return final, res

    async def _follow(self, url: str, asset: bool) -> tuple[str, httpx.Response]:
        for _ in range(6):
            try:
                url = public_url(url, query=True)
            except ValueError as e:
                raise Blocked("Invalid redirect destination") from e
            if not asset and not internal(url, self.domain):
                raise Blocked("Redirect outside company scope")
            await self._permit(url, asset)
            response = await self._get(url)
            if response.is_redirect and response.headers.get("location"):
                url = urljoin(url, response.headers["location"])
                continue
            check_status(response.status_code, response.headers.get("retry-after"))
            return url, response
        raise Failure("Too many redirects")

    async def sitemap(self, base: str) -> list[Link]:
        queue = list(dict.fromkeys(self.sitemaps)) or [urljoin(base, "/sitemap.xml")]
        links = []
        for _ in range(2):
            if not queue:
                break
            url, res = await self.get(queue.pop(0))
            urls, index = await asyncio.to_thread(parse_map, res.content)
            for loc in urls:
                if index:
                    if loc.endswith(".xml"):
                        queue.append(loc)
                elif target := candidate(url, loc, self.domain):
                    link = Link(target, 1)
                    if rank(link, set()) > 0:
                        links.append(link)
        return links


def parse_map(content: bytes) -> tuple[list[str], bool]:
    soup = BeautifulSoup(content, "xml")
    return [t.get_text(strip=True) for t in soup.find_all("loc", limit=4000)], bool(
        soup.find("sitemapindex")
    )
