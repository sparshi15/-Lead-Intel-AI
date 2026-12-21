"""Shared navigation policy and adaptive discovery, using an offline public suffix list."""

import asyncio
import ipaddress
import re
import socket
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit

import tldextract
from bs4 import BeautifulSoup

PSL = tldextract.TLDExtract(cache_dir=None, suffix_list_urls=(), include_psl_private_domains=True)
LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
SKIP = re.compile(
    r"(?:^|/)(?:login|log-in|sign-?in|sign-?up|register|auth|oauth|account|logout|checkout|cart|calendar|events|feed|page|tag|share|download|dashboard|admin|password|wp-admin)(?:/|$)|\.[a-z0-9]{1,6}$"
)
EXCLUDED_HOSTS = {
    "auth",
    "app",
    "login",
    "accounts",
    "dashboard",
    "status",
    "id",
    "calendar",
    "shop",
    "checkout",
    "community",
    "forum",
}
TOPICS = {
    "leadership": {
        "leadership": 98,
        "founders": 98,
        "founder": 98,
        "management": 96,
        "team": 95,
        "executives": 95,
        "people": 88,
    },
    "overview": {
        "about": 95,
        "about us": 95,
        "company": 90,
        "our story": 85,
        "who we are": 90,
        "careers": 60,
        "press": 55,
        "newsroom": 55,
        "news": 42,
        "blog": 30,
    },
    "contact": {
        "contact": 90,
        "contact us": 90,
        "support": 68,
        "get in touch": 85,
        "sales": 66,
        "legal": 45,
        "privacy": 40,
    },
    "audience": {
        "pricing": 75,
        "solutions": 70,
        "product": 70,
        "products": 70,
        "customers": 65,
        "partners": 60,
        "use cases": 70,
        "enterprise": 65,
        "docs": 20,
        "documentation": 20,
    },
}


@lru_cache(maxsize=4096)
def site(host: str) -> str:
    return PSL(host).top_domain_under_public_suffix


def public_url(value: str, *, query: bool = False) -> str:
    if not value or len(value) > 2048 or re.search(r"[\s\\\x00-\x1f\x7f]", value):
        raise ValueError("Invalid URL characters or length")
    u = urlsplit(value)
    if u.scheme not in ("https", "http") or not u.hostname or u.username is not None:
        raise ValueError("Expected a public HTTP(S) hostname without credentials")
    if u.netloc.endswith(":") or u.port not in (None, 443 if u.scheme == "https" else 80):
        raise ValueError("Only standard HTTP(S) ports are supported")
    host = u.hostname.removesuffix(".").encode("idna").decode("ascii").lower()
    if len(host) > 253 or not all(LABEL.fullmatch(p) for p in host.split(".")) or not site(host):
        raise ValueError("Expected a registered public domain, not an IP or local name")
    return urlunsplit((u.scheme, host, u.path or "/", u.query if query else "", ""))


def start_url(value: str) -> str:
    value = value.strip()
    url = public_url(value if "://" in value else "https://" + value)
    u = urlsplit(url)
    host = u.netloc.removeprefix("www.")
    return public_url(f"{u.scheme}://{host}/")


async def resolve(host: str) -> str:
    answers = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    ips = [ipaddress.ip_address(a[4][0]) for a in answers]
    # Some access networks synthesize NAT64 records. Only connect to a validated
    # native IP, never to a translation prefix or another unselected answer.
    ips = [
        ip
        for ip in ips
        if ip.is_global
        and not ip.is_multicast
        and not ip.is_reserved
        and (ip.version == 4 or not (ip.sixtofour or ip.teredo or ip.ipv4_mapped))
    ]
    if not ips:
        raise ValueError("Non-public DNS destination")
    return str(min(ips, key=lambda ip: ip.version))


def internal(url: str, domain: str) -> bool:
    host = urlsplit(url).netloc
    return site(host) == site(domain) and (
        host == domain or host.split(".")[0] not in EXCLUDED_HOSTS
    )


def candidate(base: str, href: str, domain: str) -> str | None:
    if not href or href.startswith(("#", "?")):
        return None
    try:
        url = public_url(urljoin(base, href))
        path = unquote(urlsplit(url).path).lower().rstrip("/")
        if not internal(url, domain) or SKIP.search(re.sub(r"\.html?$", "", path)):
            return None
        if ".." in path.split("/") or path.count("/") > 5 or re.search(r"/\d+/?$", path):
            return None
        return url
    except ValueError:
        return None


def key(url: str) -> str:
    return url.split("://", 1)[1].removeprefix("www.").rstrip("/")


@dataclass(frozen=True)
class Link:
    url: str
    depth: int
    anchor: str = ""
    context: str = "sitemap"


def rank(link: Link, missing: set[str]) -> int:
    u = urlsplit(link.url)
    path = u.path.strip("/")
    if not path and u.netloc.split(".")[0] not in {"docs", "blog", "support"}:
        return 100 if link.depth == 0 else 0
    parts = path.casefold().split("/") if path else [u.netloc.split(".")[0]]
    # Documentation menus often say "team" or "company" for account administration.
    # Keep dedicated support pages eligible even on a documentation host.
    is_docs = u.netloc.startswith("docs.") or bool({"docs", "documentation"}.intersection(parts))
    if is_docs and parts[-1] not in {"support", "contact", "contact-us"}:
        if missing & {"leadership", "profiles"} or {
            "guides",
            "reference",
            "tutorials",
            "api",
        }.intersection(parts):
            return 0
        return 20 - 4 * link.depth
    if parts[0] in {
        "changelog",
        "releases",
        "integrations",
        "templates",
        "tutorials",
        "guides",
        "contribute",
    }:
        return 0
    best = 0
    for text, penalty in [(parts[-1], 0), (link.anchor, 3), *[(p, 12) for p in parts[:-1]]]:
        text = re.sub(r"[-_./]+", " ", text.casefold()).strip()
        for topic, words in TOPICS.items():
            for term, weight in words.items():
                if (
                    topic == "leadership"
                    and text != term
                    and text
                    not in {
                        "our team",
                        "leadership team",
                        "our leadership",
                        "meet the team",
                        "our founders",
                        "executive team",
                        "meet our team",
                        "management team",
                        "board of directors",
                    }
                ):
                    continue
                if text == term or (len(text) < 65 and f" {term} " in f" {text} "):
                    bonus = (
                        20
                        if topic in missing or (topic == "audience" and "products" in missing)
                        else 0
                    )
                    if topic == "overview" and "leadership" in missing and weight >= 85:
                        bonus = max(bonus, 14)
                    if term == "careers" and "leadership" in missing:
                        bonus = max(bonus, 10)
                    best = max(best, weight + bonus - penalty - (0 if text == term else 20))
    if not best:
        return 0
    if (
        link.context == "sitemap"
        and len(parts) > 1
        and parts[0] not in {"company", "about", "team", "en", "press", "contact"}
    ):
        best = min(best, 42)
    return best + int(link.context in {"nav", "footer"}) * 3 - 4 * link.depth - 6 * (len(parts) - 1)


def discover(html: str, base: str, domain: str, depth: int) -> list[Link]:
    soup = BeautifulSoup(html, "lxml")
    links = []
    for a in soup.find_all("a", href=True, limit=2000):
        url = candidate(base, a["href"].strip(), domain)
        if url:
            parent = a.find_parent(["nav", "footer", "header", "main"])
            link = Link(
                url,
                depth,
                (a.get_text(" ", strip=True) or a.get("aria-label", ""))[:100],
                parent.name if parent else "body",
            )
            if rank(link, set()) > 0:
                links.append(link)
    return links
