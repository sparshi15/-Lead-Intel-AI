"""Chromium rendering with isolated contexts and policy-checked network requests."""

import asyncio
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass

from playwright.async_api import Browser, BrowserContext, Route, async_playwright
from playwright.async_api import Error as BrowserError
from playwright.async_api import TimeoutError as BrowserTimeout

from .config import Settings
from .network import BOT, PublicWeb
from .retry import Blocked, Failure, Transient, retries
from .urls import public_url


@dataclass(frozen=True)
class Page:
    url: str
    title: str
    html: str
    status: int
    depth: int


def challenge(title: str, text: str) -> bool:
    return bool(
        re.search(
            r"access denied|just a moment|attention required|captcha|security check|request blocked|forbidden|verify you are human",
            title,
            re.I,
        )
        or (
            len(text) < 2500
            and re.search(
                r"verify (?:that )?you are (?:a )?human|checking your browser|complete (?:the )?captcha|enable javascript and cookies to continue|unusual traffic from",
                text,
                re.I,
            )
        )
    )


@asynccontextmanager
async def chromium(settings: Settings):
    async with async_playwright() as pw:
        # Unhandled browser traffic must fail closed. All allowed reads go through PublicWeb.
        browser = await pw.chromium.launch(
            headless=settings.headless,
            args=[
                "--disable-background-networking",
                "--disable-quic",
                "--disable-dns-prefetch",
                "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
                "--proxy-server=http://unreachable.invalid:80",
                "--proxy-bypass-list=<-loopback>",
                "--host-resolver-rules=MAP * ~NOTFOUND",
            ],
        )
        try:
            yield browser
        finally:
            await browser.close()


@asynccontextmanager
async def session(browser: Browser, settings: Settings, domain: str):
    context = await browser.new_context(
        service_workers="block", accept_downloads=False, user_agent=BOT + "/1.0"
    )
    web = PublicWeb(domain)
    try:
        await context.route("**/*", lambda route: route.abort())
        await context.route_web_socket("**/*", lambda ws: ws.close())
        yield Crawler(context, web, settings)
    finally:
        try:
            await context.close()
        finally:
            await web.close()


class Crawler:
    def __init__(self, context: BrowserContext, web: PublicWeb, settings: Settings):
        self.context = context
        self.web = web
        self.settings = settings

    async def fetch(self, url: str, depth: int, deadline: float) -> Page:
        async for attempt in retries(self.settings.max_retries, deadline):
            with attempt:
                try:
                    async with asyncio.timeout(self.settings.page_timeout_ms / 1000):
                        return await self._render(url, depth)
                except (BrowserTimeout, TimeoutError) as e:
                    raise Transient("Page timeout") from e
                except BrowserError as e:
                    raise Transient("Chromium navigation failed") from e
        raise Failure("Retry budget exhausted")

    async def _render(self, url: str, depth: int) -> Page:
        final, response = await self.web.get(url)
        mime = response.headers.get("content-type", "text/html")
        if "html" not in mime.lower() or not response.content.strip():
            raise Failure("Empty or non-HTML document")
        if "noindex" in response.headers.get("x-robots-tag", "").lower():
            raise Blocked("Page excluded by X-Robots-Tag")
        page = await self.context.new_page()
        served = False
        count = 0
        closing = False
        pending: set[asyncio.Task] = set()

        async def intercept(route: Route) -> None:
            nonlocal served, count
            if closing:
                await route.abort()
                return
            req = route.request
            try:
                if not served and req.resource_type == "document" and req.frame == page.main_frame:
                    served = True
                    await route.fulfill(
                        status=response.status_code,
                        headers=dict(response.headers),
                        body=response.content,
                    )
                    return
                if (
                    req.method == "GET"
                    and req.resource_type in {"script", "stylesheet", "xhr", "fetch"}
                    and count < 100
                ):
                    count += 1
                    task = asyncio.create_task(
                        self.web.get(req.url, asset=req.resource_type in {"script", "stylesheet"})
                    )
                    pending.add(task)
                    try:
                        _, res = await task
                    except asyncio.CancelledError:
                        if closing:
                            await route.abort()
                            return
                        raise
                    finally:
                        pending.discard(task)
                    if closing:
                        await route.abort()
                        return
                    await route.fulfill(
                        status=res.status_code, headers=dict(res.headers), body=res.content
                    )
                    return
            except (Failure, ValueError, BrowserError):
                # A blocked script or failed optional stylesheet need not discard a readable page.
                if page.is_closed():
                    return
            try:
                await route.abort()
            except BrowserError:
                if not page.is_closed():
                    raise

        try:
            await page.route("**/*", intercept)
            await page.goto(final, wait_until="commit", timeout=self.settings.page_timeout_ms)
            try:
                await page.wait_for_function(
                    "() => document.body && document.body.innerText.trim().length >= 120 && (document.readyState !== 'loading' || performance.now() > 3500)",
                    timeout=min(17000, self.settings.page_timeout_ms * 0.75),
                )
            except BrowserTimeout:
                if not await page.locator("body").count():
                    raise Failure("No document body") from None
            title = await page.title()
            text = await page.locator("body").inner_text(timeout=2000)
            if challenge(title, text):
                raise Blocked("Access challenge")
            if not text.strip():
                raise Failure("No rendered text")
            if await page.locator('meta[name="robots" i][content*="noindex" i]').count():
                raise Blocked("Page excluded by robots meta tag")
            return Page(
                public_url(final), title[:300], await page.content(), response.status_code, depth
            )
        finally:
            closing = True
            tasks = list(pending)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if not page.is_closed():
                await page.unroute_all(behavior="wait")
                await page.close()
