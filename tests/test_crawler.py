import asyncio
import socket

import httpx
import pytest

from leadintel.batch import inputs
from leadintel.browser import challenge, chromium, session
from leadintel.cli import expand
from leadintel.network import PublicWeb
from leadintel.retry import Blocked, Failure
from leadintel.urls import (
    Link,
    candidate,
    discover,
    internal,
    key,
    public_url,
    rank,
    resolve,
    start_url,
)


def test_input_normalization_and_cli():
    assert expand(["--domains", "one.org", "two.org", "--headed"]) == [
        "--domains",
        "one.org",
        "--domains",
        "two.org",
        "--headed",
    ]
    assert inputs([" https://WWW.One.org/about ", "one.org", "http://two.org"]) == {
        "one.org": "https://one.org/",
        "two.org": "http://two.org/",
    }


@pytest.mark.parametrize(
    "value",
    [
        "localhost",
        "127.0.0.1",
        "ftp://one.com",
        "file:///tmp/file",
        "https://[::1]",
        "https://foo@one.com",
        "https://one.com:22",
        "bad name.org",
        "a..com",
        "one.org\\@evil.com",
        "localhost.localdomain",
        "co.uk",
        "//example.com",
        "javascript:alert(1)",
        "192.168.0.1",
        "10.1.2.3",
    ],
)
def test_invalid_domain(value):
    with pytest.raises(ValueError):
        start_url(value)


def test_url_normalization_and_scope(page):
    assert public_url("https://WWW.ONE.org/a?utm_x=1#foo") == "https://www.one.org/a"
    assert internal("https://www.one.co.uk/team", "one.co.uk")
    assert not internal("https://one.co.uk.fake.com/", "one.co.uk")
    assert not internal("https://a.github.io/", "b.github.io")
    assert len({key(lk.url) for lk in discover(page.html, page.url, "auroralabs.com", 1)}) == 1
    for target in (
        "mailto:a@b.com",
        "/login",
        "/file.pdf",
        "/page/3",
        "https://www.auroralabs.com.evil.com/team",
        "/calendar/week",
        "/checkout",
    ):
        assert candidate(page.url, target, "auroralabs.com") is None


def test_ranking():
    team, contact, blog = [Link("https://one.com/" + p, 1) for p in ("team", "contact", "blog")]
    assert rank(team, set()) > rank(contact, set()) > rank(blog, set())
    assert rank(contact, {"contact"}) > rank(team, {"contact"})
    assert rank(Link("https://one.com/who", 1, "Founders", "nav"), set()) > rank(blog, set())


async def test_private_dns_rejected(monkeypatch):
    async def dns(*a, **kw):
        return [(socket.AF_INET, 0, 0, None, ("10.0.0.9", 0))]

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", dns)
    with pytest.raises(ValueError):
        await resolve("one.com")


async def test_robots_and_redirects(monkeypatch):
    web = PublicWeb("one.com")
    requests = []

    async def read(url):
        requests.append(url)
        if url.endswith("/robots.txt"):
            return httpx.Response(
                200, text="User-agent: *\nDisallow: /internal*\nSitemap: https://one.com/map.xml"
            )
        if url.endswith("/map.xml"):
            return httpx.Response(
                200, text="<urlset><url><loc>https://one.com/contact</loc></url></urlset>"
            )
        return httpx.Response(302, headers={"Location": "http://localhost/private"})

    monkeypatch.setattr(web, "_get", read)
    with pytest.raises(Blocked):
        await web.get("https://one.com/internal-only")
    with pytest.raises(Blocked):
        await web.get("https://one.com/")
    assert [link.url for link in await web.sitemap("https://one.com/")] == [
        "https://one.com/contact"
    ]
    assert requests == ["https://one.com/robots.txt", "https://one.com/", "https://one.com/map.xml"]


def test_challenges():
    assert challenge("Just a moment...", "")
    assert challenge("Loading", "Verify you are human to proceed")
    assert not challenge("Technology", "Learn about CAPTCHA support")


async def test_javascript_rendered_offline(monkeypatch, config):
    """Real headless Chromium, without any website requests."""
    import time
    from pathlib import Path

    from playwright.async_api import async_playwright

    async with async_playwright() as pw:
        if not await asyncio.to_thread(Path(pw.chromium.executable_path).exists):
            pytest.skip("Install Chromium for local rendering test")

    async def fixture(self, url, **kwargs):
        if url != "https://one.com/":
            raise Failure("Unexpected request")
        return url, httpx.Response(
            200,
            text="<body><script>document.body.innerText='rendered '.repeat(25)</script></body>",
            headers={"content-type": "text/html"},
        )

    monkeypatch.setattr(PublicWeb, "get", fixture)
    async with chromium(config) as browser, session(browser, config, "one.com") as client:
        page = await client.fetch("https://one.com/", 0, time.monotonic() + 10)
        assert "rendered rendered" in page.html
