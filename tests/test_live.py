"""Opt-in checks only. The default suite never touches websites or providers."""

import os
import time

import pytest

from leadintel.browser import chromium, session
from leadintel.config import Settings
from leadintel.urls import discover, rank

pytestmark = pytest.mark.live


@pytest.mark.skipif(os.getenv("LEADINTEL_LIVE") != "1", reason="opt in to real websites")
@pytest.mark.parametrize("domain", ["postman.com", "supabase.com", "vapi.ai"])
async def test_real_browser(domain):
    settings = Settings(max_retries=0)
    async with chromium(settings) as browser, session(browser, settings, domain) as client:
        page = await client.fetch(f"https://{domain}/", 0, time.monotonic() + 45)
        links = discover(page.html, page.url, domain, 1)
        print(
            page.url,
            page.title,
            len(page.html),
            len(links),
            [link.url for link in sorted(links, key=lambda x: -rank(x, set()))[:4]],
        )
        assert page.status == 200 and links


@pytest.mark.skipif(os.getenv("LEADINTEL_PAID") != "1", reason="opt in to metered Groq API")
async def test_live_extraction():
    import httpx

    from leadintel.processing import parse
    from leadintel.providers import Providers, prepare
    from leadintel.schemas import Metrics

    cfg = Settings(max_retries=0)
    if not cfg.groq_api_key:
        pytest.skip("No Groq credential")
    domain = "postman.com"
    async with chromium(cfg) as browser, session(browser, cfg, domain) as client:
        page = await client.fetch("https://" + domain + "/", 0, time.monotonic() + 45)
    m = Metrics()
    evidence = prepare(domain, {"S1": parse(page, domain)}, cfg, m)
    async with httpx.AsyncClient(timeout=45) as http:
        result = await Providers(http, cfg, m, time.monotonic() + 50).extract(domain, evidence)
    assert result.company_name and m.requests[0].total_tokens


@pytest.mark.skipif(os.getenv("LEADINTEL_PAID") != "1", reason="opt in to metered Tavily API")
async def test_live_search():
    import httpx

    from leadintel.providers import Providers
    from leadintel.schemas import Metrics

    cfg = Settings(max_retries=0)
    if not cfg.tavily_api_key or not cfg.search_available:
        pytest.skip("Search not configured")
    async with httpx.AsyncClient(timeout=45) as http:
        hits = await Providers(http, cfg, Metrics(), time.monotonic() + 50).search(
            "site:supabase.com company"
        )
    assert any(h.get("url") for h in hits)
