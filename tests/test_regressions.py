"""Regression checks based on batch QA and conservative evidence handling."""

import asyncio
import time

import httpx
import pytest
from pydantic import HttpUrl

from leadintel.batch import inputs, run_batch
from leadintel.browser import chromium, session
from leadintel.evidence import affiliated, merge
from leadintel.network import PublicWeb
from leadintel.providers import TokenPacer
from leadintel.retry import Failure
from leadintel.schemas import (
    Citation,
    Claim,
    CompanyExtraction,
    CompanyResult,
    LeadershipMember,
    OverviewPair,
    RequestUsage,
    Source,
)
from leadintel.search import validate_hits
from leadintel.storage import Store
from leadintel.urls import Link, rank


def test_management_feature_is_not_a_team_page():
    gaps = {"leadership"}
    assert rank(Link("https://one.org/products/management-api", 1), gaps) < rank(
        Link("https://one.org/leadership", 1), gaps
    )
    assert not rank(Link("https://one.org/changelog/management-update", 1), gaps)


def test_external_profile_owner_is_not_a_mentioned_person():
    result = CompanyResult(
        domain="one.com",
        company_name="One",
        leadership=[
            LeadershipMember(
                name="Dana River", role="CEO", linkedin_url=None, source_urls=[], evidence=[]
            )
        ],
    )
    hits = [
        {
            "title": "Alex Lee",
            "url": "https://www.linkedin.com/in/alex",
            "content": "Alex Lee Activity - Dana River, CEO at One, shared this.",
        },
        {
            "title": "Alex Lee",
            "url": "https://www.linkedin.com/in/alex-lee",
            "content": "Dana River, CEO at One, spoke at a conference.",
        },
        {
            "title": "Dana River - CEO at One | LinkedIn",
            "url": "https://www.linkedin.com/in/dana",
            "content": "Dana River CEO at One Activity - links",
        },
    ]
    assert [url for url, _, _ in validate_hits(result, hits)] == [
        "https://www.linkedin.com/in/dana"
    ]


def test_tagline_rewrite_needs_two_official_quotes():
    from leadintel.evidence import normalize_overview

    original = "Analytics tools for teams. Build analytics tools with One for monthly reporting."
    result = CompanyResult(
        domain="one.com",
        company_name="One",
        target_audience="teams",
        company_overview=original,
        sources={
            "S1": Source(
                url=HttpUrl("https://one.com"), source_type="official_website", page_title="One"
            )
        },
    )
    normalize_overview(result)
    assert result.company_overview == original
    result.evidence["company_overview"] = [Citation(source_id="S1", quote=original)]
    normalize_overview(result)
    assert (
        result.company_overview
        == "One offers analytics tools for teams. Users can build analytics tools with One for monthly reporting."
    )


def test_product_case_variants_preserve_citations():
    from leadintel.evidence import consolidate_products

    r = CompanyResult(
        domain="one.com",
        products_and_services=["Cloud Tools", "Cloud tools", "cloud tools"],
        sources={
            key: Source(
                url=HttpUrl("https://one.com/" + key),
                source_type="official_website",
                page_title="Cloud Tools",
            )
            for key in ("S1", "S2")
        },
        evidence={
            "product/Cloud Tools": [Citation(source_id="S1", quote="Cloud Tools")],
            "product/Cloud tools": [Citation(source_id="S1", quote="Cloud tools")],
            "product/cloud tools": [Citation(source_id="S2", quote="cloud tools")],
        },
    )
    consolidate_products(r)
    assert r.products_and_services == ["Cloud Tools"]
    assert list(r.evidence) == ["product/Cloud Tools"]
    assert [c.source_id for c in r.evidence["product/Cloud Tools"]] == ["S1", "S2"]


def test_overview_selects_two_distinct_sentences():
    first = Claim(
        value="A builds tools. A builds more tools.",
        evidence=[Citation(source_id="S1", quote="A builds tools.")],
    )
    other = Claim(
        value="Teams use these tools",
        evidence=[Citation(source_id="S2", quote="Teams use these tools")],
    )
    overview = OverviewPair(description=first, offering=other).combine()
    assert overview.value == "A builds tools. Teams use these tools."
    assert len(overview.evidence) == 2
    assert OverviewPair(description=other, offering=other).combine() is None


async def test_token_pacing_is_shared_and_deadline_aware():
    pacer = TokenPacer(600)
    first = RequestUsage(provider="groq", model="offline", retry_count=0)
    deadline = time.monotonic() + 30
    async with pacer.slot(first, deadline):
        first.total_tokens = 100
    assert pacer.ready_at > time.monotonic() + 9
    with pytest.raises(Failure, match="budget"):
        async with pacer.slot(first, time.monotonic() + 1):
            pytest.fail("Infeasible request should be stopped")
    async with pacer.slot(
        RequestUsage(provider="tavily", model=None, retry_count=0), time.monotonic() + 1
    ):
        assert pacer.ready_at > time.monotonic()


def test_audience_can_use_explicit_cited_purpose():
    text = "One builds tools for engineering teams. The tools track releases."
    result = CompanyResult(
        domain="one.com",
        sources={
            "S1": Source(
                url=HttpUrl("https://one.com"), source_type="official_website", page_title="One"
            )
        },
    )
    data = CompanyExtraction(
        company_name=None,
        company_overview=Claim(value=text, evidence=[Citation(source_id="S1", quote=text)]),
        industry=None,
        products_and_services=[],
        leadership=[],
        target_audience=None,
    )
    merge(result, data, {"S1": [text]})
    assert result.target_audience == "engineering teams"
    assert result.evidence["target_audience"] == result.evidence["company_overview"]


def test_customer_affiliation_rejected():
    r = CompanyResult(
        domain="one.com",
        company_name="One",
        sources={
            "S1": Source(
                url=HttpUrl("https://one.com/company"),
                source_type="official_website",
                page_title="Company",
            )
        },
    )
    assert not affiliated(
        r, Citation(source_id="S1", quote="Jane Smith, CEO of Other, uses One"), "CEO"
    )
    assert affiliated(r, Citation(source_id="S1", quote="Jane Smith, CEO"), "CEO")


async def test_launch_failure_is_saved(config):
    def broken(cfg):
        raise RuntimeError("failed")

    urls = inputs(["one.org", "two.org"])
    store = Store(config.output_directory, list(urls), False)
    rows = await run_batch(urls, config, store, lambda *x: None, launch=broken)
    assert all(r.status == "failed" and "launch" in r.errors[0] for r in rows)


async def test_page_close_cancels_outstanding_asset(monkeypatch, config):
    from pathlib import Path

    from playwright.async_api import async_playwright

    async with async_playwright() as pw:
        if not await asyncio.to_thread(Path(pw.chromium.executable_path).exists):
            pytest.skip("Install Chromium for local rendering test")
    cancelled = asyncio.Event()

    async def read(self, url, **kwargs):
        if url.endswith(".js"):
            try:
                await asyncio.sleep(60)
            finally:
                cancelled.set()
        html = "<body><script async src='/slow.js'></script>" + ("Useful content " * 20) + "</body>"
        return url, httpx.Response(200, text=html, headers={"content-type": "text/html"})

    monkeypatch.setattr(PublicWeb, "get", read)
    async with chromium(config) as browser, session(browser, config, "one.com") as client:
        async with asyncio.timeout(10):
            await client.fetch("https://one.com/", 0, time.monotonic() + 10)
            assert cancelled.is_set()
            assert not client.context.pages
