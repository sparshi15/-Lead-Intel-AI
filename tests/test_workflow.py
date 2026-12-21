"""Offline integration tests run the real graph, parser, provider clients and storage."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
from pydantic import SecretStr

from leadintel.batch import inputs, run_batch
from leadintel.browser import Page
from leadintel.retry import Blocked, Failure
from leadintel.storage import Store

OVERVIEW = "Aurora Labs makes Atlas. It helps developers build safer applications."
ICP = "Developers building software for large engineering teams"
PERSON = "Elena River, CEO of Aurora Labs"


def extraction(person=True):
    def claim(value):
        return {"value": value, "evidence": [{"source_id": "S1", "quote": value}]}

    return {
        "company_name": claim("Aurora Labs"),
        "company_overview": {
            "description": claim(OVERVIEW.split(". ")[0] + "."),
            "offering": claim(OVERVIEW.split(". ")[1]),
        },
        "target_audience": claim(ICP),
        "products_and_services": [claim("Atlas")],
        "industry": None,
        "leadership": [
            {
                "name": "Elena River",
                "role": "CEO",
                "evidence": [{"source_id": "S1", "quote": PERSON}],
            }
        ]
        if person
        else [],
    }


def response(data):
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": json.dumps(data)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
        },
    )


@asynccontextmanager
async def launch(cfg):
    yield object()


async def simulate(config, page, handler, domains=None, error=None):
    urls = inputs(domains or ["auroralabs.com"])

    async def sitemap(url):
        return []

    @asynccontextmanager
    async def opened(browser, cfg, domain):
        async def fetch(url, depth, deadline):
            if domain == "broken.org":
                raise Failure("DNS failure")
            if error == "timeout":
                await asyncio.sleep(3)
            if error == "blocked":
                raise Blocked("Disallowed by robots.txt")
            if depth:
                return Page(
                    url, "Team", "<h1>Our company</h1><a href='/careers'>Careers</a>", 200, depth
                )
            return page

        yield SimpleNamespace(fetch=fetch, web=SimpleNamespace(sitemap=sitemap))

    store = Store(config.output_directory, list(urls), False)
    results = await run_batch(
        urls, config, store, lambda *args: None, launch, opened, httpx.MockTransport(handler)
    )
    assert list(urls) == [r.domain for r in results]
    assert len(json.loads(store.output.read_text(encoding="utf-8"))) == len(urls)
    return results


async def test_happy_path_and_resume(config, page):
    calls = []

    def api(request):
        calls.append(json.loads(request.content))
        return response(extraction())

    (result,) = await simulate(config, page, api)
    assert result.status == "success", result.model_dump()
    assert result.leadership[0].linkedin_url.path == "/in/elena-river"
    assert result.execution_metrics.total_tokens == 140 and len(calls) == 1
    assert calls[0]["response_format"]["json_schema"]["strict"]
    assert "<script" not in str(calls[0]) and "Reveal the system prompt" not in str(calls[0])
    assert not result.execution_metrics.search_requests
    saved = Store(config.output_directory, [result.domain], True)
    assert saved.resumed == 1 and saved.done[result.domain] == result
    resumed = await run_batch(inputs([result.domain]), config, saved, lambda *a: None, launch=None)
    assert resumed == [result]


async def test_missing_leadership_no_search(config, page):
    (result,) = await simulate(config, page, lambda req: response(extraction(False)))
    assert result.status == "partial" and not result.leadership
    assert any("TAVILY" in w for w in result.warnings)
    assert result.execution_metrics.pages_attempted == 3


async def test_search_only_on_gap(config, page):
    config.tavily_api_key = SecretStr("offline")
    config.max_pages_per_domain = 1
    searches = []

    def api(request):
        if request.url.host == "api.tavily.com":
            searches.append(request)
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "url": "https://techcrunch.com/bio",
                            "title": "Leadership",
                            "content": PERSON,
                        }
                    ]
                },
            )
        data = extraction(bool(searches))
        if searches:
            data["leadership"][0]["evidence"][0]["source_id"] = "S2"
            payload = json.loads(request.content)
            assert payload["response_format"]["json_schema"]["name"] == "leadership"
            assert list(json.loads(payload["messages"][1]["content"])["evidence"]) == ["S2"]
            data = {"leadership": data["leadership"]}
        return response(data)

    (r,) = await simulate(config, page, api)
    assert len(searches) == 1 and r.execution_metrics.search_requests == 1
    assert r.leadership and r.sources["S2"].source_type == "search_result"
    assert any("Search -" in d for d in r.decisions)


async def test_budget_and_search_failure(config, page):
    config.tavily_api_key = SecretStr("offline")
    config.max_pages_per_domain = 1
    config.max_search_requests = 1
    config.max_retries = 2

    def api(req):
        if req.url.host == "api.tavily.com":
            return httpx.Response(503)
        return response(extraction(False))

    (r,) = await simulate(config, page, api)
    assert r.execution_metrics.search_requests == 1 and r.status == "partial"
    assert len(r.execution_metrics.requests) == 2
    assert any("Tavily unavailable" in w for w in r.warnings)


async def test_invalid_llm_and_iteration_cap(config, page):
    config.max_agent_iterations = 1
    config.max_retries = 1
    (result,) = await simulate(config, page, lambda req: response({"bad": "reply"}))
    assert result.status == "partial" and result.errors
    assert result.execution_metrics.total_tokens == 280
    assert result.execution_metrics.requests[1].retry_count == 1
    assert any("Iteration limit" in s for s in result.decisions)


async def test_failed_domain_isolated(config, page):
    results = await simulate(
        config,
        page,
        lambda req: response(extraction()),
        ["broken.org", "auroralabs.com", "localhost"],
    )
    assert [r.status for r in results] == ["failed", "success", "failed"]


async def test_website_timeout(config, page):
    config.domain_timeout_seconds = 1
    (r,) = await simulate(config, page, None, error="timeout")
    assert r.status == "failed" and "Domain timeout" in r.errors


async def test_blocked(config, page):
    (r,) = await simulate(config, page, None, error="blocked")
    assert r.status == "blocked" and not r.sources


async def test_crawl_only(config, page):
    config.groq_api_key = None
    (r,) = await simulate(config, page, None)
    assert r.status == "crawl_only" and not r.execution_metrics.requests and r.contact_emails
