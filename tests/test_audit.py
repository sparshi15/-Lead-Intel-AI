"""Independent QA regressions use synthetic observations and no provider access."""

import json
import time

import pytest
from pydantic import HttpUrl

from leadintel.browser import Page
from leadintel.evidence import (
    add_contacts,
    match_profiles,
    merge,
    profile_matches,
    supported,
    verified,
)
from leadintel.processing import Document, parse
from leadintel.schemas import Citation, CompanyExtraction, CompanyResult, LeadershipMember, Source
from leadintel.workflow import AgentState


def example_result():
    return CompanyResult(
        domain="auroralabs.com",
        company_name="Aurora Labs",
        sources={
            "S1": Source(
                url=HttpUrl("https://auroralabs.com/company"),
                source_type="official_website",
                page_title="Company",
            )
        },
    )


def test_role_addresses_and_company_source():
    r = example_result()
    html = """<footer><a href="mailto:info-de%40auroralabs.com?subject=Call">Germany</a>
    <a href="https://linkedin.com/company/aurora-labs">LinkedIn</a>
    <a href="https://linkedin.com/company/rival">Partner</a>
    help-events@auroralabs.com accommodations@auroralabs.com person@auroralabs.com</footer>"""
    doc = parse(Page("https://auroralabs.com/company", "Company", html, 200, 0), r.domain)
    add_contacts(r, "S1", doc)
    assert {str(c.email) for c in r.contact_emails} == {
        "info-de@auroralabs.com",
        "help-events@auroralabs.com",
        "accommodations@auroralabs.com",
    }
    assert len(r.company_linkedin_urls) == 1
    assert r.company_linkedin_sources[str(r.company_linkedin_urls[0])] == ["S1"]


def test_repeated_headline_different_link_remains_ambiguous(config):
    r = example_result()
    r.leadership = [
        LeadershipMember(
            name="Dana West", role="CEO", linkedin_url=None, source_urls=[], evidence=[]
        )
    ]
    state = AgentState(r, config, None, None, time.monotonic(), lambda *a: None)
    heading = "Dana West - CEO at Aurora Labs"
    for slug in ["a", "b"]:
        url = "https://www.linkedin.com/in/" + slug
        state.register(url, heading, Document([heading], links={url: heading}))
    match_profiles(r, state.cleaned_documents)
    assert not r.leadership[0].linkedin_url


def test_cross_line_quotes_and_false_numbers():
    c = Citation(source_id="S1", quote="Dana West CEO")
    assert not verified([c], {"S1": ["Dana West", "CEO of another company"]})
    assert not supported("It serves 10 teams.", "It serves 100 teams.")
    assert not supported("It supports online sales.", "It does not support online sales.")


@pytest.mark.parametrize(
    "text",
    [
        "Dana West, CEO @ Rival, tested Aurora Labs",
        "Dana West, CEO at Aurora Labs Europe, was interviewed by Aurora Labs",
        "Dana West discussed Aurora Labs with Sam Kim, CEO at Aurora Labs",
        "Dana West, CEO of Rival using Aurora Labs",
        "Dana West wrote about the CEO of Aurora Labs",
    ],
)
def test_wrong_affiliation_or_wrong_leader(text):
    r = example_result()
    data = CompanyExtraction(
        company_name=None,
        company_overview=None,
        industry=None,
        target_audience=None,
        products_and_services=[],
        leadership=[
            dict(name="Dana West", role="CEO", evidence=[dict(source_id="S1", quote=text)])
        ],
    )
    merge(r, data, {"S1": [text]})
    assert not r.leadership


def test_wrong_employer_in_profile():
    assert not profile_matches(
        "Dana West", "CEO", "Aurora Labs", "", "Dana West Headline: CEO at Rival | Aurora Labs"
    )


def test_unrelated_person_on_company_page():
    r = example_result()
    r.leadership = [
        LeadershipMember(
            name="Dana West", role="CEO", linkedin_url=None, source_urls=[], evidence=[]
        )
    ]
    doc = Document(
        [],
        links={"https://www.linkedin.com/in/other": "Sam Lake, CEO at Rival, spoke with Dana West"},
    )
    match_profiles(r, {"S1": doc})
    assert not r.leadership[0].linkedin_url


def test_untrusted_markup_filtered_including_partial_tags():
    page = Page(
        "https://auroralabs.com",
        "Company",
        """<div>Useful content
    &lt;script src='tracker' &gt; &lt;/script&gt; &lt;iframe src=x</div>""",
        200,
        0,
    )
    doc = parse(page, "auroralabs.com")
    assert "<iframe" not in str(doc.lines) and "<script" not in str(doc.lines)


def test_unsubstantiated_overview_tail_is_dropped():
    r = example_result()
    intro = "Aurora Labs builds data infrastructure for businesses."
    clipped = (
        "It includes integrated storage, data processing, reporting, alerts, search, indexing and"
    )
    data = CompanyExtraction(
        company_name=None,
        company_overview=dict(
            value=intro + " " + clipped + " free backups.",
            evidence=[dict(source_id="S1", quote=t) for t in (intro, clipped)],
        ),
        industry=None,
        target_audience=None,
        products_and_services=[],
        leadership=[],
    )
    merge(r, data, {"S1": [intro, clipped]})
    assert r.company_overview is None


def test_role_claim_cannot_hide_prior_employment():
    r = example_result()
    quote = "Dana West, CEO"
    data = CompanyExtraction(
        company_name=None,
        company_overview=None,
        industry=None,
        target_audience=None,
        products_and_services=[],
        leadership=[
            dict(name="Dana West", role="CEO", evidence=[dict(source_id="S1", quote=quote)])
        ],
    )
    merge(r, data, {"S1": [quote + " of Rival, recommends Aurora Labs"]})
    assert r.leadership == []


def test_reliability_includes_external_profile_and_specific_use_case():
    from leadintel.scoring import score

    r = example_result()
    r.target_audience = "Sales and engineering teams"
    r.evidence["target_audience"] = [Citation(source_id="S1", quote=r.target_audience)]
    url = HttpUrl("https://www.linkedin.com/in/dana")
    r.sources["S2"] = Source(url=url, source_type="search_result", page_title="Dana West")
    p = LeadershipMember(
        name="Dana West",
        role="CEO",
        linkedin_url=url,
        source_urls=[r.sources["S1"].url, url],
        evidence=[Citation(source_id="S1", quote="Dana West, CEO at Aurora Labs")],
        linkedin_evidence=Citation(source_id="S2", quote="Dana West, CEO at Aurora Labs"),
    )
    r.leadership = [p]
    score(r)
    assert r.confidence_breakdown.source_reliability < 0.5
    assert r.confidence_breakdown.target_audience == 0.8


def test_malformed_input_cannot_hide_valid_domain_or_expose_path():
    from leadintel.batch import inputs

    result = inputs(
        ["one.org?invalid space", "one.org", "https://localhost/reset/private-value?abc"]
    )
    assert result["one.org"] == "https://one.org/"
    assert len(result) == 3 and "private-value" not in str(result)


def test_invalid_checkpoint_citation_refused():
    from pydantic import ValidationError

    payload = example_result().model_dump(mode="json")
    payload["evidence"] = {"company_name": [{"source_id": "S88", "quote": "Aurora Labs"}]}
    with pytest.raises(ValidationError):
        CompanyResult.model_validate_json(json.dumps(payload))


def test_permanent_failure_stops_irrelevant_crawling(config):
    from leadintel.urls import Link
    from leadintel.workflow import choose_action

    s = AgentState(example_result(), config, None, None, time.monotonic(), lambda *a: None)
    s.model_failed = True
    s.enqueue([Link("https://auroralabs.com/products", 1)])
    assert choose_action(s, {"overview", "leadership", "products"})[0] == "finish"


def test_recover_only_two_complete_first_party_sentences():
    from leadintel.market import enrich_market

    r = example_result()
    first = "Aurora Labs is an analytics platform for retail operations."
    second = "Build sales reports with current inventory and sales figures."
    r.sources["S2"] = Source(
        url=HttpUrl("https://auroralabs.com/"),
        source_type="official_website",
        page_title="Aurora Labs",
    )
    docs = {
        "S1": Document([first + " It also has an unfinished"]),
        "S2": Document([second], descriptions=[second]),
    }
    enrich_market(r, docs)
    assert (
        r.company_overview
        == first + " Users can build sales reports with current inventory and sales figures."
    )
    assert [c.quote for c in r.evidence["company_overview"]] == [first, second]


async def test_no_repeat_model_for_irrelevant_new_text(config):
    from leadintel.workflow import extract_company_data

    called = []

    class API:
        async def extract(self, domain, evidence):
            called.append(evidence)

    r = example_result()
    s = AgentState(r, config, None, API(), time.monotonic(), lambda *a: None)
    s.extracted = True
    s.sent = {"S1": ["Our executive team."]}
    s.missing_fields = {"leadership"}
    s.cleaned_documents["S1"] = Document(["Our executive team.", "Unrelated job listings here."])
    await extract_company_data(s)
    assert not called


async def test_keyless_tiny_prompt_does_not_trigger_extraction_error(config):
    from leadintel.workflow import extract_company_data

    config.groq_api_key = None
    config.max_input_tokens = 1500
    s = AgentState(example_result(), config, None, None, time.monotonic(), lambda *a: None)
    s.cleaned_documents["S1"] = Document(["Long introduction " * 100])
    await extract_company_data(s)
    assert not s.result.errors


async def test_concurrent_checkpoint_order_and_report(config):
    import asyncio

    from leadintel.storage import Store

    domains = [f"qa-{i}.org" for i in range(12)]
    writer = Store(config.output_directory, domains, False)
    await asyncio.gather(*(writer.save_output(CompanyResult(domain=d)) for d in reversed(domains)))
    data = json.loads(writer.output.read_bytes())
    report = json.loads(writer.report_path.read_bytes())
    assert [r["domain"] for r in data] == domains
    assert report["completed"] == report["failed_domains"] == 12
    assert not list(config.output_directory.glob("*.tmp"))


async def test_interrupt_after_save_then_resume(config):
    import asyncio
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from leadintel.batch import inputs, run_batch
    from leadintel.storage import Store

    urls = inputs(["first.org", "pending.org"])
    config.groq_api_key = None
    config.max_pages_per_domain = 1
    saved = asyncio.Event()
    waiting = asyncio.Event()
    seen = []
    closed = []

    @asynccontextmanager
    async def launch(cfg):
        yield object()

    @asynccontextmanager
    async def opened(browser, cfg, domain):
        async def fetch(url, depth, deadline):
            seen.append(domain)
            if domain == "pending.org" and seen.count(domain) == 1:
                waiting.set()
                await asyncio.Event().wait()
            return Page(url, "Title", "<p>Company website for public contacts.</p>", 200, 0)

        try:
            yield SimpleNamespace(fetch=fetch)
        finally:
            closed.append(domain)

    def progress(r, message):
        if message.startswith("Saved"):
            saved.set()

    first = Store(config.output_directory, list(urls), False)
    task = asyncio.create_task(run_batch(urls, config, first, progress, launch, opened))
    async with asyncio.timeout(10):
        await waiting.wait()
        await saved.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert sorted(closed) == sorted(urls)
    resumed = Store(config.output_directory, list(urls), True)
    assert list(resumed.done) == ["first.org"]
    rows = await run_batch(urls, config, resumed, progress, launch, opened)
    assert seen.count("first.org") == 1 and seen.count("pending.org") == 2
    assert [r.domain for r in rows] == list(urls)


async def test_challenge_releases_page_and_context(config, monkeypatch):
    import asyncio
    from pathlib import Path

    import httpx
    from playwright.async_api import async_playwright

    from leadintel.browser import chromium, session
    from leadintel.network import PublicWeb
    from leadintel.retry import Blocked

    async with async_playwright() as pw:
        if not await asyncio.to_thread(Path(pw.chromium.executable_path).exists):
            pytest.skip("This test needs the local Chromium installation")

    async def get(self, url, **args):
        return url, httpx.Response(
            200,
            text="<title>Access denied</title><body>" + "Please verify. " * 12 + "</body>",
            headers={"content-type": "text/html"},
        )

    monkeypatch.setattr(PublicWeb, "get", get)
    async with chromium(config) as browser:
        async with session(browser, config, "first.org") as crawler:
            with pytest.raises(Blocked):
                await crawler.fetch("https://first.org/", 0, time.monotonic() + 10)
            assert not crawler.context.pages
        assert not browser.contexts
    assert not browser.is_connected()


def test_costs_with_failed_and_unknown_attempts(config):
    from leadintel.schemas import RequestUsage
    from leadintel.storage import report
    from leadintel.usage import record_usage, summarize

    config.input_price_per_million = 0.2
    config.output_price_per_million = 0.5
    config.search_price_per_request = 0.008
    r = example_result()
    m = r.execution_metrics
    for i in range(2):
        req = RequestUsage(
            provider="groq",
            model="offline",
            retry_count=i,
            status="ok" if i else "invalid_response",
        )
        record_usage(req, {"usage": {"prompt_tokens": 10000, "completion_tokens": 2000}}, config)
        m.requests.append(req)
    req = RequestUsage(provider="tavily", model=None, retry_count=0)
    record_usage(req, {}, config)
    m.requests.append(req)
    summarize(r)
    assert m.estimated_llm_cost_usd == 0.006
    assert report([r], 1, 0, 0)["estimated_total_cost_usd"] == 0.014
    m.requests.append(RequestUsage(provider="groq", model="offline", retry_count=0))
    summarize(r)
    assert m.estimated_total_cost_usd is None
    assert report([r], 1, 0, 0)["estimated_total_cost_usd"] is None


def test_filter_relevant_links_before_batch_limit(config):
    from leadintel.urls import Link
    from leadintel.workflow import additional_crawling

    config.max_concurrent_pages = 1
    state = AgentState(
        example_result(),
        config,
        None,
        None,
        time.monotonic(),
        lambda *a: None,
        extracted=True,
        missing_fields={"leadership"},
    )
    state.enqueue(
        [Link("https://auroralabs.com/contact", 1), Link("https://auroralabs.com/careers", 1)]
    )
    assert additional_crawling(state)["prioritized_urls"][0].url.endswith("careers")


def test_replace_repetitive_promotions_from_official_evidence():
    from leadintel.market import enrich_market

    r = example_result()
    r.company_overview = (
        "Build complete reports from data. Start for free and build complete reports from data."
    )
    title = "Aurora Labs | The Analytics Platform"
    action = "Build complete reports from data."
    r.sources["S1"] = Source(
        url=HttpUrl("https://auroralabs.com/"), source_type="official_website", page_title=title
    )
    enrich_market(r, {"S1": Document([title, action], descriptions=[action])})
    assert (
        r.company_overview
        == "Aurora Labs is an analytics platform. Users can build complete reports from data."
    )
    assert r.industry == "Analytics Platform"


def test_first_party_launch_announcement_only():
    from leadintel.market import enrich_market

    r = example_result()
    doc = Document(
        [
            "We announced new products, including Aurora Connect, a new service built on Aurora Labs for teams."
        ]
    )
    for host in ("other.org", "auroralabs.com"):
        r.sources["S2"] = Source(
            url=HttpUrl(f"https://{host}/blog/updates"),
            source_type="search_result",
            page_title="Introducing Aurora Connect",
        )
        enrich_market(r, {"S2": doc})
        assert bool(r.products_and_services) == (host == r.domain)
    assert r.products_and_services == ["Aurora Connect"]


def test_retain_first_party_offerings_over_directory_features():
    from leadintel.evidence import consolidate_products, normalize_overview

    r = example_result()
    r.sources["S2"] = Source(
        url=HttpUrl("https://other.org/companies/aurora"),
        source_type="search_result",
        page_title="Company",
    )
    r.products_and_services = ["Studio", "Easy interface"]
    r.evidence["product/Studio"] = [Citation(source_id="S1", quote="Studio")]
    r.evidence["product/Easy interface"] = [Citation(source_id="S2", quote="Easy interface")]
    consolidate_products(r)
    assert r.products_and_services == ["Studio"] and "product/Easy interface" not in r.evidence
    r.target_audience = "engineering teams"
    r.company_overview = "Aurora Labs is an analytics platform. Build reports with Studio."
    r.evidence["company_overview"] = [Citation(source_id="S1", quote=r.company_overview)]
    normalize_overview(r)
    assert r.company_overview.endswith("Users can build reports with Studio.")
