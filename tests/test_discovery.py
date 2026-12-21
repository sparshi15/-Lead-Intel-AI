"""Profiles need an owner, current employer and compatible role. Market facts need quotes."""

import time
from types import SimpleNamespace

import httpx
import pytest
from pydantic import HttpUrl, SecretStr

from leadintel.browser import Page
from leadintel.directory import directory_profiles, founder_card, founder_links, listing_url
from leadintel.evidence import consolidate_products, match_profiles
from leadintel.market import enrich_market, use_case
from leadintel.processing import Document, parse
from leadintel.schemas import Citation, CompanyResult, LeadershipMember, Source
from leadintel.search import validate_hits
from leadintel.workflow import AgentState, next_action, resolve_profiles


def company():
    return CompanyResult(
        domain="auroralabs.com",
        company_name="Aurora Labs",
        leadership=[
            LeadershipMember(
                name="Ada Lake", role="Founder CTO", linkedin_url=None, source_urls=[], evidence=[]
            )
        ],
    )


def profile(text, slug="ada", title=None):
    url = f"https://www.linkedin.com/in/{slug}"
    return {"title": title or url, "url": url, "content": text}


@pytest.mark.parametrize(
    "content",
    [
        "# Ada Lake Headline: Co-Founder & CTO at Aurora Labs Current role: CTO",
        "# Ada Lake Headline: Chief Technology Officer @ Aurora Labs Seniority: Executive",
    ],
)
def test_equivalent_headline_variants(content):
    accepted = validate_hits(company(), [profile(content)])
    assert len(accepted) == 1
    assert accepted[0][0].endswith("/in/ada")


@pytest.mark.parametrize(
    "content",
    [
        "# Ada Lake Headline: CEO at Aurora Labs",
        "# Ada Lake Headline: CTO at Another Company Activity: I visited Aurora Labs",
        "# Ada Lake Headline: CTO at Another Company Certifications: Aurora Labs",
        "# Ada Lake Headline: Former CTO at Aurora Labs",
        "# Ari Lake Headline: CTO at Aurora Labs. Ada Lake is my colleague",
        "# Ada Lake Headline: CTO at Aurora Labs Northwind Activity: news",
        "# Ada Lake Headline: CTO at Another Company Current role: Advisor at Aurora Labs",
        "# Ada Lake Activity: Founder CTO at Aurora Labs",
    ],
)
def test_ambiguous_or_outdated_headers_rejected(content):
    assert not validate_hits(company(), [profile(content)])


def test_ambiguous_profiles_stay_null():
    r = company()
    docs = {}
    for i in range(2):
        hit = profile("# Ada Lake Headline: CTO @ Aurora Labs", f"candidate-{i}")
        [(url, title, doc)] = validate_hits(r, [hit])
        sid = f"S{i}"
        r.sources[sid] = Source(url=HttpUrl(url), page_title=title, source_type="search_result")
        docs[sid] = doc
    match_profiles(r, docs)
    assert not r.leadership[0].linkedin_url
    assert any("Ambiguous" in w for w in r.warnings)


async def test_profile_search_after_last_round(config):
    config.tavily_api_key = SecretStr("offline")

    async def search(query, domains):
        assert domains == ["linkedin.com/in"]
        assert "Ada Lake" in query
        return [profile("# Ada Lake Headline: CTO at Aurora Labs")]

    s = AgentState(
        company(),
        config,
        None,
        SimpleNamespace(search=search),
        time.monotonic(),
        lambda *a: None,
        iteration_count=config.max_agent_iterations,
        search_done=True,
        action="finish",
    )
    assert next_action(s) == "profiles"
    await resolve_profiles(s)
    assert s.result.leadership[0].linkedin_url.path == "/in/ada"
    assert next_action(s) == "finish"
    s.result.leadership[0].linkedin_url = None
    s.result.execution_metrics.search_requests = config.max_search_requests
    assert next_action(s) == "finish"


async def test_directory_only_follows_observed_named_links(monkeypatch):
    r = company()
    docs = {}
    base = "https://www.ycombinator.com/companies/aurora"
    r.sources["S1"] = Source(
        url=HttpUrl(base), page_title="Aurora Labs", source_type="search_result"
    )
    requests = []

    async def read(self, url):
        requests.append(url)
        html = (
            """<a href='https://elsewhere.com/founders/a'>Ada Lake</a>
                <a href='/founders/other'>Another Person</a>
                <a href='/founders/ada-123'>Ada Lake</a>"""
            if url == base
            else """
            <div>Ada Lake S24 Founder at Aurora Labs CTO, Aurora Labs
            <a href='https://linkedin.com/in/real-ada'>LinkedIn</a></div>"""
        )
        return url, httpx.Response(200, text=html, headers={"content-type": "text/html"})

    monkeypatch.setattr("leadintel.directory.PublicWeb.get", read)
    await directory_profiles(r, docs, 1)
    assert requests == []
    await directory_profiles(r, docs, 2)
    assert requests == [base, "https://www.ycombinator.com/founders/ada-123"]
    match_profiles(r, docs)
    assert str(r.leadership[0].linkedin_url) == "https://www.linkedin.com/in/real-ada"
    assert r.sources[r.leadership[0].linkedin_evidence.source_id].source_type == "public_directory"


def test_products_and_segments_survive_cleaning():
    result = company()
    docs = {}
    for sid, path, html in [
        (
            "S1",
            "",
            """<meta name="description" content="Build reliable analytics tools for retailers.">
        <script type="application/ld+json">{"@type":"Organization","description":"Analytics tools for retailers"}</script>
        <nav><a href="/solutions/agencies">Agencies</a>
        <a href="/product/studio">Studio</a>
        <a href="https://other.org/product/unrelated">Unrelated</a></nav>""",
        ),
        ("S2", "pricing", "<h2>For growing teams</h2><li>5 included Aurora Labs seats</li>"),
    ]:
        page = Page(f"https://auroralabs.com/{path}", "Aurora Labs", html, 200, 0)
        docs[sid] = parse(page, result.domain)
        result.sources[sid] = Source(
            url=HttpUrl(page.url), source_type="official_website", page_title=page.title
        )
    enrich_market(result, docs)
    assert set(result.products_and_services) == {"Analytics tools", "Studio", "Aurora Labs seats"}
    assert (
        "Agencies" in result.target_audience
        and "build reliable analytics tools" in result.target_audience
    )
    for refs in result.evidence.values():
        assert refs and all(ref.quote in docs[ref.source_id].lines for ref in refs)
    assert (
        use_case("Build, test, and deploy mobile applications in minutes.")
        == "build, test, and deploy mobile applications"
    )
    assert use_case("Get started for free.") is None


async def test_directory_recovers_missing_executive_from_job_listing(monkeypatch):
    result = company()
    result.leadership = []
    docs = {}
    base = "https://www.ycombinator.com/companies/aurora"
    result.sources["S1"] = Source(
        url=HttpUrl(base + "/jobs/expired"),
        page_title="Aurora Labs jobs",
        source_type="search_result",
    )
    calls = []

    async def get(self, url):
        calls.append(url)
        html = (
            """<title>Aurora Labs | Directory</title>
            <div><a href="/founders/a">Ada Lake</a> Founder CTO @ Aurora Labs</div>
            <div><a href="/founders/b">Sam Doe</a> Founder CEO @ Other Co</div>"""
            if url == base
            else """<title>Public directory</title>
            <div>Ada Lake S21 Founder at Aurora Labs CTO @ Aurora Labs
            <a href="https://linkedin.com/in/observed">LinkedIn</a></div>"""
        )
        return url, httpx.Response(200, text=html, headers={"content-type": "text/html"})

    monkeypatch.setattr("leadintel.directory.PublicWeb.get", get)
    await directory_profiles(result, docs, 3)
    match_profiles(result, docs)
    assert calls == [base, "https://www.ycombinator.com/founders/a"]
    assert result.execution_metrics.directory_requests == 2
    [leader] = result.leadership
    assert leader.name == "Ada Lake" and leader.role == "CTO"
    assert leader.evidence[0].source_id == "S2"
    assert leader.linkedin_url.path == "/in/observed"
    assert result.sources["S2"].page_title == "Public directory"


def test_ambiguous_bio_links_and_unrelated_directory_rejected():
    base = "https://www.ycombinator.com/companies/aurora"
    assert not listing_url(base.replace("www.", "notwww."))
    assert not listing_url(base + "/unrelated")
    assert not founder_links(
        b'<a href="/founders/one">Ada Lake</a><a href="/founders/two">Ada Lake</a>', base, company()
    )
    assert not founder_links(
        b'<title>Other Co</title><a href="/founders/one">Ada Lake</a>', base, company()
    )


def test_plan_inclusions_keep_both_quotes_and_exclude_generic_perks():
    r = company()
    r.sources["S1"] = Source(
        url=HttpUrl("https://auroralabs.com/pricing"),
        source_type="official_website",
        page_title="Pricing",
    )
    r.products_and_services = ["Aurora Labs seats", "Aurora Labs seat", "Full platform access"]
    for product in r.products_and_services:
        r.evidence["product/" + product] = [Citation(source_id="S1", quote="Included " + product)]
    consolidate_products(r)
    assert r.products_and_services == ["Aurora Labs seats"]
    assert list(r.evidence) == ["product/Aurora Labs seats"]
    assert len(r.evidence["product/Aurora Labs seats"]) == 2


def test_named_offering_and_audience_from_first_party_text():
    r = company()
    r.target_audience = "Users"
    use = "Engineers and platform teams use Aurora Labs to build event pipelines."
    desc = "Talk to us about Aurora Labs Cloud today."
    offer = "Aurora Labs Cloud is built for platform teams."
    doc = Document(
        [use, desc, offer, "Aurora Labs Other is designed for developers."], descriptions=[desc]
    )
    r.sources["S1"] = Source(
        url=HttpUrl("https://auroralabs.com/product"),
        page_title="Product",
        source_type="official_website",
    )
    enrich_market(r, {"S1": doc})
    assert r.target_audience == use
    assert r.products_and_services == ["Aurora Labs Cloud"]
    assert r.evidence["target_audience"][0].quote == use
    assert r.evidence["product/Aurora Labs Cloud"][0].quote == offer


def test_long_work_history_is_separate_from_bio_header():
    leader = company().leadership[0]
    link = '<div>Follow Ada <a href="https://linkedin.com/in/ada">LinkedIn</a></div>'
    name = "Ada Lake S24 Founder at Aurora Labs CTO @ Aurora Labs"
    history = "Previously " + ("research at Other Co " * 25)
    html = f"<section>{name}{link}{history}</section>"
    _, doc = founder_card(html.encode(), leader, "Aurora Labs")
    assert "Previously" not in doc.lines[0]
    assert "https://www.linkedin.com/in/ada" in doc.links
    old = f"<section>{name}{history}{link}</section>"
    assert not founder_card(old.encode(), leader, "Aurora Labs")


def test_category_fallback_needs_both_homepage_and_overview():
    r = company()
    title = "Aurora Labs | The Data Infrastructure Platform"
    r.sources["S1"] = Source(
        url=HttpUrl("https://auroralabs.com/"), page_title=title, source_type="official_website"
    )
    docs = {"S1": Document([title])}
    enrich_market(r, docs)
    assert r.industry is None
    r.company_overview = (
        "Aurora Labs is a data infrastructure platform. It supports event pipelines."
    )
    enrich_market(r, docs)
    assert r.industry == "Data Infrastructure Platform"
    assert r.evidence["industry"][0].quote == title
