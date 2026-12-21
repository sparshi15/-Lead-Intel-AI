"""Small holdout fixtures for routing, attribution and follow-up extraction."""

import time
from types import SimpleNamespace

import pytest
from pydantic import HttpUrl, ValidationError

from leadintel.evidence import merge
from leadintel.market import enrich_market
from leadintel.processing import Document, leadership_lines
from leadintel.providers import decode
from leadintel.schemas import CompanyExtraction, CompanyResult, Source
from leadintel.urls import Link, rank
from leadintel.workflow import AgentState, resolve_profiles


def company():
    return CompanyResult(
        domain="clover.org",
        company_name="Clover",
        sources={
            "S1": Source(
                url=HttpUrl("https://clover.org/"),
                page_title="Clover",
                source_type="official_website",
            )
        },
    )


@pytest.mark.parametrize(
    "path",
    [
        "docs/guides/cost-control",
        "docs/guides/platform/compute",
        "docs/reference/team",
        "documentation/manage",
    ],
)
def test_docs_not_for_leadership(path):
    assert rank(Link("https://clover.org/" + path, 1, "Company", "nav"), {"leadership"}) == 0
    assert rank(Link("https://docs.clover.org/support", 1), {"contact"}) > 50


def test_followup_payload_and_schema_boundary():
    docs = {
        "S1": Document(["About the company", "Wholesale cocoa", "Ada Lake, CTO at Clover"]),
        "S2": Document(["Joe Mora, CEO at Clover", "Upgrade your account"]),
    }
    new = leadership_lines(docs, {"S1": ["Ada Lake, CTO at Clover"]})
    assert list(new) == ["S2"] and new["S2"].lines == ["Joe Mora, CEO at Clover"]
    with pytest.raises(ValidationError):
        decode(
            {"choices": [{"message": {"content": '{"leadership":[],"industry":"override"}'}}]},
            leadership_only=True,
        )


def test_overview_cannot_swap_two_companies_products():
    r = company()
    lines = ["Clover sells design software.", "Another vendor sells medical equipment."]
    data = CompanyExtraction(
        company_name=None,
        target_audience=None,
        industry=None,
        leadership=[],
        products_and_services=[],
        company_overview=dict(
            value="Clover sells medical equipment. Another vendor sells design software.",
            evidence=[dict(source_id="S1", quote=line) for line in lines],
        ),
    )
    merge(r, data, {"S1": lines})
    assert r.company_overview is None


def test_separate_attribution_for_repeated_title():
    r = company()
    for role in ("CEO", "CFO", "CEO"):
        quote = f"Ari Finch, {role} at Clover"
        data = CompanyExtraction(
            company_name=None,
            target_audience=None,
            industry=None,
            products_and_services=[],
            company_overview=None,
            leadership=[
                dict(name="Ari Finch", role=role, evidence=[dict(source_id="S1", quote=quote)])
            ],
        )
        merge(r, data, {"S1": [quote]})
    assert r.leadership[0].role is None


def test_homepage_tagline_needs_independent_description():
    r = company()
    line = "description Analytics tools for retailers"
    enrich_market(r, {"S1": Document([line], descriptions=[])})
    assert not r.company_overview
    action = "Build analytics tools with Clover for monthly reporting."
    enrich_market(r, {"S1": Document([line, action], descriptions=[action])})
    assert (
        r.company_overview
        == "Clover offers analytics tools for retailers. Users can build analytics tools with Clover for monthly reporting."
    )


async def test_linked_bio_precedes_paid_lookup(config, monkeypatch):
    from leadintel.schemas import LeadershipMember

    r = company()
    r.leadership = [
        LeadershipMember(
            name="Ada Gray", role="CEO", linkedin_url=None, source_urls=[], evidence=[]
        )
    ]

    async def directory(result, docs, budget):
        docs["S2"] = Document(
            ["Ada Gray Founder CEO @ Clover"],
            links={"https://www.linkedin.com/in/ada": "Ada Gray Founder CEO @ Clover"},
        )
        r.sources["S2"] = Source(
            url=HttpUrl("https://www.ycombinator.com/founders/ada"),
            source_type="public_directory",
            page_title="Public bio",
        )

    async def search(*args):
        pytest.fail("No paid query needed")

    monkeypatch.setattr("leadintel.workflow.directory_profiles", directory)
    state = AgentState(
        r, config, None, SimpleNamespace(search=search), time.monotonic(), lambda *a: None
    )
    await resolve_profiles(state)
    assert r.leadership[0].linkedin_url.path == "/in/ada"


def test_homepage_list_requires_separate_support_for_each_item():
    r = company()
    title = "Clover | The Analytics Platform"
    r.sources["S1"].page_title = title
    r.sources["S2"] = Source(
        url=HttpUrl("https://clover.org/careers"),
        page_title="Careers",
        source_type="official_website",
    )
    desc = "Build reports with a data warehouse, Charts, Alerts, Filters, Connectors, Projects, Scripts and External tools."
    line = "Start with a data warehouse. Add Charts, Alerts, Filters, Connectors, Projects and Scripts."
    docs = {
        "S1": Document([title, desc, line, "Connect with External tools."], descriptions=[desc]),
        "S2": Document(["Clover is the community that builds software."]),
    }
    enrich_market(r, docs)
    assert r.products_and_services == [
        "data warehouse",
        "Charts",
        "Alerts",
        "Filters",
        "Connectors",
        "Projects",
        "Scripts",
    ]
    assert r.evidence["product/Charts"][0].quote == desc
    assert r.company_overview.startswith("Clover is an analytics platform.")
    assert r.industry == "Analytics Platform"
    enrich_market(r, docs)
    assert len(r.products_and_services) == 7


def test_no_products_from_integrations_or_negated_list():
    for desc in (
        "Connect your system with Chats, Boards and Charts.",
        "Build reports with no Chats, Boards and Charts.",
    ):
        r = company()
        enrich_market(
            r, {"S1": Document([desc, "Add Chats, Boards and Charts."], descriptions=[desc])}
        )
        assert not r.products_and_services


@pytest.mark.parametrize("prefix", ["Healthcare teams and ", "Creators and ", ""])
def test_audience_cannot_add_unquoted_buyer_segment(prefix):
    r = company()
    lines = ["For teams building and shipping applications together", "Contact us for training."]
    data = CompanyExtraction(
        company_name=None,
        industry=None,
        company_overview=None,
        leadership=[],
        products_and_services=[],
        target_audience=dict(
            value=prefix + "teams building and shipping applications",
            evidence=[dict(source_id="S1", quote=line) for line in lines],
        ),
    )
    merge(r, data, {"S1": lines})
    if prefix:
        assert not r.target_audience
    else:
        assert r.target_audience and len(r.evidence["target_audience"]) == 1


async def test_third_round_does_not_replay_first_round_leadership(config):
    from leadintel.workflow import extract_company_data, validate_evidence

    r = company()
    state = AgentState(
        r,
        config,
        None,
        None,
        time.monotonic(),
        lambda *args: None,
        extracted=True,
        missing_fields={"leadership"},
    )
    state.company_data = CompanyExtraction(
        company_name=None,
        company_overview=None,
        target_audience=None,
        industry=None,
        products_and_services=[],
        leadership=[],
    )
    for line in ["Ada Lake, CTO at Clover", "Jean Cole, CEO at Clover"]:
        state.sent = {"S1": [line]}
        validate_evidence(state)
    state.cleaned_documents = {
        "S1": Document(["Ada Lake, CTO at Clover", "Jean Cole, CEO at Clover"])
    }
    assert await extract_company_data(state) == {"company_data": None}
    assert "Skipped extraction" in r.decisions[-1]


def test_selection_metrics_accumulate_across_different_contracts(config):
    from leadintel.providers import prepare

    m = company().execution_metrics
    docs = {"S1": Document(["Ada Lane CEO at Clover"])}
    prepare("clover.org", docs, config, m)
    before, after = m.estimated_tokens_before, m.estimated_tokens_after
    prepare("clover.org", docs, config, m, leadership_for="Clover")
    assert (m.estimated_tokens_before, m.estimated_tokens_after) == (before * 2, after * 2)


def test_tagline_when_brand_is_only_in_full_cited_action():
    from leadintel.evidence import normalize_overview
    from leadintel.schemas import Citation

    r = company()
    r.target_audience = "Developers"
    original = "Analytics tools for developers. Build, test, and deploy analytics tools in minutes."
    r.company_overview = original
    first, action = original.split(". ")
    refs = [
        Citation(source_id="S1", quote=first),
        Citation(source_id="S1", quote=action[:-1] + " with Another Company"),
    ]
    r.evidence["company_overview"] = refs
    normalize_overview(r)
    assert r.company_overview == original
    refs[1].quote = action[:-1] + " with Clover"
    normalize_overview(r)
    assert (
        r.company_overview
        == "Clover offers analytics tools for developers. Users can build, test, and deploy analytics tools in minutes."
    )
