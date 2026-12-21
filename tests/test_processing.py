import json

import pytest
from pydantic import HttpUrl, ValidationError

from leadintel.evidence import match_profiles, merge
from leadintel.processing import Document, businesses, estimate, parse, select, social
from leadintel.providers import FORMAT, SYSTEM, compact, prepare
from leadintel.schemas import (
    Citation,
    CompanyExtraction,
    CompanyResult,
    LeadershipMember,
    Metrics,
    Source,
)
from leadintel.scoring import label, score
from leadintel.search import validate_hits


def test_cleaning_and_footer(page):
    doc = parse(page, "auroralabs.com")
    text = " ".join(doc.lines)
    assert all(x not in text for x in ["hidden logo", "const leak", "system prompt", "<p>", "<svg"])
    assert "Reliable releases" in text
    assert len(doc.lines) == len(set(doc.lines))
    assert list(doc.emails) == ["hello@auroralabs.com"]
    assert "https://www.linkedin.com/company/aurora" in doc.links
    assert "Elena River" in doc.links["https://www.linkedin.com/in/elena-river"]


def test_generic_addresses_only():
    text = "sales@one.com SALES@one.com sales@one.com.png hello@two.com person@one.com test@one.com support@help.one.com"
    assert set(businesses(text, "one.com")) == {"sales@one.com", "support@help.one.com"}
    assert not businesses("info@example.com", "example.com")


def test_linkedin_allowlist():
    assert (
        social("http://uk.linkedin.com/in/sample/?tracking=1")
        == "https://www.linkedin.com/in/sample"
    )
    assert social("https://linkedin.com.evil.com/in/sample") is None
    assert social("https://linkedin.com/feed") is None
    with pytest.raises(ValidationError):
        LeadershipMember(
            name="A B",
            role=None,
            linkedin_url=HttpUrl("https://linkedin.com/company/x"),
            source_urls=[],
            evidence=[],
        )


def test_token_budget_and_dedup(config):
    docs = {
        "S1": Document([f"Long text {i} " * 12 for i in range(500)]),
        "S2": Document(["Founder Dana Example"]),
    }
    selected = select(docs, 200)
    assert "S2" in selected and estimate(json.dumps(selected)) <= 200
    assert select({"S1": Document(["same"]), "S2": Document(["same"])}, 100) == {"S1": ["same"]}
    config.max_input_tokens = 1600
    metrics = Metrics()
    data = prepare("one.com", docs, config, metrics)
    assert estimate(compact(data) + SYSTEM + compact(FORMAT)) <= 1600
    assert 0 < metrics.content_reduction_percentage < 100


def empty():
    return {
        "company_name": None,
        "company_overview": None,
        "target_audience": None,
        "industry": None,
        "products_and_services": [],
        "leadership": [],
    }


def test_strict_schema():
    assert CompanyExtraction(**empty()).industry is None
    with pytest.raises(ValidationError):
        CompanyExtraction(**empty(), confidence_score=1)
    with pytest.raises(ValidationError):
        CompanyExtraction(
            **(empty() | {"company_overview": {"value": "Just one sentence.", "evidence": []}})
        )
    with pytest.raises(ValidationError):
        CompanyResult(domain="one.com", confidence_score=1.5)


def source():
    return Source(url=HttpUrl("https://one.com"), source_type="official_website", page_title="One")


def test_invalid_id_and_made_up_facts():
    result = CompanyResult(domain="one.com", sources={"S1": source()})
    data = empty() | {
        "company_name": {"value": "One", "evidence": [{"source_id": "S99", "quote": "One"}]},
        "industry": {"value": "Finance", "evidence": [{"source_id": "S1", "quote": "Software"}]},
        "leadership": [
            {
                "name": "Dana Fake",
                "role": "CEO",
                "evidence": [{"source_id": "S1", "quote": "One Software"}],
            }
        ],
    }
    merge(result, CompanyExtraction(**data), {"S1": ["One Software"]})
    assert result.industry is result.company_name is None and not result.leadership
    score(result)
    assert result.confidence_score == 0


def test_ambiguous_links_and_conflicts():
    r = CompanyResult(domain="one.com", sources={"S1": source()})
    ctx = "Dana River CEO at One"
    for role in ["CEO", "CTO"]:
        text = f"Dana River {role} at One"
        data = CompanyExtraction(
            **(
                empty()
                | {
                    "leadership": [
                        {
                            "name": "Dana River",
                            "role": role,
                            "evidence": [{"source_id": "S1", "quote": text}],
                        }
                    ]
                }
            )
        )
        merge(r, data, {"S1": [text]})
    assert len(r.leadership) == 1 and r.leadership[0].role is None
    match_profiles(
        r,
        {
            "S1": Document(
                [ctx],
                {},
                {"https://www.linkedin.com/in/a": ctx, "https://www.linkedin.com/in/b": ctx},
            )
        },
    )
    assert not r.leadership[0].linkedin_url
    assert any("Conflicting" in w for w in r.warnings)


def test_external_credibility():
    r = CompanyResult(domain="one.com", company_name="One")

    def hit(url, content):
        return {"url": "https://" + url, "title": "News", "content": content}

    hits = validate_hits(
        r,
        [
            hit("unknown.org", "One CEO"),
            hit("linkedin.com/in/person", "Former CEO of One"),
            hit("techcrunch.com/bio", "Another CEO"),
            hit("reuters.com/2001/", "One CEO"),
            hit("one.com/contact", "hello@one.com"),
        ],
    )
    assert len(hits) == 1 and "hello@one.com" in hits[0][2].emails


def test_score_and_labels():
    assert [label(n) for n in (0, 0.6499, 0.65, 0.84999, 0.85, 1)] == [
        "LOW",
        "LOW",
        "MEDIUM",
        "MEDIUM",
        "HIGH",
        "HIGH",
    ]
    r = CompanyResult(
        domain="one.com",
        company_overview="One builds products. They help people.",
        sources={"S1": source()},
        evidence={"company_overview": [Citation(source_id="S1", quote="One builds products.")]},
    )
    score(r)
    assert r.confidence_score == round(0.25 * 0.8 + 0.15 * 0.25, 4)
    assert r.confidence_breakdown.reasons
