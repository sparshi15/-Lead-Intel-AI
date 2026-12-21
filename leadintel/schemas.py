"""Strict provider contract and separate application-owned public result types."""

import re
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    HttpUrl,
    field_validator,
    model_validator,
)


class Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, allow_inf_nan=False
    )


class Citation(Strict):
    source_id: str
    quote: str


class Claim(Strict):
    value: str
    evidence: list[Citation]


class Person(Strict):
    name: str
    role: str | None
    evidence: list[Citation]


def sentences(value: str) -> list[str]:
    # Keep common abbreviations inside sentences. Conservative for ambiguous punctuation.
    masked = re.sub(r"\b(Inc|Ltd|Corp|Dr|Mr|Ms|e\.g|i\.e)\.(?=\s+\w)", r"\1∎", value)
    return [s.replace("∎", ".") for s in re.split(r"(?<=[.!?])\s+", masked)]


class Facts(Strict):
    company_name: Claim | None
    target_audience: Claim | None
    products_and_services: list[Claim]
    industry: Claim | None
    leadership: list[Person]


class OverviewPair(Strict):
    description: Claim
    offering: Claim

    def combine(self) -> Claim | None:
        """Select a full, distinct sentence per field without discarding unrelated facts."""
        parts: list[str] = []
        refs: list[Citation] = []
        for claim in (self.description, self.offering):
            for sentence in sentences(claim.value):
                if len(sentence.split()) < 3:
                    continue
                if not sentence.endswith((".", "!", "?")):
                    sentence += "."
                if parts and parts[0].casefold() == sentence.casefold():
                    continue
                parts.append(sentence)
                refs.extend(c for c in claim.evidence if c not in refs)
                break
            else:
                return None
        return Claim(value=" ".join(parts), evidence=refs)


class LeadershipExtraction(Strict):
    leadership: list[Person]


class ProviderExtraction(Facts):
    company_overview: OverviewPair | None


class CompanyExtraction(Facts):
    company_overview: Claim | None

    @field_validator("company_overview")
    @classmethod
    def two_sentences(cls, v: Claim | None) -> Claim | None:
        if v:
            parts = sentences(v.value)
            if len(parts) != 2 or any(len(p.split()) < 3 or p[-1] not in ".!?" for p in parts):
                raise ValueError("Provide two complete sentences or null")
        return v


Score = Annotated[float, Field(ge=0, le=1)]
Status = Literal["success", "partial", "failed", "blocked", "crawl_only"]


class Source(Strict):
    url: HttpUrl
    source_type: Literal["official_website", "search_result", "public_directory"]
    page_title: str
    http_status: int | None = None
    search_excerpt: str | None = None


class ContactPoint(Strict):
    email: EmailStr
    category: str
    source_url: HttpUrl
    source_type: Literal["official_website", "search_result"]
    context: str


class LeadershipMember(Strict):
    name: str
    role: str | None
    linkedin_url: HttpUrl | None
    linkedin_evidence: Citation | None = None
    source_urls: list[HttpUrl]
    evidence: list[Citation]

    @field_validator("linkedin_url")
    @classmethod
    def profile_only(cls, v: HttpUrl | None) -> HttpUrl | None:
        if v and (
            v.scheme != "https"
            or v.host != "www.linkedin.com"
            or not re.fullmatch(r"/in/[\w%-]+/?", v.path or "")
            or v.query
            or v.fragment
            or v.username
            or v.port != 443
        ):
            raise ValueError("Expected a canonical LinkedIn profile")
        return v


class Breakdown(Strict):
    company_overview: Score = 0.0
    target_audience: Score = 0.0
    contact_information: Score = 0.0
    leadership: Score = 0.0
    source_reliability: Score = 0.0
    reasons: list[str] = []


class RequestUsage(Strict):
    provider: Literal["groq", "tavily"]
    model: str | None
    retry_count: int
    duration_seconds: float = 0
    status: str = "interrupted"
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost_usd: float | None = None


class Metrics(Strict):
    pages_discovered: int = 0
    pages_attempted: int = 0
    pages_scraped: int = 0
    pages_failed: int = 0
    pages_duplicate: int = 0
    directory_requests: int = 0
    raw_html_bytes: int = 0
    cleaned_text_bytes: int = 0
    estimated_tokens_before: int = 0
    estimated_tokens_after: int = 0
    content_reduction_percentage: float = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_llm_cost_usd: float | None = None
    estimated_search_cost_usd: float | None = None
    estimated_total_cost_usd: float | None = None
    search_requests: int = 0
    execution_time_seconds: float = 0
    requests: list[RequestUsage] = []


class CompanyResult(Strict):
    domain: str
    company_name: str | None = None
    status: Status = "failed"
    company_overview: str | None = None
    target_audience: str | None = None
    industry: str | None = None
    products_and_services: list[str] = []
    contact_emails: list[ContactPoint] = []
    leadership: list[LeadershipMember] = []
    confidence_score: Score = 0.0
    confidence_label: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    confidence_breakdown: Breakdown = Field(default_factory=Breakdown)
    sources: dict[str, Source] = {}
    evidence: dict[str, list[Citation]] = {}
    company_linkedin_urls: list[HttpUrl] = []
    company_linkedin_sources: dict[str, list[str]] = {}
    execution_metrics: Metrics = Field(default_factory=Metrics)
    errors: list[str] = []
    warnings: list[str] = []
    decisions: list[str] = []
    extracted_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def known_references(self):
        """Reject dangling provenance before a recovered row can enter a new report."""
        refs = [c for values in self.evidence.values() for c in values]
        urls = {s.url for s in self.sources.values()}
        for p in self.leadership:
            refs.extend(p.evidence)
            if p.linkedin_evidence:
                refs.append(p.linkedin_evidence)
            if any(url not in urls for url in p.source_urls):
                raise ValueError("Unknown leadership source URL")
        if any(c.source_id not in self.sources for c in refs):
            raise ValueError("Unknown evidence source ID")
        if any(c.source_url not in urls for c in self.contact_emails):
            raise ValueError("Unknown email source URL")
        if any(
            sid not in self.sources for ids in self.company_linkedin_sources.values() for sid in ids
        ):
            raise ValueError("Unknown company profile source ID")
        return self
