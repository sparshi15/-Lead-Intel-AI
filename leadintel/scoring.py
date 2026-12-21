"""Explainable evidence and completeness heuristic."""

import re

from .schemas import Breakdown, CompanyResult


def label(score: float) -> str:
    return "HIGH" if score >= 0.85 else "MEDIUM" if score >= 0.65 else "LOW"


def score(r: CompanyResult) -> None:
    b = Breakdown()
    if r.company_overview and r.evidence.get("company_overview"):
        b.company_overview = 0.8 + 0.2 * bool(r.products_and_services)
    if r.target_audience and r.evidence.get("target_audience"):
        segment = re.search(
            r"\b(teams?|developers?|engineers?|users?|industries|businesses|companies|enterprises?|organizations?|agencies|startups?|designers?|students?|professionals?|managers?|creators?|retailers?)\b",
            r.target_audience,
            re.I,
        )
        use_case = re.search(
            r"\b(?:who|using|need|use|build|design|deploy|manage|create|integrate|automate|test|deliver|analy[sz]e|develop|monitor|scale|maintain|track|sell|connect|run|building|designing|managing|creating|developing|deploying|testing|automating|tracking|selling)\b\s+\w+",
            r.target_audience,
            re.I,
        )
        b.target_audience = round(0.6 + 0.2 * bool(segment) + 0.2 * bool(use_case), 2)
    if r.contact_emails:
        b.contact_information = (
            1.0 if any(c.source_type == "official_website" for c in r.contact_emails) else 0.6
        )
    if r.leadership:
        b.leadership = round(
            sum(
                (0.5 + 0.35 * bool(p.role) + 0.15 * bool(p.linkedin_url and p.linkedin_evidence))
                if p.evidence
                else 0
                for p in r.leadership
            )
            / len(r.leadership),
            4,
        )
    citations = [c for refs in r.evidence.values() for c in refs] + [
        c for p in r.leadership for c in p.evidence
    ]
    citations.extend(
        p.linkedin_evidence for p in r.leadership if p.linkedin_url and p.linkedin_evidence
    )
    sources = [r.sources[c.source_id].source_type for c in citations] + [
        c.source_type for c in r.contact_emails
    ]
    components = [b.company_overview, b.target_audience, b.contact_information, b.leadership]
    if sources:
        share = sources.count("official_website") / len(sources)
        coverage = sum(x > 0 for x in components) / 4
        penalty = 0.25 * any(w.startswith(("Conflicting", "Ambiguous")) for w in r.warnings)
        b.source_reliability = round(max(0, (0.55 + 0.45 * share) * coverage - penalty), 4)
    reasons = [
        "Overview or named products missing",
        "Audience, user segment or use case unclear",
        "No official business email",
        "Missing leaders, roles or profiles",
        "Limited coverage, external sources or conflicts",
    ]
    b.reasons = [
        reason
        for val, reason in zip([*components, b.source_reliability], reasons, strict=True)
        if val < 1
    ]
    r.confidence_breakdown = b
    r.confidence_score = round(
        0.25 * b.company_overview
        + 0.2 * b.target_audience
        + 0.15 * b.contact_information
        + 0.25 * b.leadership
        + 0.15 * b.source_reliability,
        4,
    )
    r.confidence_label = label(r.confidence_score)


def missing(r: CompanyResult) -> set[str]:
    fields = set()
    if not (r.company_name and r.company_overview):
        fields.add("overview")
    if not r.target_audience or len(r.target_audience.split()) < 4:
        fields.add("audience")
    if not r.products_and_services:
        fields.add("products")
    if not r.contact_emails:
        fields.add("contact")
    if not r.leadership or any(not p.role for p in r.leadership):
        fields.add("leadership")
    if any(not p.linkedin_url for p in r.leadership):
        fields.add("profiles")
    return fields
