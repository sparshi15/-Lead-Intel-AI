"""Conditional queries and conservative filtering of public snippets only."""

import re
from datetime import UTC, datetime
from urllib.parse import urlsplit

from .evidence import EXCLUDE, contains, profile_header, profile_matches
from .processing import Document, businesses, clean, social, unique_lines
from .schemas import CompanyResult
from .urls import internal, public_url, site

PUBLICATIONS = {
    "reuters.com",
    "techcrunch.com",
    "bloomberg.com",
    "forbes.com",
    "businesswire.com",
    "prnewswire.com",
    "ycombinator.com",
    "businessinsider.com",
}


def queries(result: CompanyResult, missing: set[str]) -> list[str]:
    name = result.company_name or site(result.domain).split(".")[0]
    terms = []
    if "leadership" in missing:
        terms.append(f'"{name}" CEO co-founder founders CTO')
    if "contact" in missing:
        terms.append(f"site:{result.domain} contact sales support email")
    if missing & {"overview", "audience", "products"}:
        terms.append(f"site:{result.domain} about products customers use cases")
    return terms


def validate_hits(result: CompanyResult, hits: list[dict]) -> list[tuple[str, str, Document]]:
    name = result.company_name or site(result.domain).split(".")[0]
    ranked = []
    for item in hits:
        if not all(isinstance(item.get(k), str) for k in ("title", "url", "content")):
            continue
        try:
            url = public_url(item["url"])
        except ValueError:
            continue
        title = clean(item["title"])[:200]
        text = clean(title + " " + item["content"][:900])
        host = urlsplit(url).netloc
        when = str(item.get("published_date") or "") + " " + url
        years = re.findall(r"\b20\d{2}\b", when)
        profile = social(url)
        is_profile = bool(profile and profile.startswith("https://www.linkedin.com/in/"))
        if is_profile:
            text = profile_header(text)
        if EXCLUDE.search(text) or (years and max(map(int, years)) < datetime.now(UTC).year - 2):
            continue
        links = {}
        if internal(url, result.domain):
            priority = 0
        elif not contains(name, text):
            continue
        elif is_profile:
            if not any(
                profile_matches(p.name, p.role, name, title, text) for p in result.leadership
            ):
                continue
            priority = 1
            url = profile
            links[url] = text
        elif site(host) in PUBLICATIONS:
            priority = 2
        else:
            continue
        lines = unique_lines([text])
        if lines:
            ranked.append(
                (priority, url, title, Document(lines, businesses(text, result.domain), links))
            )
    return [(url, title, doc) for _, url, title, doc in sorted(ranked, key=lambda hit: hit[0])]
