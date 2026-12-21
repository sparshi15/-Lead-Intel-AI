"""Optional public founder-card verification from discovered directory links only."""

import asyncio
import re
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup
from pydantic import HttpUrl

from .evidence import contains, profile_header, profile_matches
from .network import PublicWeb
from .processing import Document, clean, nearby, social
from .retry import Failure
from .schemas import Citation, CompanyResult, LeadershipMember, Source
from .urls import public_url

DIRECTORY = "www.ycombinator.com"


def directory_url(url: str, section: str) -> bool:
    parsed = urlsplit(url)
    return (
        parsed.scheme == "https"
        and parsed.netloc == DIRECTORY
        and parsed.path.startswith("/" + section + "/")
    )


def listing_url(url: str) -> str | None:
    """A job result can outlive the job. Verify the enclosing company listing."""
    if not directory_url(url, "companies"):
        return None
    path = urlsplit(url).path
    m = re.fullmatch(r"(/companies/[\w-]+)(?:/jobs(?:/.*)?)?/?", path)
    return f"https://{DIRECTORY}{m[1]}" if m else None


def founder_links(
    html: bytes, base: str, result: CompanyResult
) -> list[tuple[LeadershipMember, str]]:
    """Keep only unambiguous, named bios. Require explicit affiliation for new people."""
    soup = BeautifulSoup(html, "lxml")
    brand = result.company_name
    if not brand or (soup.title and not contains(brand, soup.title.get_text(" ", strip=True))):
        return []
    known = {p.name.casefold(): p for p in result.leadership}
    found = {}
    ambiguous = set()
    for a in soup.select("a[href]"):
        try:
            url = public_url(urljoin(base, a["href"]))
        except ValueError:
            continue
        if not directory_url(url, "founders"):
            continue
        name = clean(a.get_text(" ", strip=True))
        if not re.fullmatch(r"[\w.'’ -]{3,90}", name) or len(name.split()) < 2:
            continue
        key = name.casefold()
        person = known.get(key)
        if person and (person.linkedin_url or not person.role):
            continue
        if not person:
            context = nearby(a)
            role = re.search(r"\b(?:CEO|CTO|COO|CPO|CFO|CMO)\b", context)
            if not role or not profile_matches(name, role[0], brand, "", context):
                continue
            person = LeadershipMember(
                name=name, role=role[0], linkedin_url=None, source_urls=[], evidence=[]
            )
        if key in found and found[key][1] != url:
            ambiguous.add(key)
        found[key] = person, url
    return sorted(
        (item for key, item in found.items() if key not in ambiguous),
        key=lambda item: item[0].name.casefold() not in known,
    )


def founder_card(html: bytes, person: LeadershipMember, brand: str) -> tuple[str, Document] | None:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.select("svg,script,style,nav,footer,[hidden]"):
        tag.decompose()
    matches = {}
    for a in soup.select("a[href]"):
        link = social(a["href"])
        if not link or not link.startswith("https://www.linkedin.com/in/"):
            continue
        # A bio may put the current job and the profile link before a long work history.
        # Inspect only a short, named header that actually contains this link.
        label = clean(a.get_text(" ", strip=True))
        for parent in a.parents:
            if parent.name in ("body", "html"):
                break
            text = clean(parent.get_text(" ", strip=True))
            if len(text) > 1200:
                break
            header = profile_header(text)
            if label and label not in header:
                continue
            if profile_matches(person.name, person.role, brand, "", header):
                matches[link] = header
                break
    if len(matches) == 1:
        title = clean(soup.title.get_text(" ", strip=True)) if soup.title else ""
        return title, Document(list(matches.values()), links=matches)
    return None


async def directory_profiles(result: CompanyResult, docs: dict[str, Document], budget: int) -> None:
    """Use a previously retrieved directory result and at most two linked bios."""
    if not result.company_name or budget < 2:
        return
    listings = {
        url
        for s in result.sources.values()
        if s.source_type == "search_result" and (url := listing_url(str(s.url)))
    }
    if len(listings) != 1:
        return
    web = PublicWeb(DIRECTORY)

    async def read(url: str, section: str) -> tuple[str, bytes]:
        result.execution_metrics.directory_requests += 1
        final, response = await web.get(url)
        if (
            not directory_url(final, section)
            or "html" not in response.headers.get("content-type", "")
            or "noindex" in response.headers.get("x-robots-tag", "").lower()
            or re.search(rb"<meta[^>]+noindex", response.content, re.I)
        ):
            raise Failure("Directory page unavailable for verification")
        return final, response.content

    try:
        url, html = await read(listings.pop(), "companies")
        linked = await asyncio.to_thread(founder_links, html, url, result)
        for person, href in linked[: min(budget - 1, 2)]:
            try:
                final, html = await read(href, "founders")
            except Failure:
                result.warnings.append(f"Directory bio unavailable for {person.name}")
                continue
            card = await asyncio.to_thread(founder_card, html, person, result.company_name)
            if not card:
                continue
            title, doc = card
            sid = f"S{len(result.sources) + 1}"
            result.sources[sid] = Source(
                url=HttpUrl(final),
                source_type="public_directory",
                page_title=title,
                http_status=200,
            )
            docs[sid] = doc
            if person not in result.leadership:
                person.evidence = [Citation(source_id=sid, quote=doc.lines[0])]
                person.source_urls = [HttpUrl(final)]
                result.leadership.append(person)
    finally:
        await web.close()
