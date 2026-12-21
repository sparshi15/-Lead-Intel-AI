"""One bounded LangGraph run per company. State is private to this invocation."""

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from langgraph.graph import END, START, StateGraph
from pydantic import HttpUrl

from .browser import Crawler, Page
from .config import Settings
from .directory import directory_profiles, listing_url
from .evidence import add_contacts, match_profiles, merge
from .market import enrich_market
from .processing import Document, leadership_lines, parse
from .providers import Providers, prepare
from .retry import Blocked, Failure
from .schemas import CompanyExtraction, CompanyResult, Source
from .scoring import missing, score
from .search import PUBLICATIONS, queries, validate_hits
from .urls import Link, discover, key, rank, start_url
from .usage import summarize


@dataclass
class AgentState:
    result: CompanyResult
    settings: Settings
    crawler: Crawler
    api: Providers
    started: float
    progress: Callable[[CompanyResult, str], None]
    normalized_url: str = ""
    discovered_urls: dict[str, Link] = field(default_factory=dict)
    visited_urls: set[str] = field(default_factory=set)
    prioritized_urls: list[Link] = field(default_factory=list)
    scraped_pages: list[Page] = field(default_factory=list)
    cleaned_documents: dict[str, Document] = field(default_factory=dict)
    sent: dict[str, list[str]] = field(default_factory=dict)
    submitted: dict[str, list[str]] = field(default_factory=dict)
    company_data: CompanyExtraction | None = None
    missing_fields: set[str] = field(default_factory=set)
    searched: set[str] = field(default_factory=set)
    search_results: list[dict] = field(default_factory=list)
    iteration_count: int = 0
    extracted: bool = False
    model_failed: bool = False
    search_done: bool = False
    search_failed: bool = False
    blocked: bool = False
    action: str = ""

    @property
    def remaining_page_budget(self) -> int:
        m = self.result.execution_metrics
        return self.settings.max_pages_per_domain - m.pages_attempted - m.directory_requests

    @property
    def remaining_search_budget(self) -> int:
        return self.settings.max_search_requests - self.result.execution_metrics.search_requests

    @property
    def deadline(self) -> float:
        return self.started + self.settings.domain_timeout_seconds

    def note(self, message: str) -> None:
        self.result.decisions.append(message)
        self.progress(self.result, message)

    def register(self, url: str, title: str, doc: Document, status: int | None = None) -> bool:
        r = self.result
        if any(str(source.url) == url for source in r.sources.values()):
            r.execution_metrics.pages_duplicate += int(status is not None)
            return False
        sid = f"S{len(r.sources) + 1}"
        r.sources[sid] = Source(
            url=HttpUrl(url),
            source_type="official_website" if status else "search_result",
            page_title=title,
            http_status=status,
            search_excerpt=" ".join(doc.lines)[:1100] if status is None else None,
        )
        add_contacts(r, sid, doc)
        if not doc.lines or any(
            d.lines == doc.lines and d.links == doc.links for d in self.cleaned_documents.values()
        ):
            r.execution_metrics.pages_duplicate += int(status is not None)
            return False
        self.cleaned_documents[sid] = doc
        r.execution_metrics.cleaned_text_bytes += len("\n".join(doc.lines).encode())
        return True

    def enqueue(self, links: list[Link]) -> None:
        for link in links:
            k = key(link.url)
            prev = self.discovered_urls.get(k)
            if not prev or rank(link, set()) > rank(prev, set()):
                self.discovered_urls[k] = link
        self.result.execution_metrics.pages_discovered = len(self.discovered_urls)

    def ordered(self) -> list[Link]:
        gaps = set(self.missing_fields)
        if "profiles" in gaps:
            gaps.add("leadership")
        pool = [
            link
            for k, link in self.discovered_urls.items()
            if k not in self.visited_urls
            and link.depth <= self.settings.max_crawl_depth
            and rank(link, gaps) >= 15
        ]
        return sorted(
            pool, key=lambda link: (-rank(link, gaps), link.depth, len(link.url), link.url)
        )


def validate_input(s: AgentState) -> dict:
    url = start_url(s.normalized_url)
    s.enqueue([Link(url, 0)])
    return {"normalized_url": url}


async def fetch(s: AgentState, link: Link) -> Page | None:
    m = s.result.execution_metrics
    s.visited_urls.add(key(link.url))
    m.pages_attempted += 1
    try:
        page = await s.crawler.fetch(link.url, link.depth, s.deadline)
    except Exception as e:
        m.pages_failed += 1
        detail = str(e) if isinstance(e, Failure) else type(e).__name__
        message = f"{link.url} - {detail}"
        if link.depth:
            s.result.warnings.append(message)
        else:
            s.result.errors.append(message)
            if isinstance(e, Blocked):
                s.result.status = "blocked"
        return None
    s.visited_urls.add(key(page.url))
    m.raw_html_bytes += len(page.html.encode())
    return page


async def fetch_homepage(s: AgentState) -> dict:
    s.note("Loading homepage")
    page = await fetch(s, Link(s.normalized_url, 0))
    return {"scraped_pages": [page] if page else [], "blocked": s.result.status == "blocked"}


async def discover_pages(s: AgentState) -> dict:
    page = s.scraped_pages[0]
    if s.settings.max_crawl_depth and s.remaining_page_budget:
        s.enqueue(await asyncio.to_thread(discover, page.html, page.url, s.result.domain, 1))
        try:
            async with asyncio.timeout(min(10, max(1, (s.deadline - time.monotonic()) * 0.15))):
                s.enqueue(await s.crawler.web.sitemap(page.url))
        except (Failure, TimeoutError, ValueError) as e:
            detail = str(e) if isinstance(e, Failure) else type(e).__name__
            s.result.warnings.append("Sitemap unavailable - " + detail)
    s.note(f"Discovered {len(s.discovered_urls)} relevant URLs including homepage")
    return {"discovered_urls": s.discovered_urls}


def rank_pages(s: AgentState) -> dict:
    count = min(s.remaining_page_budget, s.settings.max_concurrent_pages)
    return {"prioritized_urls": s.ordered()[:count]}


async def crawl_relevant_pages(s: AgentState) -> dict:
    if s.prioritized_urls:
        s.note(f"Fetching {len(s.prioritized_urls)} ranked pages")
    pages = await asyncio.gather(*(fetch(s, link) for link in s.prioritized_urls))
    return {"scraped_pages": s.scraped_pages + [page for page in pages if page]}


async def preprocess_content(s: AgentState) -> dict:
    r = s.result
    for page in s.scraped_pages:
        try:
            doc = await asyncio.to_thread(parse, page, r.domain)
            if s.register(page.url, page.title, doc, page.status):
                r.execution_metrics.pages_scraped += 1
            if page.depth and s.remaining_page_budget and page.depth < s.settings.max_crawl_depth:
                s.enqueue(
                    await asyncio.to_thread(discover, page.html, page.url, r.domain, page.depth + 1)
                )
        except Exception as e:
            r.execution_metrics.pages_failed += 1
            r.warnings.append(f"Parsing {page.url} failed ({type(e).__name__})")
    s.note(f"Cleaned {len(s.cleaned_documents)} distinct sources")
    return {"scraped_pages": [], "iteration_count": s.iteration_count + 1}


async def extract_company_data(s: AgentState) -> dict:
    r = s.result
    if not s.cleaned_documents or s.model_failed:
        return {"company_data": None}
    try:
        docs = s.cleaned_documents
        leadership_for = None
        if s.extracted:
            enrich_market(r, docs)
            gaps = (missing(r) & s.missing_fields) - {"contact", "profiles"}
            if not gaps:
                return {"company_data": None}
            if gaps == {"leadership"}:
                leadership_for = r.company_name or r.domain
                docs = leadership_lines(docs, s.submitted)
                if not docs:
                    s.note("Skipped extraction because new excerpts lack named leadership signals")
                    return {"company_data": None}
        evidence = await asyncio.to_thread(
            prepare, r.domain, docs, s.settings, r.execution_metrics, leadership_for=leadership_for
        )
        if not s.settings.groq_api_key or evidence == s.sent:
            return {"company_data": None, "sent": evidence}
        if leadership_for:
            s.note(f"Requesting leadership only from {len(evidence)} sources")
            data = await s.api.extract(r.domain, evidence, leadership_for=leadership_for)
        else:
            s.note(f"Requesting structured extraction from {len(evidence)} sources")
            data = await s.api.extract(r.domain, evidence)
        return {"company_data": data, "sent": evidence, "extracted": True}
    except Failure as e:
        if not s.settings.groq_api_key:
            return {"company_data": None}
        r.errors.append(f"Extraction failed - {e}")
        return {"company_data": None, "model_failed": True}


def validate_evidence(s: AgentState) -> dict:
    if s.company_data:
        # Validate against this request alone. The cumulative history is for
        # excluding repeats from later leadership requests, never for citations.
        merge(s.result, s.company_data, s.sent)
        for sid, lines in s.sent.items():
            prior = s.submitted.setdefault(sid, [])
            prior.extend(line for line in lines if line not in prior)
        s.note("Checked model claims against submitted evidence")
    if s.extracted:
        enrich_market(s.result, s.cleaned_documents)
    match_profiles(s.result, s.cleaned_documents)
    return {"company_data": None}


def choose_action(s: AgentState, gaps: set[str]) -> tuple[str, str]:
    cfg = s.settings
    if s.deadline - time.monotonic() < 2:
        return "finish", "Time budget nearly exhausted"
    if gaps == {"profiles"} and cfg.search_available and s.remaining_search_budget:
        return "finish", "Only profile verification remains"
    if not gaps and s.result.confidence_score >= cfg.min_confidence_threshold:
        return "finish", "Required evidence and confidence threshold met"
    if s.iteration_count >= cfg.max_agent_iterations:
        return "finish", "Iteration limit reached"
    pending = s.ordered()
    if s.model_failed:
        # Only deterministic contacts can still benefit from a website request.
        if (
            "contact" in gaps
            and s.remaining_page_budget
            and any(rank(link, {"contact"}) > rank(link, set()) for link in pending)
        ):
            return "crawl", "Extraction unavailable, checking business contacts"
        return "finish", "No further extraction possible"
    detail = ", ".join(sorted(gaps)) or "confidence below threshold"
    can_search = (
        cfg.search_available
        and not s.model_failed
        and not s.search_done
        and s.remaining_search_budget
    )
    relevant = [
        p
        for p in pending
        if rank(p, gaps | ({"leadership"} if "profiles" in gaps else set())) > rank(p, set())
    ]
    # Save the last round for search when the website has no targeted pages left.
    last_round = s.iteration_count + 1 == cfg.max_agent_iterations
    if (
        pending
        and s.remaining_page_budget
        and (not can_search or (relevant and not last_round) or not gaps)
    ):
        return "crawl", "More website evidence needed - " + detail
    if can_search and queries(s.result, gaps):
        return "search", "Website evidence insufficient - " + detail
    return "finish", "No further useful actions within budgets - " + detail


def identify_missing_fields(s: AgentState) -> dict:
    score(s.result)
    gaps = missing(s.result)
    action, reason = choose_action(s, gaps)
    s.note(f"{action.capitalize()} - {reason}")
    return {"missing_fields": gaps, "action": action}


def additional_crawling(s: AgentState) -> dict:
    if s.model_failed:
        contacts = [p for p in s.ordered() if rank(p, {"contact"}) > rank(p, set())]
        return {
            "prioritized_urls": contacts[
                : min(s.remaining_page_budget, s.settings.max_concurrent_pages)
            ]
        }
    gaps = s.missing_fields | ({"leadership"} if "profiles" in s.missing_fields else set())
    pending = s.ordered()
    if s.extracted:
        targeted = [link for link in pending if rank(link, gaps) > rank(link, set())]
        pending = targeted or pending
    count = min(s.remaining_page_budget, s.settings.max_concurrent_pages)
    return {"prioritized_urls": pending[:count]}


async def external_search(s: AgentState) -> dict:
    for query in queries(s.result, s.missing_fields):
        if not s.remaining_search_budget or time.monotonic() + 2 >= s.deadline:
            break
        if query in s.searched:
            continue
        s.searched.add(query)
        try:
            allowed = None if "site:" in query else [s.result.domain, *sorted(PUBLICATIONS)]
            hits = await s.api.search(query, allowed)
        except Failure as e:
            s.result.warnings.append(f"Tavily unavailable - {e}")
            return {
                "search_done": True,
                "search_failed": True,
                "iteration_count": s.iteration_count + 1,
            }
        s.search_results.extend(hits)
    return {"search_done": True, "iteration_count": s.iteration_count + 1}


def merge_and_validate(s: AgentState) -> dict:
    for url, title, doc in validate_hits(s.result, s.search_results):
        s.register(url, title, doc)
    match_profiles(s.result, s.cleaned_documents)
    s.note(f"Reviewed {len(s.search_results)} public snippets from {len(s.searched)} queries")
    return {"search_results": []}


def next_action(s: AgentState) -> str:
    if (
        s.action == "finish"
        and s.settings.search_available
        and not s.search_failed
        and not s.model_failed
        and s.deadline > time.monotonic() + 3
        and (
            (
                s.remaining_search_budget > 0
                and any(p.role and not p.linkedin_url for p in s.result.leadership)
            )
            or (
                s.remaining_page_budget >= 2
                and not s.result.execution_metrics.directory_requests
                and (
                    not s.result.leadership or any(not p.linkedin_url for p in s.result.leadership)
                )
                and any(
                    src.source_type == "search_result" and listing_url(str(src.url))
                    for src in s.result.sources.values()
                )
            )
        )
    ):
        return "profiles"
    return s.action


async def resolve_profiles(s: AgentState) -> dict:
    """One terminal pass can inspect leaders that only surfaced in the last model call."""
    r = s.result
    brand = r.company_name or r.domain
    count = 0
    # Prefer a named public bio over a paid search for an alternate profile slug.
    if s.remaining_page_budget >= 2 and s.deadline - time.monotonic() > 3:
        try:
            async with asyncio.timeout(min(16, s.deadline - time.monotonic() - 1)):
                await directory_profiles(r, s.cleaned_documents, s.remaining_page_budget)
        except (Failure, TimeoutError, ValueError) as exc:
            r.warnings.append(f"Directory verification unavailable - {type(exc).__name__}")
        match_profiles(r, s.cleaned_documents)
    for person in r.leadership:
        if not s.remaining_search_budget or s.deadline - time.monotonic() < 3:
            break
        if person.linkedin_url or not person.role:
            continue
        query = f'"{person.name}" "{brand}"'
        if query in s.searched:
            continue
        s.searched.add(query)
        try:
            async with asyncio.timeout(max(1, s.deadline - time.monotonic() - 1)):
                hits = await s.api.search(query, ["linkedin.com/in"])
        except (Failure, TimeoutError) as exc:
            r.warnings.append(f"Public profile lookup unavailable - {exc or type(exc).__name__}")
            break
        count += 1
        for url, title, doc in validate_hits(r, hits):
            if doc.links:
                s.register(url, title, doc)
        match_profiles(r, s.cleaned_documents)
    matched = sum(bool(p.linkedin_url) for p in r.leadership)
    s.note(
        f"Verified {matched}/{len(r.leadership)} profiles after {count} targeted searches and {r.execution_metrics.directory_requests} directory reads"
    )
    return {}


def calculate_confidence(s: AgentState) -> dict:
    score(s.result)
    s.note(f"Evidence score {s.result.confidence_score:.2f}")
    return {"result": s.result}


def finalize_result(s: AgentState) -> dict:
    r = s.result
    if s.blocked:
        r.status = "blocked"
    elif not s.cleaned_documents:
        r.status = "failed"
        if not r.errors:
            r.errors.append("No usable website content")
    elif not s.settings.groq_api_key:
        r.status = "crawl_only"
    elif (
        s.extracted
        and not r.errors
        and not (missing(r) - {"profiles"})
        and r.confidence_score >= s.settings.min_confidence_threshold
    ):
        r.status = "success"
    else:
        r.status = "partial"
    return {"result": r}


def build_graph():
    graph = StateGraph(AgentState)
    for node in (
        validate_input,
        fetch_homepage,
        discover_pages,
        rank_pages,
        crawl_relevant_pages,
        preprocess_content,
        extract_company_data,
        validate_evidence,
        identify_missing_fields,
        additional_crawling,
        external_search,
        merge_and_validate,
        resolve_profiles,
        calculate_confidence,
        finalize_result,
    ):
        graph.add_node(node)
    graph.add_edge(START, "validate_input")
    graph.add_edge("validate_input", "fetch_homepage")
    graph.add_conditional_edges(
        "fetch_homepage", lambda s: "discover_pages" if s.scraped_pages else "calculate_confidence"
    )
    graph.add_edge("discover_pages", "rank_pages")
    graph.add_edge("rank_pages", "crawl_relevant_pages")
    graph.add_edge("crawl_relevant_pages", "preprocess_content")
    graph.add_edge("preprocess_content", "extract_company_data")
    graph.add_edge("extract_company_data", "validate_evidence")
    graph.add_edge("validate_evidence", "identify_missing_fields")
    graph.add_conditional_edges(
        "identify_missing_fields",
        next_action,
        {
            "crawl": "additional_crawling",
            "search": "external_search",
            "finish": "calculate_confidence",
            "profiles": "resolve_profiles",
        },
    )
    graph.add_edge("additional_crawling", "crawl_relevant_pages")
    graph.add_edge("external_search", "merge_and_validate")
    graph.add_edge("merge_and_validate", "extract_company_data")
    graph.add_edge("resolve_profiles", "calculate_confidence")
    graph.add_edge("calculate_confidence", "finalize_result")
    graph.add_edge("finalize_result", END)
    return graph.compile()


def finish(r: CompanyResult, started: float) -> None:
    score(r)
    summarize(r)
    r.execution_metrics.execution_time_seconds = round(time.monotonic() - started, 3)
    r.extracted_at = datetime.now(UTC)
    r.warnings = list(dict.fromkeys(r.warnings))
