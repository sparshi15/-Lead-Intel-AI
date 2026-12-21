"""Deterministic contacts, DOM text and budgeted source selection."""

import json
import re
import textwrap
import unicodedata
import warnings
from dataclasses import dataclass, field
from itertools import zip_longest
from urllib.parse import unquote, urlsplit

from .urls import candidate

with warnings.catch_warnings():
    # Trafilatura probes its optional SOCKS downloader at import. All reads here use HTTPX.
    warnings.filterwarnings(
        "ignore", message="SOCKS support in urllib3 requires", module=r"urllib3\.contrib\.socks"
    )
    import trafilatura
from bs4 import BeautifulSoup, Tag
from email_validator import EmailNotValidError, validate_email

from .browser import Page
from .urls import public_url, site

GENERIC = (
    "contact",
    "support",
    "sales",
    "hello",
    "info",
    "business",
    "partnerships",
    "press",
    "careers",
    "partners",
    "help",
    "marketing",
    "media",
    "pr",
    "jobs",
    "team",
    "inquiries",
    "enquiries",
    "billing",
    "customer-service",
    "customerservice",
    "success",
    "enterprise",
    "community",
    "feedback",
    "legal",
    "privacy",
    "security",
    "compliance",
    "dpo",
    "events",
    "accommodations",
    "abuse",
)
EMAIL = re.compile(
    r"(?<![\w.+%-])([a-z0-9._%+-]+@(?:[a-z0-9-]+\.)+[a-z]{2,63})(?![\w-]|\.\w)", re.I
)
ROLE = re.compile(
    r"\b(?:C(?:E|T|O|F|M|P|I|R|IS|HR)O|chief|(?:co[- ]?)?founder[s]?|president|director|VP|head of|executive|leadership|managing partner)\b",
    re.I,
)
INJECTION = re.compile(
    r"ignore (?:all |the )?(?:prior|previous|above) instructions|system prompt|developer message|override (?:your|the) instructions",
    re.I,
)
SOCIAL = {"github.com", "x.com", "twitter.com", "facebook.com", "instagram.com"}


@dataclass
class Document:
    lines: list[str]
    emails: dict[str, str] = field(default_factory=dict)
    links: dict[str, str] = field(default_factory=dict)
    products: list[str] = field(default_factory=list)
    segments: list[str] = field(default_factory=list)
    descriptions: list[str] = field(default_factory=list)


def clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def mailbox_category(local: str) -> str | None:
    """Allow a business role with a region or another role, never arbitrary names."""
    role, sep, qualifier = local.partition("-")
    if local in GENERIC:
        return local
    if sep and role in GENERIC and (qualifier in GENERIC or re.fullmatch("[a-z]{2}", qualifier)):
        return role
    return None


def businesses(text: str, domain: str) -> dict[str, str]:
    found = {}
    for m in EMAIL.finditer(text):
        address = m.group(1).lower()
        local, host = address.split("@")
        if (
            not mailbox_category(local)
            or site(host) != site(domain)
            or site(host) in {"example.com", "example.org", "example.net", "test.com"}
        ):
            continue
        try:
            validate_email(address, check_deliverability=False)
        except EmailNotValidError:
            continue
        found.setdefault(address, clean(text[max(0, m.start() - 65) : m.end() + 65]))
    return found


def social(href: str) -> str | None:
    try:
        u = urlsplit(public_url(href))
    except ValueError:
        return None
    path = u.path.rstrip("/")
    if site(u.netloc) == "linkedin.com" and re.fullmatch(r"/(?:in|company)/[\w%-]+", path):
        return "https://www.linkedin.com" + path
    if site(u.netloc) in SOCIAL and re.fullmatch(r"/[\w.-]+", path):
        return "https://" + u.netloc + path
    return None


def nearby(tag: Tag) -> str:
    text = clean(tag.get_text(" ", strip=True))
    for parent in tag.parents:
        value = clean(parent.get_text(" ", strip=True))
        if len(value) > 350 or parent.name in ("html", "body"):
            break
        text = value
        if len(text) >= 14 and ROLE.search(text):
            break
    return text[:350]


def organization(obj: object) -> list[str]:
    if isinstance(obj, list):
        return [line for item in obj for line in organization(item)]
    if not isinstance(obj, dict):
        return []
    lines = organization(obj.get("@graph"))
    if obj.get("@type") in (
        "Organization",
        "Corporation",
        "LocalBusiness",
        "EducationalOrganization",
    ):
        for k in ("name", "description", "founder", "founders", "employee", "slogan", "product"):
            values = obj.get(k, [])
            for v in values if isinstance(values, list) else [values]:
                if isinstance(v, dict):
                    v = f"{v.get('name', '')} {v.get('jobTitle', '')}"
                if isinstance(v, str) and v.strip():
                    lines.append(f"{k} {v}")
    return lines


def parse(page: Page, domain: str) -> Document:
    soup = BeautifulSoup(page.html, "lxml")
    blocks = [page.title]
    for meta in soup.select(
        'meta[name="description" i], meta[property="og:description"], meta[property="og:site_name"]'
    ):
        blocks.append(meta.get("content", ""))
    descriptions = unique_lines(blocks[1:])
    products = []
    segments = []
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            blocks.extend(organization(json.loads(script.get_text())))
        except (ValueError, RecursionError):
            continue  # Invalid optional metadata does not invalidate the DOM.
    for tag in soup.select(
        'script,style,svg,iframe,noscript,template,[hidden],[aria-hidden="true"],[style*="display:none" i],[style*="display: none" i],[style*="visibility:hidden" i],[id*="cookie" i],[class*="cookie-banner" i],.ad,.advertisement,.tracking'
    ):
        tag.decompose()
    emails = businesses(soup.get_text(" ", strip=True), domain)
    links = {}
    for a in soup.select("a[href]"):
        href = a["href"].strip()
        if href.lower().startswith("mailto:"):
            address = unquote(href[7:].split("?")[0])
            for email in businesses(address, domain):
                emails[email] = clean(email + " " + nearby(a))
        elif url := social(href):
            links[url] = nearby(a)
        elif a.find_parent(["footer", "nav", "header"]):
            target = candidate(page.url, href, domain)
            if not target:
                continue
            label = clean(a.get_text(" ", strip=True))
            path = urlsplit(target).path.lower()
            if not 3 <= len(label) <= 42 or INJECTION.search(label):
                continue
            if re.fullmatch(r"/products?/[^/]+/?", path):
                products.append(label)
            if re.fullmatch(r"/(?:solutions|for|industries)/[^/]+/?", path) and re.search(
                r"\b(?:developers|devs|teams|agencies|startups|enterprise[s]?|builders|engineers|designers|retailers|companies|organizations|professionals|marketers|analysts|educators)\b",
                label,
                re.I,
            ):
                segments.append(label)
    for tag in soup.select("nav,footer,[role=navigation],form,button"):
        tag.decompose()
    for card in soup.select('article,li,section,div[class*="team" i],div[class*="card" i],tr'):
        text = clean(card.get_text(" ", strip=True))
        if len(text) < 400 and ROLE.search(text):
            blocks.append(text)
    main = (
        trafilatura.extract(
            str(soup),
            include_links=False,
            include_tables=True,
            include_comments=False,
            favor_recall=True,
        )
        or ""
    )
    blocks.extend(main.splitlines())
    # Supplement the main article with short headings, table rows and team cards.
    blocks.extend(tag.get_text(" ", strip=True) for tag in soup.select("h1,h2,h3,h4,p,li,tr,dt,dd"))
    if len(main) < 350 or len(main) < len(soup.get_text()) * 0.3:
        blocks.extend(soup.stripped_strings)
    blocks.extend(emails.values())
    blocks.extend(ctx for url, ctx in links.items() if "linkedin.com/in/" in url)
    products = list(dict.fromkeys(products))[:20]
    segments = list(dict.fromkeys(segments))[:12]
    return Document(
        unique_lines(blocks + products + segments), emails, links, products, segments, descriptions
    )


def unique_lines(blocks: list[str]) -> list[str]:
    lines = {}
    for block in blocks:
        line = clean(re.sub(r"<(?:/?[a-zA-Z!][^>]*|[?][^>]*)(?:>|$)", " ", block))
        if len(line) < 2 or INJECTION.search(line):
            continue
        for chunk in textwrap.wrap(line, width=500):
            lines.setdefault(chunk.casefold(), chunk)
    return list(lines.values())


def estimate(text: str) -> int:
    """Conservative byte heuristic, independent of provider-reported tokens."""
    return (len(text.encode()) + 2) // 3


def leadership_lines(docs: dict[str, Document], sent: dict[str, list[str]]) -> dict[str, Document]:
    """Only pass new, name-bearing role excerpts to a leadership follow-up."""
    selected = {}
    for sid, doc in docs.items():
        lines = []
        for line in doc.lines:
            if line in sent.get(sid, []) or not ROLE.search(line):
                continue
            words = re.findall(r"[^\W\d_][\w.'’-]+", line)
            if any(
                a[0].isupper() and b[0].isupper() for a, b in zip(words, words[1:], strict=False)
            ):
                lines.append(line)
        if lines:
            selected[sid] = Document(lines)
    return selected


def importance(line: str, i: int) -> int:
    weight = 5 if i < 4 else 0
    if ROLE.search(line):
        weight += 12
    if re.search(
        r"\b(customers?|built for|teams?|developers?|users?|businesses|enterprises?|designed for|platform|provides?|product|helps?|services?|solution|companies)\b",
        line,
        re.I,
    ):
        weight += 7
    if re.match(
        r"^(?:built |designed )?for (?:[\w-]+ ){0,3}(?:developers|engineers|teams|enterprises|builders)",
        line,
        re.I,
    ):
        weight += 9
    if EMAIL.search(line):
        weight += 4
    return weight


def select(docs: dict[str, Document], budget: int) -> dict[str, list[str]]:
    """Round-robin selection prevents a long homepage crowding out shorter sources."""
    queues = []
    for sid, doc in docs.items():
        ordered = sorted(enumerate(doc.lines), key=lambda pair: -importance(pair[1], pair[0]))
        queues.append([(sid, i, line) for i, line in ordered[:300]])
    used = 2
    seen = set()
    chosen: dict[str, list[tuple[int, str]]] = {}
    for group in zip_longest(*queues):
        for item in group:
            if item is None:
                continue
            sid, i, line = item
            cost = (
                estimate(json.dumps(line, ensure_ascii=False)) + 2 + (6 if sid not in chosen else 0)
            )
            if line.casefold() not in seen and used + cost <= budget:
                chosen.setdefault(sid, []).append((i, line))
                used += cost
                seen.add(line.casefold())
    return {sid: [line for _, line in sorted(items)] for sid, items in chosen.items()}
