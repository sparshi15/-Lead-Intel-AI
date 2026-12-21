"""Resolve source IDs against the exact model input and reject unsupported fields."""

import re
from collections import defaultdict
from urllib.parse import urlsplit

from pydantic import HttpUrl

from .processing import GENERIC, ROLE, Document, clean, mailbox_category
from .schemas import (
    Citation,
    Claim,
    CompanyExtraction,
    CompanyResult,
    ContactPoint,
    LeadershipMember,
    Person,
    sentences,
)
from .urls import internal, site

EXCLUDE = re.compile(
    r"\b(former(?:ly)?|ex-ceo|investor|advisor|adviser|testimonial|customer story|resigned|stepped down|left the company|previously|retired|guest author)\b",
    re.I,
)
STOP = set(
    "a an to the of with and or for in on who that its it is are at their our we them by as from this".split()
)


def contains(value: str, text: str) -> bool:
    return bool(value) and bool(
        re.search(r"(?<!\w)" + re.escape(clean(value)) + r"(?!\w)", clean(text), re.I)
    )


def tokens(value: str) -> set[str]:
    return set(re.findall(r"\w+", value.casefold())) - STOP


def supported(value: str, quote: str) -> bool:
    if re.search(r"https?://|@|<[^>]+>", value):
        return False
    for sentence in sentences(value):
        parts = tokens(sentence)
        if not parts or len(parts & tokens(quote)) / len(parts) < 0.7:
            return False
        numbers = r"(?<!\w)\d+(?:[.,]\d+)*%?"
        if not set(re.findall(numbers, sentence)) <= set(re.findall(numbers, quote)):
            return False
        negation = r"\b(?:never|no|not|without|cannot|\w+n['’]t)\b"
        if bool(re.search(negation, sentence, re.I)) != bool(re.search(negation, quote, re.I)):
            return False
    return True


def verified(citations: list[Citation], sent: dict[str, list[str]]) -> list[Citation]:
    accepted = []
    for c in citations:
        lines = sent.get(c.source_id, [])
        if (
            3 <= len(c.quote) <= 450
            and any(clean(c.quote).casefold() in clean(line).casefold() for line in lines)
            and c not in accepted
        ):
            accepted.append(c)
    return accepted


def complete_quotes(value: str, refs: list[Citation], sent: dict[str, list[str]]) -> list[Citation]:
    """Extend a clipped quotation only when the full sentence is present in the same source."""
    result = []
    for ref in refs:
        for sentence in sentences(value):
            phrase = sentence.rstrip(".!?")
            if len(phrase) > 450 or not contains(ref.quote, phrase):
                continue
            if any(contains(phrase, line) for line in sent[ref.source_id]):
                ref = Citation(source_id=ref.source_id, quote=phrase)
                break
        if ref not in result:
            result.append(ref)
    return result


def official(r: CompanyResult, c: Citation) -> bool:
    return r.sources[c.source_id].source_type == "official_website"


def add_contacts(r: CompanyResult, sid: str, doc: Document) -> None:
    src = r.sources[sid]
    existing = {str(e.email): e for e in r.contact_emails}
    for email, context in doc.emails.items():
        prior = existing.get(email)
        category = mailbox_category(email.split("@")[0])
        if not category:
            continue
        if prior and prior.source_type == "search_result" and src.source_type == "official_website":
            r.contact_emails.remove(prior)
            prior = None
        if not prior:
            r.contact_emails.append(
                ContactPoint(
                    email=email,
                    category=category,
                    source_url=src.url,
                    source_type=src.source_type,
                    context=context,
                )
            )
    r.contact_emails.sort(
        key=lambda e: (e.source_type != "official_website", GENERIC.index(e.category))
    )
    if src.source_type != "official_website":
        return
    brand = site(r.domain).split(".")[0].replace("-", "")
    for link in doc.links:
        if not link.startswith("https://www.linkedin.com/company/"):
            continue
        slug = link.rsplit("/", 1)[-1].lower()
        if not brand or not any(
            "-".join(slug.split("-")[:n]).replace("-", "") == brand
            for n in range(1, slug.count("-") + 2)
        ):
            continue
        if HttpUrl(link) not in r.company_linkedin_urls:
            r.company_linkedin_urls.append(HttpUrl(link))
        ids = r.company_linkedin_sources.setdefault(link, [])
        if sid not in ids:
            ids.append(sid)


def wrong_employer(text: str, brand: str) -> bool:
    """Do not let a later mention of a client override an explicit employer."""
    for match in re.finditer(
        r"\b(?:C[A-Z]{1,3}O|Chief \w+ Officer|(?:co[ -]?)?founder|director|president|manager|engineer)\s*(?:@|\b(?:at|of)\b)\s*",
        text,
        re.I,
    ):
        employer = text[match.end() :]
        if re.match(
            r"(engineering|product|marketing|operations|sales|technology|finance|design)\b",
            employer,
            re.I,
        ):
            continue
        if not re.match(
            rf"{re.escape(brand)}(?=$|[.,;|()]|\s+(?:[|–—(·#-]|CEO\b|CTO\b|Founder\b|Follow\b|LinkedIn\b|Headline:|Current role:|Profile\b|is\b|and\b|who\b|since\b))",
            employer,
            re.I,
        ):
            return True
    return False


def affiliated(r: CompanyResult, ref: Citation, role: str | None) -> bool:
    brand = r.company_name or site(r.domain).split(".")[0]
    if wrong_employer(ref.quote, brand):
        return False
    path = urlsplit(str(r.sources[ref.source_id].url)).path
    if official(r, ref) and re.search(
        r"\b(about|leadership|team|company|founders|management|people)\b", path, re.I
    ):
        return True
    if not contains(brand, ref.quote):
        return False
    if not role:
        return bool(ROLE.search(ref.quote))
    # Explicit employer, possessive company title, or a compact directory card.
    return bool(
        re.search(
            rf"(?:\b(?:at|of)\s+|[@,|]\s*){re.escape(brand)}(?!\w)|"
            rf"(?<!\w){re.escape(brand)}(?:['’]s)?\s+{re.escape(role)}(?!\w)",
            ref.quote,
            re.I,
        )
    )


def role_belongs_to(name: str, role: str | None, brand: str, text: str) -> bool:
    """Require the title to describe this person, even on a first-party page."""
    person = rf"(?<!\w){re.escape(name)}(?!\w)"
    title = re.escape(role) if role else ROLE.pattern
    sep = r"[\s,:|()–—-]+"
    company = rf"(?:{re.escape(brand)}(?:['’]s)?\s+)?"
    return bool(
        re.search(
            rf"{person}{sep}(?:(?:is|serves as) (?:the )?)?{company}(?:(?:co[ -]?)?founder[, &]+)?{title}(?!\w)"
            rf"|(?<!\w){title}(?: (?:at|of) {re.escape(brand)})?{sep}{person}",
            text,
            re.I,
        )
    )


def consolidate_products(r: CompanyResult) -> None:
    """Collapse spelling variants from different rounds and retain their source references."""
    canonical: dict[str, str] = {}
    # A directory search for founders can also list generic plan features.
    # Prefer the company's own catalog when it is available.
    primary = {
        p
        for p in r.products_and_services
        if any(
            internal(str(r.sources[c.source_id].url), r.domain)
            for c in r.evidence.get("product/" + p, [])
        )
    }
    for product in r.products_and_services:
        if primary and product not in primary:
            r.evidence.pop("product/" + product, None)
            continue
        label = clean(product).casefold()
        if re.fullmatch(
            r"(?:(?:full|unlimited) )?(?:platform access|access to the platform)|named support team with .+",
            label,
        ):
            r.evidence.pop("product/" + product, None)
            continue
        # Quantity-based plan inclusions often appear twice, once with each inflection.
        key = re.sub(
            r"\b(numbers?|seats?|licenses?|credits?|accounts?)$", lambda m: m[0].rstrip("s"), label
        )
        first = canonical.setdefault(key, product)
        if first == product:
            continue
        refs = r.evidence.setdefault("product/" + first, [])
        for citation in r.evidence.pop("product/" + product, []):
            if not any(
                citation.source_id == old.source_id
                and clean(citation.quote).casefold() == clean(old.quote).casefold()
                for old in refs
            ):
                refs.append(citation)
    r.products_and_services = list(canonical.values())


def normalize_overview(r: CompanyResult) -> None:
    """Turn a cited product tagline and matching call to action into two statements."""
    if not r.company_name or not r.target_audience or not r.company_overview:
        return
    parts = sentences(r.company_overview)
    if len(parts) != 2:
        return
    tagline, action = parts
    if not re.match(
        r"^(Build|Create|Manage|Design|Develop|Deploy|Automate|Analyze|Test),? ", action
    ):
        return
    excerpts = [c.quote for c in r.evidence.get("company_overview", []) if official(r, c)]
    task = action.rstrip(".!?")
    if not any(contains(tagline.rstrip(".!?"), q) for q in excerpts) or not any(
        contains(task, q) for q in excerpts
    ):
        return
    if tagline.casefold().startswith(r.company_name.casefold() + " "):
        r.company_overview = f"{tagline} Users can {action[0].lower()}{action[1:]}"
        return
    phrase = re.fullmatch(
        r"([\w-]+(?: [\w-]+){0,5} (?:agents|tools|services|solutions|software|platform)) for ([\w -]{3,50})\.",
        tagline,
        re.I,
    )
    if not phrase or not contains(phrase[2], r.target_audience):
        return
    # A model can stop the sentence just before a cited "with <brand>".
    attributed = contains(r.company_name, task) or any(
        contains(f"{task} with {r.company_name}", q) for q in excerpts
    )
    if not contains(phrase.group(1), task) or not attributed:
        return
    subject = tagline if tagline.split()[0].isupper() else tagline[0].lower() + tagline[1:]
    normalized = f"{r.company_name} offers {subject} Users can {action[0].lower()}{action[1:]}"
    if supported(normalized, " ".join(excerpts)) and len(sentences(normalized)) == 2:
        r.company_overview = normalized


def accept(r: CompanyResult, sent: dict[str, list[str]], field: str, claim: Claim) -> bool:
    refs = verified(claim.evidence, sent)
    if field == "company_overview":
        refs = complete_quotes(claim.value, refs, sent)
    elif field == "target_audience":
        # A single unsupported segment can change who a seller would contact.
        refs = [
            c
            for c in refs
            if any(
                tokens(claim.value) <= tokens(part) and supported(claim.value, part)
                for part in sentences(c.quote)
            )
        ]
    else:
        refs = [c for c in refs if contains(claim.value, c.quote)]
    text = " ".join(c.quote for c in refs)
    ok = refs and supported(claim.value, text)
    if field == "company_overview":
        # High overlap alone can hide an invented product at the end of a list.
        connective = {
            "can",
            "users",
            "offers",
            "provides",
            "lets",
            "enables",
            "helps",
            "its",
            "their",
        }
        # Both sentences must stand on their own. Never transfer an offering
        # or a statistic between two unrelated claims in the same prompt.
        statements = [piece for ref in refs for piece in sentences(ref.quote)]
        for sentence in sentences(claim.value):
            required = tokens(sentence) - connective
            if not required or not any(
                required <= tokens(piece) and supported(sentence, piece) for piece in statements
            ):
                ok = False
    if not ok:
        r.warnings.append(f"Discarded unsupported {field.split('/')[0]}")
        return False
    prior = r.evidence.get(field, [])
    if prior and any(official(r, c) for c in prior) and not any(official(r, c) for c in refs):
        return False
    r.evidence[field] = refs
    return True


def leadership_evidence(
    r: CompanyResult, person: Person, sent: dict[str, list[str]]
) -> list[Citation]:
    name = clean(person.name)
    refs = []
    if re.fullmatch(r"[\w.'’ -]{3,90}", name) and len(name.split()) >= 2:
        for c in verified(person.evidence, sent):
            if not contains(name, c.quote) or EXCLUDE.search(c.quote):
                continue
            brand = r.company_name or site(r.domain).split(".")[0]
            # Check the adjoining employer even if the model stopped quoting at the title.
            occurrences = [
                (
                    line[max(0, match.start() - 25) : match.start()],
                    line[match.end() : match.end() + 90],
                )
                for line in sent[c.source_id]
                for match in re.finditer(re.escape(c.quote), line, re.I)
            ]
            if not any(
                not re.search(r"\b(former|previously|ex)[,: -]*$", before, re.I)
                and not (
                    re.match(r"^\s*(?:@|(?:at|of)\s)", after, re.I)
                    and wrong_employer(c.quote + after, brand)
                )
                for before, after in occurrences
            ):
                continue
            if not role_belongs_to(name, person.role, brand, c.quote):
                continue
            if not affiliated(r, c, person.role):
                continue
            if person.role and (not contains(person.role, c.quote) or len(person.role) > 100):
                continue
            if ROLE.search(person.role or c.quote) or (
                person.role
                and re.search(r"\b(engineer|manager|designer|lead|architect)\b", person.role, re.I)
            ):
                refs.append(c)
    return refs


def merge(r: CompanyResult, data: CompanyExtraction, sent: dict[str, list[str]]) -> None:

    for field in ("company_name", "company_overview", "target_audience", "industry"):
        claim = getattr(data, field)
        if claim and accept(r, sent, field, claim):
            setattr(r, field, claim.value)
    if not r.target_audience:
        # A cited first-party description can directly name a user group even when
        # the model's longer paraphrase did not pass the evidence check.
        for ref in r.evidence.get("company_overview", []):
            if not official(r, ref):
                continue
            audience = re.search(
                r"\bfor ((?:(?:software|enterprise|engineering|product|security|marketing|sales|small|large|technical|data|design|platform) ){0,2}"
                r"(?:developers|engineers|teams|designers|enterprises|startups|agencies|professionals|organizations|businesses|students|creators|retailers))\b",
                ref.quote,
                re.I,
            )
            if audience:
                r.target_audience = audience.group(1)
                r.evidence["target_audience"] = [ref]
                break
    for claim in data.products_and_services:
        if (
            accept(r, sent, "product/" + claim.value, claim)
            and claim.value not in r.products_and_services
        ):
            r.products_and_services.append(claim.value)
    consolidate_products(r)
    normalize_overview(r)
    people = {clean(p.name).casefold(): p for p in r.leadership}
    for person in data.leadership:
        name = clean(person.name)
        refs = leadership_evidence(r, person, sent)
        if not refs:
            r.warnings.append("Discarded unsupported leadership claim")
            continue
        old = people.get(name.casefold())
        role = person.role
        if old:
            unresolved = not old.role and f"Conflicting leadership titles for {name}" in r.warnings
            if unresolved and (
                any(official(r, c) for c in old.evidence) or not any(official(r, c) for c in refs)
            ):
                role = None
            if (
                old.role
                and role
                and old.role.casefold() != role.casefold()
                and not (
                    role_markers(role)
                    and role_markers(old.role)
                    and compatible_role(role, old.role)
                    and compatible_role(old.role, role)
                )
            ):
                r.warnings.append(f"Conflicting leadership titles for {name}")
                was_official = any(official(r, c) for c in old.evidence)
                now_official = any(official(r, c) for c in refs)
                if was_official and not now_official:
                    continue
                if was_official == now_official:
                    role = None
            else:
                role = old.role or role
            refs = old.evidence + [c for c in refs if c not in old.evidence]
        people[name.casefold()] = LeadershipMember(
            name=name,
            role=role,
            linkedin_url=None,
            evidence=refs,
            source_urls=list(dict.fromkeys(r.sources[c.source_id].url for c in refs)),
        )
    r.leadership = list(people.values())


def profile_header(content: str) -> str:
    """Keep the profile header. Posts, recommendations and activity can name other people."""
    header = re.split(
        r"\b(?:activity|posts?|recommendations|reposts?|comments?|certifications|people also viewed|previously|education|seniority)\b",
        content,
        maxsplit=1,
        flags=re.I,
    )[0]
    header = re.sub(r"https?://\S+", "", header)
    return clean(header).strip("# -|")[:350]


def identifies_owner(name: str, title: str, header: str) -> bool:
    # Some providers return the profile URL as title. Require a named heading in that case.
    heading = title if title and not title.startswith(("https://", "http://")) else header
    return bool(
        re.match(
            rf"^{re.escape(clean(name))}(?=$|\s*[-–—|,·:#(]|\s+(?:headline:|current role:|founder\b|[SWFX]\d\d\b))",
            clean(heading),
            re.I,
        )
    )


def role_markers(text: str) -> set[str]:
    for full, short in (
        ("executive", "CEO"),
        ("technology", "CTO"),
        ("technical", "CTO"),
        ("operating", "COO"),
        ("financial", "CFO"),
        ("marketing", "CMO"),
        ("product", "CPO"),
    ):
        text = re.sub(rf"\bchief {full} officer\b", short, text, flags=re.I)
    roles = {m.upper() for m in re.findall(r"\bC(?:E|T|O|F|M|P|I|R|IS|HR)O\b", text, re.I)}
    if re.search(r"\b(?:co[ -]?)?founder\b", text, re.I):
        roles.add("FOUNDER")
    return roles


def compatible_role(role: str, context: str) -> bool:
    expected = role_markers(role)
    seen = role_markers(context)
    executive = expected - {"FOUNDER"}
    if executive:
        return bool(executive & seen) and not (seen - expected - {"FOUNDER"})
    if expected == {"FOUNDER"}:
        return "FOUNDER" in seen
    return contains(role, context)


def profile_matches(name: str, role: str | None, brand: str, title: str, header: str) -> bool:
    if not role or not identifies_owner(name, title, header) or EXCLUDE.search(header):
        return False
    if not contains(name, header) or not compatible_role(role, header):
        return False
    # A current employer must be linked to the job title. Other sections may
    # mention a customer, a past employer or a certification.
    headline = re.split(
        r"\b(?:current role:|location:|about\b|experience\b)", header, maxsplit=1, flags=re.I
    )[0].strip()
    if wrong_employer(headline, brand):
        return False
    if contains(brand, headline) and compatible_role(role, headline):
        return bool(
            re.search(
                rf"(?:\b(?:at|of|for)\s+|[@,|–—-]\s*){re.escape(brand)}"
                rf"(?=$|[.,;|()]|\s+(?:[|–—(·#-]|CEO\b|CTO\b|Founder\b|Follow\b|LinkedIn\b|Headline:))"
                rf"|(?<!\w){re.escape(brand)}\s+(?:CEO|CTO|co-?founder|founder)\b",
                headline,
                re.I,
            )
        )
    return False


def match_profiles(r: CompanyResult, docs: dict[str, Document]) -> None:
    matches = defaultdict(dict)
    owners = defaultdict(set)
    for person in r.leadership:
        person.linkedin_url = None
        person.linkedin_evidence = None
        person.source_urls = list(
            dict.fromkeys(r.sources[c.source_id].url for c in person.evidence)
        )
        for sid, doc in docs.items():
            for url, context in doc.links.items():
                if not url.startswith("https://www.linkedin.com/in/") or EXCLUDE.search(context):
                    continue
                if (
                    not contains(person.name, context)
                    or sum(contains(p.name, context) for p in r.leadership) != 1
                ):
                    continue
                direct = r.sources[sid].source_type == "official_website"
                if not direct:
                    title = (
                        r.sources[sid].page_title
                        if r.sources[sid].source_type == "search_result"
                        else ""
                    )
                    context = profile_header(context)
                    brand = r.company_name or site(r.domain).split(".")[0]
                    if not profile_matches(person.name, person.role, brand, title, context):
                        continue
                else:
                    brand = r.company_name or site(r.domain).split(".")[0]
                    if wrong_employer(context, brand):
                        continue
                    if ROLE.search(context):
                        if not role_belongs_to(person.name, person.role, brand, context):
                            continue
                    elif not re.match(
                        rf"^{re.escape(person.name)}(?:$|[,:| -]+(?:LinkedIn|Profile)\b)",
                        context,
                        re.I,
                    ):
                        continue
                link_key = url.rstrip("/").casefold()
                if direct or link_key not in matches[person.name]:
                    matches[person.name][link_key] = (url, sid, direct)
                owners[url.casefold()].add(person.name)
    for p in r.leadership:
        options = list(matches[p.name].values())
        direct = [m for m in options if m[2]]
        options = direct or options
        if len(options) == 1 and len(owners[options[0][0].casefold()]) == 1:
            url, sid, _ = options[0]
            p.linkedin_url = HttpUrl(url)
            p.linkedin_evidence = Citation(source_id=sid, quote=docs[sid].links[url][:450])
            if r.sources[sid].url not in p.source_urls:
                p.source_urls.append(r.sources[sid].url)
        elif options:
            r.warnings.append(f"Ambiguous profile match for {p.name}")
