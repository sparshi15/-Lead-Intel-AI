"""Use labeled first-party links, pricing text and descriptions to qualify model claims."""

import re
from urllib.parse import urlsplit

from .evidence import consolidate_products, contains, tokens
from .processing import Document
from .schemas import Citation, CompanyResult, sentences
from .urls import internal

OFFER = re.compile(
    r"^(?:description )?((?:[\w-]+ ){1,5}(?:agents|platform|software|tools|services|solutions|systems|infrastructure|applications|analytics|automation|hosting)) for ([\w -]{3,50})[.!]?$",
    re.I,
)
SEGMENT = re.compile(
    r"\b(?:teams|businesses|companies|developers|engineers|agencies|builders|startups|designers|enterprises?|organizations|users|professionals|creators|analysts|marketers|retailers|managers)\b",
    re.I,
)
ACTION = re.compile(
    r"^(Build|Develop|Create|Manage|Design|Deliver|Track|Automate|Test|Analyze|Connect|Deploy|Run|Scale|Monitor|Integrate)\b",
    re.I,
)


def list_phrase(items: list[str]) -> str:
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + (", and " if len(items) > 2 else " and ") + items[-1]


def use_case(text: str) -> str | None:
    """Select a self-contained action from the site's own metadata."""
    value = re.split(
        r"[.!?]\s+|[.!?]$| in (?:minutes|seconds)\b|,\s+(?-i:(?=[A-Z][a-z]{2,}\b))",
        text,
        maxsplit=1,
        flags=re.I,
    )[0]
    if (
        not ACTION.match(value)
        or not 4 <= len(value.split()) <= 18
        or re.search(r"(?i)\b(we|your|our|you|free|trial|account|demo)\b", value)
    ):
        return None
    return value[0].lower() + value[1:]


def site_category(name: str, title: str, doc: Document) -> str | None:
    if title not in doc.lines:
        return None
    category = re.fullmatch(
        rf"{re.escape(name)}\s+[|–—-]\s+(?:The )?((?:[\w-]+ ){{1,4}}(?:Platform|Software|Infrastructure|Services))",
        title,
        re.I,
    )
    return category[1] if category else None


def listed_capabilities(doc: Document, sid: str) -> dict[str, Citation]:
    """Cross-check a homepage feature list against distinct onboarding instructions."""
    instructions = [
        line
        for line in doc.lines
        if re.match(r"^(?:Start with|Start [\w -]{1,55} with|Add) ", line, re.I)
        and not re.search(
            r"\b(?:without|not|no|integrations?|third-party|connect|external)\b", line, re.I
        )
    ]
    if not instructions:
        return {}
    for desc in doc.descriptions:
        phrase = sentences(desc)[0]
        match = re.fullmatch(
            r"(?:Build|Create|Develop) [\w -]{3,60} with (.{5,220})\.", phrase, re.I
        )
        if not match or not use_case(phrase) or " and " not in match[1]:
            continue
        if re.search(
            r"\b(?:without|no|not|integrations?|third-party|partners?|connect|your|any)\b",
            phrase,
            re.I,
        ):
            continue
        items = re.split(r",? and |, ", re.sub(r"^(?:a|an) ", "", match[1]))
        if not 3 <= len(items) <= 10 or any(
            not re.fullmatch(r"[\w-]+(?: [\w-]+){0,3}", item) for item in items
        ):
            continue
        supported = {
            item: Citation(source_id=sid, quote=phrase)
            for item in items
            if any(contains(item, line) for line in instructions)
        }
        if len(supported) >= 3:
            return supported
    return {}


def recover_overview(result: CompanyResult, docs: dict[str, Document]) -> None:
    """Use a complete official definition and a homepage capability when generation fails."""
    if not result.company_name:
        return
    if result.company_overview:
        parts = sentences(result.company_overview)
        if not ACTION.match(parts[0]) and not any(
            re.match(r"^(?:start|try|get started|sign up)\b", p, re.I) for p in parts
        ):
            return
    intro = action = title_ref = None
    definition = ""
    for sid, doc in docs.items():
        src = result.sources[sid]
        if src.source_type != "official_website":
            continue
        path = urlsplit(str(src.url)).path.strip("/")
        if path not in {"", "about", "company", "careers", "product", "products"}:
            continue
        if not intro:
            for line in doc.lines:
                phrase = sentences(line)[0]
                if (
                    5 <= len(phrase.split()) <= 28
                    and phrase.endswith(".")
                    and re.match(
                        rf"^{re.escape(result.company_name)} is (?:a|an|the) ", phrase, re.I
                    )
                    and not re.search(r"\b(?:not|former|best|top|leading)\b", phrase, re.I)
                ):
                    intro = Citation(source_id=sid, quote=phrase)
                    break
        if not path:
            label = site_category(result.company_name, src.page_title, doc)
            if label:
                label = re.sub(
                    r"\b(?:Analytics|Development|Platform|Software|Infrastructure|Services)\b",
                    lambda m: m[0].lower(),
                    label,
                )
                article = "an" if label[:1].lower() in "aeiou" else "a"
                if label.lower().endswith(("services", "infrastructure", "software")):
                    definition = f"{result.company_name} provides {label}."
                else:
                    definition = f"{result.company_name} is {article} {label}."
                title_ref = Citation(source_id=sid, quote=src.page_title)
            if not title_ref:
                for line in doc.lines:
                    offer = OFFER.fullmatch(line)
                    if not offer or ACTION.match(offer[1]) or not SEGMENT.search(offer[2]):
                        continue
                    if any(contains(offer[1], desc) for desc in doc.descriptions):
                        noun = offer[1]
                        if not noun.split()[0].isupper():
                            noun = noun[0].lower() + noun[1:]
                        definition = f"{result.company_name} offers {noun} for {offer[2]}."
                        title_ref = Citation(source_id=sid, quote=line)
                        break
            for line in doc.descriptions:
                phrase = sentences(line)[0]
                if use_case(phrase) and phrase.endswith(".") and len(phrase.split()) <= 32:
                    action = Citation(source_id=sid, quote=phrase)
                    break
    if action and (intro or title_ref):
        # Prefer an explicit homepage category over generic recruiting copy.
        first = definition if title_ref else intro.quote
        result.company_overview = f"{first} Users can {action.quote[0].lower()}{action.quote[1:]}"
        result.evidence["company_overview"] = [title_ref or intro, action]


def enrich_market(result: CompanyResult, docs: dict[str, Document]) -> None:
    """Preserve stronger model evidence and fill concrete gaps with observed phrases."""
    if not result.company_name:
        return
    recover_overview(result, docs)
    audiences: dict[str, Citation] = {}
    candidates: dict[str, Citation] = {}
    actions = []
    explicit = []
    for sid, doc in docs.items():
        source = result.sources[sid]
        # An explicit product launch must be attributed to the company in the same
        # first-party excerpt, with the actual product name in the headline.
        if source.source_type == "search_result" and internal(str(source.url), result.domain):
            for line in doc.lines:
                launch = re.search(
                    rf"\b(?:announced|launched) new products\b[^.!?]{{0,60}}?\bincluding ([\w-]+(?: [\w-]+){{0,3}}), a new [\w-]+ built (?:by|on) {re.escape(result.company_name)}\b",
                    line,
                    re.I,
                )
                if launch and contains(launch[1], source.page_title):
                    candidates.setdefault(launch[1], Citation(source_id=sid, quote=launch[0]))
        if source.source_type != "official_website":
            continue
        path = urlsplit(str(source.url)).path.strip("/")
        if not path and not result.industry:
            category = site_category(result.company_name, source.page_title, doc)
            if category and contains(category, result.company_overview or ""):
                result.industry = category
                result.evidence["industry"] = [Citation(source_id=sid, quote=source.page_title)]
        if not path:
            candidates.update(listed_capabilities(doc, sid))
        for product in doc.products:
            candidates.setdefault(product, Citation(source_id=sid, quote=product))
        for segment in doc.segments:
            audiences.setdefault(segment, Citation(source_id=sid, quote=segment))
        if path in {"sales", "pricing", "plans", "products", "product"}:
            for line in doc.lines:
                named = re.match(
                    rf"^({re.escape(result.company_name)}(?: [A-Z][\w-]*){{1,3}}) is (?:built|designed) for\b",
                    line,
                )
                if named and any(contains(named[1], v) for v in doc.descriptions):
                    candidates.setdefault(named[1], Citation(source_id=sid, quote=line))
        if path in {"", "product", "products", "pricing", "plans"}:
            for line in doc.lines:
                if (
                    9 <= len(line.split()) <= 36
                    and len(line) <= 230
                    and line.endswith(".")
                    and SEGMENT.search(line)
                    and re.search(rf"\buse {re.escape(result.company_name)}\b", line, re.I)
                    and re.search(
                        r"\b(?:building|managing|testing|designing|deploying|to build|to manage|to test)\b",
                        line,
                        re.I,
                    )
                    and not re.search(
                        r"\b(?:how|why|some|not|don't|can|do|you|they|we)\b", line, re.I
                    )
                ):
                    explicit.append(Citation(source_id=sid, quote=line))
                if not path and (match := OFFER.fullmatch(line)):
                    offering, segment = match.groups()
                    if (
                        not ACTION.match(offering)
                        and SEGMENT.search(segment)
                        and any(contains(offering, v) for v in doc.descriptions)
                    ):
                        ref = Citation(source_id=sid, quote=line)
                        candidates.setdefault(offering, ref)
                        audiences.setdefault(segment, ref)
                if path in {"pricing", "plans"}:
                    if re.fullmatch(r"For [\w &-]{4,60}", line, re.I) and SEGMENT.search(line):
                        audiences.setdefault(line[4:], Citation(source_id=sid, quote=line))
                    match = re.fullmatch(
                        rf"[-• ]*\d+ included ({re.escape(result.company_name)}(?: [\w-]+){{1,4}})",
                        line,
                        re.I,
                    )
                    if match:
                        candidates.setdefault(match[1], Citation(source_id=sid, quote=line))
        if not path:
            for desc in doc.descriptions:
                if action := use_case(desc):
                    actions.append((action, Citation(source_id=sid, quote=desc[:450])))

    for label, ref in candidates.items():
        if len(result.products_and_services) >= 10:
            break
        if any(label.casefold() == v.casefold() for v in result.products_and_services):
            continue
        result.products_and_services.append(label)
        result.evidence["product/" + label] = [ref]
    consolidate_products(result)

    choose_audience(result, audiences, actions, explicit)


def choose_audience(
    result: CompanyResult,
    audiences: dict[str, Citation],
    actions: list[tuple[str, Citation]],
    explicit: list[Citation],
) -> None:
    model = result.target_audience or ""
    prior = result.evidence.get("target_audience", [])
    if explicit:
        result.target_audience = explicit[0].quote
        result.evidence["target_audience"] = [explicit[0]]
        return
    # Richer user and task language can already be present in a validated excerpt.
    for ref in prior:
        if (
            contains(model, ref.quote)
            and len(ref.quote.split()) > len(model.split())
            and len(ref.quote) <= 215
            and len(model.split()) >= 4
            and ref.quote.casefold().startswith(model.casefold())
            and re.search(
                r"\b(use|using|build|building|manage|managing|deploy|deploying)\b", ref.quote, re.I
            )
        ):
            result.target_audience = ref.quote
            return
    if len(model.split()) >= 7 and re.search(
        r"\b(who|build|manage|use|using|creating|building|deploying|managing|developing|testing|designing)\b",
        model,
        re.I,
    ):
        return
    if not actions or not (audiences or (model and prior and SEGMENT.search(model))):
        return
    # Prefer an explicit audience from the model when the website confirms it.
    selected = []
    refs = []
    if (
        model
        and len(model.split()) <= 12
        and SEGMENT.search(model)
        and any(contains(model, ref.quote) for ref in prior)
    ):
        selected.append(model)
        refs.extend(prior)
    has_specialists = any(re.search(r"\S+ (?:developers|devs)$", seg, re.I) for seg in audiences)
    if has_specialists and len(selected) == 1 and selected[0].casefold() == "developers":
        selected.clear()
        refs.clear()
    for segment, ref in audiences.items():
        if has_specialists and segment.casefold() == "developers":
            continue
        if len(selected) >= 3 or (selected and len(selected[0].split()) > 4):
            break
        if any(
            tokens(segment) <= tokens(prev) or tokens(prev) <= tokens(segment) for prev in selected
        ):
            continue
        if not selected and not SEGMENT.search(segment):
            continue
        if not selected and segment.islower():
            segment = segment[0].upper() + segment[1:]
        selected.append(segment)
        refs.append(ref)
    if not selected:
        return
    action, ref = actions[0]
    labels = []
    for segment in selected:
        segment = re.sub(r"\bdevs\b", "developers", segment, flags=re.I)
        segment = SEGMENT.sub(lambda m: m[0].lower(), segment)
        segment = re.sub(
            r"\b(scaling|growing) (teams|companies|businesses) (in [\w-]+)\b",
            r"\2 \1 \3",
            segment,
            flags=re.I,
        )
        labels.extend(segment.split(" & "))
    phrase = list_phrase(list(dict.fromkeys(labels)))
    result.target_audience = f"{phrase[0].upper() + phrase[1:]} who {action}"
    result.evidence["target_audience"] = refs + [ref]
