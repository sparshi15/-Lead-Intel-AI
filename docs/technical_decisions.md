# Technical decisions

| Choice | Reason and trade-off |
|---|---|
| [Playwright](https://playwright.dev/python/docs/network) and HTTPX | Chromium executes site JavaScript. Interception lets the application check robots and redirects and [preserve TLS hostname verification](https://www.python-httpx.org/advanced/extensions/) with a pinned IP. A constrained GET-only renderer can miss cookie-dependent, interactive or streaming content. |
| [LangGraph](https://docs.langchain.com/oss/python/langgraph/graph-api) | Conditional edges make crawl, search and stop decisions inspectable. Explicit budgets and deterministic rules keep orchestration predictable. No second planning model is required. |
| [Pydantic v2](https://docs.pydantic.dev/latest/concepts/models/) | Separate provider and result contracts prevent a model from assigning costs, status or confidence. Required nullable fields distinguish absence from omitted fields. |
| [Groq structured outputs](https://console.groq.com/docs/structured-outputs) | Native strict mode avoids an extra repair framework. The strict-mode list included `openai/gpt-oss-20b` and `openai/gpt-oss-120b` when checked. All properties are required, objects forbid extras and the client uses no tools or streaming. Model availability can differ by account. The client records rejected model requests. |
| Deterministic contacts | An allowlist of generic mailbox names, same-site checks and syntax validation constrain results to observed business addresses. This excludes unusual departmental aliases and addresses on third-party mail systems. |
| Conditional [Tavily search](https://docs.tavily.com/documentation/api-reference/endpoint/search) | Missing high-value facts justify a limited search phase. Query content uses the company domain, supported brand or supported individual. Official snippets outrank public profile snippets and selected business sources. Age checks reject clearly dated older material where a year is available. Undated information can still be stale. |
| [Trafilatura](https://trafilatura.readthedocs.io/en/latest/corefunctions.html) plus DOM extraction | Main-content extraction can omit a short team card, mailto link or footer. Collect them early, remove boilerplate and use normalized DOM blocks for coverage. Rank chunks within each page and take turns across documents. A compact byte estimate avoids tokenizer downloads but can undercount some inputs. |
| Local files | An OS file lock prevents two local CLI writers from sharing an output directory. Async serialization and atomic file replacement protect the checkpoint. Recovery restarts unfinished domains. |

## Changes driven by live checks

Groq returned syntactically valid JSON with an overview that failed the sentence-count rule. The provider contract now requests a description and an offering separately, each with citations. The adapter selects one distinct sentence per field, adds terminal punctuation if missing, and leaves the overview empty if a pair cannot be assembled. The two-sentence validator and evidence checks still run. If a longer audience paraphrase fails verification, an explicit user phrase in a validated official overview quote can support a shorter audience.

One public profile result mentioned a leader in its activity feed. Matching on a name in the whole snippet could attach the wrong profile. Search-based profile matches now require an owner heading, the company and a supported role in the profile header. Posts, comments and activity are excluded. A missing match leaves the URL null.

The last extraction may identify a leader after the general search phase. The terminal step first checks available founder bios, then spends the remaining search allowance on unresolved profiles. It accepts equivalent role wording and rejects different executives, former titles, employer mismatches and competing links. It never fetches a LinkedIn page. A Y Combinator listing found through search can also lead to named bios, including when the search result points to a job under that listing. A newly discovered executive must match both the company card and the current bio. The profile link must appear in that bio. Directory pages use the guarded public transport and count toward the same page limit.

Market extraction preserves same-site product and solution labels before removing navigation. It checks branded offerings against sales or pricing text and merges singular and plural plan inclusions while retaining quotes. A complete company statement naming users and their work takes priority. Otherwise the application can combine cited customer segments with a task from the homepage. Missing products and very short audience labels keep the corresponding research gap open.

## Confidence calculation

Each component starts at zero. Only accepted evidence can raise it.

- **Overview, 25%.** A supported two-sentence description earns 0.8. A supported product or service adds 0.2.
- **Audience, 20%.** A supported audience earns 0.6. Recognized user or organization terms and use-case phrasing each add 0.2. These are English-language signals.
- **Contact, 15%.** An observed official business mailbox earns 1.0. Search-only contacts earn 0.6. This does not measure mailbox suitability for sales.
- **Leadership, 25%.** Average each supported member's 0.5 for identity and affiliation, 0.35 for an accepted title and 0.15 for a matched public profile.
- **Reliability, 15%.** Multiply the share of four populated categories by `0.55 + 0.45 × official citation share`. Count field, leadership and matched profile citations plus business mailboxes. Deduct 0.25 for unresolved identity or title warnings, floored at zero. Evidence on search and directory pages remains external. Multiple citations can come from the same page.

The result is rounded to four decimals before assigning a label. These weights make the score reproducible and auditable. They have no statistical calibration. Evaluate facts manually before use.

## Evidence limits

Each model quote must occur within one submitted line under normalized whitespace and case. Each sentence needs at least 70% overlap in non-stopword tokens with the accepted quotes. Numeric tokens and negation receive separate checks. For model-generated audiences and each overview sentence, substantive words must occur together in one cited statement. An explicit homepage capability list can fill gaps when separate onboarding copy confirms the items. A complete first-party definition and a homepage capability can supply missing sentences. Extractive rules retain their citations separately. Before and after token estimates sum across selection passes. Request usage comes from provider responses. These checks reduce fabrication, though wording alone cannot establish meaning or freshness.

The leadership check tests whether the role is attached to the name and whether nearby text names another employer. A title conflict between equally credible sources clears the role. Profile checks preserve competing URLs even when the profile headers are identical. Official company links need a matching domain label and page provenance. Rebranded companies and unconventional slugs may be missed.

Input text is treated as untrusted. The model cannot initiate navigation, issue tool calls or directly populate application-owned metrics. Common injection phrases are filtered. Semantic manipulation can still slip through. Network controls should also be enforced outside the application for multi-user deployment.
