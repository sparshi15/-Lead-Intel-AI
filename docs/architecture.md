# Runtime architecture

## Boundaries

One Python process runs one event loop and one Chromium browser per batch. `batch.run_batch` schedules companies behind a semaphore. Each company owns its context, pinned website HTTP clients, graph state and deadline. A separate HTTPX client handles provider endpoints. Browser traffic never receives provider headers. LangSmith tracing is disabled during graph execution.

`AgentState` stores mutable domain-local collections and a typed `CompanyResult`. LangGraph nodes return changes to scalar state. Per-domain graph steps are sequential. Concurrent page fetches share an origin gate and return their pages in rank order. HTML parsing and file writes move off the event loop.

## State transitions

| From | Decision and destination |
|---|---|
| CLI and batch input | Normalize and deduplicate. Invalid values receive failed records. Valid inputs enter `validate_input` and `fetch_homepage`. |
| Homepage | No usable page goes to `calculate_confidence`. Otherwise `discover_pages` reads links and bounded sitemap files, then `rank_pages` selects a batch. |
| `crawl_relevant_pages` | Gather navigations, then `preprocess_content` creates IDs, collects deterministic facts and discovers deeper links. Drop processed HTML from active state. |
| `extract_company_data` | Select excerpts and schema within the prompt budget. Skip deterministic-only gaps. For a leadership gap, send just new name and role excerpts. Validate against the current request. Keep cumulative history only for deduplication. |
| `validate_evidence` | Resolve model claims against the submitted excerpts. Examine official descriptions, navigation and pricing for additional cited products and audiences. Compare observed profiles. |
| `identify_missing_fields` | Recompute score. Stop for sufficient data, limits or no useful action. Otherwise route to `additional_crawling` or `external_search`. |
| `additional_crawling` | Rerank unvisited URLs for missing fields and re-enter the crawl node. |
| `external_search` | Bound and deduplicate queries. `merge_and_validate` filters snippets before one further extraction phase. |
| `resolve_profiles` | Check a discovered public directory listing and up to two linked founder bios first. Search for remaining profiles by supported person and company within the Tavily budget. Directory reads share the page limit. This terminal step makes no model calls. |
| `calculate_confidence` and `finalize_result` | Recompute component scores and set status. The batch then closes the context, records time and usage and calls `Store.save_output`. |

Saving happens outside the graph so invalid inputs, browser startup failures and domain timeouts use the same checkpoint logic. A graph recursion limit backs up the explicit round counter. A round is one page batch or one search phase.

## Request path

1. `public_url` rejects non-HTTP schemes, credentials, nonstandard ports, malformed hosts and IP literals. A bundled suffix list defines site boundaries.
2. DNS selection keeps a globally routable native address. HTTPX uses that IP for the socket and the original hostname for HTTP Host and TLS verification. Redirects return to validation at each hop.
3. The transport caches robots rules, gates requests by host and caps bytes, hosts and redirects. A missing robots file with HTTP 404 or 410 permits crawling. A refusal or unreadable policy prevents it.
4. Playwright receives the final document through a route. JavaScript runs, while guarded GET requests serve scripts, styles and same-site fetches. The context blocks service workers and sockets. Static resources may come from other public hosts subject to policy checks. Unhandled traffic has a nonresolving proxy.
5. On page exit, outstanding asset tasks are cancelled and intercepted requests are settled before the context and HTTP clients close.

## Provider budgets

The optional Groq token pacer is shared by all jobs in a batch. It serializes Groq calls when enabled, then schedules the next eligible start using the last response's reported token count and the configured tokens per minute. The wait counts toward the company deadline. Tavily and browser tasks are independent of this gate. Retry-After remains applicable because account limits can also involve requests per minute or usage by other clients.

## Recovery

Page-level failures become warnings when the homepage is usable. A failed Groq request leaves deterministic contacts and stops further extraction calls. Search failures keep existing website facts. A domain deadline interrupts only that job. The writer serializes updates, preserves requested order and flushes a temporary file before replacing its target. The two files are individually atomic. If interrupted between replacements, `output.json` is the checkpoint of record. Resume reconstructs the report and skips saved domains. In-flight domains restart from the homepage. The CLI takes an OS file lock before loading a checkpoint and holds it through the final write. The async lock remains held until a cancelled writer's thread finishes.
