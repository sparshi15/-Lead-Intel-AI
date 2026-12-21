# LeadIntel AI

**Autonomous company research from public websites** · Python 3.11+ · Playwright · LangGraph · Groq · Pydantic

A company page can mention customers, investors and employees in the same paragraph. LeadIntel checks who a claim belongs to and preserves the text behind it. Give the CLI a domain to collect a two-sentence overview, customer segments and use cases, offerings, business mailboxes and named leaders with public profile evidence.

[Watch the 2:55 demo](https://anupam2607.github.io/LeadIntel-AI/) · [Company results](outputs/output.json) · [Execution report](outputs/execution_report.json) · [Architecture](docs/architecture.md) · [QA record](docs/testing.md)

## How the agent decides

```mermaid
flowchart LR
  A[Domains] --> B[Isolated Chromium context]
  B --> C[Rank and read public pages]
  C --> D[Clean text and extract contacts]
  D --> E[Groq strict JSON]
  E --> F[Validate quotes and affiliations]
  F --> G{Evidence gaps?}
  G -->|Useful site pages| C
  G -->|Site exhausted| H[Tavily snippets]
  H --> E
  G -->|Profiles only| I[Named bios and profile headers]
  G -->|Done or budget reached| J[Score and save JSON]
  I --> J
  B -->|Blocked or failed| J
```

- **Browse.** Playwright executes JavaScript in isolated contexts. HTTPX checks public addresses, robots rules and redirects. BeautifulSoup ranks links and sitemaps by relevance to each missing field.
- **Extract.** Trafilatura and DOM parsing remove clutter. Round-robin selection deduplicates text and reserves room for instructions and schema. Only selected text goes to Groq. Follow-up leadership requests use new name and title excerpts with a smaller schema.
- **Verify.** Pydantic checks typed JSON. Python matches quotes, numbers, role context and affiliations. A missing or ambiguous profile stays null. Generic business mailboxes come from observed text or links.
- **Recover.** LangGraph chooses further crawling, optional search or completion within page, attempt, time and iteration limits. Retries handle transient failures. Each completed domain is checkpointed. A second writer to the same directory is rejected.

## Run on Windows

From a PowerShell terminal in the cloned repository, use Python 3.11 or newer. The tested Windows interpreter was 3.13.3. These commands work without activating the environment or changing execution policy.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m playwright install chromium
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
$env:OUTPUT_DIRECTORY = "outputs/local"
.\.venv\Scripts\python.exe main.py --crawl-only
```

If the Python launcher is missing, substitute `python -m venv .venv` with a compatible interpreter. On macOS or Linux, use `python3 -m venv .venv`, `source .venv/bin/activate` and the same installation commands with `python`. Only Windows was tested.

### Configure enrichment

Edit the local `.env` using the settings in [.env.example](.env.example). Shell variables take precedence. Keep keys private. Groq receives selected site excerpts. Optional search sends targeted company or person queries to Tavily.

| Variable | Behavior |
|---|---|
| `GROQ_API_KEY` | Enables LLM extraction. A blank key selects crawl-only mode. |
| `GROQ_MODEL` | Defaults to `openai/gpt-oss-20b`. Requires strict JSON schema support. |
| `TAVILY_API_KEY` and `ENABLE_EXTERNAL_SEARCH` | Optional fallback when evidence is missing and a search budget remains. |
| `MAX_PAGES_PER_DOMAIN`, `MAX_AGENT_ITERATIONS`, `MAX_SEARCH_REQUESTS` | Default caps of 8 page reads, 3 rounds and 3 search attempts per company. |
| `MAX_INPUT_TOKENS`, `GROQ_TOKENS_PER_MINUTE` | Approximate prompt budget and optional shared pacing. |
| `INPUT_PRICE_PER_MILLION`, `OUTPUT_PRICE_PER_MILLION`, `SEARCH_PRICE_PER_REQUEST` | Supply your plan's USD rates. Missing rates or usage leave affected costs null. |
| `OUTPUT_DIRECTORY` | Defaults to `outputs`. Choose `outputs/local` to preserve the checked-in sample. |

```powershell
$env:OUTPUT_DIRECTORY = "outputs/local"
.\.venv\Scripts\python.exe main.py --input data/domains.json
.\.venv\Scripts\python.exe main.py --domains postman.com supabase.com vapi.ai
.\.venv\Scripts\python.exe main.py --domains vapi.ai --no-search --headed
.\.venv\Scripts\python.exe main.py --resume
```

Choose one invocation per run. Configured provider requests can incur charges. The default [input file](data/domains.json) contains the three assignment domains. Resume keeps every saved row for the requested domains, including failed and crawl-only results. Start fresh after configuring keys.

## Actual sample run

The [unmodified export](outputs/output.json) contains the contact contexts, leader titles, public profile URLs, indexed sources, warnings and per-request usage. The [QA record](docs/testing.md) gives settings and evidence limits.

| Domain | Status | Offerings | Emails | Leaders with profiles | Tokens | Confidence |
|---|---|---:|---:|---:|---:|---:|
| postman.com | success | 8 | 3 | 1 | 3,967 | 0.9964 |
| supabase.com | success | 7 | 5 | 2 | 5,991 | 0.9888 |
| vapi.ai | success | 4 | 1 | 2 | 5,897 | 0.9812 |

Selected fields from the third record

```json
{
  "domain": "vapi.ai",
  "company_name": "Vapi",
  "status": "success",
  "company_overview": "Vapi offers voice AI agents for developers. Users can build, test, and deploy advanced voice AI agents in minutes with Vapi.",
  "target_audience": "Developers, builders, early teams, and teams scaling in production who build, test, and deploy advanced voice AI agents",
  "products_and_services": ["Voice AI agents", "Vapi phone number", "Vapi Scale", "Agent Loop"],
  "confidence_score": 0.9812
}
```

**Confidence** combines overview and offerings (25%), audience (20%), contacts (15%), leadership (25%) and source reliability (15%). This 0–1 heuristic measures observed coverage. It cannot certify accuracy or completeness. See [scoring rules](docs/technical_decisions.md).

**Limitations.** Public snippets can be stale. Role addresses may serve legal, support or accessibility needs. Profile ownership and mailbox delivery are unverified. English matching rules, restricted navigation and absent public information can reduce coverage. A successful row can contain warnings about rejected claims.

## Project layout and tests

| Path | Responsibility |
|---|---|
| `main.py`, `leadintel/cli.py`, `batch.py` | CLI and bounded domain workers |
| `leadintel/browser.py`, `network.py`, `urls.py` | Rendering, request policy and discovery |
| `leadintel/processing.py`, `providers.py`, `schemas.py` | Text selection and strict contracts |
| `leadintel/workflow.py`, `search.py`, `directory.py` | Graph decisions and fallback |
| `leadintel/evidence.py`, `market.py`, `scoring.py` | Attribution, customer segments and confidence |
| `leadintel/storage.py`, `usage.py` | Checkpoints, tokens and costs |
| `tests/`, `docs/`, `outputs/` | Fixtures, QA record and real results |

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
```

**Verified on Windows** · 130 offline tests passed. Five opt-in tests passed separately. Ruff and dependency checks passed. See [live test commands](docs/testing.md) before enabling paid tests.
