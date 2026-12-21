# Verification record

A fresh Python 3.13.3 virtual environment on Windows installed the pinned direct dependencies in `requirements.txt`. The three-company batch used the existing working Chromium installation. The separate fresh environment passed the CLI help check, all tests, lint, formatting and dependency validation. No operating system other than Windows was exercised.

## Automated checks

| Command in an activated environment | Observed result |
|---|---|
| `python -m pytest -q` | 130 passed, 5 opt-in checks skipped |
| `python -m pytest -v -m live` with both flags below | 3 real homepages, 1 Groq extraction and 1 Tavily search passed |
| `python -m ruff check .` and `python -m ruff format --check .` | Passed |
| `python -m pip check` | No broken requirements |

The default suite uses synthetic websites and mocked provider responses. Local Chromium checks require an installed browser. Regression cases cover dynamic JavaScript, HTML cleaning, schema violations, wrong employers, conflicting roles, missing evidence, deadlines, provider rejection, partial batches, writer contention, interruption and recovery.

### Optional live tests

Configure both credentials privately in `.env`. The second flag enables metered requests.

```powershell
$env:LEADINTEL_LIVE = "1"
$env:LEADINTEL_PAID = "1"
python -m pytest -v -m live
Remove-Item Env:LEADINTEL_LIVE, Env:LEADINTEL_PAID
```

## Reproduce the submitted run

With the environment active and credentials configured, use these settings to match the recorded budgets. The USD rates below are the sample assumptions. Check current rates for your account.

```powershell
$env:OUTPUT_DIRECTORY = "outputs/local"
$env:MAX_CONCURRENT_DOMAINS = "1"
$env:MAX_PAGES_PER_DOMAIN = "10"
$env:MAX_SEARCH_REQUESTS = "5"
$env:DOMAIN_TIMEOUT_SECONDS = "240"
$env:MAX_INPUT_TOKENS = "5400"
$env:GROQ_TOKENS_PER_MINUTE = "7400"
$env:INPUT_PRICE_PER_MILLION = "0.17"
$env:OUTPUT_PRICE_PER_MILLION = "0.36"
$env:SEARCH_PRICE_PER_REQUEST = "0.008"
python main.py --domains postman.com supabase.com vapi.ai
```

## Evidence review

The submitted [output](../outputs/output.json) and [report](../outputs/execution_report.json) came directly from one recorded CLI invocation. No records were resumed. The batch took 144.008 seconds, with 17 website pages, 6 directory reads, 7 Groq requests and 3 Tavily requests. The 13,994 input and 1,861 output tokens cost an estimated $0.00304894. Searches added $0.024 for a combined estimate of $0.02704894. Separate tests and account billing are excluded.

A separate calculation checked the exported request counts, decimal costs, domain ordering, token sums and confidence weights. Re-reading 17 official pages and 4 public bios, plus checking 14 retained search excerpts, supported 52 citations, 9 business email contexts, 2 company links and 5 personal profile matches.

| Company | How to check the evidence in its source registry |
|---|---|
| Postman | S2 names Abhinav Asthana. S5 describes API and QA users. S8 contains the matching public profile headline. |
| Supabase | S1 describes the database, services and audience. S10 names Paul Copplestone and Ant Wilson. S13 and S14 are their public founder bios. |
| Vapi | S3 and S4 support the pricing and scale offerings. S6 names Jordan Dearsley and Nikhil Gupta. S8 reports Agent Loop. S12 and S13 link the two profiles. |

No LinkedIn profile page was fetched and no mailbox was contacted. The directory link for Ant Wilson uses an expanded first name. Redirect equivalence with other possible slugs is unverified. Evidence checks establish that the cited wording and links were observed. They cannot prove current employment, ownership or exhaustive coverage.

## Manual checks for a new run

1. Confirm that the report accounts for every input and that each non-null overview contains two sentences.
2. Compare roles, mailboxes, audience terms and offerings with the cited sources. Inspect rejected-claim warnings.
3. Include an invalid domain alongside a valid domain in a separate directory. The invalid row should fail independently.
4. Resume a completed batch in that directory. Saved domains should require no new navigation or provider calls.
