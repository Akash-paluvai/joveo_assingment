# Talent Scout

Talent Scout turns a natural-language hiring request into a recruitment market brief. It helps a customer success manager discuss observed hiring demand, employers, skills, advertised pay, and the limits of the evidence with a client. Results describe the jobs retrieved for a particular search, not the whole labour market.

The application offers a Streamlit workspace and a CLI. It asks targeted questions when a request is vague, optionally pauses for search-plan edits, retrieves jobs through model-bound tools, deduplicates vacancies, and analyses posting batches in parallel. Gemini interprets requests, chooses valid job tools, and classifies relevance and skills. Python validates tool scope and computes counts, percentages, salary statistics, confidence, and recommendations from the classified evidence. Reports are validated as Pydantic `MarketBrief` objects before JSON and Markdown output. Neon PostgreSQL keeps research history, limited posting snapshots, evidence, reports, and provider attempt ledgers.

## How it works

```mermaid
flowchart TD
    A[Hiring request] --> B[Gemini resolves intent]
    B --> C{Clarification needed?}
    C -- Yes --> D[interrupt: ask user]
    D --> E[Command resume on same thread]
    E --> B
    C -- No --> F[Plan search]
    F --> G{Plan review enabled?}
    G -- Yes --> H[interrupt: approve or edit]
    H --> I[Command resume]
    I --> J[Gemini selects bound jobs tools]
    G -- No --> J
    J --> K[Validate scope and quotas]
    K --> L[Retrieve and deduplicate]
    L --> M[Send posting batches for extraction]
    M --> N{Enough evidence?}
    N -- Next page or bounded expansion --> J
    N -- Stop --> O[Python MarketStats]
    O --> P[Validated MarketBrief and Neon history]
```

Normal pagination is separate from the maximum two semantic expansions. Research aims for at least 80 relevant unique vacancies, prefers 200, and analyses at most 400. Provider availability, quota, market size, and Gemini capacity can stop a run earlier. Failed classifications are counted rather than treated as relevant evidence.

## Stack and files

Python 3.12; LangGraph and LangChain; Gemini 3.5 Flash Lite; Adzuna and JSearch Direct jobs APIs; optional Headcount Labs adapter; Pydantic; Streamlit; Psycopg 3 and Neon PostgreSQL.

| Path | Purpose |
| --- | --- |
| `scout/graph.py`, `scout/runtime.py` | Typed StateGraph, model setup, interrupts, routing, `Send` workers |
| `scout/jobs.py`, `scout/retrieval.py` | Provider adapters and model-bound tools |
| `scout/schemas.py`, `scout/analytics.py`, `scout/report.py` | Data contracts, deterministic statistics, validated reports |
| `scout/db.py`, `schema.sql` | PostgreSQL schema, history, evidence, quota reservations |
| `app.py`, `cli.py` | Streamlit and command-line interfaces |
| `tests/`, `samples/`, `docs/WRITEUP.md` | Offline checks, genuine sample briefs, design note |

## Setup

Install Python 3.12 and create an environment from the pinned dependencies:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Create a Neon PostgreSQL database. In `.env`, set `DATABASE_URL` to its PostgreSQL connection string, `GOOGLE_API_KEY` to a Gemini key, and at least one jobs source: `JSEARCH_API_KEY` for JSearch Direct or both `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`. Headcount Labs and RapidAPI variables are optional; Headcount job search is disabled by default after observed timeouts and HTTP 503. The UI and CLI call `db.initialize()` at startup, which applies `schema.sql` idempotently; no manual migration command is needed. Keep `.env` private.

```bash
.venv/bin/python -m streamlit run app.py
.venv/bin/python cli.py 'Senior Software Engineer in New York City, United States' --live
.venv/bin/python cli.py 'Engineer in Texas' --live --approve-plan
.venv/bin/python cli.py --list-history
.venv/bin/python cli.py --history RUN_ID
.venv/bin/python -m pytest -q
```

The CLI only calls a jobs provider with `--live` (or an explicitly authorized private replay). Opening history makes no provider or model call. `--no-expansion` is a bounded diagnostic mode that also stops pagination. The Streamlit workspace provides research input, clarification and plan review, progress, a dashboard, evidence explorer, history, and JSON/Markdown downloads. Older saved reports can be exported in the current format from saved statistics; original files remain available separately.

## Sample runs

- [Clear request](samples/jsearch_clear/) — Customer Success Manager in Bengaluru, India.
- [Ambiguous request](samples/jsearch_ambiguous/) — “Need a Customer Success Manager,” followed by a location and seniority clarification.

Each folder has `brief.json`, `brief.md`, and `provenance.json`. Both are genuine **partial** JSearch runs: some Gemini classifications failed and neither supports a salary benchmark. They contain derived analysis, attribution, and posting identifiers, without raw responses or descriptions. [OpenWeb Ninja's terms](https://www.openwebninja.com/terms) license API-data use and redistribution within a broader product while requiring respect for original-source rights.

## Limits and trade-offs

The shared in-process Gemini limiter caps calls at 12 per minute; a long run can take minutes, and separate CLI/UI processes do not share the limiter. Structured extraction can still fail, so coverage and failed counts matter. Adzuna's test plan has a persistent quota ledger and eight protected interview calls. JSearch may return only ten jobs per page and does not expose a reliable total market count. Headcount's job endpoint was unavailable during testing. Salary values need supported currency, pay period, provenance, and at least five comparable observations before a band is recommended; missing pay is never zero. Outlook is a demand-side proxy, not a measurement of candidate supply. The LangGraph checkpointer is in memory, so an interrupted thread cannot resume after a server restart; completed reports remain in Neon. Historical briefs cannot be fully reanalysed because raw descriptions are not stored.

## System Architecture

See [ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete system design, LangGraph workflow, evidence pipeline and persistence architecture.
