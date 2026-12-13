# Talent Scout: implementation note

## Architecture

Talent Scout uses one typed LangGraph `StateGraph` because the work has explicit stages, conditional decisions, and user pauses that should share one state. The state carries the original request, resolved scope, search plan, query history, provider artifacts, canonical postings, extraction results, errors, statistics, and final brief. Gemini resolves intent, prepares the plan, and selects real LangChain jobs tools. Python checks each tool call against the approved role, location, country, date window, and provider budget before HTTP. Tool messages carry short summaries; full responses travel as in-memory artifacts. Retrieval pages and up to two semantic expansions feed normalization and conservative vacancy deduplication.

`Send` distributes new posting batches to extraction workers. Posting-keyed reducers preserve successful classifications when another worker fails, and every eligible posting receives either a classification or an explicit failed status. Gemini judges relevance and extracts skills; Python calculates `MarketStats`, including demand, employer shares, recency, skill frequencies, salary percentiles, and confidence. The final `MarketBrief` is Pydantic validated. Neon PostgreSQL stores the run, clarification and plan history, provider attempts, queries, permitted posting snapshots, extractions, statistics, and report. Evidence entries link computed metrics to posting identifiers. Quota reservations commit before HTTP, separately from later evidence transactions.

## Human-in-the-loop

A clear request goes directly to planning. When role, location, or another essential scope detail is ambiguous, the graph calls `interrupt()` with targeted questions. The UI or CLI submits the answer with `Command(resume=...)` using the same thread ID and in-memory checkpointer. A separate optional interrupt lets the user approve or edit the search title, location, country, and date window. Subsequent tool-call validation enforces the approved scope.

## Failure modes

JSearch supplied small pages and no dependable total match count. Headcount Labs authentication worked, but job searches timed out or returned HTTP 503, so its job tool stays disabled by default. Gemini has produced parser and provider errors during extraction; the sample reports retain partial status, failed counts, and low confidence. A shared 12-request-per-minute limiter addresses observed free-tier request frequency, but it cannot coordinate separate processes or guarantee model availability. Search results are a sample and may miss employers or vacancies. Advertised salaries often lack supported currency, pay-period, or disclosure evidence; the system leaves benchmarks unavailable rather than inferring them from magnitude. Hiring outlook reflects observed demand only, not candidate supply, applicant conversion, or time-to-hire. Pooling, batched PostgreSQL writes, extraction recovery, and richer report exports are implemented; complete live research at the preferred 200-posting target remains unverified.

## What's next

Improve extraction efficiency and description-quality checks so more relevant postings can be classified within Gemini limits. Test broader evidence coverage and reliable cross-source overlap when provider quotas allow. Restore Headcount only after its jobs endpoint responds consistently. Replace the in-memory checkpointer with a durable one for interrupted runs, coordinate model quotas across processes, and then prepare deployment with monitoring. Any public or commercial use of provider content should continue to follow the providers' and original publishers' rights and retention rules.
