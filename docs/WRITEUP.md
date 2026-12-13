# Talent Scout — Implementation Note

## Architecture

Talent Scout uses a typed LangGraph `StateGraph` to manage research as a sequence of explicit stages with conditional routing and user interaction.

Gemini handles intent resolution, search planning, tool selection, relevance classification and skill extraction. Python handles scope validation, provider budgets, deduplication and statistical calculations. This separation keeps the analytical results reproducible rather than relying on the model to calculate market statistics.

Job postings are retrieved through model-bound LangChain tools, normalized into a common schema and deduplicated. LangGraph `Send` distributes new postings across extraction workers. The graph continues pagination and allows up to two search expansions when evidence is insufficient.

The final market brief is validated using Pydantic and presented through Streamlit, JSON and Markdown. Neon PostgreSQL preserves research history, provider usage, evidence references and reports. API quota reservations are committed before external requests to maintain accurate usage accounting.

For the complete system design and workflow diagrams, see [System Architecture](ARCHITECTURE.md).

## Human-in-the-loop

Clear requests proceed directly to search planning. Ambiguous requests trigger `interrupt()` with targeted clarification questions. The application resumes the same graph thread using `Command(resume=...)` and an in-memory checkpointer.

A second pause allows the user to approve or edit the proposed search plan before retrieval. Subsequent tool calls are validated against the approved scope and execution budget.

## Failure Modes

Live testing exposed Gemini extraction failures, limited provider page sizes and incomplete salary disclosures. A shared 12-RPM rate limiter, bounded retries and smaller-batch recovery were introduced to improve reliability while preserving successful results.

Headcount Labs remains disabled by default because its jobs endpoint returned timeouts and HTTP 503 errors.

When evidence is insufficient, the system retains available results, reports failed classifications and communicates confidence limitations. Salary benchmarks remain unavailable unless compensation observations are comparable. Hiring outlook is a demand-side assessment, not a measurement of candidate availability.

The in-memory checkpointer and process-local rate limiter also limit recovery and coordination across application processes. Full-scale live research at the preferred 200-relevant-posting target remains unverified.

## What's Next

The immediate priorities are improving extraction efficiency, preserving hiring constraints more reliably and increasing usable compensation coverage.

Further improvements include durable checkpointing, cross-process rate limiting, broader provider validation and monitored deployment. These would strengthen reliability without changing the core research architecture.
