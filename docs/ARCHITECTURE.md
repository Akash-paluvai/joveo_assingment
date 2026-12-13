# Talent Scout — System Architecture

Talent Scout turns a hiring requirement into an evidence-backed market intelligence brief. It retrieves job advertisements, identifies relevant vacancies, computes demand, compensation and skill statistics, and presents recommendations with supporting evidence.

This document describes the logical architecture and component responsibilities. The diagrams are conceptual views of the workflow, not a literal export of LangGraph's internal node names. The source code in `scout/graph.py` and database definitions in `schema.sql` are the authoritative implementation details.

## 1. System overview

```mermaid
flowchart TB
    U[Hiring team or research user]
    subgraph UI[Presentation layer]
        ST[Streamlit workspace]
        CLI[Command-line interface]
        DASH[Market intelligence dashboard]
        EV[Evidence explorer and research history]
    end
    subgraph CORE[Research engine]
        G[Typed LangGraph StateGraph]
        I[Intent resolution and search planning]
        R[Model-bound retrieval tools]
        N[Normalization and deduplication]
        X[Parallel semantic extraction]
        A[Deterministic analytics]
        B[Validated market brief]
    end
    subgraph EXT[External services]
        GEM[Google Gemini]
        JS[JSearch]
        AD[Adzuna]
        HC[Headcount Labs - disabled by default]
    end
    subgraph DATA[State and persistence]
        CP[In-memory graph checkpointer]
        DB[(Neon PostgreSQL)]
    end
    U --> ST & CLI
    ST & CLI --> G
    G --> I --> R --> N --> X --> A --> B
    I & R & X & B <--> GEM
    R --> JS & AD
    R -. optional .-> HC
    G <--> CP
    G & R & N & X & A & B --> DB
    B --> DASH
    DB --> EV
    B --> OUT[JSON and Markdown]
    DASH & EV --> U
```

The project is a modular Python application. Streamlit and the CLI share the same research engine; neither implements its own market analytics. LangGraph manages execution and state, Gemini handles semantic decisions, and Python computes numerical findings. PostgreSQL stores research history and evidence, while the graph checkpointer supports pauses and resumes within a running process.

## 2. Agent orchestration

```mermaid
flowchart TD
    START([Start]) --> IN[Resolve role, location and constraints]
    IN --> Q{Clarification needed?}
    Q -->|Yes| HITL[Interrupt: ask targeted questions]
    HITL --> RES[Resume on the same thread]
    RES --> IN
    Q -->|No| PLAN[Generate structured search plan]
    PLAN --> AP[Interrupt for plan approval or edits when enabled]
    AP --> VALID[Validate approved plan]
    VALID --> TOOL[Model selects jobs tool and arguments]
    TOOL --> GUARD{Scope and budget valid?}
    GUARD -->|Yes| FETCH[Reserve quota and retrieve jobs]
    GUARD -->|No| STOP[Record limitation and stop or recover]
    FETCH --> NORM[Normalize, deduplicate and filter]
    NORM --> SEND[Dispatch new evidence with Send]
    SEND --> W1[Extraction batch A]
    SEND --> W2[Extraction batch B]
    SEND --> W3[Other batches as needed]
    W1 & W2 & W3 --> MERGE[Merge validated results and failures]
    MERGE --> CHECK{Preferred evidence target reached?}
    CHECK -->|Yes| STAT[Compute market statistics]
    CHECK -->|No| NEXT{Useful retrieval and budget remain?}
    NEXT -->|Next page| TOOL
    NEXT -->|New search strategy allowed| EXP[Adapt search within approved scope]
    EXP --> TOOL
    NEXT -->|No| STOP
    STOP --> STAT
    STAT --> BRIEF[Generate and validate structured brief]
    BRIEF --> SAVE[Persist research and render outputs]
    SAVE --> END([End])
```

The graph has two distinct kinds of decisions: semantic decisions made by the model and deterministic routing decisions made by the application. The model is bound to LangChain jobs tools, rather than merely generating a suggested search query in prose. The application validates tool arguments and enforces scope and resource limits before a request can reach a provider.

Normal pagination is separate from semantic expansion. The preferred research target is 200 relevant unique postings, the minimum evidence target is 80, and the analysis cap is 400 unique postings. At most two semantic expansions are allowed. These are configurable research objectives, not promises about available vacancies. The workflow can terminate earlier because of exhausted results, quota restrictions or failures and report the available evidence honestly.

### Human-in-the-loop

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit or CLI
    participant Graph as LangGraph
    participant CP as Checkpointer
    participant API as Jobs tools
    User->>UI: Submit hiring request
    UI->>Graph: Start with thread ID
    alt Ambiguous request
        Graph->>CP: Checkpoint state at interrupt
        Graph-->>UI: Clarification questions
        UI-->>User: Request answers
        User->>UI: Provide answers
        UI->>Graph: Command resume, same thread ID
        Graph->>CP: Restore execution state
    end
    Graph-->>UI: Proposed search plan
    opt Plan approval enabled
        Graph->>CP: Checkpoint before retrieval
        UI-->>User: Review or edit plan
        User->>UI: Approve scope
        UI->>Graph: Command resume, same thread ID
    end
    Graph->>API: Validated model-selected tool call
    API-->>Graph: Job evidence
    Graph-->>UI: Validated brief or explicit limitations
```

Clarification is conditional: clear requests need not pause for questions. The second pause lets the user review the proposed search plan before spending provider quota. Resumption uses the same graph thread and checkpointer. The checkpointer is in memory; saved PostgreSQL reports are not equivalent to durable graph checkpoints across process restarts.

## 3. State and component boundaries

The graph carries typed research state rather than relying on an unstructured conversation transcript. The following are logical state groups, not exact Python field names.

| State group | Responsibility |
|---|---|
| Intent and scope | Original request, resolved constraints, clarification and approval decisions |
| Search control | Plan, query/page history, expansion count, provider budgets and termination reason |
| Evidence | Canonical postings, source references, deduplication and filtering outcomes |
| Semantic results | Per-posting relevance, skills and other extracted evidence; failures and coverage |
| Analytics | Computed demand, employer, title, skill and compensation statistics; confidence and evidence mappings |
| Output | Validated brief, recommendations, outlook, run notes and execution status |

### Source layout

| File | Responsibility |
|---|---|
| `app.py` | Research workspace, graph interaction, dashboard, evidence and history views |
| `cli.py` | Terminal research and historical report access |
| `scout/schemas.py` | Typed research and structured report schemas |
| `scout/graph.py` | Graph construction, execution nodes, routing and recovery |
| `scout/jobs.py` | Jobs API adapters and model-callable tools |
| `scout/retrieval.py` | Evidence normalization and deduplication |
| `scout/runtime.py` | Model runtime and shared request-rate controls |
| `scout/analytics.py` | Deterministic aggregation and evidence metrics |
| `scout/report.py` | Validated brief presentation and Markdown rendering |
| `scout/db.py`, `schema.sql` | PostgreSQL access and persistent data model |
| `tests/` | Offline tests and opt-in database integration tests |

## 4. Evidence processing and intelligence

```mermaid
flowchart LR
    P[Provider response] --> C[Canonical posting records]
    C --> D[Deduplicate across pages and sources]
    D --> F[Apply scope checks]
    F --> S[Token-aware extraction batches]
    S --> L[Gemini semantic extraction]
    L --> V[Validate structured output and posting IDs]
    V -->|Unresolved IDs| R[Bounded smaller-batch recovery]
    R --> M[Merge results and explicit failures]
    V -->|Valid results| M
    M --> A[Python aggregation]
    A --> E[Evidence registry]
    E --> B[Pydantic market brief]
    B --> UI[Dashboard and exports]
```

The provider adapters translate heterogeneous API responses into a common posting representation. Deduplication is conservative: confirmed overlap is merged while source provenance is retained. Provider-reported query totals remain separate; adding them could double-count vacancies. Headcount Labs is an optional integration and is disabled for automatic retrieval after observed timeouts and service errors.

New eligible postings are sent to parallel semantic workers. The model determines relevance and extracts skills and other semantic evidence from available descriptions. Existing structured provider fields are retained where applicable. Results are validated against the assigned posting IDs; valid results are preserved, unresolved records receive bounded recovery, and remaining failures are counted explicitly. The Gemini limiter is shared across model calls within a process and configured at 12 requests per minute. Separate CLI and Streamlit processes do not share that in-memory limit.

| Market dimension | Deterministic calculation |
|---|---|
| Demand | Count distinct confirmed relevant postings; group by recency and identifiable employer |
| Skills | Count canonical skill mentions once per relevant posting; divide by the skill-assessed population |
| Role positioning | Count observed title variants and explicit title seniority where supported |
| Compensation | Validate disclosed salary bounds, currency and pay period; compute median and quartiles of comparable normalized observations |
| Coverage | Reconcile retrieved records, duplicates, exclusions, assessed postings and failed classifications |
| Confidence | Apply evidence-quality heuristics using supporting observations, coverage and applicable limitations |

Compensation is not inferred from the model's general knowledge. Incomparable or unsupported observations are excluded from the benchmark. A single observation is not a market salary band. Hiring outlook is a demand-side proxy, not a measurement of candidate supply or time-to-hire.

## 5. Persistence and traceability

```mermaid
flowchart LR
    G[Research execution] --> Q[Committed quota reservation]
    Q --> API[External provider request]
    API --> LOG[Query and attempt records]
    G --> RUN[Run, clarification and plan records]
    LOG --> P[Posting snapshots and source references]
    P --> X[Extraction records]
    X --> S[Market statistics and evidence registry]
    S --> B[Validated reports]
    subgraph NEON[Neon PostgreSQL - logical record groups]
        Q
        LOG
        RUN
        P
        X
        S
        B
    end
    B --> H[Research history]
    P & S --> E[Evidence explorer]
    H --> UI[Historical dashboard and downloads]
```

PostgreSQL persists research results, provider usage and evidence across runs. Connection pooling and batched writes reduce repeated network round trips. Quota reservation is committed independently before external requests so later failures cannot erase consumed attempts. Historical reports retain their original output; updated presentations can be rendered from the saved validated statistics without fresh provider or model calls.

Each major insight has supporting counts and evidence identifiers linking it to retained posting snapshots or query records. The main report can use compact references while structured JSON and the evidence explorer preserve traceability. Retention and publication of provider content must respect the applicable data rights; raw descriptions are not required in a public sample.

## 6. Output contract

The validated brief includes an executive summary, demand and employer intelligence, compensation, skills, recommendations, one hiring-outlook category, and research notes. Available role-positioning and coverage statistics support these sections. The dashboard, JSON and Markdown are views of the same structured findings, not independent sources of truth.

Execution status and evidence sufficiency are distinct concepts. Successfully rendering a brief does not establish that its underlying sample is adequate. Missing data and low-confidence findings are shown explicitly instead of being filled with plausible-looking values.

## 7. Failure handling and trade-offs

| Situation | Handling or current limitation |
|---|---|
| Ambiguous request | Ask targeted questions and resume the same graph thread |
| Invalid tool arguments | Reject scope violations; current live runs have exposed premature termination on invalid scope |
| Sparse results | Continue useful pagination and bounded expansion; report limitations when evidence remains insufficient |
| Provider outage or quota exhaustion | Enforce budgets and record unavailable or incomplete evidence |
| Malformed model output or API error | Validate outputs, use bounded retries and smaller-batch recovery, retain successful records |
| Missing or incomparable salary | Exclude unsupported observations and withhold unsupported salary recommendations |
| Process restart during a pause | In-memory graph checkpoints are not durable across restarts |

Offline and synthetic tests cover graph routing, pagination, extraction recovery, report rendering and persistence. Live execution has also exposed incomplete extraction, small relevant samples and insufficient compensation evidence. Larger successful live research runs remain an important validation objective. The current design prioritizes bounded execution, traceable calculations and honest limitations over producing a confident report regardless of evidence quality.
