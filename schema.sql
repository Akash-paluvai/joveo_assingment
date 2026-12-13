CREATE TABLE IF NOT EXISTS scout_runs (
    run_id text PRIMARY KEY,
    raw_request text NOT NULL,
    source_mode text NOT NULL,
    status text NOT NULL DEFAULT 'running',
    request_json jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS scout_clarifications (
    run_id text NOT NULL REFERENCES scout_runs(run_id),
    round_number integer NOT NULL,
    questions jsonb NOT NULL,
    answer text NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, round_number)
);

CREATE TABLE IF NOT EXISTS scout_search_plans (
    plan_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id text NOT NULL REFERENCES scout_runs(run_id),
    plan_json jsonb NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS scout_plans_run_content_uidx
    ON scout_search_plans(run_id, plan_json);

CREATE TABLE IF NOT EXISTS scout_api_attempts (
    attempt_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id text,
    kind text NOT NULL,
    request_key jsonb NOT NULL DEFAULT '{}'::jsonb,
    status text NOT NULL DEFAULT 'reserved',
    attempted_at timestamptz NOT NULL DEFAULT now(),
    legacy_index integer UNIQUE
);
ALTER TABLE scout_api_attempts ADD COLUMN IF NOT EXISTS provider text NOT NULL DEFAULT 'adzuna';
ALTER TABLE scout_api_attempts ADD COLUMN IF NOT EXISTS access_plan text NOT NULL DEFAULT 'test';
ALTER TABLE scout_api_attempts ADD COLUMN IF NOT EXISTS billable_records integer NOT NULL DEFAULT 0;
CREATE INDEX IF NOT EXISTS scout_api_attempts_run_idx ON scout_api_attempts(run_id);
CREATE INDEX IF NOT EXISTS scout_api_attempts_provider_month_idx
    ON scout_api_attempts(provider, access_plan, attempted_at);

CREATE TABLE IF NOT EXISTS scout_queries (
    query_record_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id text NOT NULL REFERENCES scout_runs(run_id),
    tool_call_id text NOT NULL,
    logical_query_id text NOT NULL,
    page integer NOT NULL,
    query_json jsonb NOT NULL,
    provider_count integer,
    fetched_count integer NOT NULL,
    status text NOT NULL,
    source_mode text NOT NULL,
    retrieved_at timestamptz NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (run_id, tool_call_id)
);
CREATE INDEX IF NOT EXISTS scout_queries_run_idx ON scout_queries(run_id);

CREATE TABLE IF NOT EXISTS scout_posting_snapshots (
    snapshot_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id text NOT NULL REFERENCES scout_runs(run_id),
    query_record_id bigint NOT NULL REFERENCES scout_queries(query_record_id),
    provider_id text NOT NULL,
    snapshot_json jsonb NOT NULL,
    captured_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (query_record_id, provider_id)
);
CREATE INDEX IF NOT EXISTS scout_postings_run_idx ON scout_posting_snapshots(run_id);

CREATE TABLE IF NOT EXISTS scout_extractions (
    extraction_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id text NOT NULL REFERENCES scout_runs(run_id),
    provider_id text NOT NULL,
    extraction_json jsonb NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS scout_extractions_run_idx ON scout_extractions(run_id);
CREATE UNIQUE INDEX IF NOT EXISTS scout_extractions_run_provider_uidx
    ON scout_extractions(run_id, provider_id);

CREATE TABLE IF NOT EXISTS scout_market_stats (
    stats_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id text NOT NULL REFERENCES scout_runs(run_id),
    stats_json jsonb NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS scout_stats_run_idx ON scout_market_stats(run_id, stats_id DESC);
CREATE UNIQUE INDEX IF NOT EXISTS scout_stats_run_uidx ON scout_market_stats(run_id);

CREATE TABLE IF NOT EXISTS scout_reports (
    report_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id text NOT NULL REFERENCES scout_runs(run_id),
    brief_json jsonb NOT NULL,
    markdown text NOT NULL,
    source_mode text NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS scout_reports_run_idx ON scout_reports(run_id, report_id DESC);
CREATE UNIQUE INDEX IF NOT EXISTS scout_reports_run_uidx ON scout_reports(run_id);
