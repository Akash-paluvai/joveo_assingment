"""Minimal Neon/PostgreSQL persistence. Raw Adzuna descriptions are never stored."""

from __future__ import annotations

import json
import os
import atexit
from threading import Lock
from datetime import datetime
from pathlib import Path
from typing import Any, ContextManager

import psycopg
from dotenv import load_dotenv
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

ROOT = Path(__file__).resolve().parents[1]
LEGACY_LEDGER = ROOT / ".private" / "adzuna_attempts.json"
TOTAL_TEST_CALLS = 25
INTERVIEW_RESERVE = 8
PHASE0_CAP = 2
QUOTA_LOCK = "talent-market-scout-adzuna-test-quota"
SNAPSHOT_FIELDS = (
    "id", "title", "employer", "location", "posted_at", "retrieved_at",
    "query_id", "salary_min", "salary_max", "currency", "pay_period",
    "period_source", "salary_is_predicted", "salary_conflict", "contract_type", "contract_time",
    "provider", "provider_job_id", "canonical_vacancy_id", "source_refs",
    "compensation_observations", "missing_fields", "work_arrangement",
)


_pool: ConnectionPool | None = None
_pool_lock = Lock()


def connect() -> ContextManager[psycopg.Connection]:
    global _pool
    load_dotenv(ROOT / ".env")
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        raise RuntimeError("DATABASE_URL is required for persistent quota accounting")
    with _pool_lock:
        if _pool is None:
            _pool = ConnectionPool(dsn, min_size=1, max_size=4, open=True,
                kwargs={"autocommit": True, "connect_timeout": 10,
                        "prepare_threshold": None})
            atexit.register(_pool.close)
        return _pool.connection()


def _import_legacy(conn: psycopg.Connection) -> None:
    """Called under the quota advisory lock, in the caller's transaction."""
    if not LEGACY_LEDGER.exists():
        return
    attempts = json.loads(LEGACY_LEDGER.read_text(encoding="utf-8"))["attempts"]
    for index, item in enumerate(attempts, 1):
        conn.execute(
            """INSERT INTO scout_api_attempts
               (run_id, kind, status, attempted_at, legacy_index)
               VALUES (%s, %s, 'legacy-counted', %s, %s)
               ON CONFLICT (legacy_index) DO NOTHING""",
            (item.get("run_id"), item["kind"], datetime.fromisoformat(item["at"]), index),
        )


def initialize() -> None:
    """Idempotent schema setup and migration of the six existing local attempts."""
    statements = (ROOT / "schema.sql").read_text(encoding="utf-8").split(";")
    with connect() as conn, conn.transaction():
        for statement in statements:
            if statement.strip():
                conn.execute(statement)
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (QUOTA_LOCK,))
        _import_legacy(conn)


def reserve_api_attempt(kind: str, run_id: str | None, request_key: dict[str, Any]) -> int:
    """Commit the reservation before any HTTP call or later evidence transaction."""
    if kind not in {"phase0", "run", "interview"}:
        raise ValueError("Unknown Adzuna request kind")
    with connect() as conn, conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (QUOTA_LOCK,))
        _import_legacy(conn)
        total, phase0, this_run = conn.execute(
            """SELECT count(*), count(*) FILTER (WHERE kind = 'phase0'),
               count(*) FILTER (WHERE kind = 'run' AND run_id = %s)
               FROM scout_api_attempts WHERE provider = 'adzuna'""", (run_id,),
        ).fetchone()
        cap = TOTAL_TEST_CALLS if kind == "interview" else TOTAL_TEST_CALLS - INTERVIEW_RESERVE
        if total >= cap:
            raise RuntimeError("Adzuna request budget exhausted")
        if kind == "phase0" and phase0 >= PHASE0_CAP:
            raise RuntimeError("Phase 0's two Adzuna calls are already spent")
        run_cap = min(5, int(os.getenv("SCOUT_RUN_ATTEMPT_LIMIT", "5")))
        if kind == "run" and (not run_id or this_run >= run_cap):
            raise RuntimeError(f"Sample run requires a unique run_id and has a {run_cap}-call cap")
        attempt_id = conn.execute(
            """INSERT INTO scout_api_attempts (run_id, kind, request_key)
               VALUES (%s, %s, %s) RETURNING attempt_id""",
            (run_id, kind, Jsonb(request_key)),
        ).fetchone()[0]
    return attempt_id


def mark_api_attempt(attempt_id: int, status: str, billable_records: int = 0) -> None:
    with connect() as conn:
        conn.execute("""UPDATE scout_api_attempts SET status = %s,
                       billable_records = %s WHERE attempt_id = %s""",
                     (status, billable_records, attempt_id))


def attempts_used() -> int:
    with connect() as conn, conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (QUOTA_LOCK,))
        _import_legacy(conn)
        return conn.execute("SELECT count(*) FROM scout_api_attempts WHERE provider = 'adzuna'").fetchone()[0]


def reserve_provider_attempt(provider: str, access_plan: str, run_id: str | None,
                             request_key: dict, *, monthly_request_cap: int | None = None,
                             monthly_record_cap: int | None = None,
                             reserved_records: int = 0) -> int:
    """Serialize quota checks and commit a conservative reservation before HTTP."""
    if provider not in {"headcountlabs", "jsearch"} or access_plan not in {"direct", "rapidapi"}:
        raise ValueError("Unknown provider or access plan")
    with connect() as conn, conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"scout-{provider}-{access_plan}",))
        used_requests, used_records = conn.execute(
            """SELECT count(*), COALESCE(sum(billable_records), 0)
               FROM scout_api_attempts WHERE provider = %s AND access_plan = %s
               AND attempted_at >= date_trunc('month', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'""",
            (provider, access_plan),
        ).fetchone()
        if monthly_request_cap is not None and used_requests >= monthly_request_cap:
            raise RuntimeError(f"{provider} local monthly request cap reached")
        if monthly_record_cap is not None and used_records + reserved_records > monthly_record_cap:
            raise RuntimeError(f"{provider} local monthly record cap reached")
        return conn.execute(
            """INSERT INTO scout_api_attempts
               (run_id, kind, provider, access_plan, request_key, billable_records)
               VALUES (%s, 'run', %s, %s, %s, %s) RETURNING attempt_id""",
            (run_id, provider, access_plan, Jsonb(request_key), reserved_records),
        ).fetchone()[0]


def provider_usage() -> dict[str, dict[str, int]]:
    """Current UTC-month local accounting, kept separate from Adzuna's lifetime cap."""
    with connect() as conn:
        rows = conn.execute(
            """SELECT provider, access_plan, count(*), COALESCE(sum(billable_records), 0)
               FROM scout_api_attempts
               WHERE attempted_at >= date_trunc('month', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'
               GROUP BY provider, access_plan"""
        ).fetchall()
    return {f"{provider}:{plan}": {"attempts": attempts, "reserved_records": records}
            for provider, plan, attempts, records in rows}


def start_run(run_id: str, raw_request: str, source_mode: str) -> None:
    with connect() as conn:
        conn.execute(
            """INSERT INTO scout_runs (run_id, raw_request, source_mode)
               VALUES (%s, %s, %s)""", (run_id, raw_request, source_mode),
        )


def set_run_status(run_id: str, status: str, request: dict | None = None) -> None:
    with connect() as conn:
        conn.execute(
            """UPDATE scout_runs SET status = %s,
               request_json = COALESCE(%s, request_json), updated_at = now()
               WHERE run_id = %s""",
            (status, Jsonb(request) if request is not None else None, run_id),
        )


def save_clarification(run_id: str, round_number: int, questions: list[str], answer: str) -> None:
    with connect() as conn:
        inserted = conn.execute(
            """INSERT INTO scout_clarifications (run_id, round_number, questions, answer)
               VALUES (%s, %s, %s, %s) ON CONFLICT (run_id, round_number) DO NOTHING
               RETURNING run_id""",
            (run_id, round_number, Jsonb(questions), answer),
        ).fetchone()
        if inserted is None:
            prior = conn.execute("""SELECT questions, answer FROM scout_clarifications
                                    WHERE run_id = %s AND round_number = %s""",
                                 (run_id, round_number)).fetchone()
            if prior != (questions, answer):
                raise ValueError("Conflicting clarification for an existing round")


def save_plan(run_id: str, plan: dict) -> None:
    with connect() as conn:
        conn.execute("""INSERT INTO scout_search_plans (run_id, plan_json) VALUES (%s, %s)
                        ON CONFLICT (run_id, plan_json) DO NOTHING""",
                     (run_id, Jsonb(plan)))


def save_query_and_postings(
    run_id: str, tool_call_id: str, query: dict, postings: dict[str, dict],
) -> int:
    """The query and its limited snapshots commit or roll back together."""
    with connect() as conn, conn.transaction():
        row = conn.execute(
            """INSERT INTO scout_queries
               (run_id, tool_call_id, logical_query_id, page, query_json,
                provider_count, fetched_count, status, source_mode, retrieved_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (run_id, tool_call_id) DO NOTHING
               RETURNING query_record_id""",
            (run_id, tool_call_id, query["query_id"], query["page"], Jsonb(query),
             query.get("count"), query.get("fetched", 0), query["status"],
             query["source"], datetime.fromisoformat(query["retrieved_at"])),
        ).fetchone()
        if row:
            query_record_id = row[0]
        else:
            query_record_id, prior = conn.execute(
                """SELECT query_record_id, query_json FROM scout_queries
                   WHERE run_id = %s AND tool_call_id = %s""",
                (run_id, tool_call_id),
            ).fetchone()
            if {k: v for k, v in prior.items() if k != "retrieved_at"} != {
                    k: v for k, v in query.items() if k != "retrieved_at"}:
                raise ValueError("Conflicting query for an existing tool call")
        with conn.cursor() as cursor:
            cursor.executemany(
                """INSERT INTO scout_posting_snapshots
                   (run_id, query_record_id, provider_id, snapshot_json)
                   VALUES (%s, %s, %s, %s)
                   ON CONFLICT (query_record_id, provider_id) DO NOTHING""",
                [(run_id, query_record_id, provider_id,
                  Jsonb({key: posting.get(key) for key in SNAPSHOT_FIELDS}))
                 for provider_id, posting in postings.items()],
            )
    return query_record_id


def save_analysis(run_id: str, extractions: dict[str, dict], stats: dict) -> None:
    with connect() as conn, conn.transaction():
        with conn.cursor() as cursor:
            cursor.executemany(
                """INSERT INTO scout_extractions (run_id, provider_id, extraction_json)
                   VALUES (%s, %s, %s)
                   ON CONFLICT (run_id, provider_id) DO NOTHING""",
                [(run_id, provider_id, Jsonb(extraction))
                 for provider_id, extraction in extractions.items()],
            )
        if extractions:
            stored = dict(conn.execute(
                """SELECT provider_id, extraction_json FROM scout_extractions
                   WHERE run_id = %s AND provider_id = ANY(%s)""",
                (run_id, list(extractions)),
            ).fetchall())
            if stored != extractions:
                raise ValueError("Conflicting extraction for an existing run")
        inserted = conn.execute("""INSERT INTO scout_market_stats (run_id, stats_json)
                                   VALUES (%s, %s) ON CONFLICT (run_id) DO NOTHING
                                   RETURNING stats_id""",
                                (run_id, Jsonb(stats))).fetchone()
        if inserted is None:
            prior = conn.execute("SELECT stats_json FROM scout_market_stats WHERE run_id = %s",
                                 (run_id,)).fetchone()[0]
            if prior != stats:
                raise ValueError("Conflicting statistics for an existing run")


def save_report(run_id: str, brief: dict, markdown: str, source_mode: str) -> None:
    with connect() as conn, conn.transaction():
        inserted = conn.execute(
            """INSERT INTO scout_reports (run_id, brief_json, markdown, source_mode)
              VALUES (%s, %s, %s, %s)
              ON CONFLICT (run_id) DO NOTHING RETURNING report_id""",
            (run_id, Jsonb(brief), markdown, source_mode),
        ).fetchone()
        if inserted is None:
            prior = conn.execute("""SELECT brief_json, markdown, source_mode
                                    FROM scout_reports WHERE run_id = %s""",
                                 (run_id,)).fetchone()
            if prior != (brief, markdown, source_mode):
                raise ValueError("Conflicting report for an existing run")
        conn.execute("UPDATE scout_runs SET status = %s, updated_at = now() WHERE run_id = %s",
                     (brief["status"], run_id))


def get_previous_report(run_id: str) -> dict | None:
    with connect() as conn:
        row = conn.execute(
            """SELECT r.run_id, r.raw_request, r.source_mode AS run_source,
               p.source_mode AS report_source, p.brief_json, p.markdown, p.recorded_at,
               plan.plan_json, queries.last_retrieved
               FROM scout_runs r JOIN scout_reports p ON p.run_id = r.run_id
               LEFT JOIN LATERAL (
                   SELECT plan_json FROM scout_search_plans WHERE run_id = r.run_id
                   ORDER BY plan_id DESC LIMIT 1
               ) plan ON true
               LEFT JOIN LATERAL (
                   SELECT max(retrieved_at) AS last_retrieved FROM scout_queries
                   WHERE run_id = r.run_id
               ) queries ON true
               WHERE r.run_id = %s ORDER BY p.report_id DESC LIMIT 1""",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        return dict(zip(("run_id", "raw_request", "run_source", "report_source",
                         "brief", "markdown", "recorded_at", "plan", "last_retrieved"), row))


def list_previous_runs(limit: int = 20) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """SELECT r.run_id, r.raw_request, r.source_mode, r.status, r.created_at
               FROM scout_runs r ORDER BY r.created_at DESC LIMIT %s""",
            (min(max(limit, 1), 100),),
        ).fetchall()
        return [dict(zip(("run_id", "raw_request", "source_mode", "status", "created_at"), row))
                for row in rows]


def list_research_history(limit: int = 100) -> list[dict]:
    """Read-only history summary; no provider or model calls."""
    with connect() as conn:
        rows = conn.execute(
            """SELECT r.run_id, r.raw_request, r.source_mode, r.status, r.created_at,
                      p.plan_json,
                      (s.stats_json->'demand'->>'relevant')::integer,
                      s.stats_json->>'outlook',
                      s.stats_json->'demand'->'source_contributions',
                      (s.stats_json->'demand'->>'classification_coverage')::float,
                      rp.brief_json->>'evidence_status', q.last_retrieved
               FROM scout_runs r
               LEFT JOIN LATERAL (
                   SELECT plan_json FROM scout_search_plans
                   WHERE run_id = r.run_id ORDER BY plan_id DESC LIMIT 1
               ) p ON true
               LEFT JOIN scout_market_stats s ON s.run_id = r.run_id
               LEFT JOIN scout_reports rp ON rp.run_id = r.run_id
               LEFT JOIN LATERAL (
                   SELECT max(retrieved_at) AS last_retrieved FROM scout_queries
                   WHERE run_id = r.run_id
               ) q ON true
               ORDER BY r.created_at DESC LIMIT %s""",
            (min(max(limit, 1), 100),),
        ).fetchall()
    return [dict(zip(("run_id", "raw_request", "source_mode", "status", "created_at",
                      "plan", "relevant", "outlook", "providers", "classification_coverage",
                      "evidence_status", "last_retrieved"), row)) for row in rows]


def get_run_evidence(run_id: str) -> list[dict]:
    """One permitted snapshot per posting, joined to its run's extraction."""
    with connect() as conn:
        rows = conn.execute(
            """SELECT DISTINCT ON (p.provider_id) p.provider_id, p.snapshot_json,
                      e.extraction_json
               FROM scout_posting_snapshots p
               LEFT JOIN scout_extractions e
                 ON e.run_id = p.run_id AND e.provider_id = p.provider_id
               WHERE p.run_id = %s
               ORDER BY p.provider_id, p.snapshot_id DESC""",
            (run_id,),
        ).fetchall()
    return [dict(zip(("posting_id", "snapshot", "extraction"), row)) for row in rows]


def get_run_queries(run_id: str) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """SELECT logical_query_id, page, query_json, provider_count,
                      fetched_count, status, source_mode, retrieved_at
               FROM scout_queries WHERE run_id = %s ORDER BY query_record_id""",
            (run_id,),
        ).fetchall()
    return [dict(zip(("query_id", "page", "query", "provider_count", "fetched",
                      "status", "source", "retrieved_at"), row)) for row in rows]
