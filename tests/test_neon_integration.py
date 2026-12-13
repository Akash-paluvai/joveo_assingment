"""Opt-in synthetic graph test against Neon; no Adzuna or Gemini calls."""

import json
import os
import threading
import time
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage

from scout import db
from scout.graph import build_graph
from scout.report import NARRATIVE_CHOICES, Narrative, render_markdown
from scout.schemas import BatchExtraction, IntentDecision, MarketBrief, PostingExtraction

pytestmark = pytest.mark.skipif(os.getenv("SCOUT_TEST_NEON") != "1",
                                reason="opt-in Neon integration test")


def test_complete_graph_persists_synthetic_research_without_spending_quota():
    db.initialize()
    before = db.attempts_used()
    run_id = "synthetic_graph_" + uuid4().hex
    db.start_run(run_id, "Synthetic Data Analyst in Bangalore", "synthetic test")

    class Retrieval:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            return AIMessage(content="", tool_calls=[{
                "name": "adzuna_jobs",
                "args": {"country": "in", "title": "Data Analyst",
                         "location": "Bangalore", "days": 30, "page": 1},
                "id": "synthetic-tool", "type": "tool_call",
            }])

    class Extractor:
        def invoke(self, prompt):
            rows = json.loads(prompt.split("Postings: ", 1)[1])
            return BatchExtraction(results=[PostingExtraction(
                posting_id=row["id"], relevance="relevant", reason="SQL in synthetic snippet",
                skills=["SQL"],
            ) for row in rows])

    class Narrator:
        def invoke(self, prompt):
            return Narrative(summary=NARRATIVE_CHOICES["summary"][0],
                             demand=NARRATIVE_CHOICES["demand"][0],
                             compensation=NARRATIVE_CHOICES["compensation"][0],
                             skills=NARRATIVE_CHOICES["skills"][0])

    def search(country, title, location, *, days, page):
        return {"count": 2, "results": [
            {"id": str(i), "title": "Data Analyst", "description": "Synthetic SQL job",
             "company": {"display_name": "Synthetic Employer"},
             "location": {"display_name": "Bangalore"}, "salary_min": 1000,
             "salary_max": 2000, "salary_is_predicted": "0"}
            for i in range(2)]}

    graph = build_graph(
        lambda prompt: IntentDecision(role="Data Analyst", location="Bangalore", country="in"),
        retrieval_model=Retrieval(), extraction_model=Extractor(), narrative_model=Narrator(),
        search=search, source_label="synthetic test", persist_run_id=run_id,
    )
    graph_started = time.perf_counter()
    state = graph.invoke({"raw_request": "Synthetic Data Analyst in Bangalore"},
                         {"configurable": {"thread_id": run_id}, "recursion_limit": 100,
                          "max_concurrency": 3})
    if os.getenv("SCOUT_SHOW_TIMINGS") == "1":
        print({"synthetic_graph_wall_seconds": round(time.perf_counter() - graph_started, 3),
               "stage_seconds": {key: round(value, 3) for key, value in state.get("timings", {}).items()}})
    brief = MarketBrief.model_validate(state["brief"])
    assert state["status"] == "completed"
    assert brief.stats.demand.relevant == 2
    assert brief.recommended_salary_band is None
    assert db.get_previous_report(run_id)["brief"] == brief.model_dump(mode="json")
    with db.connect() as conn:
        counts = [conn.execute(f"SELECT count(*) FROM {table} WHERE run_id = %s", (run_id,))
                  .fetchone()[0] for table in (
                      "scout_search_plans", "scout_queries", "scout_posting_snapshots",
                      "scout_extractions", "scout_market_stats", "scout_reports")]
        snapshots = conn.execute(
            "SELECT snapshot_json FROM scout_posting_snapshots WHERE run_id = %s", (run_id,)
        ).fetchall()
    assert counts == [1, 1, 2, 2, 1, 1]
    assert all("description" not in row[0] and "url" not in row[0] for row in snapshots)
    history = next(row for row in db.list_research_history() if row["run_id"] == run_id)
    assert history["plan"]["primary_title"] == "Data Analyst"
    assert history["relevant"] == 2
    evidence = db.get_run_evidence(run_id)
    assert len(evidence) == 2
    assert all(row["extraction"]["relevance"] == "relevant" for row in evidence)
    assert all("description" not in row["snapshot"] for row in evidence)
    assert db.get_run_queries(run_id)[0]["fetched"] == 2
    db.save_query_and_postings(run_id, "synthetic-tool:primary:1", state["query_history"][0],
                               state["postings"])
    db.save_plan(run_id, state["plan"])
    db.save_analysis(run_id, state["extractions"], state["stats"])
    db.save_report(run_id, brief.model_dump(mode="json"), render_markdown(brief), "synthetic test")
    with db.connect() as conn:
        repeated = [conn.execute(f"SELECT count(*) FROM {table} WHERE run_id = %s", (run_id,))
                    .fetchone()[0] for table in (
                        "scout_search_plans", "scout_extractions", "scout_market_stats",
                        "scout_reports")]
    assert repeated == [1, 2, 1, 1]
    with pytest.raises(ValueError, match="Conflicting report"):
        db.save_report(run_id, {**brief.model_dump(mode="json"), "status": "partial"},
                       render_markdown(brief), "synthetic test")
    assert db.get_previous_report(run_id)["brief"]["status"] == "completed"
    assert db.attempts_used() == before


def test_quota_advisory_lock_serializes_connections():
    """The same transaction lock used by reserve_api_attempt blocks a second writer."""
    acquired = threading.Event()
    with db.connect() as first, db.connect() as second:
        def take_second_lock():
            with second.transaction():
                second.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (db.QUOTA_LOCK,))
                acquired.set()

        with first.transaction():
            first.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (db.QUOTA_LOCK,))
            worker = threading.Thread(target=take_second_lock)
            worker.start()
            time.sleep(.2)
            assert not acquired.is_set()
        worker.join(timeout=5)
        assert acquired.is_set()


def test_multi_provider_graph_persists_canonical_source_evidence(monkeypatch):
    """Two synthetic model-selected providers traverse the actual Neon write path."""
    from scout import retrieval

    db.initialize()
    before = db.attempts_used()
    run_id = "synthetic_multi_" + uuid4().hex
    db.start_run(run_id, "Synthetic Customer Success Manager in New York", "synthetic multi-provider")

    class Retrieval:
        def bind_tools(self, tools): return self
        def invoke(self, messages):
            args = {"country": "us", "title": "Customer Success Manager",
                    "location": "New York", "days": 30, "page": 1}
            return AIMessage(content="", tool_calls=[
                {"name": name, "args": args, "id": name, "type": "tool_call"}
                for name in ("headcount_jobs", "jsearch_jobs")])

    class Extractor:
        def invoke(self, prompt):
            rows = json.loads(prompt.split("Postings: ", 1)[1])
            return BatchExtraction(results=[PostingExtraction(
                posting_id=row["id"], relevance="relevant", reason="Synthetic matching job")
                for row in rows])

    now = "2026-12-13T10:00:00Z"
    monkeypatch.setattr(retrieval, "search_headcount", lambda *a, **k: {"data": [{
        "job_id": "h1", "title": {"state": "known", "value": "Customer Success Manager"},
        "description": {"state": "known", "value": "Customer success"}, "locations": [],
        "postings": [{"posting_id": "p1", "source_posting_id": "1",
            "posting_url": {"state": "known", "value": "https://employer.example/jobs/1"},
            "source_posted_at": now}]}], "next_cursor": None})
    monkeypatch.setattr(retrieval, "search_jsearch", lambda *a, **k: {"data": {"jobs": [
        {"job_id": "j1", "job_title": "Customer Success Manager",
         "job_description": "Customer success", "job_posted_at_datetime_utc": now,
         "apply_options": [{"apply_link": "https://employer.example/jobs/1", "is_direct": True}]},
        {"job_id": "j2", "job_title": "Customer Success Manager",
         "job_description": "Customer success", "job_posted_at_datetime_utc": now,
         "apply_options": [{"apply_link": "https://employer.example/jobs/2", "is_direct": True}]}
    ], "cursor": None}})
    graph = build_graph(
        lambda prompt: IntentDecision(role="Customer Success Manager", location="New York", country="us"),
        retrieval_model=Retrieval(), extraction_model=Extractor(),
        search=lambda *a, **k: pytest.fail("Adzuna called"), source_label="synthetic multi-provider",
        multi_provider=True, headcount_enabled=True, persist_run_id=run_id)
    state = graph.invoke({"raw_request": "Synthetic Customer Success Manager in New York"},
                         {"configurable": {"thread_id": run_id}, "recursion_limit": 100})
    assert state["status"] == "completed"
    assert state["stats"]["demand"]["unique"] == 2
    assert state["stats"]["demand"]["cross_provider_overlap"] == 1
    assert len(db.get_run_queries(run_id)) == 2
    evidence = db.get_run_evidence(run_id)
    assert len(evidence) == 2
    assert any(len(item["snapshot"]["source_refs"]) >= 3 for item in evidence)
    assert all("description" not in item["snapshot"] for item in evidence)
    assert db.get_previous_report(run_id)["brief"]["stats"]["demand"]["unique"] == 2
    assert db.attempts_used() == before
