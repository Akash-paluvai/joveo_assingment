from langchain_core.messages import AIMessage
import json
import threading
import time
import httpx2
from types import SimpleNamespace
from google.genai.errors import APIError

from scout.graph import build_graph
from scout.schemas import BatchExtraction, IntentDecision, MarketBrief, PostingExtraction
from scout.report import NARRATIVE_CHOICES, Narrative, render_markdown


class FakeRetrievalModel:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return AIMessage(content="", tool_calls=[{"name": "adzuna_jobs",
            "args": {"country": "in", "title": "Data Analyst", "location": "Bangalore",
                     "days": 30, "page": 1}, "id": "synthetic-call", "type": "tool_call"}])


class FakeExtractionModel:
    def invoke(self, prompt):
        return BatchExtraction(results=[PostingExtraction(posting_id="synthetic-1",
            relevance="relevant", reason="Matching title and SQL", skills=["SQL"])])


def test_full_synthetic_slice_uses_real_graph_and_toolnode():
    def synthetic_search(country, title, location, *, days, page):
        return {"count": 1, "results": [{"id": "synthetic-1", "title": "Data Analyst",
            "description": "Synthetic SQL role", "company": {"display_name": "Test Company"},
            "location": {"display_name": "Bangalore"}, "salary_min": 1000,
            "salary_max": 2000, "salary_is_predicted": 0}]}
    graph = build_graph(lambda prompt: IntentDecision(role="Data Analyst", location="Bangalore", country="in",
                        requested_currency="USD"),
                        retrieval_model=FakeRetrievalModel(), extraction_model=FakeExtractionModel(),
                        search=synthetic_search)
    state = graph.invoke({"raw_request": "Data Analyst, Bangalore"},
                         {"configurable": {"thread_id": "synthetic-slice"}, "recursion_limit": 100})
    assert state["status"] == "completed"
    assert state["brief"]["stats"]["demand"]["relevant"] == 1
    assert state["brief"]["stats"]["compensation"]["median"] is None
    assert state["brief"]["retrieved_at"] is not None
    markdown = render_markdown(MarketBrief.model_validate(state["brief"]))
    assert "### Key market indicators" in markdown
    assert "### Evidence references" in markdown
    assert "### Posting reference index" in markdown
    assert state["messages"][-1].artifact["results"][0]["id"] == "synthetic-1"
    assert "Synthetic SQL role" not in state["messages"][-1].content
    assert any("no FX conversion" in note for note in state["brief"]["run_notes"])


def test_worker_validates_and_discards_verbatim_salary_quote():
    class SalaryModel:
        def invoke(self, prompt):
            return BatchExtraction(results=[PostingExtraction(
                posting_id="synthetic-1", relevance="relevant", reason="Matching role",
                skills=["SQL"], salary_quote="₹8–12 LPA")])

    def search(country, title, location, *, days, page):
        return {"count": 1, "results": [{"id": "synthetic-1", "title": "Data Analyst",
                "description": "SQL role. Salary: ₹8–12 LPA.",
                "salary_is_predicted": 0}]}

    graph = build_graph(lambda prompt: IntentDecision(role="Data Analyst", location="Bangalore", country="in"),
                        retrieval_model=FakeRetrievalModel(), extraction_model=SalaryModel(), search=search)
    state = graph.invoke({"raw_request": "Data Analyst Bangalore"},
                         {"configurable": {"thread_id": "explicit-salary"}, "recursion_limit": 100})
    assert state["stats"]["compensation"]["median"] == 1000000
    assert state["extractions"]["synthetic-1"]["salary_quote"] is None


def test_240_synthetic_postings_use_six_batches_with_concurrency_cap():
    lock = threading.Lock()
    active = 0
    peak = 0
    calls = 0

    class BatchModel:
        def invoke(self, prompt):
            nonlocal active, peak, calls
            payload = json.loads(prompt.split("Postings: ", 1)[1])
            with lock:
                active += 1
                peak = max(peak, active)
                calls += 1
            time.sleep(.01)
            with lock:
                active -= 1
            return BatchExtraction(results=[PostingExtraction(posting_id=row["id"],
                relevance="relevant", reason="Synthetic SQL role", skills=["SQL"])
                for row in payload])

    def synthetic_search(country, title, location, *, days, page):
        return {"count": 240, "results": [{"id": str(i), "title": "Data Analyst",
            "description": "Synthetic SQL job", "company": {"display_name": f"Company {i}"},
            "location": {"display_name": "Bangalore"}} for i in range(240)]}

    graph = build_graph(lambda prompt: IntentDecision(role="Data Analyst", location="Bangalore", country="in"),
                        retrieval_model=FakeRetrievalModel(), extraction_model=BatchModel(),
                        search=synthetic_search)
    state = graph.invoke({"raw_request": "Data Analyst, Bangalore"},
                         {"configurable": {"thread_id": "synthetic-240"},
                          "max_concurrency": 3, "recursion_limit": 100})
    assert calls == 6
    assert 1 < peak <= 3
    assert state["stats"]["demand"]["relevant"] == 240
    assert state["stats"]["skills"]["counts"]["SQL"] == 240


def test_one_failed_batch_does_not_abort_other_send_workers():
    class PartlyBrokenExtractor:
        def invoke(self, prompt):
            rows = json.loads(prompt.split("Postings: ", 1)[1])
            if rows[0]["id"] == "0":
                raise ValueError("Synthetic malformed batch")
            return BatchExtraction(results=[PostingExtraction(
                posting_id=row["id"], relevance="relevant", reason="Synthetic SQL role",
                skills=["SQL"]) for row in rows])

    def search(country, title, location, *, days, page):
        return {"count": 240, "results": [
            {"id": str(i), "title": "Data Analyst", "description": "Synthetic SQL job"}
            for i in range(240)]}

    graph = build_graph(lambda prompt: IntentDecision(role="Data Analyst", location="Bangalore", country="in"),
                        retrieval_model=FakeRetrievalModel(), extraction_model=PartlyBrokenExtractor(),
                        search=search)
    state = graph.invoke({"raw_request": "Data Analyst Bangalore"},
                         {"configurable": {"thread_id": "partial-send"},
                          "max_concurrency": 3, "recursion_limit": 100})
    assert state["status"] == "partial"
    assert state["stats"]["demand"]["relevant"] == 220
    assert state["stats"]["demand"]["failed"] == 20
    assert state["stats"]["skills"]["counts"]["SQL"] == 220


def test_invalid_structured_narrative_gets_one_corrective_retry():
    class Narrator:
        calls = 0
        prompts = []
        def invoke(self, prompt):
            self.calls += 1
            self.prompts.append(prompt)
            if self.calls == 1:
                return Narrative(summary="There are 900 jobs", demand="Steady demand",
                                 compensation="Pay is high", skills="SQL is limited")
            return Narrative(**{key: choices[0] for key, choices in NARRATIVE_CHOICES.items()})
    narrator = Narrator()
    def synthetic_search(country, title, location, *, days, page):
        return {"count": 1, "results": [{"id": "synthetic-1", "title": "Data Analyst",
            "description": "Synthetic SQL role"}]}
    graph = build_graph(lambda prompt: IntentDecision(role="Data Analyst", location="Bangalore", country="in"),
                        retrieval_model=FakeRetrievalModel(), extraction_model=FakeExtractionModel(),
                        narrative_model=narrator, search=synthetic_search)
    state = graph.invoke({"raw_request": "Data Analyst, Bangalore"},
                         {"configurable": {"thread_id": "narrative-retry"}, "recursion_limit": 100})
    assert narrator.calls == 2
    assert "unverified numeric claim" in narrator.prompts[1]
    assert not state["validation_errors"]


def test_batch_retry_preserves_valid_ids_and_marks_unresolved_failed():
    class PartialExtractor:
        calls = 0
        def invoke(self, prompt):
            self.calls += 1
            if self.calls == 1:
                return BatchExtraction(results=[PostingExtraction(posting_id="a", relevance="relevant",
                    reason="SQL", skills=["SQL"]), PostingExtraction(posting_id="unknown",
                    relevance="relevant", reason="bad ID")])
            raise ValueError("Synthetic malformed output")
    extractor = PartialExtractor()
    def synthetic_search(country, title, location, *, days, page):
        return {"count": 2, "results": [{"id": pid, "title": "Data Analyst",
            "description": "Synthetic SQL job"} for pid in ("a", "b") ]}
    graph = build_graph(lambda prompt: IntentDecision(role="Data Analyst", location="Bangalore", country="in"),
                        retrieval_model=FakeRetrievalModel(), extraction_model=extractor,
                        search=synthetic_search)
    state = graph.invoke({"raw_request": "Data Analyst Bangalore"},
                         {"configurable": {"thread_id": "partial-extraction"}, "recursion_limit": 100})
    assert extractor.calls == 2
    assert state["stats"]["demand"]["relevant"] == 1
    assert state["stats"]["demand"]["failed"] == 1
    assert state["status"] == "partial"


def test_malformed_large_batch_recovers_in_smaller_groups():
    class RecoveringExtractor:
        calls = 0

        def invoke(self, prompt):
            self.calls += 1
            rows = json.loads(prompt.split("Postings: ", 1)[1])
            if len(rows) > 2:
                raise ValueError("Synthetic malformed structured output")
            return BatchExtraction(results=[PostingExtraction(
                posting_id=row["id"], relevance="relevant", reason="SQL role",
                skills=["SQL"]) for row in rows])

    extractor = RecoveringExtractor()

    def search(country, title, location, *, days, page):
        return {"count": 4, "results": [{"id": str(i), "title": "Data Analyst",
            "description": "Synthetic SQL job"} for i in range(4)]}

    graph = build_graph(lambda prompt: IntentDecision(role="Data Analyst", location="Bangalore", country="in"),
                        retrieval_model=FakeRetrievalModel(), extraction_model=extractor,
                        search=search)
    state = graph.invoke({"raw_request": "Data Analyst Bangalore"},
                         {"configurable": {"thread_id": "smaller-batch-recovery"},
                          "recursion_limit": 100})
    assert extractor.calls == 3
    assert state["stats"]["demand"]["relevant"] == 4
    assert state["stats"]["demand"]["failed"] == 0


def test_gemini_429_retry_waits_for_server_delay(monkeypatch):
    waits = []
    monkeypatch.setattr("scout.graph.sleep", waits.append)

    class RateLimitedOnce:
        calls = 0

        def invoke(self, prompt):
            self.calls += 1
            if self.calls == 1:
                raise APIError(429, {"error": {"code": 429}},
                               response=SimpleNamespace(headers={"Retry-After": "23"}))
            return BatchExtraction(results=[PostingExtraction(
                posting_id="one", relevance="relevant", reason="SQL role", skills=["SQL"])])

    def search(country, title, location, *, days, page):
        return {"count": 1, "results": [{"id": "one", "title": "Data Analyst",
            "description": "Synthetic SQL job"}]}

    graph = build_graph(lambda prompt: IntentDecision(role="Data Analyst", location="Bangalore", country="in"),
                        retrieval_model=FakeRetrievalModel(), extraction_model=RateLimitedOnce(),
                        search=search)
    state = graph.invoke({"raw_request": "Data Analyst Bangalore"},
                         {"configurable": {"thread_id": "server-retry-delay"},
                          "recursion_limit": 100})
    assert waits == [23]
    assert state["stats"]["demand"]["relevant"] == 1
    assert state["stats"]["demand"]["failed"] == 0


def test_unique_analysis_cap_reconciles_unprocessed_source_records():
    class Extractor:
        def invoke(self, prompt):
            rows = json.loads(prompt.split("Postings: ", 1)[1])
            return BatchExtraction(results=[PostingExtraction(
                posting_id=row["id"], relevance="relevant", reason="Synthetic") for row in rows])

    def search(country, title, location, *, days, page):
        return {"count": 405, "results": [{"id": str(i), "title": "Data Analyst",
            "description": "Synthetic SQL job"} for i in range(405)]}

    graph = build_graph(lambda prompt: IntentDecision(role="Data Analyst", location="Bangalore", country="in"),
                        retrieval_model=FakeRetrievalModel(), extraction_model=Extractor(),
                        search=search)
    state = graph.invoke({"raw_request": "Data Analyst Bangalore"},
                         {"configurable": {"thread_id": "posting-cap"},
                          "max_concurrency": 3, "recursion_limit": 100})
    demand = state["stats"]["demand"]
    assert (demand["retrieved"], demand["unique"], demand["excluded_by_cap"],
            demand["duplicates"], demand["assessed"], demand["relevant"]) == (405, 400, 5, 0, 400, 400)
    assert state["brief"]["termination_reason"] == "preferred_evidence_target_reached"


def test_seniority_conflict_filtered_and_missing_evidence_uncertain():
    class AllRelevant:
        def invoke(self, prompt):
            rows = json.loads(prompt.split("Postings: ", 1)[1])
            return BatchExtraction(results=[PostingExtraction(posting_id=row["id"],
                relevance="relevant", reason="Synthetic", skills=["SQL"]) for row in rows])
    def synthetic_search(country, title, location, *, days, page):
        return {"count": 3, "results": [
            {"id": "junior", "title": "Junior Data Analyst", "description": "SQL"},
            {"id": "senior", "title": "Senior Data Analyst", "description": "SQL"},
            {"id": "unknown", "title": "Data Analyst", "description": "SQL"}]}
    graph = build_graph(lambda prompt: IntentDecision(role="Data Analyst", location="Bangalore",
                        country="in", seniority="Senior"), retrieval_model=FakeRetrievalModel(),
                        extraction_model=AllRelevant(), search=synthetic_search)
    state = graph.invoke({"raw_request": "Senior Data Analyst Bangalore"},
                         {"configurable": {"thread_id": "hard-filter"}, "recursion_limit": 100})
    demand = state["stats"]["demand"]
    assert (demand["unique"], demand["filtered"], demand["assessed"],
            demand["relevant"], demand["uncertain"], demand["failed"]) == (3, 1, 2, 1, 1, 0)


def test_retrieval_model_outage_produces_degraded_brief():
    class BrokenModel(FakeRetrievalModel):
        def invoke(self, messages):
            raise httpx2.ConnectError("Synthetic Gemini outage")
    graph = build_graph(lambda prompt: IntentDecision(role="Data Analyst", location="Bangalore", country="in"),
                        retrieval_model=BrokenModel(), extraction_model=FakeExtractionModel(),
                        search=lambda *args, **kwargs: None)
    state = graph.invoke({"raw_request": "Data Analyst Bangalore"},
                         {"configurable": {"thread_id": "retrieval-outage"}, "recursion_limit": 100})
    assert state["status"] == "partial"
    assert state["brief"]["stats"]["demand"]["primary_query_count"] is None
    assert "Job data was unavailable" in state["brief"]["summary"]
