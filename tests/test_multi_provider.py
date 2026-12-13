"""Provider contracts and conservative evidence identity, using synthetic records."""

from datetime import datetime, timezone
import json
from types import SimpleNamespace

import pytest

from scout import db
from scout.graph import country_code, dedupe_provider_rows
from scout.jobs import normalize_headcount, normalize_jsearch
from scout.schemas import Posting
from scout.graph import build_graph
from scout.schemas import BatchExtraction, IntentDecision, PostingExtraction
from langchain_core.messages import AIMessage


def test_headcount_source_pay_and_missing_field_state():
    data = {"data": [{"job_id": "one", "title": {"state": "known", "value": "CSM"},
        "employer_name": {"state": "known", "value": "Acme"},
        "description": {"state": "source_omitted"}, "locations": [],
        "postings": [{"posting_id": "p1", "source_posting_id": "77",
            "posting_url": {"state": "known", "value": "https://acme.com/jobs/77?ref=board"},
            "pay": {"state": "known", "value": {"min": 100000, "max": 120000,
                "currency": "USD", "interval": "year"}}}]}]}
    row = normalize_headcount(data, "primary")["headcountlabs:one"]
    assert (row.salary_min, row.salary_max, row.currency, row.pay_period) == (100000, 120000, "USD", "year")
    assert row.salary_is_predicted is False
    assert row.missing_fields["description"] == "source_omitted"
    assert len(row.source_refs) == 2


def test_explicit_country_name_normalizes_without_new_model_call():
    assert country_code("United States") == "us"
    assert country_code("India") == "in"
    assert country_code("Singapore") is None


def test_jsearch_requires_explicit_currency_and_period():
    base = {"job_id": "j1", "job_title": "CSM", "job_salary_string": "$90,000 a year",
            "job_min_salary": 90000, "job_max_salary": 110000, "job_salary_period": "YEAR"}
    row = normalize_jsearch({"data": {"jobs": [base]}}, "primary")["jsearch:j1"]
    assert (row.currency, row.pay_period, row.salary_is_predicted) == ("USD", "year", False)
    unknown = normalize_jsearch({"data": {"jobs": [{**base, "job_salary_string": "90,000 a year"}]}},
                                "primary")["jsearch:j1"]
    assert unknown.salary_min is None


def test_cross_provider_dedupe_requires_same_direct_url():
    now = datetime.now(timezone.utc)
    first = Posting(id="headcountlabs:h1", title="CSM", retrieved_at=now, query_id="primary",
                    source_refs=[{"provider": "source", "job_id": "1", "url": "https://acme.com/jobs/1?ref=x"}],
                    salary_min=100, salary_max=120, currency="USD", pay_period="year",
                    period_source="explicit", salary_is_predicted=False)
    same = Posting(id="jsearch:j1", title="CSM", retrieved_at=now, query_id="primary",
                   source_refs=[{"provider": "jsearch", "job_id": "j1", "url": "https://acme.com/jobs/1"}],
                   salary_min=110, salary_max=130, currency="USD", pay_period="year",
                   period_source="explicit", salary_is_predicted=False)
    distinct = Posting(id="jsearch:j2", title="CSM", retrieved_at=now, query_id="primary",
                       source_refs=[{"provider": "jsearch", "job_id": "j2", "url": "https://acme.com/jobs/2"}])
    updates, new, overlap = dedupe_provider_rows({first.id: first.model_dump(mode="json")},
                                                 {same.id: same, distinct.id: distinct})
    assert overlap == 1
    assert [row["id"] for row in new] == [distinct.id]
    assert updates[first.id]["salary_conflict"] is True
    assert len(updates[first.id]["source_refs"]) == 2


def test_provider_quota_rejects_before_insert(monkeypatch):
    statements = []

    class Connection:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def transaction(self): return self
        def execute(self, sql, params=None):
            statements.append(sql)
            return SimpleNamespace(fetchone=lambda: (100, 0))

    monkeypatch.setattr(db, "connect", Connection)
    with pytest.raises(RuntimeError, match="request cap"):
        db.reserve_provider_attempt("jsearch", "direct", None, {}, monthly_request_cap=100)
    assert not any("INSERT INTO scout_api_attempts" in sql for sql in statements)


def test_two_model_bound_provider_calls_analyse_unique_vacancies_once(monkeypatch):
    from scout import retrieval

    class Retrieval:
        def bind_tools(self, tools):
            assert {tool.name for tool in tools} == {"adzuna_jobs", "jsearch_jobs", "headcount_jobs"}
            return self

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
                posting_id=row["id"], relevance="relevant", reason="Synthetic matching role",
                skills=[]) for row in rows])

    now = datetime.now(timezone.utc).isoformat()
    def headcount(*args, **kwargs):
        return {"data": [{"job_id": "h1", "title": {"state": "known", "value": "Customer Success Manager"},
                "description": {"state": "known", "value": "Customer success work"},
                "locations": [], "postings": [{"source_posting_id": "1", "posting_id": "p1",
                    "posting_url": {"state": "known", "value": "https://employer.example/jobs/1"},
                    "source_posted_at": now, "pay": {"state": "source_omitted"}}]}],
                "next_cursor": None}

    def jsearch(*args, **kwargs):
        return {"data": {"jobs": [
            {"job_id": "j1", "job_title": "Customer Success Manager", "job_description": "Customer success work",
             "job_posted_at_datetime_utc": now, "job_apply_link": "https://employer.example/jobs/1",
             "apply_options": [{"apply_link": "https://employer.example/jobs/1", "is_direct": True}]},
            {"job_id": "j2", "job_title": "Customer Success Manager", "job_description": "Customer success work",
             "job_posted_at_datetime_utc": now, "job_apply_link": "https://employer.example/jobs/2",
             "apply_options": [{"apply_link": "https://employer.example/jobs/2", "is_direct": True}]}
        ], "cursor": None}}

    monkeypatch.setattr(retrieval, "search_headcount", headcount)
    monkeypatch.setattr(retrieval, "search_jsearch", jsearch)
    graph = build_graph(lambda prompt: IntentDecision(role="Customer Success Manager",
        location="New York", country="us"), retrieval_model=Retrieval(),
        extraction_model=Extractor(), search=lambda *a, **k: pytest.fail("Adzuna called"),
        multi_provider=True, headcount_enabled=True, source_label="synthetic multi-provider")
    state = graph.invoke({"raw_request": "Customer Success Manager in New York, US"},
                         {"configurable": {"thread_id": "multi-provider-synthetic"}})
    assert len(state["query_history"]) == 2
    assert len(state["postings"]) == 2
    assert len(state["extractions"]) == 2
    assert state["stats"]["demand"]["cross_provider_overlap"] == 1
    assert state["stats"]["demand"]["source_contributions"] == {"headcountlabs": 1, "jsearch": 2}


def test_jsearch_cursor_is_used_for_second_page(monkeypatch):
    from scout import retrieval
    seen_cursors = []

    class Retrieval:
        def __init__(self): self.calls = 0
        def bind_tools(self, tools): return self
        def invoke(self, messages):
            self.calls += 1
            args = {"country": "us", "title": "Customer Success Manager",
                    "location": "New York", "days": 30, "page": self.calls,
                    "cursor": "" if self.calls == 1 else "next"}
            return AIMessage(content="", tool_calls=[
                {"name": "jsearch_jobs", "args": args, "id": f"j{self.calls}", "type": "tool_call"}])

    class Extractor:
        def invoke(self, prompt):
            rows = json.loads(prompt.split("Postings: ", 1)[1])
            return BatchExtraction(results=[PostingExtraction(
                posting_id=row["id"], relevance="relevant", reason="Synthetic") for row in rows])

    def search(*args, **kwargs):
        seen_cursors.append(kwargs.get("cursor"))
        n = len(seen_cursors)
        return {"data": {"jobs": [{"job_id": f"job{n}", "job_title": "Customer Success Manager",
                 "job_description": "Customer success", "job_posted_at_datetime_utc":
                 datetime.now(timezone.utc).isoformat()}], "cursor": "next" if n == 1 else None}}

    monkeypatch.setattr(retrieval, "search_jsearch", search)
    graph = build_graph(lambda prompt: IntentDecision(role="Customer Success Manager",
        location="New York", country="us"), retrieval_model=Retrieval(),
        extraction_model=Extractor(), search=lambda *a, **k: pytest.fail("Adzuna called"),
        multi_provider=True, enable_expansion=True, source_label="synthetic multi-provider")
    state = graph.invoke({"raw_request": "Customer Success Manager in New York, US"},
                         {"configurable": {"thread_id": "jsearch-cursor"}})
    assert seen_cursors == [None, "next"]
    assert len(state["postings"]) == 2


@pytest.mark.parametrize("available_pages, expected_relevant, termination", [
    (8, 80, "retrieval_options_exhausted"),
    (25, 200, "preferred_evidence_target_reached"),
])
def test_normal_jsearch_research_continues_past_three_pages(
        monkeypatch, available_pages, expected_relevant, termination):
    from scout import retrieval
    cursors = []

    class Retrieval:
        def bind_tools(self, tools): return self
        def invoke(self, messages):
            prompt = messages[-1].content
            page = len(cursors) + 1
            cursor = "" if page == 1 else f"cursor-{page - 1}"
            return AIMessage(content="", tool_calls=[{"name": "jsearch_jobs",
                "args": {"country": "us", "title": "Customer Success Manager",
                         "location": "New York", "days": 30, "page": page,
                         "cursor": cursor},
                "id": f"page-{page}", "type": "tool_call"}])

    class Extractor:
        def invoke(self, prompt):
            rows = json.loads(prompt.split("Postings: ", 1)[1])
            return BatchExtraction(results=[PostingExtraction(
                posting_id=row["id"], relevance="relevant", reason="Synthetic") for row in rows])

    def search(*args, **kwargs):
        cursors.append(kwargs.get("cursor"))
        page = len(cursors)
        return {"data": {"jobs": [{"job_id": f"job-{page}-{i}",
            "job_title": "Customer Success Manager", "job_description": "Customer success",
            "job_posted_at_datetime_utc": datetime.now(timezone.utc).isoformat()}
            for i in range(10)], "cursor": f"cursor-{page}" if page < available_pages else None}}

    monkeypatch.setattr(retrieval, "search_jsearch", search)
    graph = build_graph(lambda prompt: IntentDecision(role="Customer Success Manager",
        location="New York", country="us"), retrieval_model=Retrieval(),
        extraction_model=Extractor(), search=lambda *a, **k: pytest.fail("Adzuna called"),
        multi_provider=True, enable_expansion=True, source_label="synthetic multi-provider")
    state = graph.invoke({"raw_request": "Customer Success Manager in New York, US"},
                         {"configurable": {"thread_id": "jsearch-eight-pages"},
                          "recursion_limit": 600})
    assert len(cursors) == min(available_pages, 20)
    assert state["stats"]["demand"]["retrieved"] == expected_relevant
    assert state["stats"]["demand"]["relevant"] == expected_relevant
    assert state["stats"]["demand"]["unique"] == expected_relevant
    assert state["stats"]["demand"]["assessed"] == expected_relevant
    assert state["stats"]["demand"]["duplicates"] == 0
    assert state["brief"]["evidence_status"] == "sufficient"
    assert state["brief"]["termination_reason"] == termination
    assert state.get("broaden_attempts", 0) == 0


def test_one_provider_failure_keeps_paginating_successful_source(monkeypatch):
    from scout import retrieval
    pages = []

    class Retrieval:
        def bind_tools(self, tools): return self
        def invoke(self, messages):
            page = len(pages) + 1
            names = ("adzuna_jobs", "jsearch_jobs") if page == 1 else ("jsearch_jobs",)
            return AIMessage(content="", tool_calls=[{"name": name,
                "args": {"country": "us", "title": "Customer Success Manager",
                         "location": "New York", "days": 30, "page": page,
                         **({"cursor": "" if page == 1 else "next"} if name == "jsearch_jobs" else {})},
                "id": f"{name}-{page}", "type": "tool_call"} for name in names])

    class Extractor:
        def invoke(self, prompt):
            rows = json.loads(prompt.split("Postings: ", 1)[1])
            return BatchExtraction(results=[PostingExtraction(
                posting_id=row["id"], relevance="relevant", reason="Synthetic") for row in rows])

    def jsearch(*args, **kwargs):
        pages.append(kwargs.get("cursor"))
        page = len(pages)
        return {"data": {"jobs": [{"job_id": f"job-{page}-{i}",
            "job_title": "Customer Success Manager", "job_description": "Customer success",
            "job_posted_at_datetime_utc": datetime.now(timezone.utc).isoformat()}
            for i in range(10)], "cursor": "next" if page == 1 else None}}

    monkeypatch.setattr(retrieval, "search_jsearch", jsearch)
    graph = build_graph(lambda prompt: IntentDecision(role="Customer Success Manager",
        location="New York", country="us"), retrieval_model=Retrieval(),
        extraction_model=Extractor(),
        search=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Synthetic outage")),
        multi_provider=True, enable_expansion=True, source_label="synthetic multi-provider")
    state = graph.invoke({"raw_request": "Customer Success Manager in New York, US"},
                         {"configurable": {"thread_id": "partial-provider-pagination"},
                          "recursion_limit": 100})
    assert pages == [None, "next"]
    assert state["stats"]["demand"]["relevant"] == 20
    assert state["status"] == "partial"
