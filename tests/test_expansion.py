import re

from langchain_core.messages import AIMessage

from scout.graph import build_graph
from scout.schemas import BatchExtraction, IntentDecision, PostingExtraction


class QueryModel:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        prompt = messages[-1].content
        match = re.search(r"country=(.*?), title=(.*?), location=(.*?), days=(\d+), page=(\d+)", prompt)
        country, title, location, days, page = match.groups()
        return AIMessage(content="", tool_calls=[{"name": "adzuna_jobs",
            "args": {"country": country, "title": title, "location": location,
                     "days": int(days), "page": int(page)},
            "id": f"call-{title}", "type": "tool_call"}])


class Extractor:
    def invoke(self, prompt):
        ids = re.findall(r'"id": "([^"]+)"', prompt.split("Postings: ", 1)[1])
        return BatchExtraction(results=[PostingExtraction(posting_id=pid,
            relevance="relevant", reason="Synthetic matching title", skills=["SQL"]) for pid in ids])


def request(_):
    return IntentDecision(role="Data Analyst", location="Bangalore", country="in",
                          equivalent_titles=["Analytics Analyst", "Reporting Analyst"])


def test_successful_empty_primary_expands_twice_without_scope_drift():
    calls = []
    def search(country, title, location, *, days, page):
        calls.append((country, title, location, days, page))
        ids = [] if title == "Data Analyst" else [f"{title}-{i}" for i in range(10)]
        return {"count": len(ids), "results": [{"id": pid, "title": title,
            "description": "Synthetic SQL job"} for pid in ids]}
    graph = build_graph(request, retrieval_model=QueryModel(), extraction_model=Extractor(),
                        search=search, enable_expansion=True)
    state = graph.invoke({"raw_request": "Data Analyst Bangalore"},
                         {"configurable": {"thread_id": "expansion"}, "recursion_limit": 100})
    assert len(calls) == 3
    assert all(country == "in" and location == "Bangalore" and days == 30 and page == 1
               for country, title, location, days, page in calls)
    assert state["broaden_attempts"] == 2
    assert len(state["query_history"]) == 3
    assert state["stats"]["demand"]["primary_query_count"] == 0
    assert state["stats"]["demand"]["relevant"] == 20
    assert len(state["messages"]) == 3  # reset before each retrieval turn


def test_successful_zero_results_remains_observed_zero():
    graph = build_graph(lambda _: IntentDecision(role="Data Analyst", location="Bangalore", country="in"),
                        retrieval_model=QueryModel(), extraction_model=Extractor(),
                        search=lambda *args, **kwargs: {"count": 0, "results": []},
                        enable_expansion=True)
    state = graph.invoke({"raw_request": "Data Analyst Bangalore"},
                         {"configurable": {"thread_id": "successful-zero"}, "recursion_limit": 100})
    assert state["status"] == "completed"
    assert state["stats"]["demand"]["primary_query_count"] == 0
    assert state["stats"]["demand"]["relevant"] == 0
    assert "Job data was unavailable" not in state["brief"]["summary"]


def test_terminal_api_failure_does_not_expand():
    calls = 0
    def fail(country, title, location, *, days, page):
        nonlocal calls
        calls += 1
        raise RuntimeError("Synthetic provider failure")
    graph = build_graph(request, retrieval_model=QueryModel(), extraction_model=Extractor(),
                        search=fail, enable_expansion=True)
    state = graph.invoke({"raw_request": "Data Analyst Bangalore"},
                         {"configurable": {"thread_id": "failure"}, "recursion_limit": 100})
    assert calls == 1
    assert state["status"] == "partial"
    assert state["stats"]["demand"]["primary_query_count"] is None
    assert state["stats"]["demand"]["relevant"] == 0
    assert "data was unavailable" in state["brief"]["summary"]
    assert state["query_history"][0]["title"] == "Data Analyst"
    assert state["query_history"][0]["error"] == "Provider/tool failure"


def test_partial_expansion_failure_keeps_primary_evidence():
    calls = []
    def search(country, title, location, *, days, page):
        calls.append(title)
        if title != "Data Analyst":
            raise RuntimeError("Synthetic outage")
        return {"count": 10, "results": [{"id": str(i), "title": title,
            "description": "Synthetic SQL job"} for i in range(10)]}
    graph = build_graph(request, retrieval_model=QueryModel(), extraction_model=Extractor(),
                        search=search, enable_expansion=True)
    state = graph.invoke({"raw_request": "Data Analyst Bangalore"},
                         {"configurable": {"thread_id": "partial-expansion"}, "recursion_limit": 100})
    assert len(calls) == 2
    assert state["status"] == "partial"
    assert state["stats"]["demand"]["primary_query_count"] == 10
    assert state["stats"]["demand"]["relevant"] == 10


def test_primary_pagination_precedes_semantic_expansion_and_preserves_headline():
    calls = []
    def search(country, title, location, *, days, page):
        calls.append((title, page))
        ids = [f"{title}-p{page}-{i}" for i in range(50)]
        return {"count": 120, "results": [{"id": pid, "title": title,
            "description": "Synthetic SQL job"} for pid in ids]}
    graph = build_graph(request, retrieval_model=QueryModel(), extraction_model=Extractor(),
                        search=search, enable_expansion=True)
    state = graph.invoke({"raw_request": "Data Analyst Bangalore"},
                         {"configurable": {"thread_id": "pagination"}, "recursion_limit": 100,
                          "max_concurrency": 3})
    assert calls == [("Data Analyst", 1), ("Data Analyst", 2),
                     ("Data Analyst", 3), ("Analytics Analyst", 1)]
    assert state["page_attempts"] == 2
    assert state.get("broaden_attempts", 0) == 1
    assert state["stats"]["demand"]["primary_query_count"] == 120
    assert state["stats"]["demand"]["relevant"] == 200
