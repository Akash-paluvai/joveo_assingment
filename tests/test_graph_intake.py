from langgraph.types import Command
import httpx2

from scout.graph import build_graph
from scout.schemas import IntentDecision


def test_clear_request_skips_interrupt():
    graph = build_graph(lambda prompt: IntentDecision(role="Data Analyst", location="Bangalore", country="in"))
    result = graph.invoke({"raw_request": "Data Analyst, Bangalore"},
                          {"configurable": {"thread_id": "clear"}})
    assert "__interrupt__" not in result
    assert result["plan"]["primary_title"] == "Data Analyst"


def test_ambiguous_request_resumes_same_thread():
    def parse(prompt):
        if "civil engineer" not in prompt.lower():
            return IntentDecision(role="Engineer", location="Texas", country="us",
                                  questions=["Which engineering specialization?"])
        return IntentDecision(role="Civil Engineer", location="Texas", country="us")
    graph = build_graph(parse)
    config = {"configurable": {"thread_id": "ambiguous"}}
    first = graph.invoke({"raw_request": "Engineer, Texas"}, config)
    assert first["__interrupt__"][0].value["questions"] == ["Which engineering specialization?"]
    final = graph.invoke(Command(resume="Civil engineer"), config)
    assert final["plan"]["primary_title"] == "Civil Engineer"
    assert final["clarifications"] == ["Civil engineer"]
    assert final["clarify_rounds"] == 1


def test_unsupported_country_exits():
    graph = build_graph(lambda prompt: IntentDecision(role="Analyst", location="Paris", country="fr"))
    result = graph.invoke({"raw_request": "Analyst Paris"},
                          {"configurable": {"thread_id": "unsupported"}})
    assert result["status"] == "incomplete"
    assert "plan" not in result


def test_two_vague_answers_stop():
    graph = build_graph(lambda prompt: IntentDecision(role="Engineer", location="Texas", country="us",
                                                       questions=["Which specialization?"]))
    config = {"configurable": {"thread_id": "vague"}}
    graph.invoke({"raw_request": "Engineer, Texas"}, config)
    graph.invoke(Command(resume="Anything"), config)
    result = graph.invoke(Command(resume="Unsure"), config)
    assert result["status"] == "incomplete"
    assert result["clarify_rounds"] == 2


def test_structured_plan_edit_applies_directly_before_retrieval():
    graph = build_graph(lambda prompt: IntentDecision(role="Data Analyst", location="Bangalore", country="in"),
                        approve_plan=True)
    config = {"configurable": {"thread_id": "approval"}}
    first = graph.invoke({"raw_request": "Data Analyst Bangalore"}, config)
    assert first["__interrupt__"][0].value["plan"]["primary_title"] == "Data Analyst"
    final = graph.invoke(Command(resume={"primary_title": "Senior Data Analyst", "days": 25}), config)
    assert final["plan"]["primary_title"] == "Senior Data Analyst"
    assert final["request"]["role"] == "Senior Data Analyst"
    assert final["active_query"]["days"] == 25


def test_invalid_plan_edit_reprompts_then_exits():
    graph = build_graph(lambda prompt: IntentDecision(role="Data Analyst", location="Bangalore", country="in"),
                        approve_plan=True)
    config = {"configurable": {"thread_id": "approval-invalid"}}
    graph.invoke({"raw_request": "Data Analyst Bangalore"}, config)
    second = graph.invoke(Command(resume={"days": 80}), config)
    assert "__interrupt__" in second
    assert second["__interrupt__"][0].value["errors"]
    final = graph.invoke(Command(resume={"days": 80}), config)
    assert final["status"] == "incomplete"


def test_broad_scope_requires_explicit_answer():
    graph = build_graph(lambda prompt: IntentDecision(role="Engineer", location="Texas", country="us",
        questions=["Which specialization?"], safe_broad_scope=True))
    config = {"configurable": {"thread_id": "broad"}}
    first = graph.invoke({"raw_request": "Engineer Texas"}, config)
    assert "__interrupt__" in first
    final = graph.invoke(Command(resume="Any engineering specialization is acceptable"), config)
    assert final["broad_scope"] is True
    assert final["plan"]["primary_title"] == "Engineer"


def test_intake_transport_failure_is_explicit_failed_outcome():
    def fail(prompt):
        raise httpx2.ConnectError("Synthetic Gemini transport failure")
    graph = build_graph(fail)
    result = graph.invoke({"raw_request": "Data Analyst Bangalore"},
                          {"configurable": {"thread_id": "intake-outage"}})
    assert result["status"] == "failed"
    assert result["errors"] == ["Gemini intake was unavailable."]
