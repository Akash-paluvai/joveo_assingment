from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage

from scout.retrieval import make_jobs_tool


def test_bound_tool_keeps_full_records_in_artifact():
    def synthetic_search(country, title, location, *, days, page):
        return {"count": 1, "results": [{"id": "synthetic-1", "title": "Analyst",
                                         "description": "Synthetic private description"}]}
    tool = make_jobs_tool(synthetic_search)
    call = {"name": "adzuna_jobs", "args": {"country": "in", "title": "Analyst",
            "location": "Bangalore", "days": 30, "page": 1}, "id": "call-1", "type": "tool_call"}
    class State(TypedDict):
        messages: Annotated[list[AnyMessage], add_messages]
    builder = StateGraph(State)
    builder.add_node("tools", ToolNode([tool]))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    output = builder.compile().invoke({"messages": [AIMessage(content="", tool_calls=[call])]})
    message = output["messages"][-1]
    assert message.artifact["results"][0]["id"] == "synthetic-1"
    assert "Synthetic private description" not in message.content
