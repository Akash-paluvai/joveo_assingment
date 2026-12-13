"""Shared live/replay graph assembly for the CLI and Streamlit."""

import os

from langchain_google_genai import ChatGoogleGenerativeAI

from .graph import GEMINI_RATE_LIMITER, build_graph
from .report import Narrative
from .schemas import BatchExtraction, IntentDecision

MODEL = "gemini-3.5-flash-lite"


def make_graph(run_id, *, search, source_label, enable_expansion, approve_plan,
               replay_titles=()):
    model = ChatGoogleGenerativeAI(model=MODEL, max_retries=0,
                                   rate_limiter=GEMINI_RATE_LIMITER)
    parse_model = model.with_structured_output(IntentDecision, method="json_schema")

    def parse(prompt):
        decision = parse_model.invoke(prompt)
        if replay_titles:
            decision.equivalent_titles = [title for title in replay_titles
                                          if title != decision.role][:2]
        return decision

    return build_graph(
        parse, retrieval_model=model,
        extraction_model=model.with_structured_output(BatchExtraction, method="json_schema"),
        narrative_model=model.with_structured_output(Narrative, method="json_schema"),
        search=search, source_label=source_label, enable_expansion=enable_expansion,
        approve_plan=approve_plan, persist_run_id=run_id,
        multi_provider=source_label.startswith("live") and bool(os.getenv("JSEARCH_API_KEY")),
        headcount_enabled=os.getenv("SCOUT_ENABLE_HEADCOUNT") == "1",
    )
