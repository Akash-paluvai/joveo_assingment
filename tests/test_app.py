"""Streamlit interactions are synthetic and never contact providers or Neon."""

from datetime import datetime, timezone
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

import app as ui
from scout import db, jobs, runtime
from scout.analytics import compute_stats
from scout.report import make_brief, render_markdown


def fake_services(monkeypatch, graph_factory, *, history=()):
    monkeypatch.setattr(db, "initialize", lambda: None)
    monkeypatch.setattr(db, "attempts_used", lambda: 6)
    monkeypatch.setattr(db, "start_run", lambda *args: None)
    monkeypatch.setattr(db, "list_research_history", lambda limit=100: list(history))
    monkeypatch.setattr(jobs, "credential_status", lambda: {
        "ADZUNA_APP_ID": True, "ADZUNA_APP_KEY": True,
        "GOOGLE_API_KEY": True, "DATABASE_URL": True,
    })
    monkeypatch.setattr(runtime, "make_graph", graph_factory)
    monkeypatch.setattr(ui, "make_graph", graph_factory)
    monkeypatch.setattr(ui, "credential_status", lambda: {
        "ADZUNA_APP_ID": True, "ADZUNA_APP_KEY": True,
        "GOOGLE_API_KEY": True, "DATABASE_URL": True,
    })


def test_ui_clarification_resumes_same_graph(monkeypatch):
    class Graph:
        def __init__(self):
            self.values = {}
            self.thread_ids = []

        def stream(self, value, config, stream_mode):
            self.thread_ids.append(config["configurable"]["thread_id"])
            if isinstance(value, dict):
                self.values = {"status": "waiting"}
                yield {"intake_parse": {}}
                yield {"__interrupt__": (SimpleNamespace(value={
                    "questions": ["Which specialization?"]}),)}
            else:
                self.values = {"status": "incomplete", "errors": ["Synthetic end"]}
                yield {"incomplete_exit": {}}

        def get_state(self, config):
            return SimpleNamespace(values=self.values)

    graph = Graph()
    fake_services(monkeypatch, lambda *args, **kwargs: graph)
    app = AppTest.from_file("app.py").run()
    assert not app.exception
    app.text_area[0].set_value("Engineer, Texas")
    next(button for button in app.button if button.label == "Start fresh research").click().run()
    assert not app.exception
    assert any(item.value == "Clarification needed" for item in app.subheader)
    next(item for item in app.text_area if item.label == "Your answer").set_value("Civil")
    next(button for button in app.button if button.label == "Continue research").click().run()
    assert not app.exception
    assert len(graph.thread_ids) == 2 and graph.thread_ids[0] == graph.thread_ids[1]
    assert any("Synthetic end" in item.value for item in app.info)


def test_ui_plan_approval_report_downloads_and_history(monkeypatch):
    brief = make_brief(compute_stats({}, {}, country="in", primary_query_count=0),
                       "Data Analyst", ["Synthetic UI test"], status="partial")
    saved = {"brief": brief.model_dump(mode="json"), "markdown": render_markdown(brief),
             "recorded_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
             "report_source": "synthetic test"}
    row = {"run_id": "saved-synthetic", "raw_request": "Saved request",
           "status": "partial", "source_mode": "synthetic test",
           "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
           "plan": {"primary_title": "Data Analyst", "location": "Bangalore"},
           "relevant": 0, "outlook": "Competitive"}

    class Graph:
        def __init__(self):
            self.values = {}

        def stream(self, value, config, stream_mode):
            if isinstance(value, dict):
                self.values = {"status": "waiting"}
                yield {"plan_search": {}}
                yield {"__interrupt__": (SimpleNamespace(value={
                    "plan": {"primary_title": "Data Analyst", "location": "Bangalore",
                             "country": "in", "days": 30, "max_days": 30}, "errors": []}),)}
            else:
                self.values = {"status": "partial", "brief": brief.model_dump(mode="json")}
                yield {"render_brief": {}}

        def get_state(self, config):
            return SimpleNamespace(values=self.values)

    options = []
    def graph_factory(*args, **kwargs):
        options.append(kwargs["approve_plan"])
        return Graph()
    fake_services(monkeypatch, graph_factory, history=[row])
    monkeypatch.setattr(db, "get_previous_report", lambda run_id: saved)
    app = AppTest.from_file("app.py").run()
    next(item for item in app.radio if item.label == "Navigate").set_value("Research history").run(timeout=10)
    next(item for item in app.checkbox if item.label == "Show synthetic test records").set_value(True).run()
    next(button for button in app.button if button.label == "Load historical report").click().run()
    assert not app.exception
    assert any("Historical snapshot" in item.value for item in app.caption)
    next(item for item in app.radio if item.label == "Navigate").set_value("Research workspace").run()
    next(item for item in app.text_area if item.label == "Hiring request").set_value("Data Analyst, Bangalore")
    next(item for item in app.checkbox if item.label == "Review search plan before retrieval").set_value(True)
    next(button for button in app.button if button.label == "Start fresh research").click().run()
    assert options == [True]
    assert any(item.value == "Review search plan" for item in app.subheader)
    next(button for button in app.button if button.label == "Approve search plan").click().run()
    assert not app.exception
    assert any("Fresh research" in item.value for item in app.caption)


def test_ui_report_offers_both_download_formats(monkeypatch):
    downloads = []
    monkeypatch.setattr(ui.st, "caption", lambda value: None)
    monkeypatch.setattr(ui.st, "markdown", lambda value: None)
    monkeypatch.setattr(ui.st, "download_button", lambda label, data, **kwargs:
                        downloads.append((label, data, kwargs["mime"])))
    brief = make_brief(compute_stats({}, {}, country="in", primary_query_count=0),
                       "Data Analyst", ["Synthetic UI test"], status="partial")
    ui.show_report(brief.model_dump(mode="json"), render_markdown(brief), label="Synthetic")
    assert [item[0] for item in downloads] == ["Download JSON", "Download Markdown"]
    assert downloads[0][2] == "application/json" and downloads[1][2] == "text/markdown"
    assert downloads[1][1] == render_markdown(brief)
    downloads.clear()
    original = {"brief": brief.model_dump(mode="json"), "markdown": "# Original report\n"}
    ui.show_report(brief.model_dump(mode="json"), render_markdown(brief),
                   label="Historical", original=original)
    assert [item[0] for item in downloads] == ["Download JSON", "Download Markdown",
                                               "Download original JSON", "Download original Markdown"]
    assert downloads[-1][1] == "# Original report\n"


def test_dashboard_renders_supported_salary_range_and_role_evidence(monkeypatch):
    from scout.schemas import Posting, PostingExtraction

    now = datetime(2026, 12, 13, tzinfo=timezone.utc)
    rows = {str(i): Posting(id=str(i), title="Senior Data Engineer",
        employer=f"Employer {i}", description="SQL Python", posted_at=now,
        retrieved_at=now, query_id="primary", salary_min=100000 + i * 10000,
        salary_max=120000 + i * 10000, currency="USD", pay_period="year",
        period_source="explicit", salary_is_predicted=False) for i in range(5)}
    decisions = {pid: PostingExtraction(posting_id=pid, relevance="relevant",
        reason="Synthetic", skills=["SQL", "Python"]) for pid in rows}
    brief = make_brief(compute_stats(rows, decisions, country="us", primary_query_count=5),
                       "Senior Data Engineer", ["Synthetic UI data"])
    saved = {"brief": brief.model_dump(mode="json"), "markdown": render_markdown(brief),
             "recorded_at": now, "report_source": "synthetic test"}
    history = [{"run_id": "salary-synthetic", "raw_request": "Senior Data Engineer in New York",
        "status": "completed", "source_mode": "synthetic test", "created_at": now,
        "plan": {"primary_title": "Senior Data Engineer", "location": "New York"},
        "relevant": 5, "outlook": "Competitive"}]
    fake_services(monkeypatch, lambda *a, **k: None, history=history)
    monkeypatch.setattr(db, "get_previous_report", lambda rid: saved)
    app = AppTest.from_file("app.py").run()
    next(item for item in app.radio if item.label == "Navigate").set_value("Research history").run()
    next(item for item in app.checkbox if item.label == "Show synthetic test records").set_value(True).run()
    next(item for item in app.button if item.label == "Load historical report").click().run()
    assert not app.exception
    assert any(item.value == "Role positioning" for item in app.subheader)
    monkeypatch.setattr(db, "get_run_evidence", lambda rid: [])
    monkeypatch.setattr(db, "get_run_queries", lambda rid: [])
    next(item for item in app.button if item.label == "View salary evidence").click().run()
    assert not app.exception
    assert any(item.value == "Evidence explorer" for item in app.header)


def test_ui_reruns_and_separate_sessions_do_not_start_research(monkeypatch):
    started = []
    built = []
    fake_services(monkeypatch, lambda *args, **kwargs: built.append(args))
    monkeypatch.setattr(db, "start_run", lambda *args: started.append(args))
    first = AppTest.from_file("app.py").run()
    first.run()
    second = AppTest.from_file("app.py").run()
    assert not first.exception and not second.exception
    assert started == [] and built == []
    assert "result" not in first.session_state and "result" not in second.session_state


def test_ui_sends_structured_plan_edit_to_same_graph(monkeypatch):
    class Graph:
        def __init__(self):
            self.values = {}
            self.configs = []
            self.edits = []

        def stream(self, value, config, stream_mode):
            self.configs.append(config["configurable"]["thread_id"])
            if isinstance(value, dict):
                self.values = {"status": "waiting"}
                yield {"plan_search": {}}
                yield {"__interrupt__": (SimpleNamespace(value={
                    "plan": {"primary_title": "Data Analyst", "location": "Bangalore",
                             "country": "in", "days": 30, "max_days": 30}, "errors": []}),)}
            else:
                self.edits.append(value.resume)
                self.values = {"status": "incomplete", "errors": ["Synthetic stop"]}
                yield {"incomplete_exit": {}}

        def get_state(self, config):
            return SimpleNamespace(values=self.values)

    graph = Graph()
    fake_services(monkeypatch, lambda *args, **kwargs: graph)
    app = AppTest.from_file("app.py").run()
    next(item for item in app.text_area if item.label == "Hiring request").set_value("Data Analyst Bangalore")
    next(button for button in app.button if button.label == "Start fresh research").click().run()
    next(item for item in app.text_input if item.label == "Search title").set_value("Senior Data Analyst")
    next(item for item in app.number_input if item.label == "Initial date window (days)").set_value(25)
    next(button for button in app.button if button.label == "Approve search plan").click().run()
    assert not app.exception
    assert graph.edits == [{"primary_title": "Senior Data Analyst", "days": 25}]
    assert len(graph.configs) == 2 and graph.configs[0] == graph.configs[1]


def test_history_dashboard_and_evidence_explorer_use_saved_data_only(monkeypatch):
    from scout.schemas import Posting, PostingExtraction
    row = Posting(id="synthetic-1", title="Data Analyst", employer="Example",
                  location="Bangalore", description="Synthetic SQL job",
                  retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc), query_id="primary")
    extraction = PostingExtraction(posting_id=row.id, relevance="relevant",
                                   reason="Synthetic relevant role", skills=["SQL"])
    brief = make_brief(compute_stats({row.id: row}, {row.id: extraction},
                                     country="in", primary_query_count=1),
                       "Data Analyst", ["Synthetic test"])
    saved = {"brief": brief.model_dump(mode="json"), "markdown": render_markdown(brief),
             "recorded_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
             "report_source": "synthetic test"}
    history = [{"run_id": "synthetic-1", "raw_request": "Data Analyst Bangalore",
                "status": "completed", "source_mode": "synthetic test",
                "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
                "plan": {"primary_title": "Data Analyst", "location": "Bangalore", "days": 30},
                "relevant": 1, "outlook": "Competitive"}]
    fake_services(monkeypatch, lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("History must not construct a live graph")), history=history)
    monkeypatch.setattr(db, "get_previous_report", lambda run_id: saved)
    monkeypatch.setattr(db, "get_run_evidence", lambda run_id: [{
        "posting_id": row.id, "snapshot": {"title": row.title, "employer": row.employer,
        "location": row.location, "posted_at": None}, "extraction": extraction.model_dump()}])
    monkeypatch.setattr(db, "get_run_queries", lambda run_id: [{
        "query_id": "primary", "page": 1, "query": {"title": "Data Analyst"},
        "provider_count": 1, "fetched": 1, "status": "ok", "retrieved_at": row.retrieved_at}])
    app = AppTest.from_file("app.py").run()
    next(item for item in app.radio if item.label == "Navigate").set_value("Research history").run(timeout=10)
    next(item for item in app.checkbox if item.label == "Show synthetic test records").set_value(True).run()
    next(button for button in app.button if button.label == "Load historical report").click().run(timeout=10)
    assert not app.exception
    assert any("Resolved scope" in item.value for item in app.markdown)
    next(item for item in app.radio if item.label == "Navigate").set_value("Evidence explorer").run(timeout=10)
    assert not app.exception
    assert any("Showing 1 of 1" in item.value for item in app.caption)
    assert app.dataframe[0].value.iloc[0]["Posting ID"] == "synthetic-1"


def test_historical_export_rerenders_without_changing_original(monkeypatch):
    now = datetime(2026, 12, 13, tzinfo=timezone.utc)
    brief = make_brief(compute_stats({}, {}, country="us", primary_query_count=0),
                       "Engineer", ["Synthetic test"], status="partial")
    saved = {"brief": brief.model_dump(mode="json"), "markdown": "# Original short report\n",
             "recorded_at": now, "last_retrieved": now,
             "raw_request": "Engineer in Texas", "plan": {"primary_title": "Engineer",
                 "location": "Texas", "country": "us", "days": 30},
             "report_source": "synthetic test"}
    history = [{"run_id": "old-synthetic", "raw_request": "Engineer in Texas",
                "status": "partial", "source_mode": "synthetic test", "created_at": now,
                "plan": saved["plan"], "relevant": 0, "outlook": "Competitive"}]
    fake_services(monkeypatch, lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("History must not construct a graph")), history=history)
    monkeypatch.setattr(db, "get_previous_report", lambda run_id: saved)
    app = AppTest.from_file("app.py").run()
    next(item for item in app.radio if item.label == "Navigate").set_value("Research history").run()
    assert any("No matching research runs" in item.value for item in app.info)
    next(item for item in app.checkbox if item.label == "Show synthetic test records").set_value(True).run()
    next(button for button in app.button if button.label == "Load historical report").click().run()
    assert not app.exception
    markdown = "\n".join(item.value for item in app.markdown)
    assert "### Key market indicators" in markdown
    assert "### Evidence references" in markdown
    assert "Last retrieval: 2026-12-13" in markdown
    assert "Synthetic fixtures (no external provider)" in markdown
    assert "Engineer in Texas" in markdown
    assert any("Original historical report" in item.label for item in app.expander)
    assert saved["markdown"] == "# Original short report\n"
