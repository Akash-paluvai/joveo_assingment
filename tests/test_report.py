from scout.analytics import compute_stats
from scout.report import Narrative, make_brief, render_json, render_markdown, validate_narrative
from scout.schemas import MarketBrief


def test_empty_report_keeps_unknown_salary_and_source():
    stats = compute_stats({}, {}, country="us", primary_query_count=None)
    brief = make_brief(stats, "Analyst", ["Synthetic test; no live retrieval."], status="partial")
    assert brief.recommended_salary_band is None
    assert brief.recommended_title is None
    assert '"median": null' in render_json(brief)
    assert "0 of 0" in brief.compensation.text
    assert "0 were comparable" in brief.compensation.text
    assert "salary recommendation cannot be justified" in brief.compensation.text
    markdown = render_markdown(brief)
    assert "Salary band: Unavailable" in markdown
    assert "Synthetic fixtures (no external provider)" in markdown
    assert isinstance(brief, MarketBrief)
    assert MarketBrief.model_validate_json(render_json(brief)) == brief


def test_narrative_rejects_unverified_numbers_and_salary_claim():
    stats = compute_stats({}, {}, country="us", primary_query_count=None)
    narrative = Narrative(summary="There are 1000 jobs.", demand="Candidate shortage.",
                          compensation="Pay is attractive.", skills="Skills are unavailable.")
    errors = validate_narrative(narrative, stats)
    assert len(errors) >= 3


def test_broad_scope_suppresses_pooled_salary_band():
    from datetime import datetime, timezone
    from scout.schemas import Posting, PostingExtraction
    rows = {"1": Posting(id="1", title="Engineer", description="SQL",
                         retrieved_at=datetime.now(timezone.utc), query_id="primary",
                         salary_min=50000, salary_max=70000, currency="USD",
                         pay_period="year", period_source="explicit", salary_is_predicted=False)}
    extracted = {"1": PostingExtraction(posting_id="1", relevance="relevant", reason="Synthetic", skills=["SQL"])}
    stats = compute_stats(rows, extracted, country="us", primary_query_count=1)
    assert stats.compensation.p25 is not None
    brief = make_brief(stats, "Engineer", [], broad_scope=True)
    assert brief.recommended_salary_band is None


def test_single_comparable_salary_is_reported_without_recommendation():
    from datetime import datetime, timezone
    from scout.schemas import Posting, PostingExtraction
    posting = Posting(id="jsearch:j1", provider="jsearch", title="CSM",
        description="Customer success", retrieved_at=datetime.now(timezone.utc), query_id="primary",
        salary_min=250000, salary_max=290000, currency="INR", pay_period="year",
        period_source="explicit", salary_is_predicted=False,
        source_refs=[{"provider": "jsearch", "job_id": "j1"}])
    extraction = PostingExtraction(posting_id=posting.id, relevance="relevant", reason="Synthetic")
    stats = compute_stats({posting.id: posting}, {posting.id: extraction},
                          country="in", primary_query_count=None)
    stats.demand.source_contributions = {"jsearch": 1}
    brief = make_brief(stats, "CSM", [])
    assert brief.recommended_salary_band is None
    assert "insufficient for a salary recommendation" in brief.compensation.text
    assert "JSearch by OpenWeb Ninja" in render_markdown(brief)
    assert "The Adzuna API" not in render_markdown(brief)
    assert "## 05 — Recommendations for the client" in render_markdown(brief)
    assert "## 07 — Research evidence and coverage" in render_markdown(brief)


def test_full_markdown_uses_validated_statistics_and_evidence():
    from datetime import datetime, timezone
    from scout.schemas import Posting, PostingExtraction

    retrieved = datetime(2026, 12, 13, tzinfo=timezone.utc)
    postings = {str(i): Posting(id=str(i), provider="jsearch", title="Senior Data Engineer",
        employer=f"Employer {i % 2}", description="SQL Python", posted_at=retrieved,
        retrieved_at=retrieved, query_id="primary", salary_min=100000 + i * 10000,
        salary_max=120000 + i * 10000, currency="USD", pay_period="year",
        period_source="explicit", salary_is_predicted=False) for i in range(5)}
    extractions = {pid: PostingExtraction(posting_id=pid, relevance="relevant",
        reason="Synthetic", skills=["SQL", "Python"]) for pid in postings}
    stats = compute_stats(postings, extractions, country="us", primary_query_count=None)
    brief = make_brief(stats, "Senior Data Engineer", ["Synthetic test"])
    brief.retrieved_at = retrieved
    brief.resolved_scope = {"primary_title": "Senior Data Engineer", "location": "New York", "days": 30}
    markdown = render_markdown(brief, source_mode="synthetic test")
    for text in ("Last retrieval: 2026-12-13", "### Key market indicators", "### Posting recency",
                 "### Top observed hiring employers", "| P25 |", "| Median |", "| P75 |",
                 "| Disclosure coverage |", "| SQL | 5 | 100.0%", "## 04 — Role positioning",
                 "## 05 — Recommendations", "## 06 — Hiring outlook", "### Evidence references",
                 "**skills.SQL**", "### Posting reference index", "P001", "P005"):
        assert text in markdown
    assert MarketBrief.model_validate_json(render_json(brief)).stats == stats
