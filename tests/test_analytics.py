from datetime import datetime, timezone

from scout.analytics import compute_stats, parse_explicit_compensation
from scout.schemas import Posting, PostingExtraction


def posting(pid, **changes):
    data = dict(id=str(pid), title="Data Analyst", employer=f"Employer {pid}",
                location="Texas", description="Python SQL", retrieved_at=datetime.now(timezone.utc),
                query_id="primary", salary_min=60000, salary_max=100000,
                currency="USD", pay_period="year", period_source="explicit",
                salary_is_predicted=False, contract_time="full_time")
    data.update(changes)
    return Posting(**data)


def extraction(pid, relevance="relevant", skills=None):
    return PostingExtraction(posting_id=str(pid), relevance=relevance, reason="synthetic test",
                             skills=["Python", "py", "SQL"] if skills is None else skills)


def test_empty_is_unknown_not_zero():
    result = compute_stats({}, {}, country="us", primary_query_count=None)
    assert result.compensation.median is None
    assert result.demand.classification_coverage is None
    assert result.outlook_reason.startswith("Insufficient")


def test_salary_periods_and_origin_are_conservative():
    rows = {
        "1": posting(1),
        "2": posting(2, salary_min=5000, salary_max=7000, pay_period="month"),
        "3": posting(3, salary_min=40, salary_max=60, pay_period="hour"),
        "4": posting(4, salary_is_predicted="1"),
        "5": posting(5, pay_period=None),
        "6": posting(6, salary_max=None),
        "7": posting(7, currency="INR"),
        "8": posting(8, salary_min=90000, salary_max=80000),
        "9": posting(9, salary_min=30000, salary_max=40000, contract_type="contract"),
    }
    result = compute_stats(rows, {pid: extraction(pid) for pid in rows},
                           country="us", primary_query_count=20)
    assert result.compensation.usable == 3
    assert result.compensation.median == 80000
    assert result.compensation.p25 == 76000
    assert result.compensation.p75 == 92000
    assert result.compensation.predicted == 1
    assert result.compensation.exclusions["unknown_period"] == 1
    assert result.skills.counts == {"Python": 9, "SQL": 9}
    assert result.skills.percentages["Python"] == 1


def test_salary_missing_invalid_and_incomparable_cases():
    rows = {
        "missing": posting("missing", salary_min=None, salary_max=None),
        "unknown": posting("unknown", salary_is_predicted=None),
        "nan": posting("nan", salary_min=float("nan")),
        "infinite": posting("infinite", salary_max=float("inf")),
        "hourly": posting("hourly", salary_min=30, salary_max=40,
                          pay_period="hour", contract_time=None),
        "part": posting("part", contract_time="part_time"),
        "one-sided": posting("one-sided", salary_max=None),
        "negative": posting("negative", salary_min=-1),
    }
    result = compute_stats(rows, {pid: extraction(pid) for pid in rows},
                           country="us", primary_query_count=8)
    comp = result.compensation
    assert (comp.missing, comp.unknown_origin, comp.usable) == (1, 1, 0)
    assert comp.median is None
    assert comp.exclusions["invalid_range"] == 3
    assert comp.exclusions["hourly_full_time_unverified"] == 1
    assert comp.exclusions["incomparable_contract_or_hours"] == 1
    assert comp.exclusions["one_sided_range"] == 1


def test_annual_amount_is_not_annualized_again():
    rows = {"annual": posting("annual", salary_min=60000, salary_max=80000,
                              pay_period="year", period_source="provider-normalized")}
    result = compute_stats(rows, {"annual": extraction("annual")},
                           country="us", primary_query_count=1)
    assert result.compensation.median == 70000


def test_verbatim_description_salary_periods_and_lpa():
    cases = [
        ("₹8–12 LPA", "INR", "year", 800000, 1200000),
        ("INR 50,000 to 70,000 per month", "INR", "month", 50000, 70000),
        ("$35–45 per hour", "USD", "hour", 35, 45),
        ("USD 90,000 annually", "USD", "year", 90000, 90000),
    ]
    for quote, currency, period, low, high in cases:
        found = parse_explicit_compensation(quote, f"Salary: {quote}. Apply now.")
        assert found is not None
        assert (found.currency, found.pay_period, found.salary_min, found.salary_max) == (
            currency, period, low, high)
    assert parse_explicit_compensation("$35 per hour", "Salary not disclosed") is None
    assert parse_explicit_compensation("$35–45", "Salary $35–45") is None
    assert parse_explicit_compensation("estimated $35 per hour", "estimated $35 per hour") is None


def test_explicit_description_pay_does_not_annualize_provider_bounds():
    row = posting("explicit", salary_min=200000, salary_max=300000, pay_period=None,
                  period_source="unknown", description="Salary: ₹8–12 LPA", currency="INR")
    observation = parse_explicit_compensation("₹8–12 LPA", row.description)
    extracted = extraction("explicit").model_copy(update={"compensation": observation})
    result = compute_stats({row.id: row}, {row.id: extracted}, country="in", primary_query_count=1)
    assert result.compensation.median == 1000000
    assert result.compensation.usable == 1
    assert result.evidence["compensation.median"].posting_ids == [row.id]
    predicted = row.model_copy(update={"salary_is_predicted": True})
    excluded = compute_stats({row.id: predicted}, {row.id: extracted}, country="in", primary_query_count=1)
    assert excluded.compensation.median is None


def test_explicit_hourly_requires_full_time():
    row = posting("hour", description="Pay: $35–45 per hour", salary_min=None,
                  salary_max=None, contract_time=None)
    extracted = extraction("hour").model_copy(update={
        "compensation": parse_explicit_compensation("$35–45 per hour", row.description)})
    result = compute_stats({row.id: row}, {row.id: extracted}, country="us", primary_query_count=1)
    assert result.compensation.usable == 0
    assert result.compensation.exclusions["hourly_full_time_unverified"] == 1
    full = compute_stats({row.id: row.model_copy(update={"contract_time": "full_time"})},
                         {row.id: extracted}, country="us", primary_query_count=1)
    assert full.compensation.median == 40 * 40 * 52


def test_outlook_thresholds_and_failure_counts():
    rows = {str(i): posting(i) for i in range(20)}
    results = {str(i): extraction(i) for i in range(19)}
    result = compute_stats(rows, results, country="us", primary_query_count=30,
                           primary_assessed=25)
    assert result.outlook.value == "Favourable"
    assert result.demand.failed == 1
    hard = compute_stats(rows, results, country="us", primary_query_count=500,
                         primary_employers=30)
    assert hard.outlook.value == "Hard to fill"
    weak = compute_stats(rows, {"0": extraction(0)}, country="us", primary_query_count=500,
                         primary_employers=30)
    assert weak.outlook.value == "Competitive"


def test_skill_case_variants_count_once_per_posting():
    row = posting(1)
    result = compute_stats({"1": row}, {"1": extraction(1, skills=["analytics", "Analytics", "SQL"])},
                           country="us", primary_query_count=1)
    assert len(result.skills.counts) == 2
    assert result.skills.counts["analytics"] == 1


def test_recency_missing_dates_and_employer_share_denominator():
    fixed = datetime(2026, 12, 13, tzinfo=timezone.utc)
    rows = {"1": posting(1, employer="A", retrieved_at=fixed,
                         posted_at=datetime(2026, 12, 10, tzinfo=timezone.utc)),
            "2": posting(2, employer="A", retrieved_at=fixed, posted_at=None),
            "3": posting(3, employer=None, retrieved_at=fixed,
                         posted_at=datetime(2026, 11, 20, tzinfo=timezone.utc))}
    result = compute_stats(rows, {pid: extraction(pid) for pid in rows},
                           country="us", primary_query_count=3,
                           query_counts={"primary": 3})
    assert result.demand.query_counts == {"primary": 3}
    assert result.demand.recency == {"0-7 days": 1, "missing": 1, "22-30 days": 1}
    assert result.demand.missing_posted_dates == 1
    assert result.demand.top_employer_shares == {"A": 1.0}
    assert result.demand.title_counts == {"Data Analyst": 3}
    assert result.demand.title_shares == {"Data Analyst": 1.0}
    assert result.evidence["demand.recency.0-7 days"].posting_ids == ["1"]
    assert set(result.evidence["demand.title.Data Analyst"].posting_ids) == set(rows)


def test_seniority_uses_only_explicit_title_labels():
    rows = {"1": posting(1, title="Sr. Data Engineer"),
            "2": posting(2, title="Junior Data Engineer"),
            "3": posting(3, title="Data Engineer")}
    result = compute_stats(rows, {pid: extraction(pid) for pid in rows},
                           country="us", primary_query_count=3)
    assert result.demand.seniority_counts == {"senior": 1, "junior": 1}
