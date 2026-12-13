"""Deterministic, posting-level calculations; no LLM arithmetic."""

from __future__ import annotations

from collections import Counter
from datetime import timezone
from math import isfinite
import re
from statistics import median

from .schemas import (
    CompensationStats, DemandStats, HiringOutlook, MarketStats, MetricEvidence,
    ExtractedCompensation, Posting, PostingExtraction, SkillStats,
)

ALIASES = {"py": "Python", "python": "Python", "sql": "SQL", "postgresql": "PostgreSQL",
           "postgre sql": "PostgreSQL", "ms excel": "Excel", "microsoft excel": "Excel",
           "excel": "Excel", "power bi": "Power BI", "powerbi": "Power BI",
           "amazon web services": "AWS", "aws": "AWS", "spark": "Apache Spark",
           "apache spark": "Apache Spark", "gcp": "Google Cloud",
           "google cloud platform": "Google Cloud", "google cloud": "Google Cloud"}
LOCAL_CURRENCY = {"in": "INR", "us": "USD"}


def parse_explicit_compensation(quote: str | None, snippet: str | None) -> ExtractedCompensation | None:
    """Accept only a verbatim, self-contained salary expression from the snippet."""
    if not quote or not snippet or quote not in snippet:
        return None
    phrase = quote.strip()
    if re.search(r"\b(estimated|estimate|predicted|approximately|approx|up to|from)\b", phrase, re.I):
        return None
    inr = bool(re.search(r"₹|\b(?:INR|Rs\.?|rupees?)\b|\bLPA\b", phrase, re.I))
    usd = bool(re.search(r"\$|\bUSD\b", phrase, re.I))
    if inr == usd:
        return None
    lpa = bool(re.search(r"\bLPA\b", phrase, re.I))
    periods = [name for name, pattern in (
        ("year", r"\b(?:LPA|annual|annually|yearly|per\s+(?:year|annum))\b|/\s*(?:year|yr)\b"),
        ("month", r"\b(?:monthly|per\s+month)\b|/\s*(?:month|mo)\b"),
        ("hour", r"\b(?:hourly|per\s+hour)\b|/\s*(?:hour|hr)\b"),
    ) if re.search(pattern, phrase, re.I)]
    if len(periods) != 1:
        return None
    values = re.findall(r"\d[\d,]*(?:\.\d+)?", phrase)
    if len(values) not in {1, 2}:
        return None
    amounts = [float(value.replace(",", "")) * (100_000 if lpa else 1) for value in values]
    low, high = amounts[0], amounts[-1]
    if not isfinite(low) or not isfinite(high) or low <= 0 or high < low:
        return None
    return ExtractedCompensation(salary_min=low, salary_max=high,
                                 currency="INR" if inr else "USD", pay_period=periods[0])


def confidence(observations: int, coverage: float | None, *, snippet: bool = False) -> str:
    if coverage is None:
        result = "Low"
    elif observations >= 50 and coverage >= .70:
        result = "High"
    elif observations >= 15 and coverage >= .30:
        result = "Medium"
    else:
        result = "Low"
    return "Medium" if snippet and result == "High" else result


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _annual_disclosed_midpoint(posting: Posting, currency: str) -> tuple[float | None, str | None]:
    if posting.salary_is_predicted is not False:
        return None, "not_employer_disclosed"
    if posting.currency != currency:
        return None, "unknown_or_incompatible_currency"
    if posting.pay_period not in {"year", "month", "hour"} or posting.period_source == "unknown":
        return None, "unknown_period"
    if posting.contract_time == "part_time" or posting.contract_type == "contract":
        return None, "incomparable_contract_or_hours"
    lo, hi = posting.salary_min, posting.salary_max
    if lo is None or hi is None:
        return None, "one_sided_range"
    if not isfinite(lo) or not isfinite(hi) or lo <= 0 or hi <= 0 or lo > hi:
        return None, "invalid_range"
    if posting.pay_period == "hour" and posting.contract_time != "full_time":
        return None, "hourly_full_time_unverified"
    factor = {"year": 1, "month": 12, "hour": 40 * 52}[posting.pay_period]
    return ((lo + hi) / 2) * factor, None


def comparable_salary(posting: Posting, extraction: PostingExtraction | None,
                      currency: str) -> tuple[float | None, str | None, Posting]:
    """One vacancy's verified annual midpoint and exclusion reason."""
    if posting.salary_conflict:
        return None, "conflicting_sources", posting
    extracted = extraction.compensation if extraction else None
    if extracted is not None and posting.salary_is_predicted is not True:
        posting = posting.model_copy(update={
            "salary_min": extracted.salary_min, "salary_max": extracted.salary_max,
            "currency": extracted.currency, "pay_period": extracted.pay_period,
            "period_source": "explicit", "salary_is_predicted": False,
        })
    if posting.salary_min is None and posting.salary_max is None:
        return None, "missing_salary", posting
    amount, reason = _annual_disclosed_midpoint(posting, currency)
    return amount, reason, posting


def compute_stats(
    postings: dict[str, Posting], extractions: dict[str, PostingExtraction], *,
    country: str, primary_query_count: int | None, retrieved: int | None = None,
    primary_assessed: int = 0, primary_employers: int = 0,
    excluded_by_cap: int = 0,
    filtered_ids: set[str] | None = None, query_counts: dict[str, int | None] | None = None,
) -> MarketStats:
    rows = list(postings.values())
    filtered_ids = filtered_ids or set()
    eligible = len(rows) - len(filtered_ids & set(postings))
    valid = {pid: result for pid, result in extractions.items()
             if pid in postings and pid not in filtered_ids and result.status == "ok"}
    relevant_ids = [pid for pid, item in valid.items() if item.relevance == "relevant"]
    relevant = [postings[pid] for pid in relevant_ids]
    assessed = len(valid)
    demand = DemandStats(
        primary_query_count=primary_query_count,
        query_counts=query_counts or {},
        retrieved=len(rows) if retrieved is None else retrieved,
        duplicates=max(0, (len(rows) if retrieved is None else retrieved) - len(rows) - excluded_by_cap),
        excluded_by_cap=excluded_by_cap,
        unique=len(rows), filtered=len(filtered_ids & set(postings)),
        assessed=assessed, relevant=len(relevant),
        irrelevant=sum(x.relevance == "irrelevant" for x in valid.values()),
        uncertain=sum(x.relevance == "uncertain" for x in valid.values()),
        failed=eligible - assessed,
        classification_coverage=assessed / eligible if eligible else None,
        confirmed_relevance_rate=len(relevant) / assessed if assessed else None,
    )
    employers = Counter(p.employer for p in relevant if p.employer)
    demand.distinct_employers = len(employers)
    demand.top_employers = sorted(employers.items(), key=lambda x: (-x[1], x[0]))[:5]
    identified = sum(employers.values())
    demand.top_employer_shares = {name: count / identified for name, count in demand.top_employers}
    titles = Counter(p.title.strip() for p in relevant if p.title.strip())
    demand.title_counts = dict(sorted(titles.items(), key=lambda x: (-x[1], x[0].casefold())))
    demand.title_shares = {name: count / len(relevant) for name, count in titles.items()}
    seniority = Counter()
    for posting in relevant:
        title = posting.title.casefold()
        label = ("lead/principal" if re.search(r"\b(lead|principal|staff)\b", title) else
                 "senior" if re.search(r"\b(senior|sr\.?(?=\s|$))", title) else
                 "junior" if re.search(r"\b(junior|jr\.?(?=\s|$)|entry.level)", title) else None)
        if label:
            seniority[label] += 1
    demand.seniority_counts = dict(seniority)
    recency = Counter()
    recency_ids: dict[str, list[str]] = {}
    for posting in relevant:
        if posting.posted_at is None:
            demand.missing_posted_dates += 1
            recency["missing"] += 1
            recency_ids.setdefault("missing", []).append(posting.id)
            continue
        posted = posting.posted_at
        retrieved = posting.retrieved_at
        if posted.tzinfo is None:
            posted = posted.replace(tzinfo=timezone.utc)
        if retrieved.tzinfo is None:
            retrieved = retrieved.replace(tzinfo=timezone.utc)
        age = (retrieved - posted).days
        bucket = ("future date" if age < 0 else "0-7 days" if age <= 7 else
                  "8-14 days" if age <= 14 else "15-21 days" if age <= 21 else
                  "22-30 days" if age <= 30 else "31-60 days" if age <= 60 else ">60 days")
        recency[bucket] += 1
        recency_ids.setdefault(bucket, []).append(posting.id)
    demand.recency = dict(recency)

    currency = LOCAL_CURRENCY.get(country)
    comp = CompensationStats(currency=currency)
    amounts: list[float] = []
    salary_ids: list[str] = []
    for posting in relevant:
        amount, reason, posting = comparable_salary(posting, valid[posting.id], currency or "")
        if reason == "conflicting_sources":
            comp.exclusions["conflicting_sources"] = comp.exclusions.get("conflicting_sources", 0) + 1
            continue
        if reason == "missing_salary":
            comp.missing += 1
            continue
        if posting.salary_is_predicted is True:
            comp.predicted += 1
        elif posting.salary_is_predicted is False:
            comp.disclosed += 1
        else:
            comp.unknown_origin += 1
        if reason:
            comp.exclusions[reason] = comp.exclusions.get(reason, 0) + 1
        else:
            amounts.append(amount)
            salary_ids.append(posting.id)
    comp.usable = len(amounts)
    if relevant:
        comp.disclosed_coverage = comp.disclosed / len(relevant)
        comp.usable_coverage = comp.usable / len(relevant)
    if amounts:
        comp.median = median(amounts)
        comp.p25 = percentile(amounts, .25)
        comp.p75 = percentile(amounts, .75)

    skills = SkillStats()
    skill_counts: Counter[str] = Counter()
    skill_ids: dict[str, list[str]] = {}
    labels: dict[str, str] = {}
    for posting in relevant:
        if not posting.description:
            skills.missing_description += 1
            continue
        skills.analysed_relevant += 1
        unique: set[str] = set()
        for term in valid[posting.id].skills:
            cleaned = term.strip()
            if not cleaned:
                continue
            canonical = ALIASES.get(cleaned.casefold(), cleaned)
            key = canonical.casefold()
            labels.setdefault(key, canonical)
            unique.add(key)
        for key in unique:
            skill_counts[key] += 1
            skill_ids.setdefault(key, []).append(posting.id)
    ordered = [(labels[key], count) for key, count in sorted(
        skill_counts.items(), key=lambda x: (-x[1], labels[x[0]].casefold()))]
    skills.counts = dict(ordered)
    skills.percentages = {name: count / skills.analysed_relevant for name, count in ordered}

    outlook = HiringOutlook.COMPETITIVE
    outlook_confidence = "Low"
    reason = "Insufficient evidence to establish hiring difficulty; category is provisional."
    rate = demand.confirmed_relevance_rate or 0
    if len(relevant) >= 15 and rate >= .70 and primary_query_count is not None:
        outlook_confidence = confidence(len(relevant), demand.classification_coverage)
        if primary_query_count >= 500 and primary_employers >= 30:
            outlook = HiringOutlook.HARD_TO_FILL
            reason = "High primary-query count and employer breadth suggest demand pressure, not candidate scarcity."
        elif primary_query_count < 50 and primary_query_count > 0 and primary_assessed / primary_query_count >= .80:
            outlook = HiringOutlook.FAVOURABLE
            reason = "Low primary-query count with broad assessment of matching results suggests less observed ad competition."
        else:
            reason = "Observed demand supports only a provisional middle category; candidate supply is unknown."

    evidence = {
        "demand.primary_query_count": MetricEvidence(value=primary_query_count, unit="provider matches",
            query_id="primary", observations=1 if primary_query_count is not None else 0,
            limitations=["Search result count is a provider query observation, not a vacancy census."]),
        "demand.relevant": MetricEvidence(value=len(relevant), unit="postings", observations=assessed,
            posting_ids=relevant_ids, numerator=len(relevant), denominator=assessed,
            confidence=confidence(assessed, demand.classification_coverage)),
        "compensation.median": MetricEvidence(value=comp.median, unit=f"{currency or 'unknown'} per year",
            observations=comp.usable, posting_ids=salary_ids,
            confidence=confidence(comp.usable, comp.usable_coverage),
            limitations=["Only comparable employer-disclosed two-sided ranges are included."]),
    }
    evidence["demand.distinct_employers"] = MetricEvidence(
        value=demand.distinct_employers, unit="identifiable employers",
        observations=identified,
        posting_ids=[p.id for p in relevant if p.employer],
        confidence=confidence(identified, identified / len(relevant) if relevant else None),
        limitations=["Employer names may have aliases; unidentified employers are excluded."])
    for name, count in demand.top_employers:
        evidence[f"demand.employer.{name}"] = MetricEvidence(
            value=count, unit="relevant postings", numerator=count,
            denominator=identified, observations=identified,
            posting_ids=[p.id for p in relevant if p.employer == name],
            confidence=confidence(identified, identified / len(relevant) if relevant else None))
    for label, value in (("p25", comp.p25), ("p75", comp.p75)):
        evidence[f"compensation.{label}"] = MetricEvidence(
            value=value, unit=f"{currency or 'unknown'} per year",
            observations=comp.usable, posting_ids=salary_ids,
            confidence=confidence(comp.usable, comp.usable_coverage),
            limitations=["Only comparable employer-disclosed observations are included."])
    for name, count in demand.title_counts.items():
        evidence[f"demand.title.{name}"] = MetricEvidence(
            value=count, unit="relevant postings", numerator=count,
            denominator=len(relevant), observations=len(relevant),
            posting_ids=[p.id for p in relevant if p.title.strip() == name],
            confidence=confidence(len(relevant), demand.classification_coverage))
    for name, count in demand.recency.items():
        evidence[f"demand.recency.{name}"] = MetricEvidence(
            value=count, unit="relevant postings", numerator=count,
            denominator=len(relevant), observations=len(relevant),
            posting_ids=recency_ids[name],
            confidence=confidence(len(relevant), demand.classification_coverage))
    for name, count in ordered:
        evidence[f"skills.{name}"] = MetricEvidence(value=count, unit="snippet mentions",
            numerator=count, denominator=skills.analysed_relevant,
            observations=skills.analysed_relevant, posting_ids=skill_ids[name.casefold()],
            confidence=confidence(skills.analysed_relevant,
                                  skills.analysed_relevant / len(relevant) if relevant else None, snippet=True),
            limitations=["Snippet mentions may miss skills in the full advertisement."])
    return MarketStats(demand=demand, compensation=comp, skills=skills, outlook=outlook,
                       outlook_reason=reason, outlook_confidence=outlook_confidence,
                       evidence=evidence,
                       limitations=["Provider sample is not representative of the full job market."])
