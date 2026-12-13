"""Typed contracts shared by retrieval, extraction and reporting."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class HiringRequest(BaseModel):
    role: str = Field(min_length=1)
    location: str = Field(min_length=1)
    country: Literal["in", "us"]
    seniority: str | None = None
    work_mode: str | None = None
    requested_currency: str | None = None
    constraints: list[str] = Field(default_factory=list)


class IntentDecision(BaseModel):
    """Semantic interpretation; country stays free text until validated."""
    role: str | None = None
    location: str | None = None
    country: str | None = None
    seniority: str | None = None
    work_mode: str | None = None
    requested_currency: str | None = None
    constraints: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list, max_length=3)
    safe_broad_scope: bool = False
    equivalent_titles: list[str] = Field(default_factory=list, max_length=2)
    max_days_allowed: Literal[30, 60] = 30


class SearchPlan(BaseModel):
    primary_title: str
    variants: list[str] = Field(default_factory=list)
    location: str
    country: Literal["in", "us"]
    days: int = Field(default=30, ge=1, le=60)
    max_days: int = Field(default=60, ge=1, le=60)
    minimum_relevant: int = 80
    target_relevant: int = 200


class Posting(BaseModel):
    id: str
    provider: str = "adzuna"
    provider_job_id: str | None = None
    canonical_vacancy_id: str | None = None
    source_refs: list[dict[str, str]] = Field(default_factory=list)
    compensation_observations: list[dict] = Field(default_factory=list)
    missing_fields: dict[str, str] = Field(default_factory=dict)
    title: str
    employer: str | None = None
    location: str | None = None
    description: str | None = None
    posted_at: datetime | None = None
    retrieved_at: datetime
    url: str | None = None
    query_id: str
    salary_min: float | None = None
    salary_max: float | None = None
    currency: str | None = None
    pay_period: Literal["year", "month", "hour"] | None = None
    period_source: Literal["provider-normalized", "explicit", "inferred", "unknown"] = "unknown"
    salary_is_predicted: bool | None = None
    salary_conflict: bool = False
    contract_type: str | None = None
    contract_time: str | None = None
    work_arrangement: str | None = None


class ExtractedCompensation(BaseModel):
    salary_min: float
    salary_max: float
    currency: Literal["INR", "USD"]
    pay_period: Literal["year", "month", "hour"]
    source: Literal["description_explicit"] = "description_explicit"


class PostingExtraction(BaseModel):
    posting_id: str
    relevance: Literal["relevant", "irrelevant", "uncertain"]
    reason: str
    skills: list[str] = Field(default_factory=list)
    salary_quote: str | None = None
    compensation: ExtractedCompensation | None = None
    status: Literal["ok", "failed"] = "ok"


class BatchExtraction(BaseModel):
    results: list[PostingExtraction]


class MetricEvidence(BaseModel):
    value: float | int | str | None
    unit: str
    numerator: int | None = None
    denominator: int | None = None
    observations: int = 0
    posting_ids: list[str] = Field(default_factory=list)
    query_id: str | None = None
    confidence: Literal["High", "Medium", "Low"] = "Low"
    limitations: list[str] = Field(default_factory=list)


class DemandStats(BaseModel):
    primary_query_count: int | None = None
    query_counts: dict[str, int | None] = Field(default_factory=dict)
    provider_counts: dict[str, int | None] = Field(default_factory=dict)
    source_contributions: dict[str, int] = Field(default_factory=dict)
    cross_provider_overlap: int = 0
    retrieved: int = 0
    duplicates: int = 0
    excluded_by_cap: int = 0
    unique: int = 0
    filtered: int = 0
    assessed: int = 0
    relevant: int = 0
    irrelevant: int = 0
    uncertain: int = 0
    failed: int = 0
    distinct_employers: int = 0
    top_employers: list[tuple[str, int]] = Field(default_factory=list)
    top_employer_shares: dict[str, float] = Field(default_factory=dict)
    recency: dict[str, int] = Field(default_factory=dict)
    title_counts: dict[str, int] = Field(default_factory=dict)
    title_shares: dict[str, float] = Field(default_factory=dict)
    seniority_counts: dict[str, int] = Field(default_factory=dict)
    missing_posted_dates: int = 0
    classification_coverage: float | None = None
    confirmed_relevance_rate: float | None = None


class CompensationStats(BaseModel):
    currency: str | None = None
    period: str = "year"
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    disclosed: int = 0
    predicted: int = 0
    unknown_origin: int = 0
    missing: int = 0
    usable: int = 0
    disclosed_coverage: float | None = None
    usable_coverage: float | None = None
    exclusions: dict[str, int] = Field(default_factory=dict)


class SkillStats(BaseModel):
    analysed_relevant: int = 0
    counts: dict[str, int] = Field(default_factory=dict)
    percentages: dict[str, float] = Field(default_factory=dict)
    missing_description: int = 0


class HiringOutlook(StrEnum):
    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"


class MarketStats(BaseModel):
    demand: DemandStats
    compensation: CompensationStats
    skills: SkillStats
    outlook: HiringOutlook
    outlook_reason: str
    outlook_confidence: Literal["High", "Medium", "Low"] = "Low"
    evidence: dict[str, MetricEvidence] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)


class Insight(BaseModel):
    text: str
    confidence: Literal["High", "Medium", "Low"]
    supporting_count: int
    evidence_ids: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    status: Literal["completed", "partial", "incomplete", "failed"]
    retrieved_at: datetime | None = None
    evidence_status: Literal["sufficient", "limited"] | None = None
    termination_reason: str | None = None
    original_request: str | None = None
    resolved_scope: dict = Field(default_factory=dict)
    summary: str
    demand: Insight
    compensation: Insight
    skills: Insight
    recommended_title: str | None
    recommended_salary_band: tuple[float, float] | None
    recommended_jd_skills: list[str]
    outlook: HiringOutlook
    outlook_reason: str
    stats: MarketStats
    run_notes: list[str] = Field(default_factory=list)
