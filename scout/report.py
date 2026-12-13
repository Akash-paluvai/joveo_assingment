"""Grounded narrative and matching JSON/Markdown exports."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel

from .schemas import Insight, MarketBrief, MarketStats


class Narrative(BaseModel):
    summary: str
    demand: str
    compensation: str
    skills: str


NARRATIVE_CHOICES = {
    "summary": (
        "This sample offers a limited view of the requested hiring market.",
        "No reliable market conclusion can be drawn from this run.",
    ),
    "demand": (
        "The sampled ads show relevant hiring activity; they do not measure all vacancies.",
        "The available records do not establish relevant hiring activity.",
    ),
    "compensation": (
        "This limitation prevents a defensible salary recommendation.",
        "The band reflects only comparable sampled postings.",
        "The observed pay sample is too small for a defensible salary band.",
    ),
    "skills": (
        "The listed skills were observed in snippets and may omit other requirements.",
        "The available snippets do not establish a reliable skill pattern.",
    ),
}


def validate_narrative(narrative: Narrative, stats: MarketStats) -> list[str]:
    errors = []
    for field, text in narrative.model_dump().items():
        if text not in NARRATIVE_CHOICES[field]:
            errors.append(f"{field} must use an exact grounded statement from the allowed choices")
        if re.search(r"\d", text):
            errors.append(f"{field} contains an unverified numeric claim")
        if re.search(r"\b(shortage|scarcity|time.to.hire|candidate supply)\b", text, re.IGNORECASE):
            errors.append(f"{field} claims candidate supply or hiring speed without evidence")
        if re.search(r"\b(steady|trend|growth|growing|declining|decline|competition|competitive|pressure|interest|engagement|volume|sector|emerging|frequently|notable|strong)\b", text, re.IGNORECASE):
            errors.append(f"{field} makes an unsupported trend or market comparison")
    expected_compensation = (NARRATIVE_CHOICES["compensation"][0] if stats.compensation.usable == 0
                             else NARRATIVE_CHOICES["compensation"][2] if stats.compensation.usable < 5
                             else NARRATIVE_CHOICES["compensation"][1])
    if narrative.compensation != expected_compensation:
        errors.append("compensation wording does not match comparable observation count")
    if narrative.skills == NARRATIVE_CHOICES["skills"][0] and not stats.skills.counts:
        errors.append("skills claims listed mentions without skill evidence")
    if narrative.summary == NARRATIVE_CHOICES["summary"][0] and stats.demand.relevant == 0:
        errors.append("summary implies evidence despite no confirmed relevant postings")
    if narrative.demand == NARRATIVE_CHOICES["demand"][0] and stats.demand.relevant == 0:
        errors.append("demand implies relevant activity without confirmed relevant postings")
    if stats.compensation.disclosed and re.search(
        r"no (employers?|salary|pay).*disclos|employers? (have not|did not) disclos|insufficient disclosed",
        narrative.compensation, re.IGNORECASE,
    ):
        errors.append("compensation incorrectly claims no employer disclosure")
    if not stats.skills.counts and not re.search(
        r"unavailable|unknown|insufficient|no reliable", narrative.skills, re.IGNORECASE
    ):
        errors.append("skills must acknowledge missing evidence")
    return errors


def make_brief(stats: MarketStats, title: str, notes: list[str], narrative: Narrative | None = None,
               *, status: str = "completed", broad_scope: bool = False) -> MarketBrief:
    d, c, s = stats.demand, stats.compensation, stats.skills
    leading_skills = ", ".join(list(s.counts)[:3])
    salary_summary = (f"Comparable advertised annual salary has a median of {c.currency} {c.median:,.0f} "
                      f"across {c.usable} postings." if c.usable >= 5 and c.median is not None else
                      f"A salary benchmark is unavailable from {c.usable} comparable observations.")
    deterministic = Narrative(
        summary=(f"Research confirmed {d.relevant} relevant vacancies among {d.assessed} assessed unique postings "
                 f"across {d.distinct_employers} identifiable employers. "
                 + (f"Most observed skills: {leading_skills}. " if leading_skills else "")
                 + salary_summary + " This is an observed advertisement sample, not a market census."),
        demand=f"{d.relevant} confirmed relevant postings among {d.assessed} assessed; provider query count {d.primary_query_count if d.primary_query_count is not None else 'unknown'}.",
        compensation=(f"Salary bounds were disclosed in {c.disclosed} of {d.relevant} confirmed relevant postings; {c.usable} "
                      f"{'was' if c.usable == 1 else 'were'} comparable. "
                      + (f"Observed comparable midpoint: {c.currency} {c.median:,.0f} per year; {c.usable} "
                         f"observation{'s' if c.usable != 1 else ''} {'are' if c.usable != 1 else 'is'} insufficient for a salary recommendation."
                         if c.median is not None and c.usable < 5 else
                         f"Comparable employer-disclosed salary median: {c.currency} {c.median:,.0f} per year."
                         if c.median is not None else
                         "Comparable employer-disclosed salary is unavailable because pay periods or other comparability conditions were unverified. A salary recommendation cannot be justified.")),
        skills=(f"Observed snippet mentions among {s.analysed_relevant} relevant postings: " +
                ", ".join(f"{name} ({count})" for name, count in list(s.counts.items())[:5])
                if s.counts else "No reliable skill mention evidence was available."),
    )
    if status == "partial" and d.unique == 0:
        deterministic.summary = "Job data was unavailable for this run. No market conclusion can be drawn."
        deterministic.demand = "No provider query was completed; observed demand is unknown."
    elif d.primary_query_count == 0 and d.unique == 0:
        deterministic.summary = "The primary query returned no matches. No postings were available to assess."
        deterministic.demand = "Observed primary-query matches: 0; relevant hiring activity cannot be established."
    elif d.assessed == 0 and d.unique > 0:
        deterministic.summary = (f"A provider reported {d.primary_query_count} primary-query matches, but "
                                 "posting relevance could not be assessed. Market fit remains unknown.")
        deterministic.demand = "No sampled posting was successfully classified; confirmed relevance is unknown."
    wording = deterministic
    if narrative:
        wording = Narrative(**{key: getattr(deterministic, key) + " " + getattr(narrative, key)
                               for key in ("summary", "demand", "compensation", "skills")})
    band = ((c.p25, c.p75) if c.usable >= 5 and c.p25 is not None and
            c.p75 is not None and not broad_scope else None)
    brief = MarketBrief(
        status=status, summary=wording.summary,
        demand=Insight(text=wording.demand, confidence=stats.evidence["demand.relevant"].confidence,
                       supporting_count=d.assessed, evidence_ids=["demand.relevant", "demand.primary_query_count",
                                                                 "demand.distinct_employers"]),
        compensation=Insight(text=wording.compensation,
                             confidence=stats.evidence["compensation.median"].confidence,
                             supporting_count=c.usable, evidence_ids=["compensation.p25", "compensation.median",
                                                                     "compensation.p75"]),
        skills=Insight(text=wording.skills,
                       confidence=next((v.confidence for k, v in stats.evidence.items() if k.startswith("skills.")), "Low"),
                       supporting_count=s.analysed_relevant,
                       evidence_ids=[k for k in stats.evidence if k.startswith("skills.")][:5]),
        recommended_title=(next((name for name in d.title_counts
                                 if title.casefold() in name.casefold()), title)
                           if d.relevant else None),
        recommended_salary_band=band,
        recommended_jd_skills=list(s.counts)[:5],
        outlook=stats.outlook, outlook_reason=stats.outlook_reason,
        stats=stats, run_notes=notes,
    )
    return brief


def render_markdown(brief: MarketBrief, *, source_mode: str | None = None,
                    recorded_at=None) -> str:
    d, c, skills = brief.stats.demand, brief.stats.compensation, brief.stats.skills
    band = (f"{c.currency} {brief.recommended_salary_band[0]:,.0f}–{brief.recommended_salary_band[1]:,.0f} per year"
            if brief.recommended_salary_band else "Unavailable")
    source_links = {"adzuna": "[The Adzuna API](https://www.adzuna.co.uk/)",
                    "jsearch": "[JSearch by OpenWeb Ninja](https://www.openwebninja.com/api/jsearch)",
                    "headcountlabs": "[Headcount Labs](https://headcountlabs.com), ODbL 1.0"}
    providers = set(d.source_contributions) or {
        provider for provider in source_links if any(f"provider {provider}" in note for note in brief.run_notes)}
    source_text = ("Synthetic fixtures (no external provider)" if "synthetic" in (source_mode or "").lower() or any(
                   "source mode: synthetic" in note.lower() or "synthetic test" in note.lower()
                   for note in brief.run_notes) else
                   "; ".join(source_links[p] for p in sorted(providers)) if providers else
                   "Provider unavailable")
    clean = lambda value: str(value).replace("|", "/").replace("\n", " ")
    skill_share = lambda name: skills.percentages.get(
        name, skills.counts.get(name, 0) / skills.analysed_relevant if skills.analysed_relevant else None)
    skill_label = lambda name: f"{clean(name)} ({skill_share(name):.0%})" if skill_share(name) is not None else clean(name)
    title_share = lambda name: d.title_shares.get(
        name, d.title_counts.get(name, 0) / d.relevant if d.relevant else None)
    scope = brief.resolved_scope
    role = scope.get("primary_title") or brief.recommended_title or "Requested role"
    location = scope.get("location") or "Location unavailable"
    research_date = (f"Last retrieval: {brief.retrieved_at.isoformat()}" if brief.retrieved_at else
                     f"Saved report date: {recorded_at.isoformat()} (retrieval date unavailable)"
                     if recorded_at else "Research date: Not recorded")
    lines = ["# Talent Scout", "", "## Talent Market Intelligence Brief", "",
             f"### {clean(role)} — {clean(location)}", "",
             research_date, "",
             f"Execution: {brief.status.title()} · Demand/skill evidence: {(brief.evidence_status or 'not recorded').title()} · "
             f"Research window: {scope.get('days', 'unavailable')} days", "",
             f"Compensation evidence: {c.usable}/30 preferred comparable observations.", "",
             "Sources: " + source_text + ".",
             "", "### Executive market summary", "", brief.summary,
             "", "### Key market indicators", "",
             "| Indicator | Observed result |", "| --- | ---: |",
             f"| Source records retrieved | {d.retrieved} |",
             f"| Unique postings assessed | {d.assessed} |",
             f"| Confirmed relevant postings | {d.relevant} |",
             f"| Distinct identifiable employers | {d.distinct_employers} |",
             f"| Classification coverage | {f'{d.classification_coverage:.1%}' if d.classification_coverage is not None else 'Unavailable'} |",
             f"| Comparable salary median | {c.currency + ' ' + format(c.median, ',.0f') if c.median is not None and c.currency else 'Unavailable'} |",
             f"| Hiring outlook | {brief.outlook.value} ({brief.stats.outlook_confidence} confidence) |",
             "", "## 01 — Hiring demand", "", brief.demand.text,
             "Observed postings are a researched sample, not a complete market census.",
             f"Confidence: {brief.demand.confidence}; supporting assessed postings: {brief.demand.supporting_count}.",
             "", "### Posting recency", "", "| Posting age | Relevant postings | Share |",
             "| --- | ---: | ---: |"]
    lines += [f"| {clean(name)} | {count} | {count / d.relevant:.1%} |"
              for name, count in d.recency.items() if d.relevant]
    lines.append("")
    if not d.recency:
        lines.append("Posting recency is unavailable: dated-posting counts were not recorded in these statistics.")
    lines += [f"{d.recency.get('0-7 days', 0)} of {d.relevant} relevant postings were dated within seven days; "
              f"{d.missing_posted_dates} lacked a posting date.",
              "", "### Top observed hiring employers", "",
              "| Employer | Relevant postings | Share of identifiable postings |",
              "| --- | ---: | ---: |"]
    lines += [f"| {clean(name)} | {count} | " +
              (f"{d.top_employer_shares[name]:.1%}" if name in d.top_employer_shares else "Unavailable") + " |"
              for name, count in d.top_employers]
    lines.append("")
    if not d.top_employers:
        lines.append("Employer ranking is unavailable: employer counts were not recorded in these statistics.")
    else:
        if len(d.top_employer_shares) == len(d.top_employers):
            lines.append(f"The top five represent {sum(d.top_employer_shares.values()):.1%} of employer-identifiable relevant postings.")
        else:
            lines.append("Employer shares were not recorded in this historical report.")
    lines += ["", "## 02 — Compensation intelligence", "", brief.compensation.text,
              "| Metric | Annual amount or coverage |", "| --- | ---: |",
              f"| P25 | {c.currency + ' ' + format(c.p25, ',.0f') if c.p25 is not None and c.currency else 'Unavailable'} |",
              f"| Median | {c.currency + ' ' + format(c.median, ',.0f') if c.median is not None and c.currency else 'Unavailable'} |",
              f"| P75 | {c.currency + ' ' + format(c.p75, ',.0f') if c.p75 is not None and c.currency else 'Unavailable'} |",
              f"| Disclosed / relevant | {c.disclosed} / {d.relevant} |",
              f"| Comparable observations | {c.usable} |",
              f"| Excluded disclosed observations | {sum(c.exclusions.values())} |",
              f"| No disclosed salary | {c.missing} |",
              f"| Disclosure coverage | {f'{c.disclosed_coverage:.1%}' if c.disclosed_coverage is not None else 'Unavailable'} |",
              f"| Comparable coverage | {f'{c.usable_coverage:.1%}' if c.usable_coverage is not None else 'Unavailable'} |",
              "",
              "Exclusion reasons: " + (", ".join(f"{clean(reason)} ({count})" for reason, count in c.exclusions.items())
                                      if c.exclusions else "none recorded") + ".",
              f"Salary band: {band}. Based on the middle 50% only when at least five comparable observations exist.",
              f"Confidence: {brief.compensation.confidence}; usable postings: {brief.compensation.supporting_count}.",
              "", "## 03 — Skill intelligence", "", brief.skills.text,
              "| Skill | Posting count | Share of analysed relevant | Confidence |",
              "| --- | ---: | ---: | --- |"]
    lines += [f"| {clean(name)} | {count} | " +
              (f"{skill_share(name):.1%}" if skill_share(name) is not None else "Unavailable") +
              f" | {brief.stats.evidence.get(f'skills.{name}', brief.skills).confidence} |"
              for name, count in skills.counts.items()]
    lines.append("")
    if not skills.counts:
        lines.append("Skill ranking is unavailable: usable skill counts were not recorded in these statistics.")
    lines += [f"Confidence: {brief.skills.confidence}; analysed relevant postings: {skills.analysed_relevant}.",
              "", "## 04 — Role positioning", "",
              "| Advertised title | Relevant postings | Observed share |",
              "| --- | ---: | ---: |"]
    lines += [f"| {clean(name)} | {count} | " +
              (f"{title_share(name):.1%}" if title_share(name) is not None else "Unavailable") + " |"
              for name, count in list(d.title_counts.items())[:10]]
    lines.append("")
    if not d.title_counts:
        lines.append("Title ranking is unavailable: advertised title counts were not recorded in these statistics.")
    if d.seniority_counts:
        lines += ["", "Explicit title seniority: " + ", ".join(
            f"{name} ({count})" for name, count in d.seniority_counts.items()) +
            ". Unlabeled titles are not assigned a seniority."]
    title_support = d.title_counts.get(brief.recommended_title or "")
    lines += ["", "## 05 — Recommendations for the client", "",
              f"**Advertised title:** {clean(brief.recommended_title or 'Unavailable')}. "
              + (f"Supported by {title_support} of {d.relevant} relevant postings. "
                 if title_support is not None else "Exact-title support was not recorded. ")
              + "The requested role remains the fallback when a compatible title does not dominate.",
              f"**Salary band:** {band}. {c.usable} comparable annual observations; unavailable when evidence is insufficient.",
              "**Lead the job description with:** " +
              (", ".join(skill_label(name) for name in
                         brief.recommended_jd_skills[:3]) if brief.recommended_jd_skills else "No supported skill list") +
              f". Denominator: {skills.analysed_relevant} relevant postings with descriptions.",
              "**Additional observed competencies:** " +
              (", ".join(skill_label(name) for name in
                         brief.recommended_jd_skills[3:5]) if len(brief.recommended_jd_skills) > 3
               else "None established") + ". These frequency groups do not imply mandatory or optional requirements.",
              "**Competitive positioning:** " +
              ("Monitor the most active observed employers: " +
               ", ".join(clean(name) for name, _ in d.top_employers[:3]) + ". "
               if d.top_employers else "Employer activity is unavailable. ") +
              "Use the observed title and leading competencies to make the role's scope clear; "
              "application rates and time-to-hire are unmeasured.",
              "", "## 06 — Hiring outlook", "",
              f"{brief.outlook.value} ({brief.stats.outlook_confidence} confidence). {brief.outlook_reason}",
              "This is a demand-side proxy; candidate supply and time-to-hire are not measured.",
              "", "## 07 — Research evidence and coverage", "",
              "| Classification | Unique postings |", "| --- | ---: |",
              f"| Retrieved source records | {d.retrieved} |",
              f"| Duplicated source records | {d.duplicates} |",
              f"| Excluded by 400-vacancy cap | {d.excluded_by_cap} |",
              f"| Unique retained vacancies | {d.unique} |",
              f"| Filtered | {d.filtered} |", f"| Assessed | {d.assessed} |",
              f"| Relevant | {d.relevant} |", f"| Irrelevant | {d.irrelevant} |",
              f"| Uncertain | {d.uncertain} |", f"| Failed analysis | {d.failed} |",
              "", "Provider contributions (overlap is possible): " +
              ", ".join(f"{p} {n}" for p, n in sorted(d.source_contributions.items())) +
              f". Confirmed cross-provider overlaps: {d.cross_provider_overlap}.",
              "", "### Limitations", ""]
    lines += [f"- {clean(note)}" for note in brief.stats.limitations]
    lines += ["", "### Evidence references", "",
              "References identify retained posting snapshots for each computed metric. "
              "Descriptions are not included. Historical records may lack newer metric references.", ""]
    if brief.stats.evidence:
        posting_refs = {pid: f"P{i:03d}" for i, pid in enumerate(dict.fromkeys(
            pid for metric in brief.stats.evidence.values() for pid in metric.posting_ids), 1)}
        for key, metric in brief.stats.evidence.items():
            references = ", ".join(posting_refs[pid] for pid in metric.posting_ids)
            lines.append(f"- **{clean(key)}** ({metric.confidence} confidence; {metric.observations} observations): " +
                         (references if references else "No posting-level reference recorded.") )
        if posting_refs:
            lines += ["", "### Posting reference index", ""]
            lines += [f"- {ref}: {clean(pid)}" for pid, ref in posting_refs.items()]
    else:
        lines.append("Posting-level evidence references were not recorded in this historical brief.")
    lines += ["", "### Research details", "",
              f"Original request: {clean(brief.original_request or 'Unavailable')}.",
              f"Termination: {clean(brief.termination_reason or 'Not recorded')}."]
    lines += [f"- {clean(note)}" for note in brief.run_notes]
    return "\n".join(lines) + "\n"


def render_json(brief: MarketBrief) -> str:
    return json.dumps(brief.model_dump(mode="json"), indent=2)
