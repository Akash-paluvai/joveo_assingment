"""Recruitment intelligence workspace backed by the existing graph and Neon."""

import json
import altair as alt
import os
from time import monotonic, perf_counter
from uuid import uuid4

import psycopg
import streamlit as st
from langgraph.types import Command

from scout import db
from scout.analytics import comparable_salary
from scout.jobs import credential_status, jsearch_account_quota, search_jobs
from scout.report import render_markdown
from scout.runtime import make_graph
from scout.schemas import MarketBrief, Posting, PostingExtraction

VIEWS = ("Research workspace", "Market intelligence", "Evidence explorer", "Research history")


def event_summary(node, delta, progress):
    """Describe graph events using only their emitted state changes."""
    if node == "intake_parse":
        request = delta.get("request") or {}
        return f"Intent: {request.get('role', 'clarification needed')} · {request.get('location', 'location pending')}"
    if node in {"plan_search", "apply_plan_edit"}:
        plan = delta.get("plan") or {}
        progress["minimum"] = plan.get("minimum_relevant", 80)
        progress["preferred"] = plan.get("target_relevant", 200)
        return f"{'Approved' if node == 'apply_plan_edit' else 'Proposed'} plan: {plan.get('primary_title', 'role')} · {plan.get('location', 'location')} · {plan.get('days', '?')} days"
    if node == "collect_artifacts" and delta.get("query_history"):
        query = delta["query_history"][-1]
        same_step = [item for item in delta["query_history"]
                     if item["query_id"] == query["query_id"] and item["page"] == query["page"]]
        detail = "; ".join(f"{item.get('provider', 'adzuna')}: {item.get('fetched', 0)} fetched ({item['status']})"
                           for item in same_step)
        return f"Query {query['query_id']}, page {query['page']}: {detail}"
    if node == "normalize_dedupe":
        return f"New unique eligible postings: {len(delta.get('new_postings', []))}"
    if node == "analyse_batch":
        progress["batches"] = progress.get("batches", 0) + 1
        progress.setdefault("extractions", {}).update(delta.get("extractions") or {})
        return f"Extraction batch {progress['batches']}: {len(delta.get('extractions') or {})} postings"
    if node in {"page_search", "broaden_search"}:
        confirmed = sum(x.get("relevance") == "relevant" and x.get("status") == "ok"
                        for x in progress.get("extractions", {}).values())
        query = delta.get("active_query") or {}
        return f"Evidence check: {confirmed}/{progress.get('preferred', 200)} preferred relevant postings (minimum {progress.get('minimum', 80)}). {'Next page' if node == 'page_search' else 'Broaden title'}: {query.get('title', '?')}."
    if node == "compute_stats":
        d = (delta.get("stats") or {}).get("demand", {})
        relevant = d.get("relevant", 0)
        threshold = progress.get("preferred", 200)
        return (f"Evidence decision: {relevant}/{threshold} preferred relevant postings; proceeding with available sample. "
                f"Retrieved {d.get('retrieved', 0)}, unique {d.get('unique', 0)}, assessed {d.get('assessed', 0)} · "
                f"{d.get('irrelevant', 0)} irrelevant · {d.get('uncertain', 0)} uncertain · {d.get('failed', 0)} failed")
    if node == "render_brief":
        brief = delta.get("brief") or {}
        status = brief.get("status", "complete")
        reason = next((note for note in brief.get("run_notes", [])
                       if "failed" in note.lower() or "could not" in note.lower()), "")
        return f"Validated brief: {status}{f' · {reason}' if status != 'completed' and reason else ''}"
    return {"retrieval_llm": "Model selected the jobs tool", "validate_tool_calls": "Tool scope validated",
            "tools": "Jobs tool executed", "evaluate_evidence": "Evidence sufficiency evaluated"}.get(node)


def advance(value):
    graph, config = st.session_state.graph, st.session_state.config
    timeline = st.session_state.setdefault("timeline", [])
    progress_data = st.session_state.setdefault("progress_data", {})
    interruption = None
    with st.status("Research in progress", expanded=True) as status:
        for update in graph.stream(value, config, stream_mode="updates"):
            if "__interrupt__" in update:
                interruption = update["__interrupt__"]
                payload = interruption[0].value
                line = ("Clarification requested: " + "; ".join(payload["questions"])
                        if "questions" in payload else "Search plan approval requested")
                timeline.append(line)
                status.write(line)
                continue
            for node, delta in update.items():
                line = event_summary(node, delta or {}, progress_data)
                if line:
                    timeline.append(line)
                    status.write(line)
        status.update(label="Awaiting your input" if interruption else "Research finished", state="complete")
    result = dict(graph.get_state(config).values)
    if interruption:
        result["__interrupt__"] = interruption
    if "brief" in result:
        for key in ("messages", "postings", "new_postings", "batch"):
            result.pop(key, None)
        st.session_state.graph = None  # Release the in-memory checkpoint and raw tool artifacts.
    st.session_state.result = result
    st.session_state.pop("_summary_cache", None)


def resume_research(decision):
    try:
        if isinstance(decision, str):
            st.session_state.setdefault("timeline", []).append(f"Clarification answer: {decision}")
        advance(Command(resume=decision))
        if "brief" in st.session_state.result:
            st.session_state.active_source = "fresh"
            st.session_state.next_view = "Market intelligence"
        st.rerun()
    except (psycopg.Error, RuntimeError, ValueError) as exc:
        st.error(f"Could not resume research: {type(exc).__name__}.")


def show_timeline():
    if st.session_state.get("timeline"):
        with st.expander("Execution timeline"):
            for number, line in enumerate(st.session_state.timeline, 1):
                st.write(f"{number:02d}  {line}")


def evidence_button(metric, label):
    if st.button(label, key=f"evidence-{metric}"):
        st.session_state.evidence_focus = metric
        st.session_state.next_view = "Evidence explorer"
        st.rerun()


def show_report(brief_data, markdown, *, label, scope=None, original=None):
    brief = MarketBrief.model_validate(brief_data)
    stats = brief.stats
    d, c, skills = stats.demand, stats.compensation, stats.skills
    st.caption(label)
    st.write(f"**{brief.status.title()} research · {(brief.evidence_status or 'not recorded').title()} evidence**"
             + (f" · {brief.termination_reason.replace('_', ' ')}" if brief.termination_reason else ""))
    st.caption(f"Compensation evidence: {'30+ comparable observations' if c.usable >= 30 else f'{c.usable}/30 preferred comparable observations; limited coverage'}.")
    if scope:
        st.write(f"**Resolved scope:** {scope.get('primary_title', 'Role unavailable')} · "
                 f"{scope.get('location', 'Location unavailable')} · "
                 f"{scope.get('days', 'Date window unavailable')} days")
    if brief.status != "completed":
        st.warning(f"{brief.status.title()} result. Review run limitations before sharing.")
    st.subheader("Executive market summary")
    st.write(brief.summary)
    cols = st.columns(5)
    for col, name, value in zip(cols, ("Source records", "Relevant postings", "Hiring employers", "Salary median", "Classification"),
                                (d.retrieved, d.relevant, d.distinct_employers,
                                 f"{c.currency} {c.median:,.0f}" if c.median is not None else "Unavailable",
                                 f"{d.classification_coverage:.0%}" if d.classification_coverage is not None else "Unavailable")):
        col.metric(name, value)
    st.caption(f"Provider primary-query matches: {d.primary_query_count if d.primary_query_count is not None else 'unavailable'}; not a market census. Outlook: {stats.outlook_confidence} confidence; demand-side proxy only.")
    st.subheader("Demand and evidence")
    st.write(brief.demand.text)
    st.caption(f"{brief.demand.confidence} confidence · {brief.demand.supporting_count} assessed · classification coverage {f'{d.classification_coverage:.0%}' if d.classification_coverage is not None else 'unavailable'}")
    evidence_button("demand.relevant", "View demand evidence")
    left, right = st.columns(2)
    with left:
        st.bar_chart([{"Decision": name, "Postings": count} for name, count in
                      (("Relevant", d.relevant), ("Irrelevant", d.irrelevant), ("Uncertain", d.uncertain), ("Failed", d.failed))],
                     x="Decision", y="Postings", horizontal=True)
    with right:
        if d.recency:
            st.bar_chart([{"Posted": name, "Relevant postings": count} for name, count in d.recency.items()],
                         x="Posted", y="Relevant postings", horizontal=True)
            st.caption(f"{d.recency.get('0-7 days', 0)} of {d.relevant} relevant postings were dated within seven days; "
                       f"{d.missing_posted_dates} lack a posting date. View recency evidence in Evidence explorer.")
        else:
            st.info("Posting recency unavailable.")
    if d.top_employers:
        st.markdown("**Top observed hiring employers**")
        st.bar_chart([{"Employer": name, "Relevant postings": count} for name, count in d.top_employers],
                     x="Employer", y="Relevant postings", horizontal=True)
        st.dataframe([{"Employer": name, "Relevant postings": count,
                       "Share of identifiable relevant ads": (f"{d.top_employer_shares[name]:.0%}"
                                                           if name in d.top_employer_shares else "Unavailable")}
                      for name, count in d.top_employers], hide_index=True, width="stretch")
        st.caption((f"Top five account for {sum(d.top_employer_shares.values()):.1%} of employer-identifiable relevant postings; "
                    if len(d.top_employer_shares) == len(d.top_employers) else
                    "Employer shares were not recorded for this historical report; ") +
                   f"{d.distinct_employers} distinct named employers observed.")
        evidence_button("demand.distinct_employers", "View employer evidence")
    st.subheader("Compensation")
    st.metric("Comparable annual median", f"{c.currency} {c.median:,.0f}" if c.median is not None else "Unavailable")
    if c.usable >= 5 and c.p25 is not None and c.p75 is not None:
        st.write(f"Middle 50%: {c.currency} {c.p25:,.0f}–{c.p75:,.0f} per year.")
        values = [{"p25": c.p25, "median": c.median, "p75": c.p75, "label": "Comparable pay"}]
        range_bar = alt.Chart(alt.Data(values=values)).mark_bar(size=18, color="#316B89").encode(
            y=alt.Y("label:N", title=None), x=alt.X("p25:Q", title=f"Annual {c.currency}"),
            x2="p75:Q")
        median_tick = alt.Chart(alt.Data(values=values)).mark_tick(size=35, thickness=3,
            color="#C25B36").encode(y="label:N", x="median:Q")
        st.altair_chart(range_bar + median_tick, width="stretch")
    elif c.usable:
        st.caption("The observed pay sample is too small to establish a middle 50% band.")
    st.write(brief.compensation.text)
    evidence_button("compensation.median", "View salary evidence")
    if c.usable < 5 and "The band reflects only comparable" in brief.compensation.text:
        st.warning("This historical narrative predates the five-observation guard. The structured salary recommendation is unavailable.")
    st.caption(f"{brief.compensation.confidence} confidence · disclosed {c.disclosed}/{d.relevant} relevant postings · comparable {c.usable} · disclosure coverage {f'{c.disclosed_coverage:.0%}' if c.disclosed_coverage is not None else 'unavailable'}")
    st.dataframe([{"Evidence": "Disclosed", "Postings": c.disclosed},
                  {"Evidence": "Comparable", "Postings": c.usable},
                  {"Evidence": "No disclosed salary", "Postings": c.missing},
                  {"Evidence": "Predicted", "Postings": c.predicted}],
                 hide_index=True, width="stretch")
    if c.exclusions:
        st.caption("Excluded: " + ", ".join(f"{reason.replace('_', ' ')} ({count})" for reason, count in c.exclusions.items()))
    st.subheader("Skills in posting snippets")
    st.write(brief.skills.text)
    if skills.counts:
        st.bar_chart([{"Skill": name, "Posting count": count} for name, count in
                      list(skills.counts.items())[:10]], x="Skill", y="Posting count",
                     horizontal=True)
        st.dataframe([{"Skill": name, "Mentions": count,
                       "Share of analysed relevant": (f"{skills.percentages[name]:.0%}" if name in skills.percentages
                            else f"{count / skills.analysed_relevant:.0%}" if skills.analysed_relevant else "Unavailable"),
                       "Confidence": stats.evidence.get(f"skills.{name}", brief.skills).confidence}
                      for name, count in skills.counts.items()], hide_index=True, width="stretch")
    st.caption(f"{brief.skills.confidence} confidence · {skills.analysed_relevant} relevant snippets analysed. Snippet absence does not prove full-ad absence.")
    if skills.counts:
        evidence_button(f"skills.{next(iter(skills.counts))}", "View top skill evidence")
    st.subheader("Role positioning")
    if d.title_counts:
        st.dataframe([{"Advertised title": title, "Relevant postings": count,
                       "Observed share": (f"{d.title_shares[title]:.1%}" if title in d.title_shares
                                          else f"{count / d.relevant:.1%}" if d.relevant else "Unavailable")}
                      for title, count in list(d.title_counts.items())[:10]],
                     hide_index=True, width="stretch")
        evidence_button(f"demand.title.{next(iter(d.title_counts))}", "View title evidence")
    if d.seniority_counts:
        st.caption("Explicit title seniority: " + ", ".join(
            f"{name} {count}" for name, count in d.seniority_counts.items()) +
            ". Unlabeled titles are not assigned a level.")
    if d.source_contributions:
        st.subheader("Source coverage")
        st.write("Unique analysed vacancies by contributing provider:")
        st.dataframe([{"Provider": provider.title(), "Unique vacancies represented": count,
                       "Provider-reported total": d.provider_counts.get(provider)}
                      for provider, count in sorted(d.source_contributions.items())],
                     hide_index=True, width="stretch")
        st.caption(f"{d.cross_provider_overlap} exact destination overlaps merged. Provider totals are separate observations and are not added together.")
    st.subheader("Recommendations for the client")
    title_support = d.title_counts.get(brief.recommended_title or "")
    st.write(f"**Advertise:** {brief.recommended_title or 'No supported title'} · " +
             (f"{title_support} of {d.relevant} confirmed relevant postings used this exact title. "
              if title_support is not None else "Exact-title support was not recorded. ") +
             "Requested scope is retained when no compatible variant dominates.")
    st.write(f"**Lead the description with:** {', '.join(brief.recommended_jd_skills) or 'No supported skill list'} · observed in {skills.analysed_relevant} relevant snippets.")
    if d.top_employers:
        st.write("**Competitive positioning:** Monitor observed advertising activity from " +
                 ", ".join(name for name, _ in d.top_employers[:3]) +
                 ". Use the frequent title and competencies to clarify the role. Applicant response and time-to-hire are unmeasured.")
    band = brief.recommended_salary_band
    st.write(f"**Compensation:** {f'{c.currency} {band[0]:,.0f}–{band[1]:,.0f} per year' if band else 'No defensible salary band'} · {c.usable} comparable observation{'s' if c.usable != 1 else ''}.")
    st.write(f"**Outlook:** {brief.outlook.value} ({stats.outlook_confidence} confidence). {brief.outlook_reason} Candidate supply was not measured.")
    st.subheader("Research evidence and coverage")
    st.caption(f"Retrieved {d.retrieved} source records · {d.duplicates} duplicates · {d.excluded_by_cap} beyond cap · {d.unique} unique vacancies · "
               f"{d.filtered} filtered · {d.assessed} assessed · {d.failed} failed analysis.")
    st.caption(f"Classification: {d.relevant} relevant · {d.irrelevant} irrelevant · {d.uncertain} uncertain. "
               "Select a supporting metric in Evidence explorer to inspect permitted posting references.")
    with st.expander("Research details"):
        for note in brief.run_notes:
            st.write(f"• {note}")
    with st.expander("Full Markdown brief"):
        st.markdown(markdown)
    if original:
        st.caption("Updated presentation from saved statistics. The original research record is unchanged.")
    st.download_button("Download JSON", json.dumps(brief.model_dump(mode="json"), indent=2),
                       file_name="talent-market-brief.json", mime="application/json")
    st.download_button("Download Markdown", markdown, file_name="talent-market-brief.md", mime="text/markdown")
    if original:
        with st.expander("Original historical report and exports"):
            st.caption("As originally saved in Neon; may use an earlier report format.")
            st.download_button("Download original JSON", json.dumps(original["brief"], indent=2),
                               file_name="talent-market-brief-original.json", mime="application/json")
            st.download_button("Download original Markdown", original["markdown"],
                               file_name="talent-market-brief-original.md", mime="text/markdown")


def research_workspace(used):
    st.header("Research workspace")
    st.write("Describe the role and location. Review the plan before retrieval if you need to adjust its scope.")
    with st.form("new_research"):
        request = st.text_area("Hiring request", placeholder="Data Analyst in Bangalore, India")
        with st.expander("Optional scope details"):
            seniority = st.text_input("Seniority", placeholder="Senior, junior, or leave open")
            work_mode = st.selectbox("Work mode", ("Any", "Remote", "On-site", "Hybrid"))
            currency = st.text_input("Preferred currency", placeholder="Market-local by default")
        approve = st.checkbox("Review search plan before retrieval")
        submitted = st.form_submit_button("Start fresh research", type="primary")
    if submitted:
        if not request.strip():
            st.error("Enter a role and location.")
        elif not all(credential_status()[name] for name in ("DATABASE_URL", "GOOGLE_API_KEY")):
            st.error("Configure Neon and Gemini credentials in .env.")
        elif not (credential_status().get("JSEARCH_API_KEY") or
                  (credential_status().get("ADZUNA_APP_ID") and credential_status().get("ADZUNA_APP_KEY")
                   and used < db.TOTAL_TEST_CALLS - db.INTERVIEW_RESERVE)):
            st.error("No job provider has available configured access.")
        else:
            details = [f"Seniority: {seniority.strip()}" if seniority.strip() else "",
                       f"Work mode: {work_mode}" if work_mode != "Any" else "",
                       f"Preferred currency: {currency.strip()}" if currency.strip() else ""]
            full_request = ". ".join([request.strip()] + [x for x in details if x])
            run_id = uuid4().hex
            try:
                db.start_run(run_id, full_request, "live multi-provider")
                def search(country, title, location, *, days, page):
                    return search_jobs(country, title, location, days=days, page=page, kind="run", run_id=run_id)
                st.session_state.graph = make_graph(run_id, search=search, source_label="live multi-provider",
                                                    enable_expansion=True, approve_plan=approve)
                st.session_state.config = {"configurable": {"thread_id": run_id},
                                           "recursion_limit": 600, "max_concurrency": 2}
                st.session_state.active_run_id = run_id
                st.session_state.active_source = "fresh"
                st.session_state.timeline = []
                st.session_state.progress_data = {}
                advance({"raw_request": full_request})
                if "brief" in st.session_state.result:
                    st.session_state.next_view = "Market intelligence"
                st.rerun()
            except (psycopg.Error, RuntimeError, ValueError) as exc:
                st.error(f"Research stopped: {type(exc).__name__}. Check history.")
    result = st.session_state.get("result")
    if result and "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        if "questions" in payload:
            st.subheader("Clarification needed")
            with st.form("clarify"):
                for question in payload["questions"]:
                    st.write(question)
                answer = st.text_area("Your answer")
                submitted_answer = st.form_submit_button("Continue research")
            if submitted_answer and answer.strip():
                resume_research(answer.strip())
        else:
            plan = payload["plan"]
            st.subheader("Review search plan")
            st.caption("Only scope fields can be edited; variants and evidence targets are read-only.")
            st.write(f"Title variants: {', '.join(plan.get('variants', [])) or 'None'}")
            st.write(f"Preferred relevant postings: {plan.get('target_relevant', 200)} · minimum: {plan.get('minimum_relevant', 80)} · maximum unique analysed: 400")
            cap = min(5, int(os.getenv("SCOUT_RUN_ATTEMPT_LIMIT", "5")))
            st.caption(f"Adzuna: up to {cap} attempts in this run; JSearch: cursor pages within its separate local quota. Every request is accounted before HTTP.")
            for error in payload.get("errors", []):
                st.error(error)
            with st.form("plan_review"):
                title = st.text_input("Search title", value=plan["primary_title"])
                location = st.text_input("Search location", value=plan["location"])
                country = st.selectbox("Country", ("in", "us"), index=("in", "us").index(plan["country"]))
                max_days = st.number_input("Maximum date window (days)", 1, 60, int(plan["max_days"]))
                days = st.number_input("Initial date window (days)", 1, 60, int(plan["days"]))
                apply = st.form_submit_button("Approve search plan", type="primary")
                cancel = st.form_submit_button("Cancel research")
            if apply or cancel:
                proposed = {"primary_title": title, "location": location, "country": country,
                            "days": int(days), "max_days": int(max_days)}
                edits = {key: value for key, value in proposed.items() if value != plan[key]}
                resume_research({"cancel": True} if cancel else edits or {"approve": True})
    elif result and "brief" in result:
        if result["brief"]["status"] == "completed":
            st.success("Research completed. Open Market intelligence for the validated brief.")
        else:
            st.warning("Research ended with limited or failed evidence. Open Market intelligence for the validated brief and limitations.")
    elif result:
        st.info(f"Outcome: {result.get('status', 'unknown')}. " + " ".join(result.get("errors", [])))
    show_timeline()


def active_report():
    if st.session_state.get("active_source") == "historical" and st.session_state.get("historical"):
        saved = st.session_state.historical
        original = MarketBrief.model_validate(saved["brief"])
        brief = MarketBrief.model_validate({**original.model_dump(mode="json"),
            "original_request": original.original_request or saved.get("raw_request"),
            "resolved_scope": original.resolved_scope or saved.get("plan") or {},
            "retrieved_at": original.retrieved_at or saved.get("last_retrieved")})
        return brief.model_dump(mode="json"), render_markdown(
            brief, source_mode=saved.get("report_source"), recorded_at=saved.get("recorded_at")), (
            f"Historical snapshot · {saved['recorded_at'].isoformat()} · "
            f"{saved['report_source']} · updated presentation, no fresh provider or model calls")
    result = st.session_state.get("result") or {}
    if "brief" in result:
        brief = MarketBrief.model_validate(result["brief"])
        return brief.model_dump(mode="json"), render_markdown(brief), "Fresh research · live providers"
    return None


def evidence_explorer():
    st.header("Evidence explorer")
    run_id, report = st.session_state.get("active_run_id"), active_report()
    if not run_id or not report:
        st.info("Open a saved report to inspect its supporting evidence.")
        return
    brief = MarketBrief.model_validate(report[0])
    try:
        records, queries = db.get_run_evidence(run_id), db.get_run_queries(run_id)
    except psycopg.Error:
        st.error("Could not load retained evidence from Neon.")
        return
    st.caption("Retained posting fields, source references and extracted decisions only. Raw descriptions are unavailable.")
    options = ["All postings"] + list(brief.stats.evidence)
    focus = st.session_state.pop("evidence_focus", "All postings")
    selected = st.selectbox("Insight evidence", options,
                            index=options.index(focus) if focus in options else 0)
    ids = set(brief.stats.evidence[selected].posting_ids) if selected != "All postings" else None
    if ids is not None:
        metric = brief.stats.evidence[selected]
        st.caption(f"{metric.confidence} confidence · {metric.observations} observations · {len(ids)} supporting IDs")
    employers = sorted({row["snapshot"].get("employer") for row in records if row["snapshot"].get("employer")})
    skills = sorted({skill for row in records for skill in (row.get("extraction") or {}).get("skills", [])})
    providers = sorted({ref.get("provider") for row in records for ref in
                        row["snapshot"].get("source_refs", []) if ref.get("provider")})
    a, b, c, dcol = st.columns(4)
    employer = a.selectbox("Employer", ["All"] + employers)
    skill = b.selectbox("Skill", ["All"] + skills)
    relevance = c.selectbox("Relevance", ["All", "relevant", "irrelevant", "uncertain", "failed"])
    provider = dcol.selectbox("Provider", ["All"] + providers)
    visible = []
    for row in records:
        snap, extraction = row["snapshot"], row.get("extraction") or {}
        try:
            annual, exclusion, adjusted = comparable_salary(
                Posting.model_validate(snap),
                PostingExtraction.model_validate(extraction) if extraction else None,
                brief.stats.compensation.currency or "")
        except ValueError:
            annual, exclusion, adjusted = None, "invalid_stored_evidence", None
        decision = "failed" if extraction.get("status") == "failed" else extraction.get("relevance", "unanalysed")
        if (ids is not None and row["posting_id"] not in ids or
            employer != "All" and snap.get("employer") != employer or
            skill != "All" and skill not in extraction.get("skills", []) or
            relevance != "All" and decision != relevance or
            provider != "All" and provider not in {ref.get("provider") for ref in
                                                   snap.get("source_refs", [])}):
            continue
        visible.append({"Posting ID": row["posting_id"], "Title": snap.get("title"),
                        "Employer": snap.get("employer"), "Location": snap.get("location"),
                        "Posted": snap.get("posted_at"), "Decision": decision,
                        "Sources": ", ".join(sorted({ref.get("provider", "") for ref in snap.get("source_refs", [])})),
                        "Salary source": ", ".join(sorted({obs.get("provenance", "") for obs in
                                                           snap.get("compensation_observations", [])})),
                        "Salary range": (f"{snap.get('currency') or ''} {snap['salary_min']:,.0f}–{snap['salary_max']:,.0f} "
                                         f"per {snap.get('pay_period') or 'unknown period'}" if
                                         snap.get("salary_min") is not None and snap.get("salary_max") is not None
                                         else "Unavailable"),
                        "Pay period evidence": snap.get("period_source"),
                        "Comparable annual midpoint": (f"{adjusted.currency} {annual:,.0f}"
                                                      if annual is not None and adjusted else "Unavailable"),
                        "Salary exclusion": exclusion or "Comparable",
                        "Skills": ", ".join(extraction.get("skills", [])), "Reason": extraction.get("reason", "")})
    st.caption(f"Showing {len(visible)} of {len(records)} retained unique postings.")
    st.dataframe(visible, hide_index=True, width="stretch")
    attributions = {ref.get("attribution_text", ""): ref.get("attribution_link", "")
                    for row in records for ref in row["snapshot"].get("source_refs", [])
                    if ref.get("attribution_text")}
    for credit, link in attributions.items():
        st.caption(f"Source credit: {credit} {link}")
    with st.expander("Retrieval pages"):
        st.dataframe([{"Query": q["query_id"], "Provider": q["query"].get("provider", "adzuna"),
                       "Page": q["page"], "Title": q["query"].get("title"),
                       "Provider matches": q["provider_count"], "Fetched": q["fetched"],
                       "Status": q["status"], "Retrieved": q["retrieved_at"]} for q in queries],
                     hide_index=True, width="stretch")


def research_history(history):
    st.header("Research history")
    st.caption("Saved snapshots describe original retrieval scope and date, not current market conditions.")
    term = st.text_input("Search previous requests", placeholder="Role, location or request")
    include_synthetic = st.checkbox("Show synthetic test records", value=False)
    found = [row for row in history if term.casefold() in row["raw_request"].casefold()
             and (include_synthetic or "synthetic" not in row["source_mode"].lower())]
    if not found:
        st.info("No matching research runs.")
        return
    st.dataframe([{"Request": row["raw_request"], "Role": (row["plan"] or {}).get("primary_title"),
                   "Location": (row["plan"] or {}).get("location"),
                   "Retrieved": row.get("last_retrieved") or row["created_at"],
                   "Status": row["status"], "Evidence": row.get("evidence_status"),
                   "Relevant": row["relevant"], "Outlook": row["outlook"],
                   "Providers": ", ".join((row.get("providers") or {}).keys()),
                   "Source": row["source_mode"]} for row in found], hide_index=True, width="stretch")
    choices = {f"{row['raw_request']} · {row['status']} · {row['created_at']:%Y-%m-%d} ({row['run_id'][:8]})": row["run_id"]
               for row in found}
    selected = st.selectbox("Saved run", list(choices))
    if st.button("Load historical report"):
        try:
            saved = db.get_previous_report(choices[selected])
        except psycopg.Error:
            st.error("Could not load the saved report.")
        else:
            if saved:
                st.session_state.historical = saved
                st.session_state.active_run_id = choices[selected]
                st.session_state.active_source = "historical"
                st.session_state.next_view = "Market intelligence"
                st.rerun()
            else:
                st.info("This run has no saved report yet.")


def main():
    st.set_page_config(page_title="Talent Scout | Recruitment Intelligence", layout="wide")
    st.markdown("""<style>
      .block-container {max-width: 1240px; padding-top: 2.2rem; padding-bottom: 4rem;}
      h1 {font-size: 2.4rem !important; letter-spacing: -.035em;}
      h2, h3 {letter-spacing: -.02em;}
      [data-testid="stMetric"] {border-top: 2px solid #D8E5E8; padding-top: .8rem;}
      [data-testid="stSidebar"] {border-right: 1px solid #DFE7EA;}
      [data-testid="stCaptionContainer"] {color: #536876;}
    </style>""", unsafe_allow_html=True)
    if "next_view" in st.session_state:
        st.session_state.navigation = st.session_state.pop("next_view")
    try:
        if not st.session_state.get("db_initialized"):
            db.initialize()
            st.session_state.db_initialized = True
        cached = st.session_state.get("_summary_cache")
        if cached and monotonic() - cached[0] < 15:
            used, history, provider_usage = cached[1:]
        else:
            used, history = db.attempts_used(), db.list_research_history()
            provider_usage = db.provider_usage() if credential_status().get("JSEARCH_API_KEY") else {}
            st.session_state._summary_cache = (monotonic(), used, history, provider_usage)
    except (psycopg.Error, RuntimeError):
        st.error("Neon is unavailable. No provider request was made.")
        st.stop()
    with st.sidebar:
        st.markdown("### TALENT SCOUT")
        st.caption("Recruitment intelligence workspace")
        view = st.radio("Navigate", VIEWS, key="navigation")
        st.divider()
        st.metric("Adzuna calls remaining", max(0, db.TOTAL_TEST_CALLS - used))
        st.caption(f"{max(0, db.TOTAL_TEST_CALLS - db.INTERVIEW_RESERVE - used)} development · "
                   f"{db.INTERVIEW_RESERVE} protected for interview")
        if credential_status().get("JSEARCH_API_KEY"):
            jsearch_calls = provider_usage.get("jsearch:direct", {}).get("attempts", 0)
            st.metric("JSearch Direct local budget", max(0, 100 - jsearch_calls))
            st.caption(f"{jsearch_calls} requests reserved this UTC month; account plan may differ.")
            if st.button("Refresh JSearch account quota"):
                try:
                    st.session_state.jsearch_quota = jsearch_account_quota()
                    st.session_state.pop("_summary_cache", None)
                except (psycopg.Error, RuntimeError, ValueError):
                    st.warning("Account quota is temporarily unavailable.")
            account = st.session_state.get("jsearch_quota")
            if account:
                for item in account["quotas"]:
                    st.caption(f"{account['plan']} account: {item['remaining']} {item['name'].lower()} remain; resets {item['reset_at']}.")
        if credential_status().get("HEADCOUNTLABS_API_KEY"):
            headcount_records = provider_usage.get("headcountlabs:direct", {}).get("reserved_records", 0)
            st.metric("Headcount local record budget", max(0, 1000 - headcount_records))
            st.caption("Job search disabled by default after live timeouts and HTTP 503.")
    st.title("Talent Scout")
    st.caption("Evidence-backed market research for customer success decisions")
    if view == "Research workspace":
        research_workspace(used)
    elif view == "Market intelligence":
        st.header("Market intelligence")
        report = active_report()
        if report:
            render_started = perf_counter()
            run_id = st.session_state.get("active_run_id")
            scope = next((row["plan"] for row in history if row["run_id"] == run_id), None)
            if st.session_state.get("active_source") == "fresh":
                scope = (st.session_state.get("result") or {}).get("plan") or scope
            original = (st.session_state.get("historical") if
                        st.session_state.get("active_source") == "historical" else None)
            show_report(*report[:2], label=report[2], scope=scope, original=original)
            show_timeline()
            if st.session_state.get("active_source") == "fresh":
                timings = (st.session_state.get("result") or {}).get("timings", {})
                with st.expander("Measured execution timings"):
                    for stage, seconds in timings.items():
                        st.write(f"{stage.replace('_', ' ').title()}: {seconds:.2f} s")
                    st.caption(f"UI server render: {perf_counter() - render_started:.2f} s. Provider and parallel worker sums can overlap wall time.")
        else:
            st.info("Complete research or open a saved report to view market intelligence.")
    elif view == "Evidence explorer":
        evidence_explorer()
    else:
        research_history(history)


if __name__ == "__main__":
    main()
