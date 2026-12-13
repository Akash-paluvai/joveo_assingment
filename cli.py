"""Explicit live or private replay execution; import and startup make no job calls."""

import argparse
import json
import os
from pathlib import Path
from uuid import uuid4

import psycopg
from dotenv import load_dotenv
from langgraph.types import Command

from scout import db
from scout.jobs import credential_status, replay_jobs, replay_queries, search_jobs
from scout.report import render_json, render_markdown
from scout.runtime import make_graph
from scout.schemas import MarketBrief


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("request", nargs="?", help="Natural-language hiring request")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--live", action="store_true", help="Run enabled live providers within local quotas")
    source.add_argument("--replay", type=Path, help="Private saved Adzuna response JSON")
    source.add_argument("--history", help="Show a stored historical report by run ID; no provider calls")
    source.add_argument("--list-history", action="store_true", help="List previous research runs")
    parser.add_argument("--approve-plan", action="store_true", help="Pause for a structured plan approval/edit")
    parser.add_argument("--replay-expansion", action="store_true", help="Replay saved expansion queries too")
    parser.add_argument("--no-expansion", action="store_true", help="Limit an explicit live check to its first retrieval step")
    args = parser.parse_args()
    load_dotenv(Path(__file__).resolve().parent / ".env")
    if args.replay_expansion and not args.replay:
        parser.error("--replay-expansion requires --replay")
    if args.replay and os.getenv("ADZUNA_RAW_REPLAY_APPROVED") != "1":
        parser.error("raw response replay is disabled until Adzuna storage/replay permission is confirmed")
    if not (args.history or args.list_history) and not args.request:
        parser.error("a hiring request is required for live or replay mode")
    try:
        db.initialize()
    except psycopg.Error:
        raise SystemExit("Neon database unavailable; no provider request was made") from None
    if args.list_history:
        for item in db.list_previous_runs():
            print(item["run_id"], item["status"], item["source_mode"], item["raw_request"])
        return
    if args.history:
        previous = db.get_previous_report(args.history)
        if previous is None:
            raise SystemExit("No stored report found for that run ID")
        print(f"Historical research from {previous['recorded_at'].isoformat()} "
              f"(source: {previous['report_source']}; no fresh API calls)")
        print(previous["markdown"])
        return
    status = credential_status()
    if not status["GOOGLE_API_KEY"] or (args.live and not (status["JSEARCH_API_KEY"] or
        (status["ADZUNA_APP_ID"] and status["ADZUNA_APP_KEY"]))):
        raise SystemExit("Configure required keys in .env before this explicit run")
    run_id = uuid4().hex
    try:
        db.start_run(run_id, args.request, "live multi-provider" if args.live else "private replay")
    except psycopg.Error:
        raise SystemExit("Could not persist the research run; no provider request was made") from None
    replay_titles = ([item["title"] for item, _ in replay_queries(args.replay)[1:]
                      if item["days"] == 30] if args.replay and args.replay_expansion else [])
    if args.live:
        def search(country, title, location, *, days, page):
            return search_jobs(country, title, location, days=days, page=page,
                               kind="run", run_id=run_id)
    else:
        def search(country, title, location, *, days, page):
            return replay_jobs(args.replay, country, title, location, days=days, page=page)
    graph = make_graph(run_id, search=search,
                       source_label="live multi-provider" if args.live else "private replay",
                       enable_expansion=(args.live and not args.no_expansion) or args.replay_expansion,
                       approve_plan=args.approve_plan, replay_titles=replay_titles)
    config = {"configurable": {"thread_id": run_id}, "recursion_limit": 600,
              "max_concurrency": 2}
    state = graph.invoke({"raw_request": args.request}, config)
    while "__interrupt__" in state:
        payload = state["__interrupt__"][0].value
        if "questions" in payload:
            for question in payload["questions"]:
                print(question)
            answer = input("Answer: ")
        else:
            print("Proposed plan:", json.dumps(payload["plan"], indent=2))
            if payload["errors"]:
                print("Validation errors:", payload["errors"])
            raw = input("Plan edit JSON (Enter approves): ").strip()
            try:
                answer = json.loads(raw) if raw else {"approve": True}
            except json.JSONDecodeError:
                answer = raw
        state = graph.invoke(Command(resume=answer), config)
    if "brief" not in state:
        print("Outcome:", state.get("status"), state.get("errors", []))
        return
    brief = MarketBrief.model_validate(state["brief"])
    directory = Path("samples/live") / run_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "brief.json").write_text(render_json(brief), encoding="utf-8")
    (directory / "brief.md").write_text(render_markdown(brief), encoding="utf-8")
    print("Source:", "live" if args.live else "private replay")
    print("Outcome:", state["status"])
    print("Relevant / assessed:", brief.stats.demand.relevant, "/", brief.stats.demand.assessed)
    print("Stage timings (seconds):", {key: round(value, 2) for key, value in state.get("timings", {}).items()})
    print("Saved:", directory.resolve())


if __name__ == "__main__":
    main()
