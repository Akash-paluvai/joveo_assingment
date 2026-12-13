"""Bound Adzuna tool and artifact transfer helpers."""

from __future__ import annotations

import os
from typing import Callable
from time import perf_counter

from langchain_core.tools import tool

from .jobs import search_jobs, search_headcount, search_jsearch


def make_jobs_tool(search: Callable = search_jobs):
    @tool(response_format="content_and_artifact")
    def adzuna_jobs(country: str, title: str, location: str, days: int = 30, page: int = 1) -> tuple[str, dict]:
        """Search real Adzuna job advertisements for an authorized role and location."""
        started = perf_counter()
        data = search(country, title, location, days=days, page=page)
        artifact = {"count": data.get("count"), "results": data["results"],
                    "elapsed_seconds": perf_counter() - started,
                    "country": country, "title": title, "location": location,
                    "days": days, "page": page}
        content = (f"Adzuna query returned count={data.get('count')}, "
                   f"fetched={len(data['results'])}, page={page}.")
        return content, artifact

    return adzuna_jobs


def make_provider_tools(search: Callable = search_jobs, *, run_id: str | None = None,
                        headcount_enabled: bool = False):
    """Model-bound calls; each returns a compact summary plus an in-memory artifact."""
    adzuna = make_jobs_tool(search)

    @tool(response_format="content_and_artifact")
    def jsearch_jobs(country: str, title: str, location: str, days: int = 30,
                     page: int = 1, cursor: str = "") -> tuple[str, dict]:
        """Search current JSearch Direct postings for an approved hiring scope."""
        started = perf_counter()
        data = search_jsearch(country, title, location, days=days,
                              cursor=cursor or None, run_id=run_id)
        envelope = data["data"]
        rows = envelope["jobs"] if isinstance(envelope, dict) else envelope
        next_cursor = envelope.get("cursor") if isinstance(envelope, dict) else None
        artifact = {"provider": "jsearch", "count": None, "results": rows,
                    "elapsed_seconds": perf_counter() - started,
                    "cursor": next_cursor, "country": country, "title": title,
                    "location": location, "days": days, "page": page}
        return f"JSearch fetched={len(rows)}, page={page}; total unavailable.", artifact

    tools = [jsearch_jobs] if os.getenv("SCOUT_DISABLE_ADZUNA") == "1" else [adzuna, jsearch_jobs]
    if headcount_enabled:
        @tool(response_format="content_and_artifact")
        def headcount_jobs(country: str, title: str, location: str, days: int = 30,
                           page: int = 1, cursor: str = "") -> tuple[str, dict]:
            """Search Headcount Labs combined jobs for an approved hiring scope."""
            started = perf_counter()
            data = search_headcount(country, title, location, days=days,
                                    cursor=cursor or None, run_id=run_id)
            artifact = {"provider": "headcountlabs", "count": None,
                        "elapsed_seconds": perf_counter() - started,
                        "results": data["data"], "cursor": data.get("next_cursor"),
                        "country": country, "title": title, "location": location,
                        "days": days, "page": page}
            return f"Headcount Labs fetched={len(data['data'])}, page={page}; total requires a separate count request.", artifact
        tools.append(headcount_jobs)
    return tools
