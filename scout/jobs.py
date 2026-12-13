"""Small Adzuna adapter and a conservative, persistent request ledger."""

from __future__ import annotations

import json
import os
import re
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from typing import Any

import httpx
import psycopg
from dotenv import load_dotenv

from . import db
from .analytics import LOCAL_CURRENCY
from .schemas import Posting

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / ".private"
COUNTRIES = {"in", "us"}


def credential_status() -> dict[str, bool]:
    load_dotenv(ROOT / ".env")
    return {name: bool(os.getenv(name)) for name in
            ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GOOGLE_API_KEY", "DATABASE_URL",
             "HEADCOUNTLABS_API_KEY", "JSEARCH_API_KEY", "RAPIDAPI_KEY", "RAPIDAPI_HOST")}


def attempts_used() -> int:
    return db.attempts_used()


def _mark_attempt(attempt_id: int, status: str) -> None:
    try:
        db.mark_api_attempt(attempt_id, status)
    except psycopg.Error:
        warnings.warn("Could not update Adzuna attempt status; quota remains reserved", stacklevel=2)


def search_jobs(
    country: str, title: str, location: str, *, page: int = 1,
    days: int = 30, results_per_page: int = 50, kind: str = "run",
    client: httpx.Client | None = None, run_id: str | None = None,
) -> dict[str, Any]:
    if country not in COUNTRIES or not title.strip() or not location.strip():
        raise ValueError("Unsupported country or empty title/location")
    if not 1 <= page <= 5 or not 1 <= results_per_page <= 50 or not 1 <= days <= 60:
        raise ValueError("Search parameters exceed configured limits")
    status = credential_status()
    if not status["ADZUNA_APP_ID"] or not status["ADZUNA_APP_KEY"]:
        raise RuntimeError("Configure ADZUNA_APP_ID and ADZUNA_APP_KEY in .env")
    params = {
        "app_id": os.environ["ADZUNA_APP_ID"],
        "app_key": os.environ["ADZUNA_APP_KEY"],
        "results_per_page": results_per_page,
        "what": title,
        "where": location,
        "max_days_old": days,
        "content-type": "application/json",
    }
    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
    for retry in range(2):
        try:
            attempt_number = db.reserve_api_attempt(kind, run_id, {
                "country": country, "title": title, "location": location,
                "days": days, "page": page, "results_per_page": results_per_page,
            })
        except psycopg.Error:
            raise RuntimeError("Neon quota ledger unavailable; no Adzuna request sent") from None
        try:
            if client is None:
                with httpx.Client(timeout=15) as owned:
                    response = owned.get(url, params=params)
            else:
                response = client.get(url, params=params)
        except httpx.RequestError:
            _mark_attempt(attempt_number, "transport_error")
            if retry == 0:
                time.sleep(.25)
                continue
            raise RuntimeError("Adzuna transport failure; attempts counted") from None
        code = response.status_code
        _mark_attempt(attempt_number, f"http_{code}")
        if code == 200:
            break
        if retry == 0 and code in {429, 500, 502, 503, 504}:
            delay = .25
            if code == 429:
                try:
                    delay = float(response.headers.get("Retry-After", ".25"))
                except ValueError:
                    delay = 3
            if 0 <= delay <= 2:
                time.sleep(delay)
                continue
        raise RuntimeError(f"Adzuna HTTP {code}; attempts counted")
    data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError("Unexpected Adzuna response shape")
    return data


def replay_jobs(path: Path, country: str, title: str, location: str, *,
                days: int, page: int) -> dict[str, Any]:
    """Explicit local replay for development; never contacts the provider."""
    files = replay_queries(path)
    expected = {"country": country, "title": title, "location": location,
                "days": days, "page": page, "source": "live Adzuna"}
    for metadata, response_path in files:
        if metadata == expected:
            data = json.loads(response_path.read_text(encoding="utf-8"))
            break
    else:
        raise RuntimeError("Replay query does not match any saved live request in this run")
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError("Invalid replay file")
    return data


def replay_queries(path: Path) -> list[tuple[dict[str, Any], Path]]:
    """Read only this run's private metadata and paired response paths."""
    path = path.resolve()
    match = re.fullmatch(r"response_([A-Za-z0-9]+)_\d+\.json", path.name)
    if not path.is_relative_to(PRIVATE.resolve()) or not match:
        raise ValueError("Replay file must be in the private response directory")
    result = []
    for meta_path in sorted(path.parent.glob(f"query_{match.group(1)}_*.json"),
                            key=lambda p: int(p.stem.rsplit("_", 1)[-1])):
        response_path = meta_path.with_name(meta_path.name.replace("query_", "response_"))
        if response_path.exists():
            result.append((json.loads(meta_path.read_text(encoding="utf-8")), response_path))
    return result


def inspect_response(data: dict[str, Any]) -> dict[str, Any]:
    """Only safe shape and field summaries, never descriptions or credential-bearing URLs."""
    records = data["results"]
    all_keys = sorted({key for row in records for key in row})
    flag_values = sorted({str(row.get("salary_is_predicted")) for row in records})
    salaries = [row for row in records if row.get("salary_min") is not None or row.get("salary_max") is not None]
    return {
        "source": "live Adzuna response",
        "count": data.get("count"),
        "fetched": len(records),
        "top_level_fields": sorted(data),
        "posting_fields": all_keys,
        "id_count": sum(row.get("id") is not None for row in records),
        "employer_count": sum(bool((row.get("company") or {}).get("display_name")) for row in records),
        "location_count": sum(bool((row.get("location") or {}).get("display_name")) for row in records),
        "date_count": sum(bool(row.get("created")) for row in records),
        "url_count": sum(bool(row.get("redirect_url")) for row in records),
        "snippet_count": sum(bool(row.get("description")) for row in records),
        "salary_bounds_count": len(salaries),
        "prediction_flag_values": flag_values,
        "salary_period_fields": sorted({key for row in salaries for key in row if "period" in key.lower()}),
        "salary_currency_fields": sorted({key for row in salaries for key in row if "currency" in key.lower()}),
        "contract_types": sorted({str(row.get("contract_type")) for row in records}),
        "contract_times": sorted({str(row.get("contract_time")) for row in records}),
        "description_lengths": [len(str(row.get("description") or "")) for row in records],
    }


def normalize_results(data: dict[str, Any], query_id: str, country: str) -> dict[str, Posting]:
    """Use documented local currency; leave undocumented pay period unknown."""
    now = datetime.now(timezone.utc)
    result: dict[str, Posting] = {}
    for row in data["results"]:
        pid = str(row.get("id") or "").strip()
        if not pid or pid in result:
            continue
        result[pid] = Posting(
            id=pid, provider="adzuna", provider_job_id=pid,
            canonical_vacancy_id=f"adzuna:{pid}",
            source_refs=[{"provider": "adzuna", "job_id": pid}],
            title=str(row.get("title") or ""),
            employer=(row.get("company") or {}).get("display_name"),
            location=(row.get("location") or {}).get("display_name"),
            description=row.get("description"), posted_at=row.get("created"),
            retrieved_at=now, url=row.get("redirect_url"), query_id=query_id,
            salary_min=row.get("salary_min"), salary_max=row.get("salary_max"),
            currency=LOCAL_CURRENCY[country],
            salary_is_predicted=row.get("salary_is_predicted"),
            contract_type=row.get("contract_type"), contract_time=row.get("contract_time"),
        )
    return result


def canonical_url(url: str | None) -> str | None:
    """Only an exact destination path establishes cross-provider identity."""
    if not url:
        return None
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    query = urlencode(sorted((key, value) for key, value in parse_qsl(parsed.query)
                             if not (key.lower().startswith("utm_") or key.lower() in {"ref", "source"})))
    return urlunsplit(("https", parsed.hostname.lower(), parsed.path.rstrip("/") or "/", query, ""))


def _provider_get(provider: str, url: str, headers: dict, params: dict, *,
                  run_id: str | None, client: httpx.Client | None,
                  access_plan: str = "direct", limit: int = 10) -> dict:
    reservation = dict(monthly_record_cap=1000, reserved_records=limit) if provider == "headcountlabs" else dict(monthly_request_cap=100)
    try:
        attempt = db.reserve_provider_attempt(provider, access_plan, run_id,
            {k: v for k, v in params.items() if k not in {"cursor", "app_id", "app_key"}}, **reservation)
    except psycopg.Error:
        raise RuntimeError(f"Neon quota ledger unavailable; no {provider} request sent") from None
    try:
        if client is None:
            with httpx.Client(timeout=60) as owned:
                response = owned.get(url, headers=headers, params=params)
        else:
            response = client.get(url, headers=headers, params=params)
    except httpx.RequestError:
        _mark_attempt(attempt, "transport_error")
        raise RuntimeError(f"{provider} transport failure; attempt reserved") from None
    if response.status_code != 200:
        if provider == "headcountlabs":
            try:
                db.mark_api_attempt(attempt, f"http_{response.status_code}", 0)
            except psycopg.Error:
                warnings.warn("Quota status update failed; record reservation remains", stacklevel=2)
        else:
            _mark_attempt(attempt, f"http_{response.status_code}")
        raise RuntimeError(f"{provider} HTTP {response.status_code}; attempt reserved")
    try:
        data = response.json()
    except ValueError:
        if provider == "jsearch":
            _mark_attempt(attempt, "invalid_json")
        raise ValueError(f"Unexpected {provider} response JSON") from None
    if not isinstance(data, dict):
        raise ValueError(f"Unexpected {provider} response")
    rows = data.get("data")
    if provider == "jsearch" and isinstance(rows, dict):
        rows = rows.get("jobs")
    if not isinstance(rows, list):
        if provider == "jsearch":
            _mark_attempt(attempt, "invalid_response")
        raise ValueError(f"Unexpected {provider} jobs envelope")
    if provider == "headcountlabs":
        try:
            db.mark_api_attempt(attempt, "http_200", len(rows))
        except psycopg.Error:
            warnings.warn("Record count update failed; original reservation remains", stacklevel=2)
    else:
        _mark_attempt(attempt, "http_200")
    return data


def search_headcount(country: str, title: str, location: str, *, days: int = 30,
                     cursor: str | None = None, limit: int = 10,
                     run_id: str | None = None, client: httpx.Client | None = None) -> dict:
    if country not in COUNTRIES or not title.strip() or not location.strip() or not 1 <= days <= 60 or not 1 <= limit <= 50:
        raise ValueError("Invalid Headcount search scope")
    credential_status()
    if not os.getenv("HEADCOUNTLABS_API_KEY"):
        raise RuntimeError("HEADCOUNTLABS_API_KEY is missing")
    from datetime import timedelta
    params = {"title": title, "country": country.upper(), "location": location,
              "posted_since": (datetime.now(timezone.utc) - timedelta(days=days)).date().isoformat(),
              "limit": limit}
    if cursor:
        params["cursor"] = cursor
    return _provider_get("headcountlabs", "https://api.headcountlabs.com/v1/jobs",
                         {"Authorization": f"Bearer {os.environ['HEADCOUNTLABS_API_KEY']}"},
                         params, run_id=run_id, client=client, limit=limit)


def search_jsearch(country: str, title: str, location: str, *, days: int = 30,
                   cursor: str | None = None, run_id: str | None = None,
                   client: httpx.Client | None = None, access_plan: str = "direct") -> dict:
    if country not in COUNTRIES or not title.strip() or not location.strip() or not 1 <= days <= 60:
        raise ValueError("Invalid JSearch scope")
    credential_status()
    params = {"query": f"{title} in {location}", "country": country, "num_pages": 1,
              "date_posted": "month" if days <= 30 else "all"}
    if cursor:
        params["cursor"] = cursor
    if access_plan == "direct":
        if not os.getenv("JSEARCH_API_KEY"):
            raise RuntimeError("JSEARCH_API_KEY is missing")
        url = "https://api.openwebninja.com/jsearch/search-v2"
        headers = {"x-api-key": os.environ["JSEARCH_API_KEY"]}
    elif access_plan == "rapidapi":
        if not os.getenv("RAPIDAPI_KEY") or not os.getenv("RAPIDAPI_HOST"):
            raise RuntimeError("RapidAPI credentials are missing")
        host = os.environ["RAPIDAPI_HOST"]
        if host != "jsearch.p.rapidapi.com":
            raise ValueError("Unexpected RapidAPI host")
        url = f"https://{host}/search-v2"
        headers = {"x-rapidapi-key": os.environ["RAPIDAPI_KEY"], "x-rapidapi-host": host}
    else:
        raise ValueError("Unknown JSearch access plan")
    return _provider_get("jsearch", url, headers, params, run_id=run_id,
                         client=client, access_plan=access_plan)


def jsearch_account_quota(client: httpx.Client | None = None) -> dict:
    """Opt-in account read; the free usage request is still logged conservatively."""
    credential_status()
    if not os.getenv("JSEARCH_API_KEY"):
        raise RuntimeError("JSEARCH_API_KEY is missing")
    attempt = db.reserve_provider_attempt("jsearch", "direct", None,
                                          {"route": "usage"}, monthly_request_cap=100)
    try:
        if client is None:
            with httpx.Client(timeout=20) as owned:
                response = owned.get("https://api.openwebninja.com/usage",
                    headers={"x-api-key": os.environ["JSEARCH_API_KEY"]}, params={"api_id": "jsearch"})
        else:
            response = client.get("https://api.openwebninja.com/usage",
                headers={"x-api-key": os.environ["JSEARCH_API_KEY"]}, params={"api_id": "jsearch"})
    except httpx.RequestError:
        _mark_attempt(attempt, "transport_error")
        raise RuntimeError("JSearch account quota request failed") from None
    _mark_attempt(attempt, f"http_{response.status_code}")
    if response.status_code != 200:
        raise RuntimeError(f"JSearch quota HTTP {response.status_code}")
    data = response.json().get("data", {})
    if not isinstance(data, dict) or not isinstance(data.get("quotas"), list):
        raise ValueError("Unexpected JSearch quota response")
    return {"plan": (data.get("plan") or {}).get("nickname"), "status": data.get("status"),
            "quotas": [{key: item.get(key) for key in ("name", "limit", "used", "remaining", "reset_at")}
                       for item in data["quotas"]]}


def _known(field: Any) -> Any:
    return field.get("value") if isinstance(field, dict) and field.get("state") == "known" else None


def normalize_headcount(data: dict, query_id: str) -> dict[str, Posting]:
    rows = data.get("data")
    if not isinstance(rows, list):
        raise ValueError("Invalid Headcount response")
    now = datetime.now(timezone.utc)
    result = {}
    for row in rows:
        job_id = str(row.get("job_id") or "")
        if not job_id:
            continue
        sources = row.get("postings") or []
        refs = [{"provider": "headcountlabs", "job_id": job_id}]
        pay = []
        posted_dates = []
        for source in sources:
            if not isinstance(source, dict):
                continue
            link = _known(source.get("posting_url"))
            if link:
                ref = {"provider": "source", "job_id": str(source.get("source_posting_id") or ""),
                       "url": link}
                attribution = source.get("attribution") or {}
                if attribution.get("required"):
                    ref["attribution_text"] = str(attribution.get("text") or "")
                    ref["attribution_link"] = str(attribution.get("link") or "")
                refs.append(ref)
            if source.get("source_posted_at"):
                posted_dates.append(source["source_posted_at"])
            value = _known(source.get("pay"))
            if isinstance(value, dict):
                pay.append({"min": value.get("min"), "max": value.get("max"),
                            "currency": value.get("currency"), "period": value.get("interval"),
                            "provenance": "source_published", "source_id": str(source.get("posting_id") or "")})
        first = pay[0] if len(pay) == 1 else None
        if len(pay) > 1 and all({k: v for k, v in item.items() if k != "source_id"} ==
                                {k: v for k, v in pay[0].items() if k != "source_id"} for item in pay):
            first = pay[0]
        loc = next((_known(item) for item in row.get("locations") or [] if _known(item)), None)
        location = ", ".join(str(loc.get(k)) for k in ("city", "region", "country") if loc.get(k)) if isinstance(loc, dict) else None
        primary_url = next((ref.get("url") for ref in refs if ref.get("url")), None)
        result[f"headcountlabs:{job_id}"] = Posting(
            id=f"headcountlabs:{job_id}", provider="headcountlabs", provider_job_id=job_id,
            canonical_vacancy_id=f"headcountlabs:{job_id}", source_refs=refs,
            compensation_observations=pay,
            missing_fields={k: v.get("state", "unknown") for k, v in
                            (("description", row.get("description")), ("title", row.get("title")))
                            if isinstance(v, dict) and v.get("state") != "known"},
            title=str(_known(row.get("title")) or ""), employer=_known(row.get("employer_name")),
            location=location, description=_known(row.get("description")),
            posted_at=min(posted_dates) if posted_dates else None, retrieved_at=now,
            url=primary_url, query_id=query_id,
            salary_min=first.get("min") if first else None, salary_max=first.get("max") if first else None,
            currency=first.get("currency") if first else None,
            pay_period=first.get("period") if first else None,
            period_source="explicit" if first else "unknown", salary_is_predicted=False if first else None,
            work_arrangement=_known(row.get("work_arrangement")),
        )
    return result


def normalize_jsearch(data: dict, query_id: str) -> dict[str, Posting]:
    envelope = data.get("data")
    rows = envelope.get("jobs") if isinstance(envelope, dict) else envelope
    if not isinstance(rows, list):
        raise ValueError("Invalid JSearch response")
    now = datetime.now(timezone.utc)
    result = {}
    for row in rows:
        job_id = str(row.get("job_id") or "")
        if not job_id:
            continue
        direct = next((x.get("apply_link") for x in row.get("apply_options") or []
                       if isinstance(x, dict) and x.get("is_direct") and x.get("apply_link")), None)
        link = direct or row.get("job_apply_link")
        salary_text = str(row.get("job_salary_string") or "")
        currency = "INR" if re.search(r"₹|\bINR\b", salary_text, re.I) else "USD" if re.search(r"\$|\bUSD\b", salary_text, re.I) else None
        period = str(row.get("job_salary_period") or "").lower()
        period = period if period in {"year", "month", "hour"} else None
        low, high = row.get("job_min_salary"), row.get("job_max_salary")
        usable = bool(currency and period and low is not None and high is not None)
        ref = {"provider": "jsearch", "job_id": job_id}
        if direct:
            ref["url"] = direct
        result[f"jsearch:{job_id}"] = Posting(
            id=f"jsearch:{job_id}", provider="jsearch", provider_job_id=job_id,
            canonical_vacancy_id=f"jsearch:{job_id}", source_refs=[ref],
            compensation_observations=[{"min": low, "max": high, "currency": currency,
                                        "period": period, "provenance": "employer_explicit"}] if usable else [],
            missing_fields={key: "source_omitted" for key, value in
                            (("salary", low), ("description", row.get("job_description"))) if value is None},
            title=str(row.get("job_title") or ""), employer=row.get("employer_name"),
            location=row.get("job_location"), description=row.get("job_description"),
            posted_at=row.get("job_posted_at_datetime_utc"), retrieved_at=now,
            url=link, query_id=query_id, salary_min=low if usable else None,
            salary_max=high if usable else None, currency=currency if usable else None,
            pay_period=period if usable else None, period_source="explicit" if usable else "unknown",
            salary_is_predicted=False if usable else None,
            contract_time=str(row.get("job_employment_type") or "").lower(),
            work_arrangement="remote" if row.get("job_is_remote") else None,
        )
    return result
