import httpx
import pytest
import psycopg

from scout import jobs


@pytest.fixture
def fake_quota(monkeypatch):
    attempts = []
    def reserve(kind, run_id, request_key):
        if kind == "phase0" and sum(a["kind"] == "phase0" for a in attempts) >= 2:
            raise RuntimeError("Phase 0's two Adzuna calls are already spent")
        attempts.append({"kind": kind, "run_id": run_id, "request_key": request_key})
        return len(attempts)
    monkeypatch.setattr(jobs.db, "reserve_api_attempt", reserve)
    monkeypatch.setattr(jobs.db, "mark_api_attempt", lambda attempt_id, status: None)
    monkeypatch.setattr(jobs.db, "attempts_used", lambda: len(attempts))
    return attempts


def test_ledger_counts_failed_transport_and_caps_phase0(tmp_path, monkeypatch, fake_quota):
    monkeypatch.setattr(jobs, "PRIVATE", tmp_path)
    monkeypatch.setattr(jobs, "credential_status", lambda: {"ADZUNA_APP_ID": True, "ADZUNA_APP_KEY": True})
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    def fail(request):
        raise httpx.ConnectError("synthetic failure")
    client = httpx.Client(transport=httpx.MockTransport(fail))
    monkeypatch.setattr(jobs.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="transport failure"):
        jobs.search_jobs("in", "Analyst", "Bangalore", kind="phase0", client=client)
    assert jobs.attempts_used() == 2
    with pytest.raises(RuntimeError, match="Phase 0"):
        jobs.search_jobs("in", "Analyst", "Bangalore", kind="phase0", client=client)
    assert jobs.attempts_used() == 2
    assert "test-key" not in str(fake_quota)


def test_unavailable_quota_ledger_prevents_http(monkeypatch):
    monkeypatch.setattr(jobs, "credential_status", lambda: {"ADZUNA_APP_ID": True, "ADZUNA_APP_KEY": True})
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    monkeypatch.setattr(jobs.db, "reserve_api_attempt", lambda *args: (_ for _ in ()).throw(
        psycopg.OperationalError("synthetic database outage")))
    sent = []
    client = httpx.Client(transport=httpx.MockTransport(lambda request: sent.append(request)))
    with pytest.raises(RuntimeError, match="no Adzuna request sent"):
        jobs.search_jobs("in", "Analyst", "Bangalore", kind="run", run_id="synthetic", client=client)
    assert sent == []


def test_normalization_keeps_unknown_salary_units():
    data = {"results": [{"id": "42", "title": "Analyst", "description": "SQL",
                         "company": {"display_name": "Acme"},
                         "location": {"display_name": "Bangalore"},
                         "salary_min": 1000, "salary_max": 2000,
                         "salary_is_predicted": "0"},
                        {"id": "42", "title": "Analyst duplicate"}]}
    rows = jobs.normalize_results(data, "primary", "in")
    assert len(rows) == 1
    assert rows["42"].salary_is_predicted is False
    assert rows["42"].pay_period is None
    assert rows["42"].currency == "INR"


def test_live_queries_count_attempts_without_persisting_raw_responses(tmp_path, monkeypatch, fake_quota):
    monkeypatch.setattr(jobs, "PRIVATE", tmp_path)
    monkeypatch.setattr(jobs, "credential_status", lambda: {"ADZUNA_APP_ID": True, "ADZUNA_APP_KEY": True})
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"count": 0, "results": []})))
    jobs.search_jobs("in", "Data Analyst", "Bangalore", kind="run", run_id="synthetic", client=client)
    jobs.search_jobs("in", "Analytics Analyst", "Bangalore", kind="run", run_id="synthetic", client=client)
    assert list(tmp_path.iterdir()) == []
    assert jobs.attempts_used() == 2


@pytest.mark.parametrize("codes,expected_attempts", [([503, 200], 2), ([401], 1), ([429], 1)])
def test_http_retries_counted_and_auth_terminal(tmp_path, monkeypatch, fake_quota, codes, expected_attempts):
    monkeypatch.setattr(jobs, "PRIVATE", tmp_path)
    monkeypatch.setattr(jobs, "credential_status", lambda: {"ADZUNA_APP_ID": True, "ADZUNA_APP_KEY": True})
    monkeypatch.setattr(jobs.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    seen = []
    def respond(request):
        code = codes[len(seen)]
        seen.append(code)
        return httpx.Response(code, json={"count": 0, "results": []},
                              headers={"Retry-After": "30"} if code == 429 else {})
    client = httpx.Client(transport=httpx.MockTransport(respond))
    if codes[-1] == 200:
        jobs.search_jobs("in", "Analyst", "Bangalore", kind="phase0", client=client)
    else:
        with pytest.raises(RuntimeError, match="Adzuna HTTP"):
            jobs.search_jobs("in", "Analyst", "Bangalore", kind="phase0", client=client)
    assert seen == codes
    assert jobs.attempts_used() == expected_attempts
