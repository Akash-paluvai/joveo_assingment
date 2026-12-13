"""Historical reads must not start either external provider."""

import sys
from datetime import datetime, timezone

import cli
import pytest
from scout import db


def test_historical_report_uses_database_only(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["cli.py", "--history", "saved-run"])
    monkeypatch.setattr(cli.db, "initialize", lambda: None)
    monkeypatch.setattr(cli.db, "get_previous_report", lambda run_id: {
        "recorded_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "report_source": "live Adzuna", "markdown": "# Saved report",
    })
    monkeypatch.setattr(cli, "make_graph", lambda *args, **kwargs: 1 / 0)
    monkeypatch.setattr(cli, "search_jobs", lambda *args, **kwargs: 1 / 0)
    cli.main()
    output = capsys.readouterr().out
    assert "Historical research" in output
    assert "no fresh API calls" in output
    assert "# Saved report" in output


def test_snapshot_allowlist_excludes_raw_provider_content():
    assert "description" not in db.SNAPSHOT_FIELDS
    assert "url" not in db.SNAPSHOT_FIELDS
    assert "redirect_url" not in db.SNAPSHOT_FIELDS


def test_private_raw_replay_requires_explicit_permission(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["cli.py", "Synthetic request", "--replay", "private.json"])
    monkeypatch.delenv("ADZUNA_RAW_REPLAY_APPROVED", raising=False)
    monkeypatch.setattr(cli, "load_dotenv", lambda path: None)
    monkeypatch.setattr(cli.db, "initialize", lambda: 1 / 0)
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 2
    assert "raw response replay is disabled" in capsys.readouterr().err
