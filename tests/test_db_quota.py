"""A validation-run cap is enforced inside the committed quota reservation path."""

from types import SimpleNamespace

import pytest

from scout import db


def test_three_attempt_validation_cap_blocks_fourth_before_insert(monkeypatch):
    statements = []

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def transaction(self):
            return self

        def execute(self, sql, params=None):
            statements.append(sql)
            if "SELECT count(*)" in sql:
                return SimpleNamespace(fetchone=lambda: (9, 2, 3))
            return SimpleNamespace(fetchone=lambda: None)

    monkeypatch.setenv("SCOUT_RUN_ATTEMPT_LIMIT", "3")
    monkeypatch.setattr(db, "connect", Connection)
    monkeypatch.setattr(db, "_import_legacy", lambda conn: None)
    with pytest.raises(RuntimeError, match="3-call cap"):
        db.reserve_api_attempt("run", "validation-test", {"page": 4})
    assert not any("INSERT INTO scout_api_attempts" in sql for sql in statements)
