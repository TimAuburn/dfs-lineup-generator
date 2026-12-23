"""Historical archive view with SQLite fallback and mocked Postgres."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_archive_view_loads_with_sqlite_when_database_url_is_unset(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr("src.database.resolve_database_url", lambda: None)
    app = app_test.AppTest.from_file(str(APP), default_timeout=60)
    app.session_state["app_view"] = "Historical archive"
    app.run(timeout=60)
    assert not app.exception, app.exception
    headers = [item.value for item in app.header]
    assert "Historical archive" in headers


def test_archive_view_loads_with_mocked_postgres(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1")
    secret = "postgresql://app_user:app-secret@ep-demo.neon.tech/dfs?sslmode=require"
    monkeypatch.setenv("DATABASE_URL", secret)
    empty = pd.DataFrame()
    monkeypatch.setattr("src.database.resolve_database_url", lambda: secret)
    monkeypatch.setattr("src.database.get_recent_slates", lambda *args, **kwargs: empty)
    monkeypatch.setattr("src.database.search_player_performance", lambda *args, **kwargs: empty)
    monkeypatch.setattr(
        "src.database.get_chalk_and_cutline_summary",
        lambda *args, **kwargs: empty,
    )
    app = app_test.AppTest.from_file(str(APP), default_timeout=60)
    app.session_state["app_view"] = "Historical archive"
    app.run(timeout=60)
    assert not app.exception, app.exception
    text = " ".join(
        str(getattr(item, "value", item))
        for group in (app.header, app.caption, app.error, app.warning)
        for item in group
    )
    assert "Historical archive" in [item.value for item in app.header]
    assert "app-secret" not in text
    assert secret not in text
