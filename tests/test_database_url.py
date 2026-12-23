"""DATABASE_URL resolution, SQLite fallback, and credential redaction."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from src.database import (
    connect,
    normalize_database_url,
    redact_secrets,
    resolve_database_url,
    resolve_include_standings,
    save_contest,
    slate_exists,
    using_postgres,
)
from src.env_config import load_env

_SECRET_URL = "postgresql://neon_user:s3cret-pass@ep-demo.neon.tech/dfs?sslmode=require"
_PROCESS_URL = "postgres://proc_user:proc-pass@localhost:5432/dfs"
_DOTENV_URL = "postgresql://dotenv_user:dotenv-pass@localhost:5432/from_env"
_SECRETS_URL = "postgres://secret_user:secret-pass@ep-cloud.neon.tech/dfs"


@pytest.fixture(autouse=True)
def _isolate_database_url(monkeypatch, tmp_path):
    import src.env_config as env_config

    saved_applied = dict(env_config._DOTENV_APPLIED)
    saved_loaded = env_config._LOADED
    env_config._DOTENV_APPLIED.clear()
    env_config._LOADED = False
    monkeypatch.delenv("DATABASE_URL", raising=False)
    empty = tmp_path / ".env"
    empty.write_text("", encoding="utf-8")
    load_env(empty, override=True)
    yield
    env_config._DOTENV_APPLIED.clear()
    env_config._DOTENV_APPLIED.update(saved_applied)
    env_config._LOADED = saved_loaded


def test_postgres_scheme_is_normalized_and_sslmode_is_added_for_remote_hosts():
    assert normalize_database_url("postgres://u:p@ep-demo.neon.tech/dfs") == (
        "postgresql://u:p@ep-demo.neon.tech/dfs?sslmode=require"
    )
    kept = normalize_database_url(
        "postgresql://u:p@ep-demo.neon.tech/dfs?sslmode=require&channel_binding=require"
    )
    assert kept == (
        "postgresql://u:p@ep-demo.neon.tech/dfs?sslmode=require&channel_binding=require"
    )
    local = normalize_database_url("postgresql://u:p@127.0.0.1:5432/dfs")
    assert local == "postgresql://u:p@127.0.0.1:5432/dfs"
    assert "sslmode" not in local


def test_env_url_wins_and_is_normalized(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", _PROCESS_URL)
    assert resolve_database_url() == "postgresql://proc_user:proc-pass@localhost:5432/dfs"
    assert using_postgres() is True
    assert using_postgres("data/dfs_tracker.db") is False


def test_dotenv_supplies_database_url_when_process_env_is_absent(tmp_path, monkeypatch):
    env_file = tmp_path / "db.env"
    env_file.write_text(f"DATABASE_URL={_DOTENV_URL}\n", encoding="utf-8")
    load_env(env_file, override=True)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    # load_env wrote the value; resolve through get_env_key after marking dotenv.
    load_env(env_file, override=True)
    assert resolve_database_url() == _DOTENV_URL


def test_streamlit_secrets_supply_database_url_when_env_is_absent(monkeypatch):
    monkeypatch.setattr(
        "src.env_config.get_env_key",
        lambda name, **_kwargs: _SECRETS_URL if name == "DATABASE_URL" else None,
    )
    monkeypatch.setattr(
        "src.database.get_env_key",
        lambda name, **_kwargs: _SECRETS_URL if name == "DATABASE_URL" else None,
    )
    resolved = resolve_database_url()
    assert resolved.startswith("postgresql://")
    assert "sslmode=require" in resolved
    assert "secret-pass" in resolved


def test_missing_streamlit_or_secrets_does_not_raise(monkeypatch):
    monkeypatch.setitem(sys.modules, "streamlit", None)
    monkeypatch.setattr(
        "src.database.get_env_key",
        lambda name, **_kwargs: None,
    )
    assert resolve_database_url() is None
    assert using_postgres() is False


def test_explicit_db_path_keeps_sqlite_even_when_database_url_is_set(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", _SECRET_URL)
    db_path = tmp_path / "local.db"
    save_contest(
        {
            "contest_id": "local-1",
            "slate_name": "Local",
            "sport": "NFL",
            "slate_type": "Classic",
            "contest_date": "2026-10-18",
            "total_entries": 2,
            "entry_fee": 1,
            "cash_cutline": 10,
            "first_place_score": 20,
        },
        [],
        [],
        db_path,
    )
    assert db_path.is_file()
    assert slate_exists("local-1", db_path) is True
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT slate_name FROM slates WHERE contest_id = 'local-1'").fetchone()
        assert row["slate_name"] == "Local"
    finally:
        conn.close()


def test_redact_secrets_strips_urls_and_passwords():
    raw = f"could not connect to {_SECRET_URL} password s3cret-pass"
    cleaned = redact_secrets(raw, _SECRET_URL)
    assert "s3cret-pass" not in cleaned
    assert "neon_user" not in cleaned
    assert "postgresql://" not in cleaned
    assert "[redacted" in cleaned


def test_include_standings_defaults_follow_the_backend(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr("src.database.resolve_database_url", lambda: None)
    assert resolve_include_standings() is True
    assert resolve_include_standings(db_path=tmp_path / "local.db") is True

    monkeypatch.setattr(
        "src.database.resolve_database_url",
        lambda: "postgresql://u:p@localhost/dfs",
    )
    assert resolve_include_standings() is False
    assert resolve_include_standings(db_path=tmp_path / "local.db") is True
    assert resolve_include_standings(True) is True
    assert resolve_include_standings(False) is False
    assert resolve_include_standings(True, db_path=tmp_path / "local.db") is True


def test_unset_database_url_opens_sqlite(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr("src.database.resolve_database_url", lambda: None)
    db_path = tmp_path / "fallback.db"
    conn = connect(db_path)
    try:
        names = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
    finally:
        conn.close()
    assert {"slates", "player_performance", "contest_standings", "monitored_contests"} <= names
