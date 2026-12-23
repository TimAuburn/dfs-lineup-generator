"""salary_snapshots schema, index, and upsert parity on SQLite and Postgres."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from src.database import (
    connect,
    get_salary_snapshots,
    salary_snapshot_exists,
    save_salary_snapshot,
)

_LIVE_URL = os.environ.get(
    "DFS_TEST_DATABASE_URL",
    "postgresql://dfs:dfs@127.0.0.1:5432/dfs_test",
)


def _row(**overrides):
    row = {
        "slate_key": "slate-a",
        "slate_type": "Classic",
        "slate_date": "2026-09-10",
        "source_name": "DKSalaries.csv",
        "player_name": "Patrick Mahomes",
        "position": "QB",
        "team": "KC",
        "salary": 7200,
        "avg_fppg": 22.5,
        "game_info": "KC@BUF 09/10/2026 08:20PM ET",
        "proj_fpts": None,
        "vegas_game_total": None,
        "vegas_team_implied": None,
        "vegas_spread": None,
        "imported_at": "2026-09-10T12:00:00Z",
    }
    row.update(overrides)
    return row


def _sqlite_index(db_path: Path) -> str:
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT sql FROM sqlite_master
            WHERE type = 'index' AND name = 'idx_salary_snapshots_date_type'
            """
        ).fetchone()
    finally:
        conn.close()
    return "" if row is None else str(row[0] or "")


def test_sqlite_schema_creates_salary_snapshots_and_date_type_index(tmp_path):
    db_path = tmp_path / "dfs.db"
    conn = connect(db_path)
    try:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(salary_snapshots)")]
        unique = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'salary_snapshots'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert columns[:4] == ["id", "slate_key", "slate_type", "slate_date"]
    assert "proj_fpts" in columns
    assert "vegas_spread" in columns
    assert "UNIQUE (slate_key, player_name, team, position)" in unique.replace("\n", " ")
    index_sql = " ".join(_sqlite_index(db_path).lower().split())
    assert "slate_date" in index_sql and "slate_type" in index_sql


def test_sqlite_upsert_updates_features_and_coalesce_keeps_live_values(tmp_path):
    db_path = tmp_path / "dfs.db"
    assert salary_snapshot_exists("slate-a", db_path) is False
    assert save_salary_snapshot([_row()], db_path) == 1
    assert salary_snapshot_exists("slate-a", db_path) is True

    live = _row(
        proj_fpts=24.1,
        vegas_game_total=47.5,
        vegas_team_implied=26.0,
        vegas_spread=-4.5,
        imported_at="2026-09-10T15:00:00Z",
    )
    assert save_salary_snapshot([live], db_path) == 1
    stored = get_salary_snapshots(slate_key="slate-a", db_path=db_path)
    assert len(stored) == 1
    assert float(stored.loc[0, "proj_fpts"]) == 24.1
    assert float(stored.loc[0, "vegas_game_total"]) == 47.5
    assert float(stored.loc[0, "vegas_team_implied"]) == 26.0
    assert float(stored.loc[0, "vegas_spread"]) == -4.5

    raw_again = _row(salary=7300, imported_at="2026-09-10T16:00:00Z")
    assert save_salary_snapshot([raw_again], db_path) == 1
    kept = get_salary_snapshots(slate_key="slate-a", db_path=db_path)
    assert len(kept) == 1
    assert int(kept.loc[0, "salary"]) == 7300
    assert float(kept.loc[0, "proj_fpts"]) == 24.1
    assert float(kept.loc[0, "vegas_game_total"]) == 47.5
    assert float(kept.loc[0, "vegas_team_implied"]) == 26.0
    assert float(kept.loc[0, "vegas_spread"]) == -4.5


def _live_postgres_available() -> bool:
    try:
        import psycopg

        conn = psycopg.connect(_LIVE_URL)
        conn.close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _live_postgres_available(), reason="local Postgres is not available")
def test_live_postgres_salary_snapshot_upsert_and_index(monkeypatch):
    import psycopg

    monkeypatch.setenv("DATABASE_URL", _LIVE_URL)
    monkeypatch.setattr("src.database.resolve_database_url", lambda: _LIVE_URL)
    with psycopg.connect(_LIVE_URL) as conn:
        conn.execute("DROP TABLE IF EXISTS salary_snapshots")
        conn.commit()

    conn = connect()
    try:
        index = conn.execute(
            """
            SELECT indexname, indexdef
            FROM pg_indexes
            WHERE indexname = 'idx_salary_snapshots_date_type'
            """
        ).fetchone()
        columns = {
            row["column_name"]
            for row in conn.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_name = 'salary_snapshots'
                """
            ).fetchall()
        }
    finally:
        conn.close()
    assert index is not None
    assert "slate_date" in index["indexdef"].lower()
    assert "slate_type" in index["indexdef"].lower()
    assert {"proj_fpts", "vegas_game_total", "vegas_team_implied", "vegas_spread"} <= columns

    save_salary_snapshot([_row()])
    save_salary_snapshot(
        [
            _row(
                proj_fpts=24.1,
                vegas_game_total=47.5,
                vegas_team_implied=26.0,
                vegas_spread=-4.5,
            )
        ]
    )
    save_salary_snapshot([_row(salary=7300)])
    stored = get_salary_snapshots(slate_key="slate-a")
    assert len(stored) == 1
    assert int(stored.loc[0, "salary"]) == 7300
    assert float(stored.loc[0, "proj_fpts"]) == 24.1
    assert float(stored.loc[0, "vegas_spread"]) == -4.5

    with psycopg.connect(_LIVE_URL) as conn:
        conn.execute("DROP TABLE IF EXISTS salary_snapshots")
        conn.commit()
