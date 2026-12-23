"""One-shot SQLite to Postgres archive migration."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

from src.database import save_contest, save_monitored_contests

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "migrate_sqlite_to_postgres",
    ROOT / "scripts" / "migrate_sqlite_to_postgres.py",
)
migrate_mod = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(migrate_mod)

_LIVE_URL = os.environ.get(
    "DFS_TEST_DATABASE_URL",
    "postgresql://dfs:dfs@127.0.0.1:5432/dfs_test",
)


def _seed_sqlite(db_path: Path) -> None:
    save_contest(
        {
            "contest_id": "mig-1",
            "slate_name": "Migrated",
            "sport": "NFL",
            "slate_type": "Classic",
            "contest_date": "2026-10-18",
            "total_entries": 2,
            "entry_fee": 5,
            "cash_cutline": 100,
            "first_place_score": 140,
            "content_hash": "hash-mig-1",
            "imported_at": "2026-11-10T17:00:00Z",
            "archive_note": None,
        },
        [
            {
                "player_name": "Josh Allen",
                "position": "QB",
                "team": "BUF",
                "salary": 8000,
                "ownership_pct": 0.2,
                "actual_fpts": 30.0,
            }
        ],
        [
            {
                "entry_id": "100",
                "entry_name": "Alpha",
                "rank": 1,
                "points": 140.0,
                "lineup": "QB Josh Allen",
            }
        ],
        db_path,
    )
    save_monitored_contests(
        [
            {
                "contest_id": "mig-1",
                "slate_name": "Migrated",
                "entry_fee": 5.0,
                "prize_pool": 1000.0,
                "draft_group_id": "9",
            }
        ],
        db_path,
    )


def test_migration_fails_cleanly_when_database_url_is_unset(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(migrate_mod, "resolve_database_url", lambda: None)
    db_path = tmp_path / "dfs_tracker.db"
    _seed_sqlite(db_path)
    assert migrate_mod.migrate(db_path) == 1
    err = capsys.readouterr().err
    assert "DATABASE_URL is not set" in err
    assert "postgresql://" not in err


def test_migration_fails_cleanly_when_sqlite_file_is_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        migrate_mod,
        "resolve_database_url",
        lambda: "postgresql://u:p@localhost/dfs",
    )
    missing = tmp_path / "missing.db"
    assert migrate_mod.migrate(missing) == 1
    err = capsys.readouterr().err
    assert "SQLite archive not found" in err
    assert str(missing) in err


def _live_postgres_available() -> bool:
    try:
        import psycopg

        conn = psycopg.connect(_LIVE_URL)
        conn.close()
        return True
    except Exception:
        return False


def test_default_migration_skips_contest_standings(tmp_path, monkeypatch, capsys):
    db_path = tmp_path / "dfs_tracker.db"
    _seed_sqlite(db_path)
    monkeypatch.setattr(
        migrate_mod,
        "resolve_database_url",
        lambda: "postgresql://u:p@localhost/dfs",
    )
    written = []

    def fake_upsert(table, rows):
        written.append((table, len(rows)))
        return len(rows)

    monkeypatch.setattr(migrate_mod, "upsert_archive_rows", fake_upsert)
    assert migrate_mod.migrate(db_path) == 0
    assert written == [
        ("slates", 1),
        ("monitored_contests", 1),
        ("player_performance", 1),
        ("salary_snapshots", 0),
        ("ownership_predictions", 0),
    ]
    out = capsys.readouterr().out
    assert "Migrating table 1/" in out
    assert "slates: read 1, upserted 1" in out
    assert "monitored_contests: read 1, upserted 1" in out
    assert "player_performance: read 1, upserted 1" in out
    assert "salary_snapshots: read 0, upserted 0" in out
    assert "ownership_predictions: read 0, upserted 0" in out
    assert "contest_standings: skipped by default, read 1, upserted 0" in out
    assert "--include-standings" in out


def test_include_standings_flag_migrates_contest_standings(tmp_path, monkeypatch, capsys):
    db_path = tmp_path / "dfs_tracker.db"
    _seed_sqlite(db_path)
    monkeypatch.setattr(
        migrate_mod,
        "resolve_database_url",
        lambda: "postgresql://u:p@localhost/dfs",
    )
    written = []

    def fake_upsert(table, rows):
        written.append((table, len(rows)))
        return len(rows)

    monkeypatch.setattr(migrate_mod, "upsert_archive_rows", fake_upsert)
    assert migrate_mod.main(["--sqlite-path", str(db_path), "--include-standings"]) == 0
    assert written == [
        ("slates", 1),
        ("monitored_contests", 1),
        ("player_performance", 1),
        ("salary_snapshots", 0),
        ("ownership_predictions", 0),
        ("contest_standings", 1),
    ]
    out = capsys.readouterr().out
    assert "contest_standings: read 1, upserted 1" in out
    assert "skipped by default" not in out


def _reset_live_postgres() -> None:
    import psycopg

    with psycopg.connect(_LIVE_URL) as conn:
        conn.execute("DROP TABLE IF EXISTS contest_standings")
        conn.execute("DROP TABLE IF EXISTS player_performance")
        conn.execute("DROP TABLE IF EXISTS monitored_contests")
        conn.execute("DROP TABLE IF EXISTS salary_snapshots")
        conn.execute("DROP TABLE IF EXISTS ownership_predictions")
        conn.execute("DROP TABLE IF EXISTS slates")
        conn.commit()


def _live_counts() -> dict[str, int]:
    import psycopg

    with psycopg.connect(_LIVE_URL) as conn:
        return {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in (
                "slates",
                "monitored_contests",
                "player_performance",
                "contest_standings",
            )
        }


@pytest.mark.skipif(not _live_postgres_available(), reason="local Postgres is not available")
def test_migration_skips_standings_by_default_and_is_idempotent(
    tmp_path, monkeypatch, capsys
):
    db_path = tmp_path / "dfs_tracker.db"
    _seed_sqlite(db_path)
    monkeypatch.setenv("DATABASE_URL", _LIVE_URL)
    monkeypatch.setattr(migrate_mod, "resolve_database_url", lambda: _LIVE_URL)
    monkeypatch.setattr("src.database.resolve_database_url", lambda: _LIVE_URL)
    _reset_live_postgres()

    assert migrate_mod.migrate(db_path) == 0
    first = capsys.readouterr().out
    assert "slates: read 1, upserted 1" in first
    assert "monitored_contests: read 1, upserted 1" in first
    assert "player_performance: read 1, upserted 1" in first
    assert "salary_snapshots: read 0, upserted 0" in first
    assert "ownership_predictions: read 0, upserted 0" in first
    assert "contest_standings: skipped by default, read 1, upserted 0" in first

    assert migrate_mod.migrate(db_path) == 0
    second = capsys.readouterr().out
    assert "slates: read 1, upserted 1" in second
    assert "contest_standings: skipped by default, read 1, upserted 0" in second

    counts = _live_counts()
    _reset_live_postgres()
    assert counts == {
        "slates": 1,
        "monitored_contests": 1,
        "player_performance": 1,
        "contest_standings": 0,
    }


@pytest.mark.skipif(not _live_postgres_available(), reason="local Postgres is not available")
def test_migration_include_standings_upserts_all_tables_and_is_idempotent(
    tmp_path, monkeypatch, capsys
):
    db_path = tmp_path / "dfs_tracker.db"
    _seed_sqlite(db_path)
    monkeypatch.setenv("DATABASE_URL", _LIVE_URL)
    monkeypatch.setattr(migrate_mod, "resolve_database_url", lambda: _LIVE_URL)
    monkeypatch.setattr("src.database.resolve_database_url", lambda: _LIVE_URL)
    _reset_live_postgres()

    assert migrate_mod.migrate(db_path, include_standings=True) == 0
    first = capsys.readouterr().out
    assert "slates: read 1, upserted 1" in first
    assert "monitored_contests: read 1, upserted 1" in first
    assert "player_performance: read 1, upserted 1" in first
    assert "contest_standings: read 1, upserted 1" in first

    assert migrate_mod.migrate(db_path, include_standings=True) == 0
    second = capsys.readouterr().out
    assert "contest_standings: read 1, upserted 1" in second

    counts = _live_counts()
    _reset_live_postgres()
    assert counts == {
        "slates": 1,
        "monitored_contests": 1,
        "player_performance": 1,
        "contest_standings": 1,
    }
