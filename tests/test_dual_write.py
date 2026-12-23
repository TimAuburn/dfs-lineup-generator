"""Local scripts write SQLite first and mirror to Postgres when configured."""

from __future__ import annotations

import importlib.util
import os
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_SYNC_SPEC = importlib.util.spec_from_file_location(
    "sync_contests",
    ROOT / "scripts" / "sync_contests.py",
)
sync = importlib.util.module_from_spec(_SYNC_SPEC)
assert _SYNC_SPEC.loader is not None
_SYNC_SPEC.loader.exec_module(sync)

_HARVEST_SPEC = importlib.util.spec_from_file_location(
    "harvest_contests",
    ROOT / "scripts" / "harvest_contests.py",
)
harvest = importlib.util.module_from_spec(_HARVEST_SPEC)
assert _HARVEST_SPEC.loader is not None
_HARVEST_SPEC.loader.exec_module(harvest)

_SECRET_URL = "postgresql://dual_user:dual-secret@ep-demo.neon.tech/dfs?sslmode=require"
_ROW = {
    "contest_id": "42",
    "slate_name": "NFL $15K Quarter Jukebox",
    "entry_fee": 0.25,
    "prize_pool": 1500,
    "draft_group_id": "100",
}


def _sqlite_monitored(db_path: Path):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(
            "SELECT contest_id, slate_name, prize_pool FROM monitored_contests"
        ).fetchall()
    finally:
        conn.close()


def test_sync_writes_only_sqlite_when_database_url_is_unset(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "resolve_database_url", lambda: None)
    called = {"postgres": 0}

    def boom(*_args, **_kwargs):
        called["postgres"] += 1
        raise AssertionError("Postgres should not be used")

    monkeypatch.setattr(sync, "save_monitored_contests", boom)
    db_path = tmp_path / "tracker.db"
    assert sync.save_contests([_ROW], db_path) == 1
    assert _sqlite_monitored(db_path) == [("42", "NFL $15K Quarter Jukebox", 1500)]
    assert called["postgres"] == 0


def test_sync_mirrors_to_postgres_when_database_url_is_set(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "resolve_database_url", lambda: _SECRET_URL)
    mirrored = []
    monkeypatch.setattr(
        sync,
        "save_monitored_contests",
        lambda rows: mirrored.append(list(rows)) or len(rows),
    )
    db_path = tmp_path / "tracker.db"
    assert sync.save_contests([_ROW], db_path) == 1
    assert _sqlite_monitored(db_path) == [("42", "NFL $15K Quarter Jukebox", 1500)]
    assert mirrored == [[_ROW]]


def test_sync_keeps_sqlite_and_hides_credentials_when_postgres_fails(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(sync, "resolve_database_url", lambda: _SECRET_URL)

    def fail(_rows):
        raise RuntimeError(f"could not connect to {_SECRET_URL}")

    monkeypatch.setattr(sync, "save_monitored_contests", fail)
    db_path = tmp_path / "tracker.db"
    assert sync.save_contests([_ROW], db_path) == 1
    assert _sqlite_monitored(db_path) == [("42", "NFL $15K Quarter Jukebox", 1500)]
    captured = capsys.readouterr()
    assert "Postgres write failed" in captured.err
    assert "local SQLite copy was kept" in captured.err
    assert "dual-secret" not in captured.err
    assert "dual-secret" not in captured.out
    assert _SECRET_URL not in captured.err
    assert "postgresql://" not in captured.err


def _seed_harvest(db_path: Path) -> None:
    from src.database import connect

    conn = connect(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO monitored_contests (
                    contest_id, slate_name, entry_fee, prize_pool, draft_group_id
                ) VALUES (?, ?, ?, ?, ?)
                """,
                ("1", "NFL $15K Quarter Jukebox", 0.25, 1500, "100"),
            )
    finally:
        conn.close()


_STANDINGS = """\
Rank,EntryId,EntryName,TimeRemaining,Points,Lineup,,,,Player,Roster Position,%Drafted,FPTS
1,100,Alpha,0,180.0,CPT Josh Allen FLEX Nico Collins,,,,Josh Allen,QB,18.4%,30.2
2,200,Bravo,0,150.0,CPT Nico Collins FLEX Josh Allen,,,,Nico Collins,WR,10%,22.0
"""
_COMPLETED = {
    "slate_name": "NFL $15K Quarter Jukebox",
    "entry_fee": 0.25,
    "contest_date": "2026-10-27",
    "paid_positions": 2,
    "slate_type": "Showdown",
    "contest_state": "Completed",
}


def test_harvest_writes_only_sqlite_when_database_url_is_unset(tmp_path, monkeypatch):
    monkeypatch.setattr(harvest, "resolve_database_url", lambda: None)
    calls = {"n": 0}
    original = harvest.save_contest

    def wrapped(slate, players, standings, db_path=None, include_standings=None):
        calls["n"] += 1
        if db_path is None:
            raise AssertionError("Postgres save should not run")
        return original(
            slate,
            players,
            standings,
            db_path,
            include_standings=include_standings,
        )

    monkeypatch.setattr(harvest, "save_contest", wrapped)
    db_path = tmp_path / "dfs.db"
    log_path = tmp_path / "harvest.log"
    _seed_harvest(db_path)
    code = harvest.run_harvest(
        db_path,
        log_path,
        "session=abc",
        metadata_loader=lambda _contest_id: dict(_COMPLETED),
        downloader=lambda _contest_id: _STANDINGS.encode(),
    )
    assert code == 0
    assert calls["n"] == 1
    from src.database import get_recent_slates

    recent = get_recent_slates(db_path=db_path)
    assert list(recent["Contest ID"]) == ["1"]


def test_harvest_mirrors_to_postgres_when_database_url_is_set(tmp_path, monkeypatch):
    monkeypatch.setattr(harvest, "resolve_database_url", lambda: _SECRET_URL)
    destinations = []
    original = harvest.save_contest

    mirrored = {}

    def wrapped(slate, players, standings, db_path=None, include_standings=None):
        destinations.append(db_path)
        if db_path is None:
            mirrored["standings"] = list(standings)
            mirrored["include_standings"] = include_standings
            return None
        return original(
            slate,
            players,
            standings,
            db_path,
            include_standings=include_standings,
        )

    monkeypatch.setattr(harvest, "save_contest", wrapped)
    db_path = tmp_path / "dfs.db"
    log_path = tmp_path / "harvest.log"
    _seed_harvest(db_path)
    code = harvest.run_harvest(
        db_path,
        log_path,
        "session=abc",
        metadata_loader=lambda _contest_id: dict(_COMPLETED),
        downloader=lambda _contest_id: _STANDINGS.encode(),
    )
    assert code == 0
    assert destinations[0] == db_path
    assert destinations[1] is None
    assert mirrored["standings"] == []
    assert mirrored["include_standings"] is False
    from src.database import connect, get_recent_slates, search_player_performance

    assert list(get_recent_slates(db_path=db_path)["Contest ID"]) == ["1"]
    conn = connect(db_path)
    try:
        sqlite_standings = conn.execute(
            "SELECT COUNT(*) AS n FROM contest_standings WHERE contest_id = '1'"
        ).fetchone()["n"]
    finally:
        conn.close()
    assert sqlite_standings == 2
    players = search_player_performance(contest_id="1", db_path=db_path)
    assert set(players["Player"]) == {"Josh Allen", "Nico Collins"}


def test_harvest_keeps_sqlite_and_hides_credentials_when_postgres_fails(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(harvest, "resolve_database_url", lambda: _SECRET_URL)
    original = harvest.save_contest

    def wrapped(slate, players, standings, db_path=None, include_standings=None):
        if db_path is None:
            raise RuntimeError(f"neon rejected {_SECRET_URL}")
        return original(
            slate,
            players,
            standings,
            db_path,
            include_standings=include_standings,
        )

    monkeypatch.setattr(harvest, "save_contest", wrapped)
    db_path = tmp_path / "dfs.db"
    log_path = tmp_path / "harvest.log"
    _seed_harvest(db_path)
    code = harvest.run_harvest(
        db_path,
        log_path,
        "session=abc",
        metadata_loader=lambda _contest_id: dict(_COMPLETED),
        downloader=lambda _contest_id: _STANDINGS.encode(),
    )
    assert code == 0
    from src.database import get_recent_slates

    assert list(get_recent_slates(db_path=db_path)["Contest ID"]) == ["1"]
    log = log_path.read_text(encoding="utf-8")
    assert "Postgres write failed" in log
    assert "local SQLite copy was kept" in log
    assert "dual-secret" not in log
    assert _SECRET_URL not in log
    assert "postgresql://" not in log


_LIVE_URL = os.environ.get(
    "DFS_TEST_DATABASE_URL",
    "postgresql://dfs:dfs@127.0.0.1:5432/dfs_test",
)


def _live_postgres_available() -> bool:
    try:
        import psycopg

        conn = psycopg.connect(_LIVE_URL)
        conn.close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _live_postgres_available(), reason="local Postgres is not available")
def test_harvest_keeps_sqlite_standings_and_skips_them_on_postgres(
    tmp_path, monkeypatch
):
    import psycopg

    db_path = tmp_path / "dfs.db"
    log_path = tmp_path / "harvest.log"
    _seed_harvest(db_path)
    monkeypatch.setenv("DATABASE_URL", _LIVE_URL)
    monkeypatch.setattr(harvest, "resolve_database_url", lambda: _LIVE_URL)
    monkeypatch.setattr("src.database.resolve_database_url", lambda: _LIVE_URL)

    with psycopg.connect(_LIVE_URL) as conn:
        conn.execute("DROP TABLE IF EXISTS contest_standings")
        conn.execute("DROP TABLE IF EXISTS player_performance")
        conn.execute("DROP TABLE IF EXISTS monitored_contests")
        conn.execute("DROP TABLE IF EXISTS slates")
        conn.commit()

    code = harvest.run_harvest(
        db_path,
        log_path,
        "session=abc",
        metadata_loader=lambda _contest_id: dict(_COMPLETED),
        downloader=lambda _contest_id: _STANDINGS.encode(),
    )
    assert code == 0

    sqlite = sqlite3.connect(db_path)
    try:
        sqlite_standings = sqlite.execute(
            "SELECT COUNT(*) FROM contest_standings WHERE contest_id = '1'"
        ).fetchone()[0]
        sqlite_players = sqlite.execute(
            "SELECT COUNT(*) FROM player_performance WHERE contest_id = '1'"
        ).fetchone()[0]
        sqlite_slate = sqlite.execute(
            """
            SELECT total_entries, cash_cutline, first_place_score
            FROM slates WHERE contest_id = '1'
            """
        ).fetchone()
    finally:
        sqlite.close()
    assert sqlite_standings == 2
    assert sqlite_players == 2
    assert sqlite_slate == (2, 150.0, 180.0)

    with psycopg.connect(_LIVE_URL) as conn:
        pg_standings = conn.execute(
            "SELECT COUNT(*) FROM contest_standings WHERE contest_id = '1'"
        ).fetchone()[0]
        pg_players = conn.execute(
            "SELECT COUNT(*) FROM player_performance WHERE contest_id = '1'"
        ).fetchone()[0]
        pg_slate = conn.execute(
            """
            SELECT total_entries, cash_cutline, first_place_score
            FROM slates WHERE contest_id = '1'
            """
        ).fetchone()
        conn.execute("DROP TABLE IF EXISTS contest_standings")
        conn.execute("DROP TABLE IF EXISTS player_performance")
        conn.execute("DROP TABLE IF EXISTS monitored_contests")
        conn.execute("DROP TABLE IF EXISTS slates")
        conn.commit()
    assert pg_standings == 0
    assert pg_players == 2
    assert pg_slate == (2, 150.0, 180.0)
