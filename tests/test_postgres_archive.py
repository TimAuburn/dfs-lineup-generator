"""Postgres archive schema and public functions, with a mock and live server."""

from __future__ import annotations

import os
from typing import Any, Optional

import pandas as pd
import pytest

from src.database import (
    connect,
    get_chalk_and_cutline_summary,
    get_recent_slates,
    import_standings,
    save_contest,
    save_monitored_contests,
    save_salary_pool_if_new,
    search_player_performance,
    slate_exists,
    upsert_archive_rows,
)

_LIVE_URL = os.environ.get(
    "DFS_TEST_DATABASE_URL",
    "postgresql://dfs:dfs@127.0.0.1:5432/dfs_test",
)

SLATE = {
    "contest_id": "pg-1",
    "slate_name": "HOU at JAX",
    "sport": "NFL",
    "slate_type": "Showdown",
    "contest_date": "2026-10-18",
    "total_entries": 4,
    "entry_fee": 20.0,
    "cash_cutline": 150.0,
    "first_place_score": 180.0,
}
PLAYERS = [
    {
        "player_name": "Josh Allen",
        "position": "QB",
        "team": "BUF",
        "salary": 8000,
        "ownership_pct": 0.184,
        "actual_fpts": 30.2,
    },
    {
        "player_name": "Nico Collins",
        "position": "WR",
        "team": "HOU",
        "salary": 6000,
        "ownership_pct": 0.10,
        "actual_fpts": 22.0,
    },
]
STANDINGS = [
    {
        "entry_id": "100",
        "entry_name": "Alpha",
        "rank": 1,
        "points": 180.0,
        "lineup": "QB Josh Allen",
    }
]


class _FakeCursor:
    def __init__(self, owner: "_FakeConnection"):
        self._owner = owner
        self.description = [("contest_id",), ("content_hash",)]
        self._rows: list[Any] = []

    def execute(self, sql: str, params: Optional[tuple] = None) -> "_FakeCursor":
        self._owner.statements.append((sql, params))
        text = " ".join(sql.lower().split())
        if "from slates where contest_id" in text or "from slates where content_hash" in text:
            self._rows = []
        elif text.startswith("select"):
            self._rows = []
        return self

    def executemany(self, sql: str, seq_of_params) -> "_FakeCursor":
        self._owner.statements.append((sql, list(seq_of_params)))
        return self

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)

    def close(self) -> None:
        return None


class _FakeConnection:
    def __init__(self):
        self.statements: list[tuple[str, Any]] = []
        self.closed = False
        self.commits = 0

    def execute(self, sql: str, params: Optional[tuple] = None) -> _FakeCursor:
        cursor = _FakeCursor(self)
        return cursor.execute(sql, params)

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> "_FakeConnection":
        return self

    def __exit__(self, *_args) -> bool:
        self.commit()
        return False


def _joined_sql(conn: _FakeConnection) -> str:
    return "\n".join(sql for sql, _params in conn.statements)


def test_mock_postgres_creates_schema_and_uses_percent_placeholders(monkeypatch):
    fake = _FakeConnection()

    def fake_connect(url, row_factory=None):
        fake.seen_url = url
        fake.row_factory = row_factory
        return fake

    monkeypatch.setenv(
        "DATABASE_URL",
        "postgres://mock_user:mock-pass@ep-demo.neon.tech/dfs",
    )
    monkeypatch.setattr("src.database.resolve_database_url", lambda: (
        "postgresql://mock_user:mock-pass@ep-demo.neon.tech/dfs?sslmode=require"
    ))
    monkeypatch.setattr("psycopg.connect", fake_connect)

    conn = connect()
    try:
        sql = _joined_sql(fake)
        assert "create table if not exists slates" in sql.lower()
        assert "create table if not exists player_performance" in sql.lower()
        assert "create table if not exists contest_standings" in sql.lower()
        assert "create table if not exists monitored_contests" in sql.lower()
        assert "create table if not exists salary_snapshots" in sql.lower()
        assert "idx_slates_content_hash" in sql.lower()
        assert "idx_salary_snapshots_date_type" in sql.lower()
        assert "bigserial" in sql.lower()
        conn.execute("SELECT 1 FROM slates WHERE contest_id = ?", ("pg-1",))
        executed = fake.statements[-1][0]
        assert "%s" in executed
        assert "?" not in executed
        conn.execute('SELECT ROUND(1.0, 2) AS "Ownership %"')
        assert "%%" in fake.statements[-1][0]
    finally:
        conn.close()
    assert fake.closed is True
    assert "mock-pass" not in sql


def _mock_postgres(monkeypatch) -> _FakeConnection:
    fake = _FakeConnection()

    def fake_connect(url, row_factory=None):
        fake.seen_url = url
        fake.row_factory = row_factory
        return fake

    monkeypatch.setenv(
        "DATABASE_URL",
        "postgres://mock_user:mock-pass@ep-demo.neon.tech/dfs",
    )
    monkeypatch.setattr(
        "src.database.resolve_database_url",
        lambda: "postgresql://mock_user:mock-pass@ep-demo.neon.tech/dfs?sslmode=require",
    )
    monkeypatch.setattr("psycopg.connect", fake_connect)
    return fake


def _standings_inserts(conn: _FakeConnection) -> list[str]:
    return [
        sql
        for sql, _params in conn.statements
        if "insert into contest_standings" in " ".join(sql.lower().split())
    ]


def test_mock_postgres_save_contest_skips_standings_by_default(monkeypatch):
    fake = _mock_postgres(monkeypatch)
    save_contest(SLATE, PLAYERS, STANDINGS)
    sql = _joined_sql(fake).lower()
    assert "insert into slates" in sql
    assert "insert into player_performance" in sql
    assert _standings_inserts(fake) == []
    assert "mock-pass" not in sql


def test_mock_postgres_save_contest_writes_standings_when_opted_in(monkeypatch):
    fake = _mock_postgres(monkeypatch)
    save_contest(SLATE, PLAYERS, STANDINGS, include_standings=True)
    assert _standings_inserts(fake)
    params = [
        item
        for sql, item in fake.statements
        if "insert into contest_standings" in " ".join(sql.lower().split())
    ]
    assert params
    assert params[0][0][0] == "pg-1"


def test_mock_postgres_import_standings_skips_raw_rows_by_default(monkeypatch):
    fake = _mock_postgres(monkeypatch)
    result = import_standings(
        SLATE,
        PLAYERS,
        STANDINGS,
        "abc123",
        source_contest_id="197055070",
        imported_at="2026-11-10T17:00:00Z",
    )
    assert result.status == "imported"
    sql = _joined_sql(fake).lower()
    assert "insert into slates" in sql
    assert "insert into player_performance" in sql
    assert _standings_inserts(fake) == []


def test_mock_postgres_import_standings_writes_rows_when_opted_in(monkeypatch):
    fake = _mock_postgres(monkeypatch)
    result = import_standings(
        SLATE,
        PLAYERS,
        STANDINGS,
        "abc123",
        source_contest_id="197055070",
        imported_at="2026-11-10T17:00:00Z",
        include_standings=True,
    )
    assert result.status == "imported"
    assert _standings_inserts(fake)


def _live_postgres_available() -> bool:
    try:
        import psycopg

        conn = psycopg.connect(_LIVE_URL)
        conn.close()
        return True
    except Exception:
        return False


pytestmark_live = pytest.mark.skipif(
    not _live_postgres_available(),
    reason="local Postgres is not available",
)


@pytest.fixture
def postgres_url(monkeypatch):
    if not _live_postgres_available():
        pytest.skip("local Postgres is not available")
    import psycopg

    monkeypatch.setenv("DATABASE_URL", _LIVE_URL)
    monkeypatch.setattr("src.database.resolve_database_url", lambda: _LIVE_URL)
    with psycopg.connect(_LIVE_URL) as conn:
        conn.execute("DROP TABLE IF EXISTS contest_standings")
        conn.execute("DROP TABLE IF EXISTS player_performance")
        conn.execute("DROP TABLE IF EXISTS monitored_contests")
        conn.execute("DROP TABLE IF EXISTS salary_snapshots")
        conn.execute("DROP TABLE IF EXISTS ownership_predictions")
        conn.execute("DROP TABLE IF EXISTS slates")
        conn.commit()
    yield _LIVE_URL
    with psycopg.connect(_LIVE_URL) as conn:
        conn.execute("DROP TABLE IF EXISTS contest_standings")
        conn.execute("DROP TABLE IF EXISTS player_performance")
        conn.execute("DROP TABLE IF EXISTS monitored_contests")
        conn.execute("DROP TABLE IF EXISTS salary_snapshots")
        conn.execute("DROP TABLE IF EXISTS ownership_predictions")
        conn.execute("DROP TABLE IF EXISTS slates")
        conn.commit()


@pytestmark_live
def test_live_postgres_schema_upserts_and_public_queries(postgres_url):
    conn = connect()
    try:
        tables = {
            row["table_name"]
            for row in conn.execute(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public'
                """
            ).fetchall()
        }
        index = conn.execute(
            """
            SELECT indexname, indexdef
            FROM pg_indexes
            WHERE indexname = 'idx_slates_content_hash'
            """
        ).fetchone()
    finally:
        conn.close()
    assert {
        "slates",
        "player_performance",
        "contest_standings",
        "monitored_contests",
        "salary_snapshots",
        "ownership_predictions",
    } <= tables
    assert index is not None
    assert "content_hash is not null" in index["indexdef"].lower()

    save_contest(SLATE, PLAYERS, STANDINGS)
    assert slate_exists("pg-1") is True
    save_contest({**SLATE, "first_place_score": 200.0}, PLAYERS, STANDINGS)
    recent = get_recent_slates()
    assert list(recent["Contest ID"]) == ["pg-1"]
    assert float(recent.loc[0, "Top Score"]) == 200.0
    assert float(recent.loc[0, "Cash Cutline"]) == 150.0
    conn = connect()
    try:
        default_standings = conn.execute(
            "SELECT COUNT(*) AS n FROM contest_standings WHERE contest_id = ?",
            ("pg-1",),
        ).fetchone()["n"]
        player_count = conn.execute(
            "SELECT COUNT(*) AS n FROM player_performance WHERE contest_id = ?",
            ("pg-1",),
        ).fetchone()["n"]
    finally:
        conn.close()
    assert default_standings == 0
    assert player_count == 2

    save_contest(SLATE, PLAYERS, STANDINGS, include_standings=True)
    conn = connect()
    try:
        opted_in = conn.execute(
            "SELECT COUNT(*) AS n FROM contest_standings WHERE contest_id = ?",
            ("pg-1",),
        ).fetchone()["n"]
    finally:
        conn.close()
    assert opted_in == 1

    found = search_player_performance(player_name="josh")
    assert list(found["Player"]) == ["Josh Allen"]
    assert float(found.loc[0, "Ownership %"]) == 18.4

    summary = get_chalk_and_cutline_summary()
    assert float(summary.loc[0, "Chalk Avg FPTS"]) == 30.2

    save_monitored_contests(
        [
            {
                "contest_id": "pg-1",
                "slate_name": "HOU at JAX",
                "entry_fee": 20.0,
                "prize_pool": 15000.0,
                "draft_group_id": "55",
            }
        ]
    )
    save_monitored_contests(
        [
            {
                "contest_id": "pg-1",
                "slate_name": "Updated",
                "entry_fee": 20.0,
                "prize_pool": 16000.0,
                "draft_group_id": "55",
            }
        ]
    )
    conn = connect()
    try:
        monitored = conn.execute(
            "SELECT slate_name, prize_pool FROM monitored_contests WHERE contest_id = ?",
            ("pg-1",),
        ).fetchone()
    finally:
        conn.close()
    assert monitored["slate_name"] == "Updated"
    assert float(monitored["prize_pool"]) == 16000.0

    pool = pd.DataFrame(
        [
            {
                "Name": "Josh Allen",
                "Position": "QB",
                "TeamAbbrev": "BUF",
                "Salary": 8000,
                "Game Info": "HOU@JAX 10/18/2026 01:00PM ET",
            }
        ]
    )
    assert save_salary_pool_if_new(pool, "Classic", "file-pg", "DK.csv") is True
    assert save_salary_pool_if_new(pool, "Classic", "file-pg", "DK.csv") is False

    first = import_standings(
        SLATE,
        PLAYERS,
        STANDINGS,
        "abc123",
        source_contest_id="197055070",
        imported_at="2026-11-10T17:00:00Z",
    )
    second = import_standings(
        SLATE,
        PLAYERS,
        STANDINGS,
        "abc123",
        source_contest_id="197055070",
        imported_at="2026-11-10T18:00:00Z",
    )
    assert first.status == "imported"
    assert second.status == "duplicate"
    conn = connect()
    try:
        imported_standings = conn.execute(
            "SELECT COUNT(*) AS n FROM contest_standings WHERE contest_id = ?",
            ("197055070",),
        ).fetchone()["n"]
        imported_slate = conn.execute(
            """
            SELECT total_entries, cash_cutline, first_place_score
            FROM slates WHERE contest_id = ?
            """,
            ("197055070",),
        ).fetchone()
        imported_players = conn.execute(
            "SELECT COUNT(*) AS n FROM player_performance WHERE contest_id = ?",
            ("197055070",),
        ).fetchone()["n"]
    finally:
        conn.close()
    assert imported_standings == 0
    assert int(imported_slate["total_entries"]) == 4
    assert float(imported_slate["cash_cutline"]) == 150.0
    assert float(imported_slate["first_place_score"]) == 180.0
    assert imported_players == 2

    opted = import_standings(
        {**SLATE, "contest_id": "pg-standings"},
        PLAYERS,
        STANDINGS,
        "def456",
        source_contest_id="pg-standings",
        imported_at="2026-11-10T19:00:00Z",
        include_standings=True,
    )
    assert opted.status == "imported"
    conn = connect()
    try:
        opted_count = conn.execute(
            "SELECT COUNT(*) AS n FROM contest_standings WHERE contest_id = ?",
            ("pg-standings",),
        ).fetchone()["n"]
    finally:
        conn.close()
    assert opted_count == 1

    upsert_archive_rows(
        "player_performance",
        [
            {
                "contest_id": "pg-1",
                "player_name": "Josh Allen",
                "position": "QB",
                "team": "BUF",
                "salary": 8100,
                "ownership_pct": 0.2,
                "actual_fpts": 31.0,
            }
        ],
    )
    updated = search_player_performance(contest_id="pg-1", player_name="Allen")
    assert int(updated.loc[0, "Salary"]) == 8100
