"""player_performance unique keys treat missing team/position as empty strings."""

from __future__ import annotations

import sqlite3
from typing import Any, Optional

from src.database import (
    _migrate_player_performance_keys,
    _migrate_postgres_player_performance_keys,
    _normalize_player_performance_row,
    connect,
    save_contest,
    upsert_archive_rows,
)


SLATE = {
    "contest_id": "cpt-1",
    "slate_name": "Showdown",
    "sport": "NFL",
    "slate_type": "Showdown",
    "contest_date": "2026-10-18",
    "total_entries": 2,
    "entry_fee": 5.0,
    "cash_cutline": 100.0,
    "first_place_score": 140.0,
}


def _player_rows(db_path) -> list[tuple]:
    conn = sqlite3.connect(db_path)
    try:
        return [
            tuple(row)
            for row in conn.execute(
                """
                SELECT id, contest_id, player_name, team, position,
                       ownership_pct, actual_fpts
                FROM player_performance
                ORDER BY id
                """
            )
        ]
    finally:
        conn.close()


def _column_info(db_path) -> dict[str, tuple]:
    conn = sqlite3.connect(db_path)
    try:
        return {
            str(row[1]): row
            for row in conn.execute("PRAGMA table_info(player_performance)")
        }
    finally:
        conn.close()


def test_sqlite_null_team_upsert_updates_one_row(tmp_path):
    db_path = tmp_path / "keys.db"
    save_contest(SLATE, [], [], db_path)
    first = {
        "contest_id": "cpt-1",
        "player_name": "Josh Allen",
        "team": None,
        "position": "CPT",
        "salary": 12000,
        "ownership_pct": 0.18,
        "actual_fpts": 30.2,
    }
    second = {
        **first,
        "ownership_pct": 0.22,
        "actual_fpts": 34.5,
    }
    assert upsert_archive_rows("player_performance", [first], db_path) == 1
    assert upsert_archive_rows("player_performance", [second], db_path) == 1

    rows = _player_rows(db_path)
    assert len(rows) == 1
    _id, contest_id, name, team, position, ownership, fpts = rows[0]
    assert contest_id == "cpt-1"
    assert name == "Josh Allen"
    assert team == ""
    assert position == "CPT"
    assert float(ownership) == 0.22
    assert float(fpts) == 34.5


def test_sqlite_save_contest_normalizes_missing_team(tmp_path):
    db_path = tmp_path / "save.db"
    save_contest(
        SLATE,
        [
            {
                "player_name": "Josh Allen",
                "team": None,
                "position": "CPT",
                "salary": 12000,
                "ownership_pct": 0.18,
                "actual_fpts": 30.2,
            }
        ],
        [],
        db_path,
    )
    save_contest(
        SLATE,
        [
            {
                "player_name": "  Josh Allen  ",
                "team": None,
                "position": "CPT",
                "salary": 12000,
                "ownership_pct": 0.25,
                "actual_fpts": 36.0,
            }
        ],
        [],
        db_path,
    )
    rows = _player_rows(db_path)
    assert len(rows) == 1
    assert rows[0][3] == ""
    assert rows[0][2] == "Josh Allen"
    assert float(rows[0][5]) == 0.25
    assert float(rows[0][6]) == 36.0


def _legacy_null_key_archive(db_path) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE slates (
            contest_id TEXT PRIMARY KEY,
            slate_name TEXT
        );
        CREATE TABLE player_performance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            contest_id TEXT REFERENCES slates(contest_id),
            player_name TEXT,
            position TEXT,
            team TEXT,
            salary INTEGER,
            ownership_pct REAL,
            actual_fpts REAL,
            UNIQUE(contest_id, player_name, team, position) ON CONFLICT REPLACE
        );
        INSERT INTO slates (contest_id, slate_name) VALUES ('legacy-1', 'Legacy');
        INSERT INTO player_performance (
            id, contest_id, player_name, position, team, salary, ownership_pct, actual_fpts
        ) VALUES
            (1, 'legacy-1', 'Josh Allen', 'CPT', NULL, 12000, 0.10, 20.0),
            (2, 'legacy-1', 'Nico Collins', 'WR', 'HOU', 6000, 0.11, 18.0),
            (3, 'legacy-1', 'Josh Allen', 'CPT', NULL, 12000, 0.18, 30.2),
            (4, 'legacy-1', 'Josh Allen', 'CPT', '', 12000, 0.12, 22.0),
            (5, 'legacy-1', 'Unknown DST', NULL, NULL, NULL, 0.05, 4.0),
            (6, 'legacy-1', 'Unknown DST', '', '', NULL, 0.07, 6.0);
        """
    )
    conn.commit()
    conn.close()


def test_sqlite_init_deduplicates_legacy_null_keys(tmp_path):
    db_path = tmp_path / "legacy.db"
    _legacy_null_key_archive(db_path)

    conn = connect(db_path)
    conn.close()

    rows = _player_rows(db_path)
    by_name = {row[2]: row for row in rows}
    assert len(rows) == 3
    assert by_name["Josh Allen"][0] == 4
    assert by_name["Josh Allen"][3] == ""
    assert by_name["Josh Allen"][4] == "CPT"
    assert float(by_name["Josh Allen"][5]) == 0.12
    assert by_name["Nico Collins"][0] == 2
    assert by_name["Nico Collins"][3] == "HOU"
    assert by_name["Unknown DST"][0] == 6
    assert by_name["Unknown DST"][3] == ""
    assert by_name["Unknown DST"][4] == ""

    info = _column_info(db_path)
    assert int(info["team"][3]) == 1
    assert int(info["position"][3]) == 1
    assert str(info["team"][4]) == "''"
    assert str(info["position"][4]) == "''"

    conn = sqlite3.connect(db_path)
    try:
        nulls = conn.execute(
            """
            SELECT COUNT(*) FROM player_performance
            WHERE team IS NULL OR position IS NULL
            """
        ).fetchone()[0]
        names = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
    finally:
        conn.close()
    assert nulls == 0
    assert "player_performance_old" not in names

    before = _player_rows(db_path)
    conn = connect(db_path)
    try:
        _migrate_player_performance_keys(conn)
    finally:
        conn.close()
    assert _player_rows(db_path) == before


class _PgCursor:
    def __init__(self, owner: "_PgConnection"):
        self._owner = owner
        self._rows: list[Any] = []

    def execute(self, sql: str, params: Optional[tuple] = None) -> "_PgCursor":
        self._owner.statements.append((sql, params))
        text = " ".join(sql.lower().split())
        if "from information_schema.tables" in text:
            self._rows = [{"?column?": 1}] if self._owner.table_exists else []
        elif "from information_schema.columns" in text:
            self._rows = list(self._owner.columns)
        else:
            self._rows = []
        return self

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class _PgConnection:
    def __init__(self, columns: list[dict[str, Any]], table_exists: bool = True):
        self.columns = columns
        self.table_exists = table_exists
        self.statements: list[tuple[str, Any]] = []

    def execute(self, sql: str, params: Optional[tuple] = None) -> _PgCursor:
        return _PgCursor(self).execute(sql, params)


def test_postgres_migration_is_noop_when_already_migrated():
    conn = _PgConnection(
        [
            {
                "column_name": "team",
                "is_nullable": "NO",
                "column_default": "''::text",
            },
            {
                "column_name": "position",
                "is_nullable": "NO",
                "column_default": "''::text",
            },
        ]
    )
    _migrate_postgres_player_performance_keys(conn)
    sql = "\n".join(statement for statement, _params in conn.statements).lower()
    assert "information_schema.columns" in sql
    assert "delete from player_performance" not in sql
    assert "alter table player_performance" not in sql
    assert "update player_performance" not in sql


def test_postgres_migration_deduplicates_and_enforces_not_null():
    conn = _PgConnection(
        [
            {
                "column_name": "team",
                "is_nullable": "YES",
                "column_default": None,
            },
            {
                "column_name": "position",
                "is_nullable": "YES",
                "column_default": None,
            },
        ]
    )
    _migrate_postgres_player_performance_keys(conn)
    sql = "\n".join(statement for statement, _params in conn.statements).lower()
    assert "delete from player_performance" in sql
    assert "coalesce(team, '')" in sql
    assert "max(id)" in sql
    assert "update player_performance set team = '' where team is null" in sql
    assert "update player_performance set position = '' where position is null" in sql
    assert "alter column team set default ''" in sql
    assert "alter column team set not null" in sql
    assert "alter column position set default ''" in sql
    assert "alter column position set not null" in sql


def test_normalize_player_performance_row_strips_null_keys():
    contest_id, name, position, team, salary, ownership, fpts = (
        _normalize_player_performance_row(
            {
                "contest_id": "  cpt-1  ",
                "player_name": "  Josh Allen  ",
                "team": None,
                "position": "CPT",
                "salary": 12000,
                "ownership_pct": 0.2,
                "actual_fpts": 30.0,
            }
        )
    )
    assert contest_id == "cpt-1"
    assert name == "Josh Allen"
    assert team == ""
    assert position == "CPT"
    assert salary == 12000
    assert ownership == 0.2
    assert fpts == 30.0


def test_mock_postgres_write_normalizes_null_team(monkeypatch):
    from tests.test_postgres_archive import PLAYERS, SLATE as PG_SLATE, STANDINGS, _mock_postgres

    fake = _mock_postgres(monkeypatch)
    players = [
        {
            **PLAYERS[0],
            "team": None,
            "position": "CPT",
        }
    ]
    save_contest(PG_SLATE, players, STANDINGS)
    inserts = [
        params
        for sql, params in fake.statements
        if "insert into player_performance" in " ".join(sql.lower().split())
    ]
    assert inserts
    row = inserts[0][0]
    assert row[0] == "pg-1"
    assert row[1] == "Josh Allen"
    assert row[2] == "CPT"
    assert row[3] == ""
