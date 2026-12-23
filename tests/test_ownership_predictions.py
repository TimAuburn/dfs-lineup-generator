"""ownership_predictions schema, upsert parity, migration, and accuracy summary."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from src.database import (
    connect,
    get_ownership_accuracy_summary,
    get_ownership_predictions,
    save_contest,
    save_ownership_predictions,
    save_salary_snapshot,
)

_LIVE_URL = os.environ.get(
    "DFS_TEST_DATABASE_URL",
    "postgresql://dfs:dfs@127.0.0.1:5432/dfs_test",
)


def _row(**overrides):
    row = {
        "slate_key": "slate-own",
        "slate_type": "Classic",
        "slate_date": "2026-09-10",
        "contest_type": "large_gpp",
        "player_name": "Patrick Mahomes",
        "position": "QB",
        "team": "KC",
        "predicted_own_pct": 18.4,
        "own_low_pct": 10.0,
        "own_high_pct": 26.0,
        "model_version": "1.0.0",
        "predicted_at": "2026-09-10T12:00:00Z",
    }
    row.update(overrides)
    return row


def test_sqlite_schema_creates_ownership_predictions_and_index(tmp_path):
    db_path = tmp_path / "dfs.db"
    conn = connect(db_path)
    try:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(ownership_predictions)")]
        unique = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'ownership_predictions'"
        ).fetchone()[0]
        index = conn.execute(
            """
            SELECT sql FROM sqlite_master
            WHERE type = 'index' AND name = 'idx_ownership_predictions_date_type_contest'
            """
        ).fetchone()
    finally:
        conn.close()
    assert columns[:5] == ["id", "slate_key", "slate_type", "slate_date", "contest_type"]
    assert "predicted_own_pct" in columns
    assert "UNIQUE (slate_key, contest_type, player_name, team, position)" in unique.replace("\n", " ")
    index_sql = " ".join(str(index[0] or "").lower().split())
    assert "slate_date" in index_sql and "slate_type" in index_sql and "contest_type" in index_sql


def test_sqlite_upsert_updates_prediction_in_place(tmp_path):
    db_path = tmp_path / "dfs.db"
    assert save_ownership_predictions([_row()], db_path) == 1
    assert save_ownership_predictions([_row(predicted_own_pct=22.0, predicted_at="2026-09-10T15:00:00Z")], db_path) == 1
    stored = get_ownership_predictions(slate_key="slate-own", db_path=db_path)
    assert len(stored) == 1
    assert float(stored.loc[0, "predicted_own_pct"]) == 22.0
    assert str(stored.loc[0, "predicted_at"]) == "2026-09-10T15:00:00Z"


def _seed_accuracy_archive(db_path: Path) -> None:
    players = [
        ("Patrick Mahomes", "QB", "KC", 7200, 0.20),
        ("Josh Allen", "QB", "BUF", 7400, 0.28),
        ("Christian McCaffrey", "RB", "SF", 7800, 0.24),
        ("Tyreek Hill", "WR", "MIA", 7600, 0.22),
        ("Travis Kelce", "TE", "KC", 5600, 0.16),
        ("Bills", "DST", "BUF", 3200, 0.12),
    ]
    save_contest(
        {
            "contest_id": "acc-1",
            "slate_name": "NFL Milly Maker",
            "sport": "NFL",
            "slate_type": "Classic",
            "contest_date": "2026-09-11",
            "total_entries": 150000,
            "entry_fee": 20,
            "cash_cutline": 100,
            "first_place_score": 180,
        },
        [
            {
                "player_name": name,
                "position": position,
                "team": team,
                "salary": salary,
                "ownership_pct": own,
                "actual_fpts": 12.0,
            }
            for name, position, team, salary, own in players
        ],
        [],
        db_path,
    )
    save_salary_snapshot(
        [
            {
                "slate_key": "slate-own",
                "slate_type": "Classic",
                "slate_date": "2026-09-10",
                "source_name": "DKSalaries.csv",
                "player_name": name,
                "position": position,
                "team": team,
                "salary": salary,
                "avg_fppg": 15.0,
                "game_info": "KC@BUF 09/10/2026 08:20PM ET",
                "imported_at": "2026-09-10T12:00:00Z",
            }
            for name, position, team, salary, _own in players
        ],
        db_path,
    )
    save_ownership_predictions(
        [
            _row(
                player_name=name,
                position=position,
                team=team,
                predicted_own_pct=own * 100.0 + 1.5,
                own_low_pct=max(0.0, own * 100.0 - 5),
                own_high_pct=min(100.0, own * 100.0 + 8),
            )
            for name, position, team, _salary, own in players
        ],
        db_path,
    )


def test_accuracy_summary_matches_overlap_and_reports_mae_and_spearman(tmp_path):
    db_path = tmp_path / "dfs.db"
    empty = get_ownership_accuracy_summary(db_path)
    assert empty["empty"] is True
    _seed_accuracy_archive(db_path)
    summary = get_ownership_accuracy_summary(db_path)
    assert summary["empty"] is False
    assert summary["matched_slates"] == 1
    assert summary["matched_players"] == 6
    assert summary["mae"] == pytest.approx(1.5, abs=1e-6)
    assert summary["spearman"] == pytest.approx(1.0, abs=1e-6)
    assert summary["by_contest_type"]["large_gpp"]["matched_players"] == 6


def test_accuracy_summary_matches_empty_standings_team_and_larger_prediction_pool(tmp_path):
    db_path = tmp_path / "dfs.db"
    teams = ("KC", "BUF", "PHI", "DAL", "DET", "GB")
    positions = ("QB", "RB", "WR", "TE", "DST")
    pool = []
    for i in range(60):
        position = positions[i % 5]
        team = teams[i % 6]
        name = f"{team} DST {i:02d}" if position == "DST" else f"Archive Player {i:02d}"
        pool.append((name, position, team, 4000 + i * 40, 8.0 + (i % 10)))
    rostered = pool[:20]
    save_contest(
        {
            "contest_id": "acc-empty-team",
            "slate_name": "NFL Milly Maker",
            "sport": "NFL",
            "slate_type": "Classic",
            "contest_date": "2026-09-11",
            "total_entries": 150000,
            "entry_fee": 20,
            "cash_cutline": 100,
            "first_place_score": 180,
        },
        [
            {
                "player_name": name,
                "position": position,
                "team": "",
                "salary": salary,
                "ownership_pct": 0.05 + (idx * 0.01),
                "actual_fpts": 12.0,
            }
            for idx, (name, position, _team, salary, _fppg) in enumerate(rostered)
        ],
        [],
        db_path,
    )
    save_salary_snapshot(
        [
            {
                "slate_key": "slate-empty-team",
                "slate_type": "Classic",
                "slate_date": "2026-09-10",
                "source_name": "DKSalaries.csv",
                "player_name": name,
                "position": position,
                "team": team,
                "salary": salary,
                "avg_fppg": fppg,
                "game_info": "KC@BUF 09/10/2026 08:20PM ET",
                "imported_at": "2026-09-10T12:00:00Z",
            }
            for name, position, team, salary, fppg in pool
        ],
        db_path,
    )
    save_ownership_predictions(
        [
            _row(
                slate_key="slate-empty-team",
                player_name=name,
                position=position,
                team=team,
                predicted_own_pct=(0.05 + (idx * 0.01)) * 100.0 + 1.5 if idx < 20 else 1.5,
                own_low_pct=0.0,
                own_high_pct=40.0,
            )
            for idx, (name, position, team, _salary, _fppg) in enumerate(pool)
        ],
        db_path,
    )
    summary = get_ownership_accuracy_summary(db_path)
    assert summary["empty"] is False
    assert summary["matched_slates"] == 1
    assert summary["matched_players"] == 60
    assert summary["mae"] == pytest.approx(1.5, abs=1e-6)
    assert summary["spearman"] == pytest.approx(1.0, abs=1e-6)
    assert summary["by_contest_type"]["large_gpp"]["matched_players"] == 60


def _live_postgres_available() -> bool:
    try:
        import psycopg

        conn = psycopg.connect(_LIVE_URL)
        conn.close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _live_postgres_available(), reason="local Postgres is not available")
def test_live_postgres_ownership_prediction_upsert_and_index(monkeypatch):
    import psycopg

    monkeypatch.setenv("DATABASE_URL", _LIVE_URL)
    monkeypatch.setattr("src.database.resolve_database_url", lambda: _LIVE_URL)
    with psycopg.connect(_LIVE_URL) as conn:
        conn.execute("DROP TABLE IF EXISTS ownership_predictions")
        conn.commit()

    conn = connect()
    try:
        index = conn.execute(
            """
            SELECT indexname, indexdef
            FROM pg_indexes
            WHERE indexname = 'idx_ownership_predictions_date_type_contest'
            """
        ).fetchone()
        columns = {
            row["column_name"]
            for row in conn.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_name = 'ownership_predictions'
                """
            ).fetchall()
        }
    finally:
        conn.close()
    assert index is not None
    assert "slate_date" in index["indexdef"].lower()
    assert "contest_type" in index["indexdef"].lower()
    assert {"predicted_own_pct", "own_low_pct", "own_high_pct", "model_version"} <= columns

    save_ownership_predictions([_row()])
    save_ownership_predictions([_row(predicted_own_pct=21.5)])
    stored = get_ownership_predictions(slate_key="slate-own")
    assert len(stored) == 1
    assert float(stored.loc[0, "predicted_own_pct"]) == 21.5

    with psycopg.connect(_LIVE_URL) as conn:
        conn.execute("DROP TABLE IF EXISTS ownership_predictions")
        conn.commit()
