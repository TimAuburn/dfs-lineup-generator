"""Live Streamlit pre-lock salary snapshots with projections and Vegas lines."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.database import get_salary_snapshots
from src.parser import parse_dk_csv
from src.salary_history import (
    live_snapshot_fingerprint,
    persist_salary_snapshots_local_first,
    snapshot_rows_from_pool,
)

CLASSIC = Path(__file__).parent / "mock_dk_salaries.csv"
SHOWDOWN = Path(__file__).parent / "mock_dk_showdown.csv"
APP = Path(__file__).resolve().parents[1] / "app.py"

VEGAS = {
    "KC": {"total": 47.5, "itt": 26.0, "spread": -4.5, "game": "KC@BUF"},
    "BUF": {"total": 47.5, "itt": 21.5, "spread": 4.5, "game": "KC@BUF"},
}


def test_live_rows_include_projections_and_vegas_when_available():
    pool = parse_dk_csv(CLASSIC)
    pool["Projection"] = pool["AvgPointsPerGame"] + 1.5
    rows = snapshot_rows_from_pool(
        pool,
        slate_type="Classic",
        source_name="DKSalaries.csv",
        vegas_lines=VEGAS,
        include_features=True,
    )
    mahomes = next(row for row in rows if row["player_name"] == "Patrick Mahomes")
    assert mahomes["proj_fpts"] == pytest.approx(24.0)
    assert mahomes["vegas_game_total"] == 47.5
    assert mahomes["vegas_team_implied"] == 26.0
    assert mahomes["vegas_spread"] == -4.5
    assert mahomes["position"] == "QB"


def test_missing_vegas_and_projections_stay_null():
    pool = parse_dk_csv(CLASSIC)
    pool = pool.drop(columns=["Projection"])
    rows = snapshot_rows_from_pool(
        pool,
        include_features=True,
        vegas_lines={},
    )
    assert rows
    assert all(row["proj_fpts"] is None for row in rows)
    assert all(row["vegas_game_total"] is None for row in rows)
    assert all(row["vegas_team_implied"] is None for row in rows)
    assert all(row["vegas_spread"] is None for row in rows)


def test_showdown_live_snapshot_keeps_cpt_and_flex():
    pool = parse_dk_csv(SHOWDOWN)
    rows = snapshot_rows_from_pool(pool, slate_type="Showdown", include_features=True)
    mahomes = [row for row in rows if row["player_name"] == "Patrick Mahomes"]
    assert {row["position"] for row in mahomes} == {"CPT", "FLEX"}


def test_persist_live_snapshot_and_fingerprint_guard(tmp_path, monkeypatch):
    db_path = tmp_path / "dfs.db"
    monkeypatch.setattr("src.salary_history.database_mod.resolve_database_url", lambda: None)
    pool = parse_dk_csv(CLASSIC)
    pool["Projection"] = 18.0
    rows = snapshot_rows_from_pool(
        pool,
        vegas_lines=VEGAS,
        include_features=True,
        source_name="DKSalaries.csv",
    )
    first = live_snapshot_fingerprint(rows)
    saved, error = persist_salary_snapshots_local_first(rows, db_path)
    assert error is None
    assert saved == len(rows)
    stored = get_salary_snapshots(slate_key=rows[0]["slate_key"], db_path=db_path)
    mahomes = stored.loc[stored["player_name"] == "Patrick Mahomes"].iloc[0]
    assert float(mahomes["proj_fpts"]) == 18.0
    assert float(mahomes["vegas_game_total"]) == 47.5

    again = snapshot_rows_from_pool(
        pool,
        vegas_lines=VEGAS,
        include_features=True,
        source_name="DKSalaries.csv",
    )
    assert live_snapshot_fingerprint(again) == first

    changed = pool.copy()
    changed["Projection"] = 19.0
    later = snapshot_rows_from_pool(
        changed,
        vegas_lines=VEGAS,
        include_features=True,
        source_name="DKSalaries.csv",
    )
    assert live_snapshot_fingerprint(later) != first


def test_app_wires_live_snapshot_after_vegas_lines():
    text = APP.read_text(encoding="utf-8")
    assert "def _save_live_salary_snapshot(" in text
    assert "snapshot_rows_from_pool(" in text
    assert "persist_salary_snapshots_local_first(" in text
    assert "salary_snapshot_fingerprint" in text
    vegas_at = text.index('vegas_lines = reconciled["lines"]')
    save_at = text.index("_save_live_salary_snapshot(", vegas_at)
    assert vegas_at < save_at


def test_player_pool_view_saves_snapshot_without_crashing(tmp_path, monkeypatch):
    import json

    from src.data_loader import lines_to_frame
    from src.dk_scoring import SCORING_VERSION
    from src.slate_week import slate_games_from_pool, slate_key
    from src.sleeper import MATCH_CACHE_VERSION
    from src.vegas_cache import CACHE_SCHEMA_VERSION

    app_test = pytest.importorskip("streamlit.testing.v1")
    db_path = tmp_path / "dfs.db"
    monkeypatch.setattr("src.database.DEFAULT_DB_PATH", db_path)
    monkeypatch.setattr("src.salary_history.database_mod.resolve_database_url", lambda: None)
    monkeypatch.setattr("src.database.resolve_database_url", lambda: None)

    pool = parse_dk_csv(CLASSIC)
    pool["Projection"] = pool["AvgPointsPerGame"]
    pool["PPR"] = pd.Series(pd.NA, index=pool.index, dtype="Float64")
    pool["Scoring"] = ""
    pool["ScoringNote"] = ""
    key = slate_key(slate_games_from_pool(pool))
    pool.attrs["scoring_version"] = SCORING_VERSION
    pool.attrs["match_schema"] = MATCH_CACHE_VERSION
    pool.attrs["slate_key"] = key
    pool.attrs["fingerprint"] = f"test|{key}"
    empty_fetch = json.dumps({}, sort_keys=True, default=str)
    at = app_test.AppTest.from_file(str(APP), default_timeout=90)
    at.session_state["app_view"] = "Player pool"
    at.session_state["contest_preset"] = "classic_cash"
    at.session_state["contest_format"] = "classic"
    at.session_state["player_pool"] = pool
    at.session_state["pool_source_name"] = "DKSalaries.csv"
    at.session_state["pool_signature"] = "pool"
    at.session_state["sleeper_summary"] = {
        "ok": True,
        "applied": True,
        "scoring": SCORING_VERSION,
        "match_schema": MATCH_CACHE_VERSION,
        "season": "2026",
        "week": 1,
        "season_type": "regular",
        "fingerprint": pool.attrs["fingerprint"],
        "slate_key": key,
        "matched": 0,
        "rows": int(len(pool)),
        "inactive_rows": 0,
        "ppr_fallback_rows": 0,
    }
    at.session_state["vegas_schema"] = CACHE_SCHEMA_VERSION
    at.session_state["vegas_source_json"] = empty_fetch
    at.session_state["vegas_editor_version"] = 1
    at.session_state["vegas_frame"] = lines_to_frame(VEGAS)
    at.session_state["weather_by_home"] = {}
    at.session_state["weather_source_json"] = empty_fetch
    at.run(timeout=90)
    assert not at.exception, at.exception
    stored = get_salary_snapshots(db_path=db_path)
    assert not stored.empty
    assert set(stored["slate_type"]) == {"Classic"}
    mahomes = stored.loc[stored["player_name"] == "Patrick Mahomes"].iloc[0]
    assert float(mahomes["proj_fpts"]) == 22.5
    assert float(mahomes["vegas_game_total"]) == 47.5
    at.run(timeout=90)
    assert not at.exception, at.exception
    fingerprint = at.session_state["salary_snapshot_fingerprint"]
    assert fingerprint
    at.run(timeout=90)
    assert not at.exception, at.exception
    assert at.session_state["salary_snapshot_fingerprint"] == fingerprint
    again = get_salary_snapshots(db_path=db_path)
    assert len(again) == len(stored)
