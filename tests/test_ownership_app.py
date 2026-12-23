"""Streamlit player-pool ownership fill, overrides, export, and archive accuracy."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import lines_to_frame
from src.dk_scoring import SCORING_VERSION
from src.ownership_model import player_pool_export_frame
from src.parser import parse_dk_csv
from src.player_pool import collapse_for_editor
from src.slate_week import slate_games_from_pool, slate_key
from src.sleeper import MATCH_CACHE_VERSION
from src.vegas_cache import CACHE_SCHEMA_VERSION

CLASSIC = Path(__file__).parent / "mock_dk_salaries.csv"
APP = Path(__file__).resolve().parents[1] / "app.py"
VEGAS = {
    "KC": {"total": 47.5, "itt": 26.0, "spread": -4.5, "game": "KC@BUF"},
    "BUF": {"total": 47.5, "itt": 21.5, "spread": 4.5, "game": "KC@BUF"},
}


def _scored_pool() -> pd.DataFrame:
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
    return pool


def _sleeper_summary(pool: pd.DataFrame) -> dict:
    return {
        "ok": True,
        "applied": True,
        "scoring": SCORING_VERSION,
        "match_schema": MATCH_CACHE_VERSION,
        "season": "2026",
        "week": 1,
        "season_type": "regular",
        "fingerprint": pool.attrs["fingerprint"],
        "slate_key": pool.attrs["slate_key"],
        "matched": 0,
        "rows": int(len(pool)),
        "inactive_rows": 0,
        "ppr_fallback_rows": 0,
    }


def _player_editor(at):
    for editor in at.data_editor:
        value = editor.value
        if value is not None and "Name" in value.columns and "Projection" in value.columns:
            return editor
    raise AssertionError("player editor was not on the page")


def _run_pool_app(monkeypatch, tmp_path, *, preset: str = "classic_cash"):
    app_test = pytest.importorskip("streamlit.testing.v1")
    db_path = tmp_path / "dfs.db"
    monkeypatch.setattr("src.database.DEFAULT_DB_PATH", db_path)
    monkeypatch.setattr("src.salary_history.database_mod.resolve_database_url", lambda: None)
    monkeypatch.setattr("src.database.resolve_database_url", lambda: None)
    pool = _scored_pool()
    empty_fetch = json.dumps({}, sort_keys=True, default=str)
    at = app_test.AppTest.from_file(str(APP), default_timeout=90)
    at.session_state["app_view"] = "Player pool"
    at.session_state["contest_preset"] = preset
    at.session_state["contest_format"] = "classic"
    at.session_state["player_pool"] = pool
    at.session_state["pool_source_name"] = "DKSalaries.csv"
    at.session_state["pool_signature"] = "own-pool"
    at.session_state["sleeper_summary"] = _sleeper_summary(pool)
    at.session_state["vegas_schema"] = CACHE_SCHEMA_VERSION
    at.session_state["vegas_source_json"] = empty_fetch
    at.session_state["vegas_editor_version"] = 1
    at.session_state["vegas_frame"] = lines_to_frame(VEGAS)
    at.session_state["weather_by_home"] = {}
    at.session_state["weather_source_json"] = empty_fetch
    at.run(timeout=90)
    return at, db_path


def test_player_pool_autofills_proj_own_and_bands(monkeypatch, tmp_path):
    at, db_path = _run_pool_app(monkeypatch, tmp_path, preset="classic_cash")
    assert not at.exception, at.exception
    editor = _player_editor(at)
    labels = json.loads(editor.columns)
    assert labels["Ownership %"]["label"] == "Proj Own %"
    assert "Own Low %" in editor.value.columns
    assert "Own High %" in editor.value.columns
    owned = pd.to_numeric(editor.value["Ownership %"], errors="coerce")
    low = pd.to_numeric(editor.value["Own Low %"], errors="coerce")
    high = pd.to_numeric(editor.value["Own High %"], errors="coerce")
    assert owned.notna().all()
    assert ((low <= owned + 1e-6) & (owned <= high + 1e-6)).all()
    from src.database import get_ownership_predictions

    stored = get_ownership_predictions(db_path=db_path)
    assert not stored.empty
    assert set(stored["contest_type"]) == {"cash"}


def test_switching_contest_type_updates_non_overridden_players(monkeypatch, tmp_path):
    at, _db_path = _run_pool_app(monkeypatch, tmp_path, preset="classic_cash")
    assert not at.exception, at.exception
    editor = _player_editor(at)
    table = editor.value.reset_index(drop=True)
    mahomes_row = int(table.index[table["Name"].eq("Patrick Mahomes")][0])
    original = float(table.loc[table["Name"].eq("Josh Allen"), "Ownership %"].iloc[0])
    at.session_state[editor.key] = {
        "edited_rows": {mahomes_row: {"Ownership %": 12.5}},
        "added_rows": [],
        "deleted_rows": [],
    }
    at.run(timeout=90)
    assert not at.exception, at.exception
    at.session_state["contest_preset"] = "classic_large_gpp"
    at.run(timeout=90)
    assert not at.exception, at.exception
    editor = _player_editor(at)
    mahomes = editor.value.loc[editor.value["Name"].eq("Patrick Mahomes")].iloc[0]
    allen = editor.value.loc[editor.value["Name"].eq("Josh Allen")].iloc[0]
    assert float(mahomes["Ownership %"]) == pytest.approx(12.5)
    assert float(mahomes["Own Low %"]) <= 12.5 + 1e-6
    assert float(mahomes["Own High %"]) >= 12.5 - 1e-6
    assert float(allen["Ownership %"]) != pytest.approx(original)


def test_player_pool_csv_export_includes_ownership_columns(monkeypatch, tmp_path):
    at, _db_path = _run_pool_app(monkeypatch, tmp_path, preset="classic_large_gpp")
    assert not at.exception, at.exception
    labels = [item.label for item in at.download_button]
    assert "Download player pool CSV" in labels
    editor = _player_editor(at)
    export = player_pool_export_frame(
        collapse_for_editor(at.session_state["player_pool"], showdown=False),
        contest_type="large_gpp",
    )
    text = export.to_csv(index=False)
    header = text.splitlines()[0]
    for column in ("Proj Own %", "Own Low %", "Own High %", "Contest Type"):
        assert column in header
    assert "large_gpp" in text
    assert "Ownership %" in editor.value.columns


def test_archive_view_shows_ownership_accuracy_empty_state(monkeypatch, tmp_path):
    app_test = pytest.importorskip("streamlit.testing.v1")
    db_path = tmp_path / "dfs.db"
    monkeypatch.setattr("src.database.DEFAULT_DB_PATH", db_path)
    monkeypatch.setattr("src.database.resolve_database_url", lambda: None)
    app = app_test.AppTest.from_file(str(APP), default_timeout=60)
    app.session_state["app_view"] = "Historical archive"
    app.run(timeout=60)
    assert not app.exception, app.exception
    headers = [item.value for item in app.subheader]
    assert "Ownership prediction accuracy" in headers
    captions = " ".join(str(getattr(item, "value", item)) for item in app.caption)
    assert "No predicted slates have post-slate results yet." in captions
