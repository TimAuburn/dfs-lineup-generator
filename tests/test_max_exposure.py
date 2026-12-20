"""Per-player Max Exp % caps lineup appearances across the exported portfolio."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.optimizer import (
    GameScriptBucket,
    NFLClassicOptimizer,
    NFLShowdownOptimizer,
    optimize_game_scripts,
    optimize_preference_shares,
    optimize_tiered_salaries,
)
from src.parser import parse_dk_csv
from src.player_pool import (
    apply_pool_edits,
    carry_choices,
    clear_max_exposure_overrides,
    collapse_for_editor,
    lock_max_exposure_note,
    person_key as pool_person_key,
)
from src.portfolio import appearances_allowed, exposure_counts, person_key
from src.presets import ContestPreset, apply_preset

from tests.test_locked_exposure import _classic_slate, _id, _showdown

MOCK_CLASSIC = Path(__file__).parent / "mock_dk_salaries.csv"
MOCK_SHOWDOWN = Path(__file__).parent / "mock_dk_showdown.csv"


def _set_max(frame: pd.DataFrame, name: str, rate: float | None) -> pd.DataFrame:
    updated = frame.copy()
    if "MaxExposure" not in updated.columns:
        updated["MaxExposure"] = pd.Series(pd.NA, index=updated.index, dtype="Float64")
    mask = updated["Name"].astype(str).eq(name)
    updated.loc[mask, "MaxExposure"] = pd.NA if rate is None else float(rate)
    return updated


def _large_gpp(frame: pd.DataFrame, *, exposure: float = 50) -> NFLClassicOptimizer:
    """Large-Field GPP exposure setup: 50% players, slate-aware stacks, tiered salary."""
    optimizer = NFLClassicOptimizer()
    optimizer.load_from_dataframe(frame)
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.position_jitter_sds = None
    optimizer.jitter_seed = 42
    optimizer.slate_aware_gpp = True
    optimizer.require_wr_in_stack = True
    optimizer.set_qb_stack(True, pass_catchers=2, bring_back=False)
    optimizer.set_max_repeating_players(5)
    optimizer.set_exposure_limits(max_exposure_pct=exposure)
    return optimizer


def _tiered(optimizer: NFLClassicOptimizer, total: int = 20):
    return optimize_tiered_salaries(
        optimizer,
        total,
        leave_money_ratio=0.40,
        standard_cap=50_000,
        discount_cap=49_700,
        discount_floor=49_200,
    )


def test_classic_large_field_qb_max_exp_20_caps_at_four_of_twenty():
    frame = _set_max(_classic_slate(), "QB CIN", 0.20)
    optimizer = _large_gpp(frame)
    lineups = _tiered(optimizer, 20)
    assert len(lineups) == 20
    counts = exposure_counts(lineups)
    assert counts.get(person_key("QB CIN", "CIN"), 0) <= appearances_allowed(0.20, 20)
    assert appearances_allowed(0.20, 20) == 4
    others = {
        key: count
        for key, count in counts.items()
        if key != person_key("QB CIN", "CIN")
    }
    assert max(others.values()) <= appearances_allowed(0.50, 20)


def test_max_exp_zero_keeps_the_player_out():
    frame = _set_max(_classic_slate(), "QB CIN", 0.0)
    optimizer = _large_gpp(frame)
    lineups = _tiered(optimizer, 20)
    assert lineups
    counts = exposure_counts(lineups)
    assert counts.get(person_key("QB CIN", "CIN"), 0) == 0
    for lineup in lineups:
        assert "QB CIN" not in set(lineup["Name"].astype(str))


def test_blank_max_exp_falls_back_to_global_max_exposure():
    pool = parse_dk_csv(MOCK_CLASSIC)
    pool.loc[pool["Name"].eq("Patrick Mahomes"), ["Projection", "AvgPointsPerGame"]] = 80
    blank = _set_max(pool, "Patrick Mahomes", None)

    def solve(frame):
        optimizer = NFLClassicOptimizer()
        optimizer.load_from_dataframe(frame)
        optimizer.set_qb_stack(enabled=False)
        optimizer.set_max_repeating_players(None)
        optimizer.jitter_pct = (0.0, 0.0)
        optimizer.set_exposure_limits(max_exposure_pct=40)
        return optimizer.generate_lineups(6)

    left = solve(pool)
    right = solve(blank)
    assert len(left) == len(right) == 6
    assert [tuple(lineup["ID"].astype(str)) for lineup in left] == [
        tuple(lineup["ID"].astype(str)) for lineup in right
    ]
    counts = exposure_counts(right)
    assert counts[person_key("Patrick Mahomes", "KC")] <= appearances_allowed(0.40, 6)
    assert all(count <= appearances_allowed(0.40, 6) for count in counts.values())


def test_explicit_higher_max_exp_overrides_a_tighter_global_cap():
    pool = parse_dk_csv(MOCK_CLASSIC)
    pool.loc[pool["Name"].eq("Patrick Mahomes"), ["Projection", "AvgPointsPerGame"]] = 80
    capped = pool.copy()
    optimizer = NFLClassicOptimizer()
    optimizer.load_from_dataframe(capped)
    optimizer.set_qb_stack(enabled=False)
    optimizer.set_max_repeating_players(None)
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.set_exposure_limits(max_exposure_pct=50)
    baseline = optimizer.generate_lineups(10)
    baseline_count = exposure_counts(baseline).get(person_key("Patrick Mahomes", "KC"), 0)
    assert baseline_count <= appearances_allowed(0.50, 10)

    loosened = _set_max(capped, "Patrick Mahomes", 0.80)
    loose = NFLClassicOptimizer()
    loose.load_from_dataframe(loosened)
    loose.set_qb_stack(enabled=False)
    loose.set_max_repeating_players(None)
    loose.jitter_pct = (0.0, 0.0)
    loose.set_exposure_limits(max_exposure_pct=50)
    lineups = loose.generate_lineups(10)
    assert len(lineups) == 10
    mahomes = exposure_counts(lineups)[person_key("Patrick Mahomes", "KC")]
    assert mahomes <= appearances_allowed(0.80, 10)
    assert mahomes > appearances_allowed(0.50, 10)
    others = {
        key: count
        for key, count in exposure_counts(lineups).items()
        if key != person_key("Patrick Mahomes", "KC")
    }
    assert max(others.values()) <= appearances_allowed(0.50, 10)


def test_game_script_buckets_share_one_player_max_exp_across_the_portfolio():
    game_a = "DET@ARI 10/11/2026 01:00PM ET"
    game_b = "SF@SEA 10/11/2026 04:25PM ET"
    rows = []
    pid = 1
    for team, game, base in (
        ("DET", game_a, 30),
        ("ARI", game_a, 24),
        ("SF", game_b, 14),
        ("SEA", game_b, 12),
    ):
        for pos, salary, bump in (
            ("QB", 6200, 8),
            ("RB", 5400, 4),
            ("RB", 4800, 2),
            ("WR", 5600, 5),
            ("WR", 5000, 3),
            ("WR", 4400, 1),
            ("TE", 4200, 0),
            ("DST", 2800, -2),
        ):
            name = f"{team} {pos}" if pos != "RB" and pos != "WR" else f"{team} {pos} {pid}"
            if pos == "QB":
                name = f"{team} QB"
            rows.append(
                {
                    "Position": pos,
                    "Name + ID": f"{name} ({pid})",
                    "Name": name,
                    "ID": str(pid),
                    "Roster Position": pos if pos in {"QB", "DST"} else f"{pos}/FLEX",
                    "Salary": salary,
                    "Game Info": game,
                    "TeamAbbrev": team,
                    "AvgPointsPerGame": base + bump,
                    "Projection": base + bump,
                }
            )
            pid += 1
    frame = _set_max(pd.DataFrame(rows), "DET QB", 0.25)
    optimizer = NFLClassicOptimizer()
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.load_from_dataframe(frame)
    optimizer.set_exposure_limits(max_exposure_pct=100)
    lineups = optimize_game_scripts(
        optimizer,
        [
            GameScriptBucket("DET@ARI", 3, 50_000),
            GameScriptBucket("SF@SEA", 1, 50_000),
        ],
        max_repeating_players=6,
    )
    assert len(lineups) == 4
    assert exposure_counts(lineups).get(person_key("DET QB", "DET"), 0) <= appearances_allowed(
        0.25, 4
    )


def test_preference_share_batches_share_one_player_max_exp():
    frame = _set_max(_classic_slate(), "RB1 CIN", 0.25)
    optimizer = NFLClassicOptimizer()
    optimizer.load_from_dataframe(frame)
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.slate_aware_gpp = False
    optimizer.set_qb_stack(True, pass_catchers=1, bring_back=False)
    optimizer.require_wr_in_stack = False
    optimizer.set_max_repeating_players(7)
    optimizer.set_exposure_limits(max_exposure_pct=50)
    lineups = optimize_preference_shares(
        optimizer,
        8,
        own_wr1_share=0.5,
        bring_back_share=0.0,
        tiered=False,
    )
    assert len(lineups) == 8
    assert exposure_counts(lineups).get(person_key("RB1 CIN", "CIN"), 0) <= appearances_allowed(
        0.25, 8
    )


def test_showdown_max_exp_counts_captain_and_flex_together():
    pool = parse_dk_csv(MOCK_SHOWDOWN)
    pool.loc[pool["Name"] == "Josh Allen", ["AvgPointsPerGame", "Projection"]] = 40
    pool = _set_max(pool, "Josh Allen", 0.50)
    optimizer = NFLShowdownOptimizer()
    optimizer.load_from_dataframe(pool)
    apply_preset(optimizer, ContestPreset.SHOWDOWN_GPP, lineup_count=4, jitter_seed=1)
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.max_repeating_players = None
    optimizer.set_exposure_limits(max_exposure_pct=100)
    lineups = optimizer.generate_lineups(4)
    assert len(lineups) == 4
    counts = exposure_counts(lineups)
    allen = counts[person_key("Josh Allen", "BUF")]
    assert allen <= appearances_allowed(0.50, 4)
    table_cpt = 0
    table_flex = 0
    for lineup in lineups:
        names = lineup.loc[lineup["Name"].astype(str).eq("Josh Allen")]
        if names.empty:
            continue
        slots = set(names["Slot"].astype(str).str.upper())
        if "CPT" in slots:
            table_cpt += 1
        if slots - {"CPT"}:
            table_flex += 1
    assert table_cpt + table_flex == allen


def test_showdown_kicker_max_exp_still_respects_the_kicker_cap():
    optimizer = _showdown([], exposure=100, kicker=0.10)
    frame = optimizer._player_df.copy()
    frame = _set_max(frame, "Brandon McManus", 0.80)
    optimizer.load_from_dataframe(frame)
    optimizer.kicker_max_exposure = 0.10
    optimizer.set_exposure_limits(max_exposure_pct=100)
    lineups = optimizer.generate_lineups(4)
    assert len(lineups) == 4
    kicker = exposure_counts(lineups).get(person_key("Brandon McManus", "GB", "K"), 0)
    assert kicker <= appearances_allowed(0.10, 4)


def test_lock_wins_over_max_exp_below_100_and_reports_the_choice():
    frame = _set_max(_classic_slate(), "QB CIN", 0.20)
    frame["Lock"] = False
    frame.loc[frame["Name"].eq("QB CIN"), "Lock"] = True
    note = lock_max_exposure_note(frame)
    assert note is not None
    assert "QB CIN" in note
    assert "locked" in note
    optimizer = _large_gpp(frame)
    optimizer.set_locked_players([_id(frame, "QB CIN")])
    lineups = _tiered(optimizer, 20)
    assert lineups
    qb_id = _id(frame, "QB CIN")
    for lineup in lineups:
        assert qb_id in set(lineup["ID"].astype(str))
    assert exposure_counts(lineups)[person_key("QB CIN", "CIN")] == len(lineups)
    assert optimizer.last_lock_exposure_note == note


def test_showdown_pool_edits_write_max_exp_onto_captain_and_flex():
    pool = pd.DataFrame(
        [
            {
                "ID": "1",
                "Name": "Josh Allen",
                "TeamAbbrev": "BUF",
                "Position": "QB",
                "RosterSlot": "CPT",
                "Salary": 12000,
                "Projection": 20.0,
            },
            {
                "ID": "2",
                "Name": "Josh Allen",
                "TeamAbbrev": "BUF",
                "Position": "QB",
                "RosterSlot": "FLEX",
                "Salary": 8000,
                "Projection": 20.0,
            },
        ]
    )
    editor = collapse_for_editor(pool, showdown=True)
    assert "Max Exp %" in editor.columns
    assert "Ownership %" in editor.columns
    editor.loc[editor["Name"] == "Josh Allen", "Max Exp %"] = 20
    editor.loc[editor["Name"] == "Josh Allen", "Ownership %"] = 18.4
    updated = apply_pool_edits(pool, editor, editor, showdown=True)
    assert list(updated["MaxExposure"]) == pytest.approx([0.20, 0.20])
    assert list(updated["Ownership"]) == pytest.approx([0.184, 0.184])
    shown = collapse_for_editor(updated, showdown=True)
    cleared = clear_max_exposure_overrides(updated, shown)
    assert cleared["MaxExposure"].isna().all()
    carried = carry_choices(updated, pool)
    assert list(carried["MaxExposure"]) == pytest.approx([0.20, 0.20])
    other_slate = carry_choices(updated, pool.assign(Name="Someone Else"))
    assert other_slate["MaxExposure"].isna().all()


def _as_current_scoring(pool: pd.DataFrame) -> pd.DataFrame:
    from src.dk_scoring import SCORING_VERSION
    from src.slate_week import slate_games_from_pool, slate_key
    from src.sleeper import MATCH_CACHE_VERSION

    frame = pool.copy()
    frame["PPR"] = pd.Series(pd.NA, index=frame.index, dtype="Float64")
    frame["Scoring"] = ""
    frame["ScoringNote"] = ""
    key = slate_key(slate_games_from_pool(frame)) if "Game Info" in frame.columns else ""
    frame.attrs["scoring_version"] = SCORING_VERSION
    frame.attrs["match_schema"] = MATCH_CACHE_VERSION
    frame.attrs["slate_key"] = key
    frame.attrs["fingerprint"] = f"test|{key}"
    return frame


def _current_sleeper_summary(pool: pd.DataFrame) -> dict:
    from src.dk_scoring import SCORING_VERSION
    from src.sleeper import MATCH_CACHE_VERSION

    return {
        "ok": True,
        "applied": True,
        "scoring": SCORING_VERSION,
        "match_schema": MATCH_CACHE_VERSION,
        "season": "2026",
        "week": 9,
        "season_type": "regular",
        "fingerprint": pool.attrs.get("fingerprint") or "",
        "slate_key": pool.attrs.get("slate_key") or "",
        "matched": 0,
        "rows": int(len(pool)),
        "inactive_rows": 0,
        "ppr_fallback_rows": 0,
    }


def _classic_editor_pool() -> pd.DataFrame:
    game = "MIN@DET 11/08/2026 01:00PM ET"
    return pd.DataFrame(
        [
            {
                "ID": "1",
                "Name": "Jared Goff",
                "Position": "QB",
                "TeamAbbrev": "DET",
                "Salary": 8000,
                "AvgPointsPerGame": 18.0,
                "Projection": 18.0,
                "Game Info": game,
            },
            {
                "ID": "2",
                "Name": "Jahmyr Gibbs",
                "Position": "RB",
                "TeamAbbrev": "DET",
                "Salary": 7000,
                "AvgPointsPerGame": 16.0,
                "Projection": 16.0,
                "Game Info": game,
            },
        ]
    )


def _player_editor(at):
    for editor in at.data_editor:
        value = editor.value
        if value is not None and "Name" in value.columns and "Projection" in value.columns:
            return editor
    raise AssertionError("player editor was not on the page")


def test_player_pool_editor_shows_proj_own_and_max_exp_and_persists_edits():
    app_test = pytest.importorskip("streamlit.testing.v1")
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = app_test.AppTest.from_file(str(app_path))
    scored = _as_current_scoring(_classic_editor_pool())
    at.session_state["app_view"] = "Player pool"
    at.session_state["contest_preset"] = "classic_cash"
    at.session_state["contest_format"] = "classic"
    at.session_state["player_pool"] = scored
    at.session_state["sleeper_summary"] = _current_sleeper_summary(scored)
    at.session_state["pool_signature"] = "max-exp-pool"
    at.run(timeout=90)
    assert not at.exception, at.exception
    editor = _player_editor(at)
    labels = json.loads(editor.columns)
    assert labels["Ownership %"]["label"] == "Proj Own %"
    assert "projected field ownership" in labels["Ownership %"]["help"].casefold()
    assert "Max Exp %" in editor.value.columns
    assert labels["Max Exp %"]["label"] == "Max Exp %"

    table = editor.value.reset_index(drop=True)
    row = int(table.index[table["Name"].eq("Jared Goff")][0])
    at.session_state[editor.key] = {
        "edited_rows": {row: {"Max Exp %": 20, "Ownership %": 12.5}},
        "added_rows": [],
        "deleted_rows": [],
    }
    at.run(timeout=90)
    assert not at.exception, at.exception
    pool = at.session_state["player_pool"]
    goff = pool.loc[pool["Name"].eq("Jared Goff")]
    assert float(goff["MaxExposure"].iloc[0]) == pytest.approx(0.20)
    assert float(goff["Ownership"].iloc[0]) == pytest.approx(0.125)

    at.session_state["pool_name_max-exp-pool"] = "Gibbs"
    at.run(timeout=90)
    assert not at.exception, at.exception
    editor = _player_editor(at)
    assert list(editor.value["Name"]) == ["Jahmyr Gibbs"]
    at.session_state["pool_name_max-exp-pool"] = ""
    at.run(timeout=90)
    assert not at.exception, at.exception
    editor = _player_editor(at)
    restored = editor.value.loc[editor.value["Name"].eq("Jared Goff")].iloc[0]
    assert float(restored["Max Exp %"]) == pytest.approx(20)
    assert float(restored["Ownership %"]) == pytest.approx(12.5)

    reset = next(item for item in at.button if item.label == "Reset to automatic")
    reset.click()
    at.run(timeout=90)
    assert not at.exception, at.exception
    cleared = at.session_state["player_pool"]
    assert pd.isna(cleared.loc[cleared["Name"].eq("Jared Goff"), "MaxExposure"].iloc[0])
    editor = _player_editor(at)
    shown = editor.value.loc[editor.value["Name"].eq("Jared Goff")].iloc[0]
    assert pd.isna(shown["Max Exp %"])
    assert float(shown["Ownership %"]) == pytest.approx(12.5)


def test_showdown_editor_keeps_person_level_max_exp():
    app_test = pytest.importorskip("streamlit.testing.v1")
    from tests.test_player_pool import _showdown_pool as editor_showdown_pool

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = app_test.AppTest.from_file(str(app_path))
    shown = _as_current_scoring(editor_showdown_pool())
    at.session_state["app_view"] = "Player pool"
    at.session_state["contest_format"] = "showdown"
    at.session_state["player_pool"] = shown
    at.session_state["sleeper_summary"] = _current_sleeper_summary(shown)
    at.run(timeout=90)
    assert not at.exception, at.exception
    editor = _player_editor(at)
    labels = json.loads(editor.columns)
    assert labels["Ownership %"]["label"] == "Proj Own %"
    assert "Max Exp %" in editor.value.columns
    table = editor.value.reset_index(drop=True)
    row = int(table.index[table["Name"].eq("Josh Allen")][0])
    at.session_state[editor.key] = {
        "edited_rows": {row: {"Max Exp %": 25}},
        "added_rows": [],
        "deleted_rows": [],
    }
    at.run(timeout=90)
    assert not at.exception, at.exception
    allen = at.session_state["player_pool"]
    rates = allen.loc[allen["Name"].eq("Josh Allen"), "MaxExposure"]
    assert list(rates) == pytest.approx([0.25, 0.25])
    assert pool_person_key("Josh Allen", "BUF") == person_key("Josh Allen", "BUF")
