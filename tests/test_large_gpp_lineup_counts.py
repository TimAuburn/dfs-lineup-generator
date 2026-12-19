"""Classic Large-Field GPP accepts 1–150 lineups, including small counts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.lineup_capacity import SolvePlan, measure
from src.optimizer import (
    NFLClassicOptimizer,
    optimize_tiered_salaries,
    stack_exposure_for_slate,
    tiered_lineup_counts,
)
from src.portfolio import (
    appearances_allowed,
    exposure_counts,
    normalize_stack_spec,
    team_stack_counts,
)
from src.presets import (
    ContestFormat,
    ContestPreset,
    apply_preset,
    format_preset_summary,
    get_preset_config,
)
from tests.test_locked_exposure import PAIRS, _classic_slate

STACK = normalize_stack_spec(["QB", "WR", ("WR", "TE")])
APP = Path(__file__).resolve().parents[1] / "app.py"


def _salary_legal_slate(n_games: int | None = None) -> pd.DataFrame:
    """Locked-exposure slate with every WR1 priced so unique lineups can still spend.

    The original CIN WR1 at $7,800 is the only receiver expensive enough for a
    $49,200 floor. Raising every WR1 keeps 50% of 3 lineups from exhausting the
    only salary-legal stacks.
    """
    frame = _classic_slate().copy()
    frame.loc[frame["Name"].astype(str).str.startswith("WR1 "), "Salary"] = 7600
    if n_games is None:
        return frame
    keep = {f"{away}@{home}" for away, home in PAIRS[:n_games]}
    labels = frame["Game Info"].astype(str).str.split().str[0]
    return frame.loc[labels.isin(keep)].reset_index(drop=True)


def _solve(frame: pd.DataFrame, lineup_count: int):
    optimizer = NFLClassicOptimizer()
    optimizer.load_from_dataframe(frame)
    cfg = apply_preset(
        optimizer,
        ContestPreset.CLASSIC_LARGE_GPP,
        lineup_count=lineup_count,
        jitter_seed=42,
    )
    optimizer.set_exposure_limits(max_exposure_pct=50)
    lineups = optimize_tiered_salaries(
        optimizer,
        total_n=lineup_count,
        leave_money_ratio=float(cfg.tiered_leave_ratio),
        standard_cap=50_000,
        discount_cap=int(cfg.tiered_discount_cap),
        discount_floor=int(cfg.tiered_discount_floor),
        standard_floor=int(cfg.standard_tier_floor),
    )
    return optimizer, cfg, lineups


def test_classic_large_gpp_allows_one_through_one_hundred_fifty():
    cfg = get_preset_config(ContestPreset.CLASSIC_LARGE_GPP)
    assert cfg.lineup_count_range == (1, 150)
    assert cfg.default_lineup_count == 20
    assert cfg.label == "Large-Field Multi-Entry GPP (1–150 Max)"
    assert dict(format_preset_summary(cfg))["Lineup count"] == "20 (allowed 1–150)"

    optimizer = NFLClassicOptimizer()
    apply_preset(optimizer, ContestPreset.CLASSIC_LARGE_GPP, lineup_count=1, jitter_seed=42)
    assert optimizer.lineup_count == 1
    apply_preset(optimizer, ContestPreset.CLASSIC_LARGE_GPP, lineup_count=150, jitter_seed=42)
    assert optimizer.lineup_count == 150
    apply_preset(optimizer, ContestPreset.CLASSIC_LARGE_GPP, lineup_count=0, jitter_seed=42)
    assert optimizer.lineup_count == 1
    apply_preset(optimizer, ContestPreset.CLASSIC_LARGE_GPP, lineup_count=200, jitter_seed=42)
    assert optimizer.lineup_count == 150
    apply_preset(optimizer, ContestPreset.CLASSIC_LARGE_GPP, jitter_seed=42)
    assert optimizer.lineup_count == 20


def test_small_count_exposure_and_stack_caps_allow_at_least_one():
    assert appearances_allowed(0.50, 1) == 1
    assert appearances_allowed(0.40, 1) == 1
    assert appearances_allowed(0.40, 2) == 1
    assert appearances_allowed(0.30, 1) == 1
    assert appearances_allowed(0.30, 2) == 1
    assert appearances_allowed(0.30, 3) == 1
    assert stack_exposure_for_slate(4, True) == pytest.approx(0.30)
    assert stack_exposure_for_slate(6, True) == pytest.approx(0.40)


def test_tiered_counts_cover_one_and_one_hundred_fifty():
    cfg = get_preset_config(ContestPreset.CLASSIC_LARGE_GPP)
    assert tiered_lineup_counts(1, cfg.tiered_leave_ratio) == (1, 0)
    assert tiered_lineup_counts(3, cfg.tiered_leave_ratio) == (2, 1)
    assert tiered_lineup_counts(10, cfg.tiered_leave_ratio) == (6, 4)
    standard_n, discount_n = tiered_lineup_counts(150, cfg.tiered_leave_ratio)
    assert standard_n + discount_n == 150
    assert discount_n == 60


@pytest.mark.parametrize("lineup_count", [1, 2, 3, 5, 10])
def test_large_gpp_small_counts_generate_under_tiered_exposure_and_stack_caps(lineup_count):
    optimizer, cfg, lineups = _solve(_salary_legal_slate(), lineup_count)
    assert optimizer.lineup_count == lineup_count
    assert len(lineups) == lineup_count
    assert optimizer.last_shortfall is None
    player_cap = appearances_allowed(0.50, lineup_count)
    counts = exposure_counts(lineups)
    assert counts
    assert max(counts.values()) <= player_cap
    stack_rate = optimizer.last_stack_exposure
    assert stack_rate == pytest.approx(0.40)
    stack_cap = appearances_allowed(stack_rate, lineup_count)
    assert stack_cap >= 1
    stacks = team_stack_counts(lineups, STACK)
    assert stacks
    assert max(stacks.values()) <= stack_cap
    standard_n, discount_n = tiered_lineup_counts(lineup_count, cfg.tiered_leave_ratio)
    salaries = [int(lineup.attrs["salary"]) for lineup in lineups]
    assert all(int(cfg.standard_tier_floor) <= salary <= 50_000 for salary in salaries[:standard_n])
    assert all(
        int(cfg.tiered_discount_floor) <= salary <= int(cfg.tiered_discount_cap)
        for salary in salaries[standard_n:]
    )
    assert len(salaries[standard_n:]) == discount_n


@pytest.mark.parametrize("lineup_count", [1, 3])
def test_short_slate_thirty_percent_stack_cap_still_builds_small_counts(lineup_count):
    optimizer, _cfg, lineups = _solve(_salary_legal_slate(4), lineup_count)
    assert optimizer.last_game_count == 4
    assert optimizer.last_stack_exposure == pytest.approx(0.30)
    assert appearances_allowed(0.30, lineup_count) >= 1
    assert len(lineups) == lineup_count
    assert optimizer.last_shortfall is None
    stacks = team_stack_counts(lineups, STACK)
    assert max(stacks.values()) <= appearances_allowed(0.30, lineup_count)


def test_one_hundred_fifty_is_accepted_by_preset_tier_and_capacity_logic():
    cfg = get_preset_config(ContestPreset.CLASSIC_LARGE_GPP)
    optimizer = NFLClassicOptimizer()
    optimizer.load_from_dataframe(_salary_legal_slate())
    apply_preset(
        optimizer,
        ContestPreset.CLASSIC_LARGE_GPP,
        lineup_count=150,
        jitter_seed=42,
    )
    optimizer.set_exposure_limits(max_exposure_pct=50)
    assert optimizer.lineup_count == 150
    plan = SolvePlan(
        kind="tiered",
        leave_money_ratio=float(cfg.tiered_leave_ratio),
        discount_cap=int(cfg.tiered_discount_cap),
        discount_floor=int(cfg.tiered_discount_floor),
        standard_floor=int(cfg.standard_tier_floor),
    )
    report = measure(
        optimizer,
        requested=150,
        cap=150,
        budget_seconds=0,
        plan=plan,
        attribute=False,
    )
    assert report.cap == 150
    assert optimizer.lineup_count == 150


def test_large_gpp_ui_lineup_input_defaults_to_twenty_and_accepts_one():
    from unittest.mock import patch

    app_test = pytest.importorskip("streamlit.testing.v1")
    with patch("src.weather.fetch_slate_weather", return_value={}), patch(
        "src.vegas_cache.fetch_vegas_lines", return_value={}
    ):
        app = app_test.AppTest.from_file(str(APP), default_timeout=120)
        app.session_state["contest_format"] = ContestFormat.CLASSIC.value
        app.session_state["contest_preset"] = ContestPreset.CLASSIC_LARGE_GPP.value
        app.run()
        assert not app.exception, app.exception

        lineups = next(item for item in app.number_input if item.label == "Lineups")
        assert int(lineups.min) == 1
        assert int(lineups.max) == 150
        assert int(lineups.value) == 20
        table = None
        for frame in app.dataframe:
            value = getattr(frame, "value", None)
            if isinstance(value, pd.DataFrame) and "Setting" in getattr(value, "columns", []):
                table = value
                break
        assert table is not None
        indexed = table.set_index("Setting")
        assert indexed.loc["Lineup count", "Preset default"] == "20 (allowed 1–150)"
        assert indexed.loc["Lineup count", "Actual"] == "20 (allowed 1–150)"

        lineups.set_value(1).run()
        assert not app.exception, app.exception
        updated = next(item for item in app.number_input if item.label == "Lineups")
        assert int(updated.value) == 1
        captions = [str(getattr(item, "value", "")) for item in app.caption]
        assert any("Override: lineups 1" in text and "preset default 20" in text for text in captions)
        table = None
        for frame in app.dataframe:
            value = getattr(frame, "value", None)
            if isinstance(value, pd.DataFrame) and "Setting" in getattr(value, "columns", []):
                table = value
                break
        indexed = table.set_index("Setting")
        assert indexed.loc["Lineup count", "Actual"].startswith("1 ")
