"""Behavior of the six previously hardcoded Classic / Large-Field GPP controls.

Each case compares the untouched default with the same solve after that one
control is turned off (or, for the salary floor, moved). Preset defaults stay
the Large-Field GPP / Classic values already on main.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import app_test

from src.lineup_capacity import SolvePlan, measure
from src.optimizer import (
    DK_SALARY_CAP,
    STANDARD_TIER_FLOOR,
    NFLClassicOptimizer,
    drop_backup_players,
    optimize_tiered_salaries,
    overlap_cap_for_slate,
    stack_exposure_for_slate,
    validate_standard_tier_floor,
)
from src.player_pool import projections_for_solve
from src.portfolio import normalize_stack_spec, team_stack_counts
from src.presets import (
    ContestFormat,
    ContestPreset,
    apply_preset,
    config_with_overrides,
    format_settings_comparison,
    get_preset_config,
)
from src.weather import weather_adjustment_labels

APP = Path(__file__).resolve().parents[1] / "app.py"


def _game(away: str, home: str) -> str:
    return f"{away}@{home} 09/10/2025 01:00PM ET"


def _row(pos, name, pid, team, salary, fppg, game, **extra) -> dict:
    roster = pos if pos in {"QB", "DST"} else f"{pos}/FLEX"
    row = {
        "Position": pos,
        "Name + ID": f"{name} ({pid})",
        "Name": name,
        "ID": str(pid),
        "Roster Position": roster,
        "Salary": salary,
        "Game Info": game,
        "TeamAbbrev": team,
        "Team": team,
        "AvgPointsPerGame": fppg,
        "Projection": fppg,
    }
    row.update(extra)
    return row


def _two_game_pool() -> pd.DataFrame:
    """Two Classic games with enough salary-legal starters for a 10-lineup batch."""
    games = {
        "KC": _game("KC", "BUF"),
        "BUF": _game("KC", "BUF"),
        "PHI": _game("PHI", "DAL"),
        "DAL": _game("PHI", "DAL"),
    }
    rows = []
    pid = 1
    skill = (
        ("QB", 1, 7200, 22.0),
        ("RB", 3, 5600, 14.0),
        ("WR", 4, 4800, 12.0),
        ("TE", 2, 3800, 9.0),
        ("DST", 1, 2800, 7.0),
    )
    for team in ("KC", "BUF", "PHI", "DAL"):
        for pos, count, salary, fppg in skill:
            for index in range(count):
                rows.append(
                    _row(
                        pos,
                        f"{team} {pos}{index + 1}",
                        pid,
                        team,
                        salary - index * 200,
                        fppg - index * 0.4,
                        games[team],
                    )
                )
                pid += 1
    return pd.DataFrame(rows)


def _dominant_stack_pool() -> pd.DataFrame:
    """Two-game pool where the KC stack is clearly the highest projection."""
    pool = _two_game_pool()
    kc = pool["TeamAbbrev"].eq("KC")
    pool.loc[kc, "Projection"] = pool.loc[kc, "Projection"] + 20.0
    pool.loc[kc, "AvgPointsPerGame"] = pool.loc[kc, "AvgPointsPerGame"] + 20.0
    return pool


def _two_qb_pool() -> pd.DataFrame:
    """Two games and exactly two playable quarterbacks, with a deep skill pool."""
    games = {
        "KC": _game("KC", "BUF"),
        "BUF": _game("KC", "BUF"),
        "PHI": _game("PHI", "DAL"),
        "DAL": _game("PHI", "DAL"),
    }
    rows = []
    pid = 1
    for team, has_qb in (("KC", True), ("BUF", False), ("PHI", True), ("DAL", False)):
        skill = []
        if has_qb:
            skill.append(("QB", 1, 7200, 22.0))
        skill.extend(
            (
                ("RB", 4, 5400, 13.0),
                ("WR", 5, 4600, 11.0),
                ("TE", 2, 3600, 8.0),
                ("DST", 1, 2700, 6.0),
            )
        )
        for pos, count, salary, fppg in skill:
            for index in range(count):
                rows.append(
                    _row(
                        pos,
                        f"{team} {pos}{index + 1}",
                        pid,
                        team,
                        salary - index * 100,
                        fppg - index * 0.2,
                        games[team],
                    )
                )
                pid += 1
    return pd.DataFrame(rows)


def _tight_overlap_pool() -> pd.DataFrame:
    """Two games and 13 players. Any two Classic lineups share at least 5 players."""
    games = {
        "KC": _game("KC", "BUF"),
        "BUF": _game("KC", "BUF"),
        "PHI": _game("PHI", "DAL"),
        "DAL": _game("PHI", "DAL"),
    }
    rows = [
        _row("QB", "KC QB", 1, "KC", 7000, 22, games["KC"]),
        _row("RB", "KC RB", 2, "KC", 5500, 14, games["KC"]),
        _row("RB", "BUF RB", 3, "BUF", 5400, 13, games["BUF"]),
        _row("RB", "PHI RB", 4, "PHI", 5300, 12, games["PHI"]),
        _row("WR", "KC WR", 5, "KC", 5000, 12, games["KC"]),
        _row("WR", "BUF WR", 6, "BUF", 4900, 11, games["BUF"]),
        _row("WR", "PHI WR", 7, "PHI", 4800, 10, games["PHI"]),
        _row("WR", "DAL WR", 8, "DAL", 4700, 9, games["DAL"]),
        _row("TE", "KC TE", 9, "KC", 3600, 8, games["KC"]),
        _row("TE", "BUF TE", 10, "BUF", 3500, 7, games["BUF"]),
        _row("DST", "DAL DST", 11, "DAL", 2800, 6, games["DAL"]),
        _row("DST", "PHI DST", 12, "PHI", 2700, 5, games["PHI"]),
        _row("WR", "BUF WR2", 13, "BUF", 4500, 8, games["BUF"]),
    ]
    return pd.DataFrame(rows)


def _gpp_optimizer(
    pool: pd.DataFrame,
    *,
    repeating: int = 6,
    stack_cap: bool = True,
    overlap_clamp: bool = True,
    lineup_count: int = 2,
    qb_stack: bool = True,
) -> NFLClassicOptimizer:
    optimizer = NFLClassicOptimizer()
    optimizer.load_from_dataframe(pool)
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.position_jitter_sds = None
    optimizer.jitter_seed = 42
    if qb_stack:
        optimizer.set_qb_stack(
            True, pass_catchers=2, bring_back=True, bring_back_position="SKILL"
        )
        optimizer.require_wr_in_stack = True
    else:
        optimizer.set_qb_stack(False)
    optimizer.flex_positions = ("RB", "WR")
    optimizer.max_tes = 1
    optimizer.slate_aware_gpp = True
    optimizer.short_slate_stack_cap = bool(stack_cap)
    optimizer.short_slate_overlap_clamp = bool(overlap_clamp)
    optimizer.exclude_vs_dst = False
    optimizer.set_max_repeating_players(repeating)
    optimizer.set_lineup_count(lineup_count)
    return optimizer


def _shared_players(first: pd.DataFrame, second: pd.DataFrame) -> int:
    return len(set(first["ID"].astype(str)) & set(second["ID"].astype(str)))


def _max_shared(lineups) -> int:
    shared = 0
    for index, left in enumerate(lineups):
        for right in lineups[index + 1 :]:
            shared = max(shared, _shared_players(left, right))
    return shared


def _max_team_stacks(lineups) -> int:
    counts = team_stack_counts(
        lineups, normalize_stack_spec(["QB", "WR", ("WR", "TE")])
    )
    return max(counts.values()) if counts else 0


def test_preset_defaults_keep_the_six_controls_on_their_current_values():
    large = get_preset_config(ContestPreset.CLASSIC_LARGE_GPP)
    assert large.slate_aware_gpp is True
    assert large.short_slate_stack_cap is True
    assert large.short_slate_overlap_clamp is True
    assert large.drop_backup_players is True
    assert large.relax_construction is True
    assert large.standard_tier_floor == STANDARD_TIER_FLOOR
    assert large.apply_vegas_adjustments is True
    assert large.apply_weather_adjustments is True
    for preset in (
        ContestPreset.CLASSIC_CASH,
        ContestPreset.CLASSIC_SMALL_GPP,
        ContestPreset.SHOWDOWN_CASH,
        ContestPreset.SHOWDOWN_GPP,
    ):
        cfg = get_preset_config(preset)
        assert cfg.short_slate_stack_cap is False
        assert cfg.short_slate_overlap_clamp is False
        assert cfg.drop_backup_players is True
        assert cfg.relax_construction is True
        assert cfg.standard_tier_floor == STANDARD_TIER_FLOOR
        assert cfg.apply_vegas_adjustments is True
        assert cfg.apply_weather_adjustments is True
    shown = dict(
        (setting, value)
        for setting, _, value in format_settings_comparison(
            large,
            config_with_overrides(large, lineup_count=20, overrides={}),
        )
    )
    assert shown["Per-team stack cap"] == "On"
    assert shown["Short-slate overlap clamp"] == "On"
    assert shown["Backup players"] == "Dropped"
    assert shown["Relax construction on shortfall"] == "On"
    assert shown["Standard salary floor"] == "$49,800"
    assert shown["Vegas adjustments"] == "On"
    assert shown["Weather adjustments"] == "On"
    assert shown["Tiered salary"].startswith("12 at $49,800–$50,000")


def test_apply_preset_copies_the_new_controls_and_overrides_show_in_the_table():
    optimizer = NFLClassicOptimizer()
    apply_preset(optimizer, ContestPreset.CLASSIC_LARGE_GPP, jitter_seed=42)
    assert optimizer.short_slate_stack_cap is True
    assert optimizer.short_slate_overlap_clamp is True
    assert optimizer.drop_backup_players is True
    assert optimizer.relax_construction is True
    assert optimizer.standard_tier_floor == STANDARD_TIER_FLOOR
    cash = NFLClassicOptimizer()
    apply_preset(cash, ContestPreset.CLASSIC_CASH, jitter_seed=42)
    assert cash.short_slate_stack_cap is False
    assert cash.short_slate_overlap_clamp is False
    large = get_preset_config(ContestPreset.CLASSIC_LARGE_GPP)
    actual = config_with_overrides(
        large,
        lineup_count=20,
        overrides={
            "short_slate_stack_cap": False,
            "short_slate_overlap_clamp": False,
            "drop_backup_players": False,
            "relax_construction": False,
            "standard_tier_floor": 49_500,
            "apply_vegas_adjustments": False,
            "apply_weather_adjustments": False,
        },
    )
    compared = {
        setting: (default, value)
        for setting, default, value in format_settings_comparison(large, actual)
    }
    assert compared["Per-team stack cap"] == ("On", "Off")
    assert compared["Short-slate overlap clamp"] == ("On", "Off")
    assert compared["Backup players"] == ("Dropped", "Kept")
    assert compared["Relax construction on shortfall"] == ("On", "Off")
    assert compared["Standard salary floor"] == ("$49,800", "$49,500")
    assert compared["Vegas adjustments"] == ("On", "Off")
    assert compared["Weather adjustments"] == ("On", "Off")
    assert compared["Tiered salary"][1].startswith("12 at $49,500–$50,000")


def test_short_slate_overlap_and_stack_cap_toggle_independently():
    pool = _two_game_pool()
    assert overlap_cap_for_slate(6, 2, True) == 4
    assert overlap_cap_for_slate(6, 2, True, overlap_clamp=False) == 6
    assert stack_exposure_for_slate(2, True) == pytest.approx(0.30)
    assert stack_exposure_for_slate(6, True) == pytest.approx(0.40)
    assert stack_exposure_for_slate(2, True, short_slate_cap=False) is None
    assert stack_exposure_for_slate(6, True, short_slate_cap=False) is None

    overlap_pool = _tight_overlap_pool()
    clamped = _gpp_optimizer(
        overlap_pool,
        repeating=6,
        stack_cap=False,
        overlap_clamp=True,
        lineup_count=2,
        qb_stack=False,
    )
    try:
        clamped_lineups = clamped.generate_lineups()
    except RuntimeError:
        clamped_lineups = []
    assert clamped.last_game_count == 2
    assert clamped.last_overlap_cap == 4
    assert clamped.last_stack_exposure is None
    if len(clamped_lineups) >= 2:
        assert _max_shared(clamped_lineups) <= 4
    else:
        assert len(clamped_lineups) <= 1

    open_overlap = _gpp_optimizer(
        overlap_pool,
        repeating=6,
        stack_cap=False,
        overlap_clamp=False,
        lineup_count=2,
        qb_stack=False,
    )
    open_lineups = open_overlap.generate_lineups()
    assert open_overlap.last_overlap_cap == 6
    assert open_overlap.last_stack_exposure is None
    assert len(open_lineups) == 2
    assert 5 <= _max_shared(open_lineups) <= 6

    stacked_pool = _dominant_stack_pool()
    stacked_on = _gpp_optimizer(
        stacked_pool, repeating=8, stack_cap=True, overlap_clamp=False, lineup_count=10
    )
    stacked_on_lineups = stacked_on.generate_lineups()
    assert stacked_on.last_overlap_cap == 8
    assert stacked_on.last_stack_exposure == pytest.approx(0.30)
    assert stacked_on_lineups
    assert _max_team_stacks(stacked_on_lineups) <= 3

    stacked = _gpp_optimizer(
        stacked_pool, repeating=8, stack_cap=False, overlap_clamp=False, lineup_count=10
    )
    stacked_lineups = stacked.generate_lineups()
    assert stacked.last_overlap_cap == 8
    assert stacked.last_stack_exposure is None
    assert stacked_lineups
    assert _max_team_stacks(stacked_lineups) > 3

    both_off = _gpp_optimizer(
        stacked_pool, repeating=8, stack_cap=False, overlap_clamp=False, lineup_count=10
    )
    both_lineups = both_off.generate_lineups()
    assert both_off.last_overlap_cap == 8
    assert both_off.last_stack_exposure is None
    assert both_lineups
    assert _max_team_stacks(both_lineups) > 3


def test_two_qb_pool_builds_twenty_lineups_when_stack_cap_is_off():
    pool = _two_qb_pool()
    assert pool.loc[pool["Position"].eq("QB"), "Name"].nunique() == 2
    capped = _gpp_optimizer(
        pool, repeating=8, stack_cap=True, overlap_clamp=False, lineup_count=20
    )
    try:
        capped_lineups = capped.generate_lineups()
    except RuntimeError:
        capped_lineups = []
    assert capped.last_game_count == 2
    assert capped.last_stack_exposure == pytest.approx(0.30)
    assert len(capped_lineups) < 20

    opened = _gpp_optimizer(
        pool, repeating=8, stack_cap=False, overlap_clamp=False, lineup_count=20
    )
    opened_lineups = opened.generate_lineups()
    assert opened.last_stack_exposure is None
    assert len(opened_lineups) == 20


def test_backup_player_filter_keeps_backups_when_off():
    pool = pd.DataFrame(
        [
            {
                "ID": "1",
                "Name": "Patrick Mahomes",
                "Position": "QB",
                "TeamAbbrev": "KC",
                "Projection": 18,
                "DepthOrder": 1,
                "DepthPosition": "QB",
            },
            {
                "ID": "2",
                "Name": "Justin Fields",
                "Position": "QB",
                "TeamAbbrev": "KC",
                "Projection": 8,
                "DepthOrder": 2,
                "DepthPosition": "QB",
            },
            {
                "ID": "3",
                "Name": "Kenneth Walker",
                "Position": "RB",
                "TeamAbbrev": "KC",
                "Projection": 14,
                "DepthOrder": 1,
                "DepthPosition": "RB",
            },
            {
                "ID": "4",
                "Name": "Emmett Johnson",
                "Position": "RB",
                "TeamAbbrev": "KC",
                "Projection": 6,
                "DepthOrder": 2,
                "DepthPosition": "RB",
            },
        ]
    )
    dropped = set(drop_backup_players(pool)["Name"])
    assert "Justin Fields" not in dropped
    assert "Emmett Johnson" not in dropped

    kept_on = NFLClassicOptimizer()
    kept_on.drop_backup_players = True
    kept_on.load_from_dataframe(
        pd.concat(
            [
                pool.assign(
                    **{
                        "Name + ID": pool["Name"] + " (" + pool["ID"] + ")",
                        "Roster Position": pool["Position"],
                        "Salary": 5000,
                        "Game Info": _game("KC", "BUF"),
                        "Team": "KC",
                        "AvgPointsPerGame": pool["Projection"],
                    }
                )
            ]
        )
    )
    names_on = {player.full_name for player in kept_on._players_for_optimize()}
    assert "Justin Fields" not in names_on
    assert "Emmett Johnson" not in names_on

    kept_off = NFLClassicOptimizer()
    kept_off.drop_backup_players = False
    kept_off.load_from_dataframe(kept_on._player_df)
    names_off = {player.full_name for player in kept_off._players_for_optimize()}
    assert "Justin Fields" in names_off
    assert "Emmett Johnson" in names_off
    assert kept_off.max_repeating_players == kept_on.max_repeating_players


def test_strict_shortfall_skips_construction_relaxation():
    game = _game("KC", "BUF")
    other = _game("PHI", "DAL")
    rows = [
        _row("QB", "Patrick Mahomes", 1, "KC", 45000, 80, game),
        _row("WR", "Xavier Worthy", 2, "KC", 3000, 20, game),
        _row("TE", "Travis Kelce", 3, "KC", 3000, 20, game),
        _row("RB", "James Cook", 4, "BUF", 3000, 20, game),
        _row("QB", "Jalen Hurts", 5, "PHI", 5000, 15, other),
        _row("RB", "Saquon Barkley", 6, "PHI", 4000, 10, other),
        _row("RB", "Tony Pollard", 7, "DAL", 3500, 8, other),
        _row("WR", "AJ Brown", 8, "NYJ", 4000, 9, _game("NYJ", "NE")),
        _row("WR", "CeeDee Lamb", 9, "DAL", 4000, 9, other),
        _row("WR", "DeVonta Smith", 10, "PHI", 3000, 6, other),
        _row("TE", "Dallas Goedert", 11, "DAL", 3000, 6, other),
        _row("DST", "Eagles", 12, "PHI", 2500, 4, other),
        _row("DST", "Bills", 13, "BUF", 2500, 3, game),
    ]
    pool = pd.DataFrame(rows)

    def _build(relax: bool):
        optimizer = NFLClassicOptimizer()
        optimizer.jitter_pct = (0.0, 0.0)
        optimizer.jitter_seed = 42
        optimizer.primary_stack = True
        optimizer.primary_pass_catchers = 2
        optimizer.primary_bring_backs = 1
        optimizer.primary_game_min = 4
        optimizer.primary_game_max = 5
        optimizer.relax_construction = relax
        optimizer.load_from_dataframe(pool)
        optimizer.set_lineup_count(1)
        calls = {"count": 0}
        original = optimizer._relax_construction

        def _tracked(*args, **kwargs):
            calls["count"] += 1
            return original(*args, **kwargs)

        optimizer._relax_construction = _tracked
        return optimizer, calls

    relaxed, relaxed_calls = _build(True)
    relaxed_lineups = relaxed.generate_lineups()
    assert relaxed_calls["count"] >= 1
    assert len(relaxed_lineups) == 1
    assert "Patrick Mahomes" not in set(relaxed_lineups[0]["Name"])
    assert relaxed.last_construction_report is not None
    assert "Primary stack" in relaxed.last_construction_report.message

    strict, strict_calls = _build(False)
    with pytest.raises(RuntimeError, match="Requested|Primary stack|compliant|lineup"):
        strict.generate_lineups()
    assert strict_calls["count"] == 0
    assert strict.last_shortfall is not None
    assert strict.last_shortfall.built == 0
    report = strict.last_construction_report
    message = "" if report is None else report.message
    assert "without it" not in message
    assert strict.last_shortfall.message


def test_custom_standard_salary_floor_applies_to_tiered_solves_and_capacity():
    assert validate_standard_tier_floor(49_500, DK_SALARY_CAP) == 49_500
    with pytest.raises(ValueError, match="cannot exceed"):
        validate_standard_tier_floor(50_100, DK_SALARY_CAP)

    optimizer = NFLClassicOptimizer()
    optimizer.load_from_csv(Path(__file__).parent / "mock_dk_salaries.csv")
    optimizer.set_qb_stack(enabled=False)
    optimizer.set_max_repeating_players(None)
    lineups = optimize_tiered_salaries(
        optimizer,
        total_n=4,
        leave_money_ratio=0.5,
        standard_floor=49_500,
    )
    assert len(lineups) == 4
    salaries = [int(lu.attrs["salary"]) for lu in lineups]
    assert all(49_500 <= salary <= DK_SALARY_CAP for salary in salaries[:2])
    assert all(48_000 <= salary <= 49_500 for salary in salaries[2:])

    with pytest.raises(ValueError, match="cannot exceed"):
        optimize_tiered_salaries(
            optimizer,
            total_n=2,
            standard_floor=50_100,
        )

    from src.parser import parse_dk_csv

    cash = NFLClassicOptimizer()
    cash.load_from_dataframe(
        parse_dk_csv(Path(__file__).parent / "mock_dk_salaries.csv")
    )
    apply_preset(cash, ContestPreset.CLASSIC_CASH, jitter_seed=42)
    cash.set_lineup_count(1)
    plan = SolvePlan(
        kind="tiered",
        leave_money_ratio=0.5,
        discount_cap=49_500,
        discount_floor=48_000,
        standard_cap=DK_SALARY_CAP,
        standard_floor=49_500,
    )
    report = measure(
        cash,
        requested=1,
        budget_seconds=0.4,
        plan=plan,
        attribute=False,
    )
    assert report.exact is not None or report.lower is not None or report.capped
    default_plan = SolvePlan(
        kind="tiered",
        leave_money_ratio=0.5,
        discount_cap=49_500,
        discount_floor=48_000,
        standard_cap=DK_SALARY_CAP,
    )
    assert default_plan.standard_floor == STANDARD_TIER_FLOOR
    assert plan.standard_floor == 49_500


def test_vegas_and_weather_toggles_leave_base_projections_clean():
    pool = pd.DataFrame(
        [
            {
                "Name": "Jayden Reed",
                "Position": "WR",
                "TeamAbbrev": "GB",
                "Team": "GB",
                "Projection": 10.0,
                "AvgPointsPerGame": 10.0,
                "Sleeper": 10.0,
                "Game Info": "CHI@GB 10/12/2026 01:00PM ET",
            },
            {
                "Name": "Jordan Love",
                "Position": "QB",
                "TeamAbbrev": "GB",
                "Team": "GB",
                "Projection": 20.0,
                "AvgPointsPerGame": 20.0,
                "Sleeper": 20.0,
                "Game Info": "CHI@GB 10/12/2026 01:00PM ET",
            },
        ]
    )
    lines = {
        "GB": {"itt": 29.5, "total": 55.5, "spread": -3.5, "game": "CHI@GB"},
        "CHI": {"itt": 26.0, "total": 55.5, "spread": 3.5, "game": "CHI@GB"},
    }
    weather = {"GB": {"wind_mph": 22}}
    both = projections_for_solve(pool, lines, weather)
    vegas_only = projections_for_solve(
        pool, lines, weather, apply_vegas=True, apply_weather=False
    )
    weather_only = projections_for_solve(
        pool, lines, weather, apply_vegas=False, apply_weather=True
    )
    neither = projections_for_solve(
        pool, lines, weather, apply_vegas=False, apply_weather=False
    )
    assert both.loc[0, "ProjectionBaseline"] == pytest.approx(10.0)
    assert vegas_only.loc[0, "ProjectionBaseline"] == pytest.approx(10.0)
    assert weather_only.loc[0, "ProjectionBaseline"] == pytest.approx(10.0)
    assert neither.loc[0, "Projection"] == pytest.approx(10.0)
    assert vegas_only.loc[0, "Projection"] == pytest.approx(10.5)
    assert weather_only.loc[0, "Projection"] == pytest.approx(9.0)
    assert both.loc[0, "Projection"] == pytest.approx(9.45)
    assert both.loc[1, "Projection"] == pytest.approx(18.0)
    assert vegas_only.loc[1, "Projection"] == pytest.approx(20.0)
    restored = projections_for_solve(neither, lines, weather)
    assert restored.loc[0, "Projection"] == pytest.approx(9.45)
    assert restored.loc[0, "ProjectionBaseline"] == pytest.approx(10.0)
    again = projections_for_solve(restored, {}, {}, apply_vegas=False, apply_weather=False)
    assert again.loc[0, "Projection"] == pytest.approx(10.0)
    assert pool.loc[0, "Projection"] == pytest.approx(10.0)
    labels_on = weather_adjustment_labels(pool, weather)
    assert labels_on
    assert weather_adjustment_labels(pool, {}) == []


def test_capacity_uses_the_new_optimizer_settings():
    pool = _two_game_pool()
    optimizer = _gpp_optimizer(pool, repeating=6, lineup_count=1)
    apply_preset(optimizer, ContestPreset.CLASSIC_LARGE_GPP, lineup_count=20, jitter_seed=42)
    optimizer.primary_stack = False
    optimizer.mini_stack = False
    optimizer.rb_dst_favorite = False
    optimizer.ban_qb_favorite_window = False
    optimizer.max_dst_salary = None
    optimizer.set_max_repeating_players(6)
    optimizer.short_slate_overlap_clamp = True
    optimizer.short_slate_stack_cap = True
    first = measure(
        optimizer,
        requested=2,
        budget_seconds=0.5,
        attribute=False,
    )
    optimizer.short_slate_overlap_clamp = False
    second = measure(
        optimizer,
        requested=2,
        budget_seconds=0.5,
        attribute=False,
    )
    assert optimizer.short_slate_overlap_clamp is False
    assert first.exact is not None or first.lower is not None or first.capped or first.timed_out
    assert second.exact is not None or second.lower is not None or second.capped or second.timed_out
    optimizer.drop_backup_players = False
    third = measure(
        optimizer,
        requested=1,
        budget_seconds=0.4,
        attribute=False,
    )
    assert third.from_cache is False


def test_large_gpp_ui_shows_the_new_controls():
    at = app_test.AppTest.from_file(str(APP), default_timeout=90)
    at.session_state["contest_format"] = ContestFormat.CLASSIC.value
    at.session_state["contest_preset"] = ContestPreset.CLASSIC_LARGE_GPP.value
    at.run(timeout=90)
    assert not at.exception
    labels = [box.label for box in at.checkbox]
    assert "Per-team stack cap" in labels
    assert "Short-slate 4-player overlap clamp" in labels
    assert "Drop backup players" in labels
    assert "Relax construction rules on shortfall" in labels
    toggle_labels = [item.label for item in at.toggle]
    assert "Apply Vegas implied-total adjustments" in toggle_labels
    assert "Apply weather wind adjustments" in toggle_labels
    salary_labels = [item.label for item in at.number_input]
    assert "Standard min salary" in salary_labels
    assert "Discount min salary" in salary_labels
    assert "Discount floor" not in salary_labels
    assert "Discount Cap Ceiling" not in salary_labels
    stack = next(
        box for box in at.checkbox if box.label == "Per-team stack cap"
    )
    overlap = next(
        box for box in at.checkbox if box.label == "Short-slate 4-player overlap clamp"
    )
    backups = next(box for box in at.checkbox if box.label == "Drop backup players")
    relax = next(
        box
        for box in at.checkbox
        if box.label == "Relax construction rules on shortfall"
    )
    assert stack.value is True
    assert overlap.value is True
    assert backups.value is True
    assert relax.value is True
    vegas = next(
        item
        for item in at.toggle
        if item.label == "Apply Vegas implied-total adjustments"
    )
    weather = next(
        item for item in at.toggle if item.label == "Apply weather wind adjustments"
    )
    assert vegas.value is True
    assert weather.value is True
    floor = next(
        item for item in at.number_input if item.label == "Standard min salary"
    )
    assert int(floor.value) == 49_800
    discount = next(
        item for item in at.number_input if item.label == "Discount min salary"
    )
    assert int(discount.value) == 49_200
    stack.uncheck()
    at.run(timeout=90)
    assert not at.exception
    assert any("Per-team stack cap" in str(item.value) for item in at.info)
