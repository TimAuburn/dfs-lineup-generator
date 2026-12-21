"""Showdown Cash keeps its three construction rules on, with opt-out toggles.

Default cash still requires the starting core, at most one kicker, and at most
one player under $4,500. Turning those rules off can build a 1-QB, 1-RB, 2-WR,
2-K lineup, including when both kickers are under $4,500. Showdown GPP stays
unchanged. These tests build lineups without Streamlit, then check the sidebar
wiring with AppTest.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src.exporter import lineups_to_dk_upload_csv
from src.optimizer import NFLShowdownOptimizer
from src.parser import parse_dk_csv
from src.presets import (
    ContestFormat,
    ContestPreset,
    apply_preset,
    config_with_overrides,
    format_preset_summary,
    format_settings_comparison,
    get_preset_config,
)

APP = Path(__file__).resolve().parents[1] / "app.py"
MOCK_SHOWDOWN = Path(__file__).parent / "mock_dk_showdown.csv"
SHOWDOWN_CASH_CSV = "86f97c743ee8fc958a82bac7b4ccec9b519187e6dca0d3f80ed7b637030c489a"
SHOWDOWN_GPP_CSV = "ca1c1d108254474e30b53e304eabb040be834045eed4e19e43c72f5030f0578b"

KICKER_LABEL = "Allow at most 1 Kicker per lineup"
CORE_LABEL = "Require both starting QBs and RBs"
CHEAP_LABEL = "At most 1 player under $4,500"


def _pair(pos, name, flex_id, team, salary, fppg, depth=None) -> list[dict]:
    rows = []
    for slot, pid, listed in (
        ("CPT", flex_id + 1, int(round(salary * 1.5))),
        ("FLEX", flex_id, salary),
    ):
        row = {
            "Position": pos,
            "Name + ID": f"{name} ({pid})",
            "Name": name,
            "ID": str(pid),
            "Roster Position": slot,
            "Salary": listed,
            "Game Info": "KC@BUF 09/10/2025 08:20PM ET",
            "TeamAbbrev": team,
            "AvgPointsPerGame": fppg,
            "Projection": fppg,
        }
        if depth is not None:
            row["DepthOrder"] = depth
            row["DepthPosition"] = pos
        rows.append(row)
    return rows


def _chalk_pool() -> pd.DataFrame:
    """Kickers under $4,500 outscore the second quarterback and the second RB.

    With the three cash rules off, the best six is one quarterback, one running
    back, two receivers, and both cheap kickers. Each rule still binds when on.
    """
    rows = []
    rows += _pair("QB", "Chalk QB", 100, "KC", 12_000, 28, depth=1)
    rows += _pair("QB", "Other QB", 200, "BUF", 9_000, 12, depth=1)
    rows += _pair("RB", "Chalk RB", 110, "KC", 8_000, 18, depth=1)
    rows += _pair("RB", "Other RB", 210, "BUF", 7_000, 8, depth=1)
    rows += _pair("WR", "Chalk WR1", 120, "KC", 8_000, 20)
    rows += _pair("WR", "Chalk WR2", 220, "BUF", 7_600, 19)
    rows += _pair("WR", "Filler WR", 130, "KC", 5_000, 7)
    rows += _pair("TE", "Filler TE", 140, "BUF", 5_500, 6)
    rows += _pair("K", "Cheap K1", 160, "KC", 4_000, 22)
    rows += _pair("K", "Cheap K2", 260, "BUF", 4_200, 21)
    rows += _pair("DST", "Chiefs", 170, "KC", 4_600, 5)
    rows += _pair("DST", "Bills", 270, "BUF", 4_400, 5)
    return pd.DataFrame(rows)


def _configure_from_preset(optimizer, preset, **overrides) -> None:
    cfg = config_with_overrides(
        get_preset_config(preset),
        lineup_count=1,
        overrides=overrides,
    )
    optimizer.configure_showdown_rules(
        min_salary_cap=cfg.min_salary_cap,
        max_salary_cap=cfg.max_salary_cap,
        min_teams=cfg.min_teams,
        game_script_correlation=cfg.game_script_correlation,
        cpt_qb_pass_catchers=cfg.cpt_qb_pass_catchers,
        max_k_dst_combined=cfg.max_k_dst_combined,
        max_kickers=cfg.max_kickers,
        allow_kicker_captain=cfg.allow_kicker_captain,
        ban_k_dst_captain=cfg.ban_k_dst_captain,
        min_players_per_team_enabled=cfg.min_players_per_team_enabled,
        min_players_per_team=cfg.min_players_per_team,
        salary_floor=cfg.salary_floor,
        max_unused_salary=cfg.max_unused_salary,
        captain_positions=cfg.captain_positions,
        captain_min_salary=cfg.captain_min_salary,
        flex_min_salary=cfg.flex_min_salary,
        max_dst=cfg.max_dst,
        ban_dst=cfg.ban_dst,
        max_below_salary_players=cfg.max_below_salary_players,
        below_salary_threshold=cfg.below_salary_threshold,
        max_rbs_per_team=cfg.max_rbs_per_team,
        require_starting_core=cfg.require_starting_core,
    )


def _solve(frame: pd.DataFrame, preset=ContestPreset.SHOWDOWN_CASH, **overrides):
    optimizer = NFLShowdownOptimizer()
    optimizer.load_from_dataframe(frame)
    apply_preset(optimizer, preset, jitter_seed=42)
    if overrides:
        _configure_from_preset(optimizer, preset, **overrides)
    optimizer.set_lineup_count(1)
    return optimizer, optimizer.generate_lineups()[0]


def _listed_salary(row) -> int:
    listed = int(row["Salary"])
    if str(row["Slot"]).strip().upper() == "CPT":
        return int(round(listed / 1.5))
    return listed


def _cheap_count(lineup: pd.DataFrame, threshold: int = 4_500) -> int:
    return sum(1 for _, row in lineup.iterrows() if _listed_salary(row) < threshold)


def _sha(lineups) -> str:
    text = lineups_to_dk_upload_csv(lineups, contest_format=ContestFormat.SHOWDOWN)
    return hashlib.sha256(text.encode()).hexdigest()


def _checkbox(app, label: str):
    return next(item for item in app.checkbox if item.label == label)


def _labels(app) -> set[str]:
    return {item.label for item in app.checkbox}


def _settings(app) -> pd.DataFrame:
    for frame in app.dataframe:
        value = getattr(frame, "value", None)
        if isinstance(value, pd.DataFrame) and "Setting" in getattr(value, "columns", []):
            return value.set_index("Setting")
    raise AssertionError("settings comparison table was not rendered")


def _showdown_app(preset: ContestPreset):
    app_test = pytest.importorskip("streamlit.testing.v1")
    app = app_test.AppTest.from_file(str(APP), default_timeout=120)
    app.session_state["contest_format"] = ContestFormat.SHOWDOWN.value
    app.session_state["contest_preset"] = preset.value
    app.run()
    assert not app.exception, app.exception
    return app


def _compared(overrides):
    cash = get_preset_config(ContestPreset.SHOWDOWN_CASH)
    actual = config_with_overrides(cash, lineup_count=1, overrides=overrides)
    return {
        setting: (default, value)
        for setting, default, value in format_settings_comparison(cash, actual)
    }


def test_showdown_cash_defaults_keep_the_three_rules_on():
    cash = get_preset_config(ContestPreset.SHOWDOWN_CASH)
    assert cash.require_starting_core is True
    assert cash.max_kickers == 1
    assert cash.max_below_salary_players == 1
    assert cash.below_salary_threshold == 4_500
    rows = dict(format_preset_summary(cash))
    assert rows["Starting core"] == "Both starting QBs and RBs"
    assert rows["Max kickers"] == "1"
    assert rows["Players under $4,500"] == "At most 1"
    assert "at most one kicker" in cash.description
    assert "at most one player under $4,500" in cash.description
    assert "both starting quarterbacks" in cash.description


def test_showdown_gpp_defaults_stay_on_the_one_kicker_cap():
    gpp = get_preset_config(ContestPreset.SHOWDOWN_GPP)
    assert gpp.max_kickers == 1
    assert gpp.require_starting_core is False
    assert gpp.max_below_salary_players is None
    assert gpp.below_salary_threshold is None
    assert gpp.game_script_correlation is True
    assert gpp.min_salary_cap == 48_000
    assert gpp.max_salary_cap == 49_800
    rows = dict(format_preset_summary(gpp))
    assert rows["Max kickers"] == "1"
    assert "Starting core" not in rows
    assert "Players under $4,500" not in rows
    assert "at most one kicker" in gpp.description


def test_default_showdown_cash_enforces_the_three_rules():
    optimizer, lineup = _solve(_chalk_pool())
    assert optimizer.max_kickers == 1
    assert optimizer.max_below_salary_players == 1
    assert optimizer.require_starting_core is True
    assert optimizer.below_salary_threshold == 4_500
    names = set(lineup["Name"])
    assert {"Chalk QB", "Other QB", "Chalk RB", "Other RB"} <= names
    assert int((lineup["Position"] == "K").sum()) <= 1
    assert _cheap_count(lineup) <= 1
    assert int((lineup["Position"] == "DST").sum()) == 0


def test_turning_the_three_rules_off_builds_one_qb_one_rb_two_wr_two_kickers():
    optimizer, lineup = _solve(
        _chalk_pool(),
        require_starting_core=False,
        max_kickers=None,
        max_below_salary_players=None,
    )
    assert optimizer.max_kickers is None
    assert optimizer.max_below_salary_players is None
    assert optimizer.require_starting_core is False
    counts = lineup["Position"].value_counts().to_dict()
    assert counts == {"QB": 1, "RB": 1, "WR": 2, "K": 2}
    kickers = lineup.loc[lineup["Position"] == "K"]
    assert set(kickers["Name"]) == {"Cheap K1", "Cheap K2"}
    assert all(_listed_salary(row) < 4_500 for _, row in kickers.iterrows())
    assert _cheap_count(lineup) == 2
    salary = int(lineup.attrs.get("salary", lineup["Salary"].sum()))
    assert 49_600 <= salary <= 50_000
    compared = _compared(
        {
            "require_starting_core": False,
            "max_kickers": None,
            "max_below_salary_players": None,
        }
    )
    assert compared["Starting core"] == ("Both starting QBs and RBs", "Off")
    assert compared["Max kickers"] == ("1", "No limit")
    assert compared["Players under $4,500"] == ("At most 1", "No limit")


def test_starting_core_still_binds_when_left_on():
    _, lineup = _solve(
        _chalk_pool(),
        max_kickers=None,
        max_below_salary_players=None,
        require_starting_core=True,
    )
    names = set(lineup["Name"])
    assert {"Chalk QB", "Other QB", "Chalk RB", "Other RB"} <= names
    compared = _compared({"require_starting_core": True})
    assert compared["Starting core"] == (
        "Both starting QBs and RBs",
        "Both starting QBs and RBs",
    )


def test_one_kicker_cap_still_binds_when_left_on():
    _, lineup = _solve(
        _chalk_pool(),
        require_starting_core=False,
        max_below_salary_players=None,
        max_kickers=1,
    )
    assert int((lineup["Position"] == "K").sum()) <= 1
    compared = _compared({"max_kickers": 1})
    assert compared["Max kickers"] == ("1", "1")


def test_cheap_player_cap_still_binds_when_left_on():
    _, lineup = _solve(
        _chalk_pool(),
        require_starting_core=False,
        max_kickers=None,
        max_below_salary_players=1,
        below_salary_threshold=4_500,
    )
    assert _cheap_count(lineup) <= 1
    compared = _compared({"max_below_salary_players": 1})
    assert compared["Players under $4,500"] == ("At most 1", "At most 1")


def test_turning_starting_core_off_is_visible_in_the_settings_table():
    compared = _compared({"require_starting_core": False})
    assert compared["Starting core"] == ("Both starting QBs and RBs", "Off")


def test_turning_the_kicker_cap_off_is_visible_in_the_settings_table():
    compared = _compared({"max_kickers": None})
    assert compared["Max kickers"] == ("1", "No limit")


def test_turning_the_cheap_player_cap_off_is_visible_in_the_settings_table():
    compared = _compared({"max_below_salary_players": None})
    assert compared["Players under $4,500"] == ("At most 1", "No limit")


def test_seed_42_showdown_hashes_stay_on_main():
    showdown = parse_dk_csv(MOCK_SHOWDOWN)
    cash = NFLShowdownOptimizer()
    cash.load_from_dataframe(showdown)
    apply_preset(cash, ContestPreset.SHOWDOWN_CASH, jitter_seed=42)
    gpp = NFLShowdownOptimizer()
    gpp.load_from_dataframe(showdown)
    apply_preset(gpp, ContestPreset.SHOWDOWN_GPP, jitter_seed=42)
    assert _sha(cash.generate_lineups()) == SHOWDOWN_CASH_CSV
    assert _sha(gpp.generate_lineups()) == SHOWDOWN_GPP_CSV


def test_showdown_cash_sidebar_defaults_on_and_opt_out_overrides():
    with patch("src.weather.fetch_slate_weather", return_value={}), patch(
        "src.vegas_cache.fetch_vegas_lines", return_value={}
    ):
        cash_app = _showdown_app(ContestPreset.SHOWDOWN_CASH)
        assert _checkbox(cash_app, KICKER_LABEL).value is True
        assert _checkbox(cash_app, CORE_LABEL).value is True
        assert _checkbox(cash_app, CHEAP_LABEL).value is True
        cash_table = _settings(cash_app)
        assert cash_table.loc["Max kickers", "Preset default"] == "1"
        assert cash_table.loc["Max kickers", "Actual"] == "1"
        assert cash_table.loc["Starting core", "Preset default"] == (
            "Both starting QBs and RBs"
        )
        assert cash_table.loc["Starting core", "Actual"] == "Both starting QBs and RBs"
        assert cash_table.loc["Players under $4,500", "Preset default"] == "At most 1"
        assert cash_table.loc["Players under $4,500", "Actual"] == "At most 1"
        assert cash_app.session_state["limit_kickers_showdown_cash"] is True
        assert cash_app.session_state["require_starting_core_showdown_cash"] is True
        assert cash_app.session_state["limit_below_salary_showdown_cash"] is True

        _checkbox(cash_app, CORE_LABEL).uncheck().run()
        assert not cash_app.exception, cash_app.exception
        assert _settings(cash_app).loc["Starting core", "Actual"] == "Off"
        assert any("Starting core" in str(item.value) for item in cash_app.info)

        _checkbox(cash_app, KICKER_LABEL).uncheck().run()
        assert not cash_app.exception, cash_app.exception
        assert _settings(cash_app).loc["Max kickers", "Actual"] == "No limit"
        assert any("Max kickers" in str(item.value) for item in cash_app.info)

        _checkbox(cash_app, CHEAP_LABEL).uncheck().run()
        assert not cash_app.exception, cash_app.exception
        assert _settings(cash_app).loc["Players under $4,500", "Actual"] == "No limit"
        assert any("Players under $4,500" in str(item.value) for item in cash_app.info)

        gpp_app = _showdown_app(ContestPreset.SHOWDOWN_GPP)
        assert _checkbox(gpp_app, KICKER_LABEL).value is True
        assert CORE_LABEL not in _labels(gpp_app)
        assert CHEAP_LABEL not in _labels(gpp_app)
        gpp_table = _settings(gpp_app)
        assert gpp_table.loc["Max kickers", "Preset default"] == "1"
        assert gpp_table.loc["Max kickers", "Actual"] == "1"
        assert "Starting core" not in gpp_table.index
        assert "Players under $4,500" not in gpp_table.index

        switched = _showdown_app(ContestPreset.SHOWDOWN_CASH)
        next(item for item in switched.selectbox if item.label == "Contest Preset").set_value(
            ContestPreset.SHOWDOWN_GPP.value
        ).run()
        assert not switched.exception, switched.exception
        assert switched.session_state["contest_preset"] == ContestPreset.SHOWDOWN_GPP.value
        assert _checkbox(switched, KICKER_LABEL).value is True
        assert CORE_LABEL not in _labels(switched)
        assert CHEAP_LABEL not in _labels(switched)
        assert _settings(switched).loc["Max kickers", "Actual"] == "1"

        next(item for item in switched.selectbox if item.label == "Contest Preset").set_value(
            ContestPreset.SHOWDOWN_CASH.value
        ).run()
        assert not switched.exception, switched.exception
        assert _checkbox(switched, KICKER_LABEL).value is True
        assert _checkbox(switched, CORE_LABEL).value is True
        assert _checkbox(switched, CHEAP_LABEL).value is True
        switched_table = _settings(switched)
        assert switched_table.loc["Max kickers", "Actual"] == "1"
        assert switched_table.loc["Starting core", "Actual"] == "Both starting QBs and RBs"
        assert switched_table.loc["Players under $4,500", "Actual"] == "At most 1"
