"""Max tight ends per lineup: the cap, locks, and the sidebar control."""

from __future__ import annotations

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
from src.presets import ContestFormat, ContestPreset, apply_preset, get_preset_config


def _classic_player(pos, name, pid, team, salary, fppg, game) -> dict:
    return {
        "Position": pos,
        "Name + ID": f"{name} ({pid})",
        "Name": name,
        "ID": str(pid),
        "Roster Position": pos,
        "Salary": salary,
        "Game Info": game,
        "TeamAbbrev": team,
        "AvgPointsPerGame": fppg,
        "Projection": fppg,
    }


def _two_tight_end_pool() -> pd.DataFrame:
    """Two cheap high-projection tight ends are the optimal TE and FLEX.

    Replacing the lesser tight end with the punt receiver keeps the same
    salary, so both the capped and uncapped lineups fit a $49,800 floor.
    """
    buf = "BUF@KC 09/10/2025 08:20PM ET"
    phi = "PHI@DAL 09/11/2025 01:00PM ET"
    rows = [
        _classic_player("QB", "Josh Allen", 1, "BUF", 7000, 20, buf),
        _classic_player("RB", "James Cook", 2, "BUF", 6500, 12, buf),
        _classic_player("RB", "Ray Davis", 3, "BUF", 6000, 10, buf),
        _classic_player("WR", "Khalil Shakir", 4, "BUF", 6500, 12, buf),
        _classic_player("WR", "Keon Coleman", 5, "BUF", 6000, 10, buf),
        _classic_player("WR", "Curtis Samuel", 6, "BUF", 5500, 8, buf),
        _classic_player("TE", "Dalton Kincaid", 7, "BUF", 5000, 9, buf),
        _classic_player("DST", "Bills", 8, "BUF", 3100, 6, buf),
        _classic_player("TE", "Dawson Knox", 9, "PHI", 4400, 40, phi),
        _classic_player("WR", "Britain Covey", 10, "PHI", 5000, 1, phi),
        # Same salary as Knox, so locking Kincaid still fits under $50,000.
        _classic_player("WR", "Punt Flex", 12, "PHI", 4400, 0, phi),
        _classic_player("DST", "Eagles", 11, "PHI", 3000, 4, phi),
    ]
    return pd.DataFrame(rows)


def _te_count(lineup: pd.DataFrame) -> int:
    return int((lineup["Position"] == "TE").sum())


def _cap_optimizer(frame: pd.DataFrame, preset: ContestPreset, *, max_tes, flex):
    """Preset max_tes, then a solve where that cap is the only TE rule.

    Large-field construction, stacks, and exposure are turned off so a
    two-game pool can still prefer the second tight end in FLEX. The cap
    itself is the preset value unless this test sets another one.
    """
    optimizer = NFLClassicOptimizer()
    optimizer.load_from_dataframe(frame)
    apply_preset(optimizer, preset, lineup_count=1, jitter_seed=42)
    assert optimizer.max_tes == get_preset_config(preset).max_tes
    optimizer.set_lineup_count(1)
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.position_jitter_sds = None
    optimizer.enable_qb_stack = False
    optimizer.enable_bring_back = False
    optimizer.require_wr_in_stack = False
    optimizer.exclude_vs_dst = False
    optimizer.slate_aware_gpp = False
    optimizer.set_max_repeating_players(None)
    optimizer.max_cumulative_ownership = None
    optimizer.max_exposure = None
    optimizer.min_skill_salary = None
    optimizer.pass_catcher_team_cap = False
    optimizer.strict_pass_catcher_cap = False
    optimizer.ban_same_team_qb_rb = False
    optimizer.primary_stack = False
    optimizer.mini_stack = False
    optimizer.rb_dst_favorite = False
    optimizer.ban_underdog_rbs = False
    optimizer.ban_qb_favorite_window = False
    optimizer.max_dst_salary = None
    optimizer.own_wr1_share = 0.0
    optimizer.bring_back_top_share = 0.0
    optimizer.flex_positions = flex
    optimizer.max_tes = max_tes
    return optimizer


def test_max_tes_one_blocks_the_flex_tight_end_on_gpp_presets():
    frame = _two_tight_end_pool()
    flex = ("RB", "WR", "TE")
    for preset in (ContestPreset.CLASSIC_SMALL_GPP, ContestPreset.CLASSIC_LARGE_GPP):
        capped = _cap_optimizer(frame, preset, max_tes=1, flex=flex).generate_lineups()[0]
        assert _te_count(capped) == 1
        assert "Dawson Knox" in set(capped["Name"])
        assert "Dalton Kincaid" not in set(capped["Name"])

        for open_cap in (2, None):
            opened = _cap_optimizer(
                frame, preset, max_tes=open_cap, flex=flex
            ).generate_lineups()[0]
            assert _te_count(opened) == 2
            assert {"Dawson Knox", "Dalton Kincaid"} <= set(opened["Name"])


def test_tiered_and_portfolio_batches_keep_the_te_cap():
    frame = _two_tight_end_pool()
    flex = ("RB", "WR", "TE")
    capped = _cap_optimizer(
        frame, ContestPreset.CLASSIC_SMALL_GPP, max_tes=1, flex=flex
    )
    tiered = optimize_tiered_salaries(capped, 1, leave_money_ratio=0.0)
    assert len(tiered) == 1
    assert _te_count(tiered[0]) == 1
    assert capped.max_tes == 1

    shared = _cap_optimizer(
        frame, ContestPreset.CLASSIC_LARGE_GPP, max_tes=1, flex=flex
    )
    batches = optimize_preference_shares(
        shared, 1, own_wr1_share=0.0, bring_back_share=0.0
    )
    assert _te_count(batches[0]) == 1
    assert shared.max_tes == 1

    opened = _cap_optimizer(
        frame, ContestPreset.CLASSIC_SMALL_GPP, max_tes=None, flex=flex
    )
    uncapped = optimize_tiered_salaries(opened, 1, leave_money_ratio=0.0)
    assert _te_count(uncapped[0]) == 2


def test_game_script_keeps_the_te_cap():
    """Game-script batches keep Max TEs. The defense comes from the other game."""
    buf = "BUF@KC 09/10/2025 08:20PM ET"
    phi = "PHI@DAL 09/11/2025 01:00PM ET"
    rows = []
    pid = 1
    for team, points in (("BUF", 20), ("KC", 14)):
        for pos, salary, bump in (
            ("QB", 6400, 8),
            ("RB", 5600, 4),
            ("RB", 5000, 2),
            ("WR", 5400, 3),
            ("WR", 4800, 2),
            ("WR", 4200, 1),
            ("TE", 4000, 0),
        ):
            rows.append(
                _classic_player(
                    pos, f"{team} {pos} {pid}", pid, team, salary, points + bump, buf
                )
            )
            pid += 1
    rows.append(_classic_player("DST", "Eagles", pid, "PHI", 2800, 6, phi))
    optimizer = NFLClassicOptimizer()
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.max_tes = 1
    optimizer.load_from_dataframe(pd.DataFrame(rows))
    lineups = optimize_game_scripts(
        optimizer, [GameScriptBucket("BUF@KC", 1, 50_000)]
    )
    assert optimizer.max_tes == 1
    assert lineups
    assert _te_count(lineups[0]) <= 1


def test_locking_more_tight_ends_than_the_cap_keeps_the_locks():
    frame = _two_tight_end_pool()
    optimizer = _cap_optimizer(
        frame,
        ContestPreset.CLASSIC_SMALL_GPP,
        max_tes=1,
        flex=("RB", "WR", "TE"),
    )
    optimizer.set_locked_players(["7"])
    kept = optimizer.generate_lineups()[0]
    assert "Dalton Kincaid" in set(kept["Name"])
    assert "Dawson Knox" not in set(kept["Name"])
    assert optimizer.locked_player_ids == {"7"}

    optimizer.set_locked_players(["7", "9"])
    with pytest.raises(RuntimeError, match="No locked player was removed") as raised:
        optimizer.generate_lineups()
    message = str(raised.value)
    assert "Max TEs is 1" in message
    assert "2 tight ends are locked" in message
    assert "Dalton Kincaid" in message
    assert "Dawson Knox" in message
    assert optimizer.locked_player_ids == {"7", "9"}

    optimizer.max_tes = 2
    both = optimizer.generate_lineups()[0]
    assert {"Dalton Kincaid", "Dawson Knox"} <= set(both["Name"])
    assert optimizer.locked_player_ids == {"7", "9"}


def _showdown_pair(pos, name, flex_id, team, flex_salary, fppg) -> list:
    game = "KC@BUF 09/10/2025 08:20PM ET"
    rows = []
    for slot, pid, salary in (
        ("CPT", flex_id + 1, int(flex_salary * 1.5)),
        ("FLEX", flex_id, flex_salary),
    ):
        rows.append(
            {
                "Position": pos,
                "Name + ID": f"{name} ({pid})",
                "Name": name,
                "ID": str(pid),
                "Roster Position": slot,
                "Salary": salary,
                "Game Info": game,
                "TeamAbbrev": team,
                "AvgPointsPerGame": fppg,
                "Projection": fppg,
            }
        )
    return rows


def _showdown_optimizer(max_tes):
    rows = []
    rows += _showdown_pair("TE", "Travis Kelce", 10, "KC", 8000, 30)
    rows += _showdown_pair("TE", "Noah Gray", 20, "KC", 4000, 28)
    rows += _showdown_pair("QB", "Patrick Mahomes", 30, "KC", 7000, 18)
    rows += _showdown_pair("RB", "Isiah Pacheco", 40, "KC", 6000, 8)
    rows += _showdown_pair("WR", "Xavier Worthy", 50, "KC", 5000, 7)
    rows += _showdown_pair("QB", "Josh Allen", 60, "BUF", 7000, 16)
    rows += _showdown_pair("WR", "Khalil Shakir", 70, "BUF", 5000, 6)
    rows += _showdown_pair("RB", "James Cook", 80, "BUF", 5500, 6)
    optimizer = NFLShowdownOptimizer()
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.load_from_dataframe(pd.DataFrame(rows))
    optimizer.configure_showdown_rules(
        min_salary_cap=None,
        max_salary_cap=None,
        min_teams=2,
        game_script_correlation=False,
        max_kickers=None,
        max_k_dst_combined=None,
        ban_k_dst_captain=False,
        ban_dst=False,
        require_starting_core=False,
        flex_min_salary=None,
        captain_positions=None,
        captain_min_salary=None,
    )
    optimizer.max_tes = max_tes
    optimizer.set_lineup_count(1)
    return optimizer


def test_showdown_max_tes_counts_captain_and_flex_once_per_person():
    assert get_preset_config(ContestPreset.SHOWDOWN_CASH).max_tes is None
    assert get_preset_config(ContestPreset.SHOWDOWN_GPP).max_tes is None

    open_lineup = _showdown_optimizer(None).generate_lineups()[0]
    assert _te_count(open_lineup) == 2
    capped = _showdown_optimizer(1).generate_lineups()[0]
    assert _te_count(capped) == 1
    two = _showdown_optimizer(2).generate_lineups()[0]
    assert _te_count(two) == 2

    # One row per tight end. The cap refuses the solve and leaves both locks.
    locked = _showdown_optimizer(1)
    locked.set_locked_players(["10", "20"])
    with pytest.raises(RuntimeError, match="2 tight ends are locked") as raised:
        locked.generate_lineups()
    message = str(raised.value)
    assert "Travis Kelce" in message and "Noah Gray" in message
    assert "No locked player was removed" in message
    assert locked.locked_player_ids == {"10", "20"}

    locked.max_tes = 2
    both = locked.generate_lineups()[0]
    assert {"Travis Kelce", "Noah Gray"} <= set(both["Name"])
    assert locked.locked_player_ids == {"10", "20"}

    # Captain and flex rows of Kelce are one person, so three row ids are two tight ends.
    duplicate = _showdown_optimizer(1)
    duplicate.set_locked_players(["11", "10", "20"])
    with pytest.raises(RuntimeError, match="2 tight ends are locked") as raised:
        duplicate.generate_lineups()
    assert "3 tight ends" not in str(raised.value)
    assert duplicate.locked_player_ids == {"11", "10", "20"}


def _select(app, label: str):
    return next(item for item in app.selectbox if item.label == label)


def _radio(app, label: str):
    return next(item for item in app.radio if item.label == label)


def _captions(app) -> list[str]:
    return [str(item.value) for item in app.caption]


def _settings(app) -> pd.DataFrame:
    for frame in app.dataframe:
        value = getattr(frame, "value", None)
        if isinstance(value, pd.DataFrame) and "Setting" in getattr(value, "columns", []):
            return value.set_index("Setting")
    raise AssertionError("settings comparison table was not rendered")


def test_sidebar_max_tes_follows_the_preset_and_the_settings_table():
    from unittest.mock import patch

    app_test = pytest.importorskip("streamlit.testing.v1")
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    flex_note = "Flex can be a tight end. Max TEs still keeps each lineup to 1 tight end."
    flex_blocks = "Flex does not include a tight end, so a lineup already has at most 1 tight end."
    with patch("src.weather.fetch_slate_weather", return_value={}), patch(
        "src.vegas_cache.fetch_vegas_lines", return_value={}
    ):
        app = app_test.AppTest.from_file(str(app_path), default_timeout=120)
        app.session_state["contest_format"] = ContestFormat.CLASSIC.value
        app.session_state["contest_preset"] = ContestPreset.CLASSIC_SMALL_GPP.value
        app.run()
        assert not app.exception, app.exception

        small = _select(app, "Max TEs per lineup")
        assert list(small.options) == ["1", "2", "Off"]
        assert small.value == "1"
        assert flex_note in _captions(app)
        table = _settings(app)
        assert table.loc["Max TEs", "Preset default"] == "1"
        assert table.loc["Max TEs", "Actual"] == "1"

        # Flex that excludes TE, with the cap still at 1, agrees with Max TEs.
        _radio(app, "Flex position").set_value("WR or RB").run()
        assert not app.exception, app.exception
        assert flex_note not in _captions(app)
        assert flex_blocks not in _captions(app)
        assert _settings(app).loc["Flex", "Actual"] == "WR or RB"
        assert _settings(app).loc["Max TEs", "Actual"] == "1"

        # Off while Flex excludes TE cannot add a second tight end.
        _select(app, "Max TEs per lineup").set_value("Off").run()
        assert not app.exception, app.exception
        assert flex_blocks in _captions(app)
        assert _settings(app).loc["Max TEs", "Preset default"] == "1"
        assert _settings(app).loc["Max TEs", "Actual"] == "Off"
        assert any("Max TEs" in str(item.value) for item in app.info)

        _select(app, "Contest Preset").set_value(ContestPreset.CLASSIC_LARGE_GPP.value).run()
        assert not app.exception, app.exception
        large = _select(app, "Max TEs per lineup")
        assert large.value == "1"
        assert flex_note not in _captions(app)
        large_table = _settings(app)
        assert large_table.loc["Max TEs", "Preset default"] == "1"
        assert large_table.loc["Max TEs", "Actual"] == "1"
        assert large_table.loc["Flex", "Actual"] == "WR or RB"

        _select(app, "Contest Preset").set_value(ContestPreset.CLASSIC_CASH.value).run()
        assert not app.exception, app.exception
        assert _select(app, "Max TEs per lineup").value == "1"
        assert _settings(app).loc["Max TEs", "Actual"] == "1"

        # Small-field keeps the Off chosen above. Large and cash stay at 1.
        _select(app, "Contest Preset").set_value(ContestPreset.CLASSIC_SMALL_GPP.value).run()
        assert not app.exception, app.exception
        assert _select(app, "Max TEs per lineup").value == "Off"
        assert _radio(app, "Flex position").value == "WR or RB"
        assert _settings(app).loc["Max TEs", "Actual"] == "Off"

        showdown_app = app_test.AppTest.from_file(str(app_path), default_timeout=120)
        showdown_app.session_state["contest_format"] = ContestFormat.SHOWDOWN.value
        showdown_app.session_state["contest_preset"] = ContestPreset.SHOWDOWN_CASH.value
        showdown_app.run()
        assert not showdown_app.exception, showdown_app.exception
        showdown = _select(showdown_app, "Max TEs per lineup")
        assert list(showdown.options) == ["1", "2", "3", "4", "5", "6", "Off"]
        assert showdown.value == "Off"
        showdown_table = _settings(showdown_app)
        assert showdown_table.loc["Max TEs", "Preset default"] == "Off"
        assert showdown_table.loc["Max TEs", "Actual"] == "Off"

        showdown.set_value("4").run()
        assert not showdown_app.exception, showdown_app.exception
        assert _settings(showdown_app).loc["Max TEs", "Actual"] == "4"
        assert _settings(showdown_app).loc["Max TEs", "Preset default"] == "Off"

        gpp_app = app_test.AppTest.from_file(str(app_path), default_timeout=120)
        gpp_app.session_state["contest_format"] = ContestFormat.SHOWDOWN.value
        gpp_app.session_state["contest_preset"] = ContestPreset.SHOWDOWN_GPP.value
        gpp_app.run()
        assert not gpp_app.exception, gpp_app.exception
        assert _select(gpp_app, "Max TEs per lineup").value == "Off"
        assert _settings(gpp_app).loc["Max TEs", "Preset default"] == "Off"
