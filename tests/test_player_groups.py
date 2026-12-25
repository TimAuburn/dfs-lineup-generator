"""Player Groups and the Classic no-same-team-RB toggle.

These tests build lineups without Streamlit except for the control check.
Default empty groups and the RB toggle off leave the seed-42 Classic cash
and Showdown upload hashes on the bytes main produced. Classic GPP hashes
keep those same rosters, with FLEX holding the latest-starting player at
that FLEX position.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import app_test

from src.exporter import lineups_to_dk_upload_csv
from src.optimizer import NFLClassicOptimizer, NFLShowdownOptimizer
from src.parser import parse_dk_csv
from src.player_groups import (
    NO_SAME_TEAM_RBS_LABEL,
    RULE_AT_LEAST,
    RULE_AT_MOST,
    RULE_IF_AT_LEAST,
    RULE_IF_AT_MOST,
    infeasible_group_message,
    lineup_group_violations,
    lineup_same_team_rb_violations,
    make_rule,
    player_choice_label,
    player_choices,
    player_ref,
    rules_for_slate,
    validate_player_groups,
    with_enabled,
)
from src.presets import ContestFormat, ContestPreset, apply_preset

APP = Path(__file__).resolve().parents[1] / "app.py"
MOCK_CLASSIC = Path(__file__).parent / "mock_dk_salaries.csv"
MOCK_SHOWDOWN = Path(__file__).parent / "mock_dk_showdown.csv"

MAIN_CASH_CSV = "9b1614d798c5819fcf0be8f831d38f1ee25a323aa01c12932446b471049272fd"
# Same seed-42 rosters as main. Classic FLEX now holds the latest-starting
# player at the FLEX position, so these hashes differ from the solver slot order:
# small 7eb6d79c4bae8e22fb207c3340f0038018a8452aff350d932342a04457114176
# large a39e4aea971f8aeb6b44d09f78baeeef06d4cfec480fdc5000deffca8efe1236
MAIN_SMALL_GPP_CSV = "e915fe2814c0a1c9a915a9326ba7559951f6aba1fcb0b457e2f56c8e04eb94c5"
MAIN_LARGE_GPP_CSV = "9e35d66655dcb4928692b104f9d609f58a03e6552ad0b039e1eb7212b632ce6e"
MAIN_SHOWDOWN_CASH_CSV = "86f97c743ee8fc958a82bac7b4ccec9b519187e6dca0d3f80ed7b637030c489a"
MAIN_SHOWDOWN_GPP_CSV = "ca1c1d108254474e30b53e304eabb040be834045eed4e19e43c72f5030f0578b"

CLASSIC_GAME = "CHI@GB 09/10/2025 01:00PM ET"
OTHER_GAME = "DET@MIN 09/10/2025 01:00PM ET"
SHOWDOWN_GAME = "CHI@GB 09/10/2025 08:20PM ET"


def _classic_row(pos, name, pid, team, salary, fppg, game) -> dict:
    roster = pos if pos in {"QB", "DST"} else f"{pos}/FLEX"
    return {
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


def _showdown_pair(pos, name, flex_id, team, salary, fppg) -> list[dict]:
    flex = {
        "Position": pos,
        "Name + ID": f"{name} ({flex_id})",
        "Name": name,
        "ID": str(flex_id),
        "Roster Position": "FLEX",
        "Salary": salary,
        "Game Info": SHOWDOWN_GAME,
        "TeamAbbrev": team,
        "Team": team,
        "AvgPointsPerGame": fppg,
        "Projection": fppg,
    }
    captain = dict(flex)
    captain["ID"] = str(flex_id + 1)
    captain["Name + ID"] = f"{name} ({flex_id + 1})"
    captain["Roster Position"] = "CPT"
    captain["Salary"] = int(round(salary * 1.5))
    return [captain, flex]


def _classic_pool() -> pd.DataFrame:
    """CHI backs are the two best RBs, so the open solve rosters both."""
    rows = [
        _classic_row("QB", "Caleb Williams", 1, "CHI", 7000, 22, CLASSIC_GAME),
        _classic_row("QB", "Jordan Love", 2, "GB", 6800, 18, CLASSIC_GAME),
        _classic_row("RB", "D'Andre Swift", 10, "CHI", 6200, 20, CLASSIC_GAME),
        _classic_row("RB", "Kyle Monangai", 11, "CHI", 5400, 19, CLASSIC_GAME),
        _classic_row("RB", "Josh Jacobs", 12, "GB", 5800, 12, CLASSIC_GAME),
        _classic_row("RB", "Jahmyr Gibbs", 13, "DET", 6000, 11, OTHER_GAME),
        _classic_row("WR", "DJ Moore", 20, "CHI", 5600, 14, CLASSIC_GAME),
        _classic_row("WR", "Rome Odunze", 21, "CHI", 5000, 10, CLASSIC_GAME),
        _classic_row("WR", "Jayden Reed", 22, "GB", 5200, 13, CLASSIC_GAME),
        _classic_row("WR", "Dontayvion Wicks", 23, "GB", 4300, 8, CLASSIC_GAME),
        _classic_row("WR", "Amon-Ra St. Brown", 24, "DET", 6400, 15, OTHER_GAME),
        _classic_row("WR", "Justin Jefferson", 25, "MIN", 6600, 16, OTHER_GAME),
        _classic_row("TE", "Cole Kmet", 30, "CHI", 3800, 8, CLASSIC_GAME),
        _classic_row("TE", "Tucker Kraft", 31, "GB", 4000, 9, CLASSIC_GAME),
        _classic_row("DST", "Bears", 40, "CHI", 2800, 7, CLASSIC_GAME),
        _classic_row("DST", "Packers", 41, "GB", 2700, 6, CLASSIC_GAME),
        _classic_row("DST", "Lions", 42, "DET", 2600, 5, OTHER_GAME),
    ]
    return pd.DataFrame(rows)


def _showdown_pool() -> pd.DataFrame:
    """Swift at CPT and Monangai at FLEX is the open captain-mode build."""
    rows = []
    rows += _showdown_pair("QB", "Caleb Williams", 100, "CHI", 8000, 16)
    rows += _showdown_pair("RB", "D'Andre Swift", 110, "CHI", 7000, 22)
    rows += _showdown_pair("RB", "Kyle Monangai", 120, "CHI", 5000, 18)
    rows += _showdown_pair("WR", "DJ Moore", 130, "CHI", 6400, 12)
    rows += _showdown_pair("TE", "Cole Kmet", 140, "CHI", 4000, 8)
    rows += _showdown_pair("WR", "Rome Odunze", 150, "CHI", 4500, 7)
    rows += _showdown_pair("QB", "Jordan Love", 200, "GB", 7800, 15)
    rows += _showdown_pair("RB", "Josh Jacobs", 210, "GB", 7200, 14)
    rows += _showdown_pair("WR", "Jayden Reed", 220, "GB", 6000, 11)
    rows += _showdown_pair("WR", "Dontayvion Wicks", 230, "GB", 4200, 6)
    rows += _showdown_pair("TE", "Tucker Kraft", 240, "GB", 4300, 9)
    rows += _showdown_pair("WR", "Christian Watson", 250, "GB", 4800, 8)
    return pd.DataFrame(rows)


def _classic(pool=None, *, groups=(), no_same_team_rbs=False, locked=None):
    optimizer = NFLClassicOptimizer()
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.jitter_seed = 42
    optimizer.drop_backup_players = False
    optimizer.load_from_dataframe(pool if pool is not None else _classic_pool())
    optimizer.set_lineup_count(1)
    optimizer.set_max_repeating_players(None)
    optimizer.set_player_groups(groups)
    optimizer.no_same_team_rbs = bool(no_same_team_rbs)
    if locked:
        optimizer.set_locked_players(locked)
    return optimizer


def _showdown(pool=None, *, groups=(), locked=None):
    optimizer = NFLShowdownOptimizer()
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.jitter_seed = 42
    optimizer.load_from_dataframe(pool if pool is not None else _showdown_pool())
    optimizer.configure_showdown_rules(
        min_salary_cap=None,
        max_salary_cap=None,
        min_teams=2,
        game_script_correlation=False,
        max_k_dst_combined=None,
        max_kickers=None,
        min_players_per_team_enabled=False,
        salary_floor=False,
    )
    optimizer.set_lineup_count(1)
    optimizer.max_repeating_players = None
    optimizer.set_player_groups(groups)
    if locked:
        optimizer.set_locked_players(locked)
    return optimizer


def _names(lineup: pd.DataFrame) -> set[str]:
    return set(lineup["Name"].astype(str))


def _slot_of(lineup: pd.DataFrame, name: str) -> str:
    rows = lineup.loc[lineup["Name"].astype(str).eq(name)]
    assert not rows.empty, name
    return str(rows.iloc[0]["Slot"])


def _ref(name, team, position):
    return player_ref(name, team, position)


SWIFT = _ref("D'Andre Swift", "CHI", "RB")
MONANGAI = _ref("Kyle Monangai", "CHI", "RB")
WILLIAMS = _ref("Caleb Williams", "CHI", "QB")
MOORE = _ref("DJ Moore", "CHI", "WR")
ODUNZE = _ref("Rome Odunze", "CHI", "WR")


def test_player_choice_label_and_showdown_picker_dedupes():
    assert player_choice_label("D'Andre Swift", "RB", "CHI") == "D'Andre Swift (RB · CHI)"
    classic = player_choices(_classic_pool())
    assert any(player.label == "D'Andre Swift (RB · CHI)" for player in classic)
    showdown = player_choices(_showdown_pool())
    swift = [player for player in showdown if player.name == "D'Andre Swift"]
    assert len(swift) == 1
    assert swift[0].label == "D'Andre Swift (RB · CHI)"


def test_classic_at_most_one_blocks_both_backs():
    open_lineup = _classic().generate_lineups()[0]
    assert {"D'Andre Swift", "Kyle Monangai"} <= _names(open_lineup)

    rule = make_rule(RULE_AT_MOST, 1, [SWIFT, MONANGAI])
    lineup = _classic(groups=[rule]).generate_lineups()[0]
    chosen = _names(lineup) & {"D'Andre Swift", "Kyle Monangai"}
    assert len(chosen) == 1
    assert not lineup_group_violations(lineup, [rule])


def test_classic_at_least_one_forces_a_low_projection_player():
    rule = make_rule(RULE_AT_LEAST, 1, [ODUNZE])
    open_lineup = _classic().generate_lineups()[0]
    assert "Rome Odunze" not in _names(open_lineup)
    lineup = _classic(groups=[rule]).generate_lineups()[0]
    assert "Rome Odunze" in _names(lineup)
    assert not lineup_group_violations(lineup, [rule])


def test_classic_if_trigger_then_at_least_fires_only_when_trigger_is_in():
    rule = make_rule(RULE_IF_AT_LEAST, 1, [ODUNZE], trigger=WILLIAMS)
    forced = _classic(groups=[rule], locked=["1"]).generate_lineups()[0]
    assert "Caleb Williams" in _names(forced)
    assert "Rome Odunze" in _names(forced)

    skipped = _classic(groups=[rule], locked=["2"]).generate_lineups()[0]
    assert "Caleb Williams" not in _names(skipped)
    assert "Rome Odunze" not in _names(skipped)
    assert not lineup_group_violations(skipped, [rule])


def test_classic_if_trigger_then_at_most_fires_only_when_trigger_is_in():
    rule = make_rule(RULE_IF_AT_MOST, 0, [SWIFT, MONANGAI], trigger=WILLIAMS)
    open_lineup = _classic().generate_lineups()[0]
    assert "Caleb Williams" in _names(open_lineup)
    assert {"D'Andre Swift", "Kyle Monangai"} <= _names(open_lineup)

    blocked = _classic(groups=[rule]).generate_lineups()[0]
    if "Caleb Williams" in _names(blocked):
        assert not ({"D'Andre Swift", "Kyle Monangai"} & _names(blocked))
    assert not lineup_group_violations(blocked, [rule])

    without_trigger = _classic(groups=[rule], locked=["2"]).generate_lineups()[0]
    assert "Caleb Williams" not in _names(without_trigger)
    assert {"D'Andre Swift", "Kyle Monangai"} <= _names(without_trigger)


def test_disabled_and_empty_rules_have_zero_effect():
    baseline = _classic().generate_lineups()[0]
    disabled = with_enabled(make_rule(RULE_AT_MOST, 1, [SWIFT, MONANGAI]), False)
    same = _classic(groups=[disabled]).generate_lineups()[0]
    empty = _classic(groups=[]).generate_lineups()[0]
    assert list(baseline["ID"]) == list(same["ID"])
    assert list(baseline["ID"]) == list(empty["ID"])
    assert {"D'Andre Swift", "Kyle Monangai"} <= _names(same)


def test_showdown_at_most_counts_cpt_and_flex():
    open_lineup = _showdown().generate_lineups()[0]
    open_names = _names(open_lineup)
    assert "D'Andre Swift" in open_names
    assert "Kyle Monangai" in open_names

    rule = make_rule(RULE_AT_MOST, 1, [SWIFT, MONANGAI])
    lineup = _showdown(groups=[rule]).generate_lineups()[0]
    chosen = _names(lineup) & {"D'Andre Swift", "Kyle Monangai"}
    assert len(chosen) == 1
    assert not lineup_group_violations(lineup, [rule])


def test_showdown_at_most_forbids_swift_cpt_with_monangai_flex():
    """Lock Swift at CPT. The open FLEX fill is Monangai until the group cap."""
    open_lineup = _showdown(locked=["111"]).generate_lineups()[0]
    assert _slot_of(open_lineup, "D'Andre Swift") == "CPT"
    assert "Kyle Monangai" in _names(open_lineup)

    rule = make_rule(RULE_AT_MOST, 1, [SWIFT, MONANGAI])
    lineup = _showdown(groups=[rule], locked=["111"]).generate_lineups()[0]
    assert _slot_of(lineup, "D'Andre Swift") == "CPT"
    assert "Kyle Monangai" not in _names(lineup)


def test_showdown_at_least_counts_a_player_in_either_slot():
    rule = make_rule(RULE_AT_LEAST, 1, [ODUNZE])
    lineup = _showdown(groups=[rule]).generate_lineups()[0]
    assert "Rome Odunze" in _names(lineup)
    assert _slot_of(lineup, "Rome Odunze") in {"CPT", "FLEX"}


def test_showdown_if_trigger_in_cpt_then_at_least_fires():
    rule = make_rule(RULE_IF_AT_LEAST, 1, [ODUNZE], trigger=WILLIAMS)
    lineup = _showdown(groups=[rule], locked=["101"]).generate_lineups()[0]
    assert _slot_of(lineup, "Caleb Williams") == "CPT"
    assert "Rome Odunze" in _names(lineup)
    assert not lineup_group_violations(lineup, [rule])


def test_showdown_if_trigger_then_at_most_and_split_group_slots():
    rule = make_rule(RULE_IF_AT_MOST, 1, [SWIFT, MONANGAI], trigger=WILLIAMS)
    lineup = _showdown(groups=[rule], locked=["101"]).generate_lineups()[0]
    assert _slot_of(lineup, "Caleb Williams") == "CPT"
    chosen = _names(lineup) & {"D'Andre Swift", "Kyle Monangai"}
    assert len(chosen) <= 1
    assert not lineup_group_violations(lineup, [rule])

    at_least = make_rule(RULE_AT_LEAST, 2, [SWIFT, MONANGAI, MOORE])
    both = _showdown(groups=[at_least], locked=["111"]).generate_lineups()[0]
    assert _slot_of(both, "D'Andre Swift") == "CPT"
    assert len(_names(both) & {"D'Andre Swift", "Kyle Monangai", "DJ Moore"}) >= 2


def test_showdown_disabled_rule_matches_open_solve():
    baseline = _showdown().generate_lineups()[0]
    disabled = with_enabled(make_rule(RULE_AT_MOST, 1, [SWIFT, MONANGAI]), False)
    same = _showdown(groups=[disabled]).generate_lineups()[0]
    assert list(baseline["Name"]) == list(same["Name"])


def test_no_same_team_rbs_default_allows_two_chi_backs():
    optimizer = _classic()
    assert optimizer.no_same_team_rbs is False
    lineup = optimizer.generate_lineups()[0]
    chi_rbs = lineup.loc[
        lineup["Team"].eq("CHI") & lineup["Position"].astype(str).str.startswith("RB")
    ]
    assert len(chi_rbs) == 2
    assert lineup_same_team_rb_violations(lineup)


def test_no_same_team_rbs_forbids_two_backs_from_one_team():
    optimizer = _classic(no_same_team_rbs=True)
    optimizer.set_lineup_count(3)
    optimizer.set_max_repeating_players(7)
    lineups = optimizer.generate_lineups()
    assert lineups
    for lineup in lineups:
        assert not lineup_same_team_rb_violations(lineup)
        chi_rbs = lineup.loc[
            lineup["Team"].eq("CHI") & lineup["Position"].astype(str).str.startswith("RB")
        ]
        assert len(chi_rbs) <= 1


def test_locked_group_conflict_is_plain_english():
    pool = _classic_pool()
    rule = make_rule(RULE_AT_MOST, 1, [SWIFT, MONANGAI])
    report = validate_player_groups([rule], pool, locked_ids=["10", "11"])
    assert report.errors
    assert "At most 1 of" in report.errors[0]
    assert "locked" in report.errors[0]

    optimizer = _classic(groups=[rule], locked=["10", "11"])
    with pytest.raises(RuntimeError, match="At most 1 of"):
        optimizer.generate_lineups()


def test_excluded_player_blocks_at_least_rule():
    pool = _classic_pool()
    pool["Include"] = True
    pool.loc[pool["Name"].eq("Rome Odunze"), "Include"] = False
    rule = make_rule(RULE_AT_LEAST, 1, [ODUNZE])
    report = validate_player_groups([rule], pool)
    assert report.errors
    assert "excluded" in report.errors[0] or "unavailable" in report.errors[0]


def test_locked_trigger_and_locked_target_conflict_on_if_at_most():
    pool = _classic_pool()
    rule = make_rule(RULE_IF_AT_MOST, 0, [ODUNZE], trigger=WILLIAMS)
    report = validate_player_groups([rule], pool, locked_ids=["1", "21"])
    assert report.errors
    assert "Caleb Williams" in report.errors[0]
    assert "locked" in report.errors[0]


def test_infeasible_groups_name_the_active_rules():
    rules = [
        make_rule(RULE_AT_MOST, 0, [SWIFT]),
        make_rule(RULE_AT_LEAST, 1, [SWIFT]),
    ]
    optimizer = _classic(groups=rules)
    with pytest.raises(RuntimeError, match="active Player Group rule") as caught:
        optimizer.generate_lineups()
    message = str(caught.value)
    assert "At most 0 of" in message
    assert "At least 1 of" in message
    assert "D'Andre Swift" in message
    assert infeasible_group_message(rules).startswith("No lineup could be built")


def test_rules_from_another_slate_are_ignored():
    foreign = make_rule(
        RULE_AT_MOST,
        1,
        [_ref("Patrick Mahomes", "KC", "QB"), _ref("Josh Allen", "BUF", "QB")],
    )
    kept = rules_for_slate([foreign], _classic_pool())
    assert kept == ()
    lineup = _classic(groups=[foreign]).generate_lineups()[0]
    baseline = _classic().generate_lineups()[0]
    assert list(lineup["ID"]) == list(baseline["ID"])


def test_trigger_is_stripped_from_targets():
    rule = make_rule(RULE_IF_AT_LEAST, 1, [WILLIAMS, ODUNZE], trigger=WILLIAMS)
    assert [player.name for player in rule.players] == ["Rome Odunze"]


def _upload_hash(lineups, contest_format) -> str:
    payload = lineups_to_dk_upload_csv(lineups, contest_format=contest_format)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def test_seed_42_upload_hashes_stay_on_main_with_default_groups():
    classic = parse_dk_csv(MOCK_CLASSIC)
    showdown = parse_dk_csv(MOCK_SHOWDOWN, contest_format=ContestFormat.SHOWDOWN)
    cases = (
        (ContestPreset.CLASSIC_CASH, classic, ContestFormat.CLASSIC, MAIN_CASH_CSV, NFLClassicOptimizer),
        (ContestPreset.CLASSIC_SMALL_GPP, classic, ContestFormat.CLASSIC, MAIN_SMALL_GPP_CSV, NFLClassicOptimizer),
        (ContestPreset.CLASSIC_LARGE_GPP, classic, ContestFormat.CLASSIC, MAIN_LARGE_GPP_CSV, NFLClassicOptimizer),
        (ContestPreset.SHOWDOWN_CASH, showdown, ContestFormat.SHOWDOWN, MAIN_SHOWDOWN_CASH_CSV, NFLShowdownOptimizer),
        (ContestPreset.SHOWDOWN_GPP, showdown, ContestFormat.SHOWDOWN, MAIN_SHOWDOWN_GPP_CSV, NFLShowdownOptimizer),
    )
    for preset, pool, fmt, expected, factory in cases:
        optimizer = factory()
        optimizer.load_from_dataframe(pool)
        apply_preset(optimizer, preset, jitter_seed=42)
        assert optimizer.player_groups == ()
        assert optimizer.no_same_team_rbs is False
        lineups = optimizer.generate_lineups()
        assert _upload_hash(lineups, fmt) == expected


def test_classic_ui_shows_player_groups_and_rb_toggle_off():
    at = app_test.AppTest.from_file(str(APP), default_timeout=90)
    at.session_state["contest_format"] = ContestFormat.CLASSIC.value
    at.session_state["contest_preset"] = ContestPreset.CLASSIC_CASH.value
    at.run(timeout=90)
    assert not at.exception
    labels = [box.label for box in at.checkbox]
    assert NO_SAME_TEAM_RBS_LABEL in labels
    toggle = next(box for box in at.checkbox if box.label == NO_SAME_TEAM_RBS_LABEL)
    assert toggle.value is False
    markdown = " ".join(str(item.value) for item in at.markdown)
    captions = " ".join(str(item.value) for item in at.caption)
    assert "Player Groups" in markdown or "Player Groups" in captions
