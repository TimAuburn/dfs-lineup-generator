"""Lineup-construction rules for the Large-Field GPP preset.

Projections are compared as CSV bytes from the pool frame captured before the
solver runs. Turning a rule off is compared with the lineup ids main produces
on the same fixture, seed, and lineup count.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.exporter import CLASSIC_UPLOAD_COLUMNS, lineups_to_dk_upload_csv
from src.lineup_rules import (
    OWNERSHIP_CAP_NOT_APPLIED,
    partial_ownership_message,
    QB_WINDOW_NOT_APPLIED,
    RULE_BRING_TOP,
    RULE_DST_SALARY,
    RULE_FAVORITE,
    RULE_OWN_WR1,
    RULE_PRIMARY,
    RULE_QB_WINDOW,
    ConstructionSettings,
    assess_lineup,
    construction_check_frame,
    construction_problem_messages,
    lineup_bring_back_is_wr1_or_rb1,
    lineup_includes_own_wr1,
    team_is_favorite,
    team_is_underdog,
)
from src.optimizer import (
    NFLClassicOptimizer,
    NFLShowdownOptimizer,
    optimize_preference_shares,
)
from src.portfolio import appearances_allowed, appearances_needed, team_stack_counts, normalize_stack_spec
from src.parser import parse_dk_csv
from src.presets import (
    ContestPreset,
    apply_preset,
    config_with_overrides,
    format_preset_summary,
    format_settings_comparison,
    get_preset_config,
)

MOCK_CSV = Path(__file__).parent / "mock_dk_salaries.csv"
MOCK_SHOWDOWN = Path(__file__).parent / "mock_dk_showdown.csv"

# main at e0724cf, Large-Field GPP, seed 42, lineup count 3 (the preset's
# stack-exposure cap stops the batch at 2). Slot order is the DraftKings roster.
# The second lineup is the same nine players as main; CeeDee Lamb moved from
# WR to FLEX and Jerry Jeudy filled the vacated WR slot.
MAIN_LARGE_IDS = [
    ["1001", "2005", "2006", "3007", "3015", "3003", "4001", "3009", "5002"],
    ["1003", "2001", "2006", "3011", "3007", "3015", "4005", "3002", "5003"],
]
MAIN_CASH_IDS = ["1001", "2001", "2003", "3012", "3013", "3009", "4004", "2002", "5006"]
MAIN_SHOWDOWN_IDS = ["91003", "92006", "95002", "93010", "91002", "92008"]


def _ids(lineups) -> list[list[str]]:
    return [list(map(str, lineup["ID"].tolist())) for lineup in lineups]


def _large(n: int = 3, **flags) -> tuple[NFLClassicOptimizer, list]:
    optimizer = NFLClassicOptimizer()
    optimizer.load_from_dataframe(parse_dk_csv(MOCK_CSV))
    apply_preset(optimizer, ContestPreset.CLASSIC_LARGE_GPP, jitter_seed=42)
    for name, value in flags.items():
        setattr(optimizer, name, value)
    optimizer.set_lineup_count(n)
    return optimizer, optimizer.generate_lineups()


def _quiet() -> NFLClassicOptimizer:
    optimizer = NFLClassicOptimizer()
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.position_jitter_sds = None
    optimizer.jitter_seed = 42
    return optimizer


def _row(pos, name, pid, team, salary, fppg, game) -> dict:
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
        "AvgPointsPerGame": fppg,
        "Projection": fppg,
    }


def _solve(rows, *, settings: ConstructionSettings, spreads=None, n: int = 1):
    frame = pd.DataFrame(rows)
    optimizer = _quiet()
    optimizer.load_from_dataframe(frame)
    optimizer.primary_stack = settings.primary_stack
    optimizer.primary_pass_catchers = settings.pass_catchers
    optimizer.primary_bring_backs = settings.bring_backs
    optimizer.primary_game_min = settings.game_min
    optimizer.primary_game_max = settings.game_max
    optimizer.primary_bring_back_wr1 = settings.bring_back_wr1
    optimizer.mini_stack = settings.mini_stack
    optimizer.mini_stack_count = settings.mini_count
    optimizer.rb_dst_favorite = settings.rb_dst_favorite
    optimizer.favorite_margin = settings.favorite_margin
    optimizer.ban_underdog_rbs = settings.ban_underdog_rbs
    optimizer.underdog_margin = settings.underdog_margin
    optimizer.ban_qb_favorite_window = settings.ban_qb_favorite_window
    optimizer.qb_favorite_low = settings.qb_favorite_low
    optimizer.qb_favorite_high = settings.qb_favorite_high
    optimizer.max_dst_salary = settings.max_dst_salary
    optimizer.exempt_favorite_dst_salary = settings.exempt_favorite_dst_salary
    optimizer.own_wr1 = settings.own_wr1
    optimizer.bring_back_top = settings.bring_back_top
    optimizer.set_vegas_spreads(spreads or {})
    optimizer.set_lineup_count(n)
    lineups = optimizer.generate_lineups()
    return optimizer, lineups, frame


def _game(away, home) -> str:
    return f"{away}@{home} 09/10/2025 01:00PM ET"


def test_large_gpp_defaults_turn_three_rules_on_and_the_underdog_rule_off():
    cfg = get_preset_config(ContestPreset.CLASSIC_LARGE_GPP)
    assert cfg.primary_stack is True
    assert cfg.primary_pass_catchers == 2
    assert cfg.primary_bring_backs == 1
    assert cfg.primary_game_min == 4
    assert cfg.primary_game_max == 5
    assert cfg.primary_bring_back_wr1 is False
    assert cfg.mini_stack is True
    assert cfg.mini_stack_count == 1
    assert cfg.rb_dst_favorite is True
    assert cfg.favorite_margin == 7
    assert cfg.ban_underdog_rbs is False
    assert cfg.underdog_margin == 7
    assert cfg.ban_qb_favorite_window is True
    assert cfg.qb_favorite_low == 7
    assert cfg.qb_favorite_high == 9.5
    assert cfg.max_dst_salary == 3_400
    assert cfg.exempt_favorite_dst_salary is True
    assert cfg.own_wr1_share == 0
    assert cfg.bring_back_top_share == 0
    rows = dict(format_preset_summary(cfg))
    assert "WR/TE" in rows["Primary stack"]
    assert "including DST" in rows["QB game players"]
    assert rows["Bring-back WR1"] == "No"
    assert rows["Secondary mini-stack"].startswith("At least 1")
    assert "at least 7" in rows["Favorite RB + DST"]
    assert rows["Underdog RB restriction"] == "Off"
    assert "7–9.5" in rows["QB favorite window"]
    assert rows["Max DST salary"] == "$3,400"
    assert rows["DST salary exemption"] == "On — favorite RB + DST"
    assert rows["QB's own WR1"] == "Off"
    assert rows["Bring-back WR1 or RB1"] == "Off"
    for preset in (
        ContestPreset.CLASSIC_CASH,
        ContestPreset.CLASSIC_SMALL_GPP,
        ContestPreset.SHOWDOWN_CASH,
        ContestPreset.SHOWDOWN_GPP,
    ):
        other = get_preset_config(preset)
        assert other.primary_stack is False
        assert other.mini_stack is False
        assert other.rb_dst_favorite is False
        assert other.ban_underdog_rbs is False
        assert other.ban_qb_favorite_window is False
        assert other.max_dst_salary is None
        assert other.exempt_favorite_dst_salary is False
        assert other.own_wr1_share == 0
        if other.format.value == "classic":
            assert dict(format_preset_summary(other))["DST salary exemption"] == "Off"
        assert other.bring_back_top_share == 0


def test_large_gpp_lineups_meet_rules_that_are_on_or_the_shortfall_is_named():
    optimizer, lineups = _large(3)
    assert lineups
    report = optimizer.last_construction_report
    assert report is not None
    # The fixture has no spreads, so a favorite DST cannot be chosen.
    assert RULE_FAVORITE in report.message
    assert "missing spread" in report.message
    assert report.applied.primary_stack is True
    assert report.applied.mini_stack is True
    assert report.applied.rb_dst_favorite is False
    pool = parse_dk_csv(MOCK_CSV)
    for lineup in lineups:
        scored = assess_lineup(lineup, report.applied, pool=pool, spreads={})
        assert scored.failures == ()
        assert scored.pass_catchers >= 2
        assert scored.bring_backs >= 1
        assert 4 <= scored.game_players <= 5
        assert scored.mini_stacks >= 1


@pytest.mark.parametrize(
    "flag",
    ["primary_stack", "mini_stack", "rb_dst_favorite", "ban_underdog_rbs"],
)
def test_each_toggle_off_matches_main_on_the_fixture(flag):
    """That rule's off position is main when the other new rules are off too."""
    flags = {
        "primary_stack": False,
        "mini_stack": False,
        "rb_dst_favorite": False,
        "ban_underdog_rbs": False,
    }
    assert flags[flag] is False
    _, lineups = _large(3, **flags)
    assert _ids(lineups) == MAIN_LARGE_IDS


def test_fixture_comparison_with_each_rule_isolated():
    """Side-by-side ids: main, each rule off, and that rule on by itself."""
    comparison = {"main": MAIN_LARGE_IDS}
    for flag in ("primary_stack", "mini_stack", "rb_dst_favorite", "ban_underdog_rbs"):
        off = {
            "primary_stack": False,
            "mini_stack": False,
            "rb_dst_favorite": False,
            "ban_underdog_rbs": False,
        }
        _, off_lineups = _large(3, **off)
        comparison[f"{flag} off"] = _ids(off_lineups)
        alone = dict(off)
        alone[flag] = True
        optimizer, on_lineups = _large(3, **alone)
        comparison[f"{flag} on"] = _ids(on_lineups)
        report = optimizer.last_construction_report
        message = "" if report is None else report.message
        if flag == "rb_dst_favorite":
            # No spread on the fixture, so the rule is named and not enforced.
            assert RULE_FAVORITE in message
            assert comparison[f"{flag} on"] == MAIN_LARGE_IDS
        elif flag == "ban_underdog_rbs":
            # No spread means nobody is excluded, so the lineups stay on main.
            assert comparison[f"{flag} on"] == MAIN_LARGE_IDS
            assert "Underdog" not in message
        else:
            pool = parse_dk_csv(MOCK_CSV)
            applied = report.applied if report is not None else optimizer.construction_settings()
            for lineup in on_lineups:
                assert assess_lineup(lineup, applied, pool=pool).failures == ()
    assert comparison["primary_stack off"] == MAIN_LARGE_IDS
    assert comparison["mini_stack off"] == MAIN_LARGE_IDS
    assert comparison["rb_dst_favorite off"] == MAIN_LARGE_IDS
    assert comparison["ban_underdog_rbs off"] == MAIN_LARGE_IDS
    # The mini-stack is the rule that moves this fixture off main's second lineup.
    assert comparison["mini_stack on"] != MAIN_LARGE_IDS


def test_projections_are_byte_identical_with_rules_on_and_off():
    on, on_lineups = _large(3)
    off, _ = _large(
        3,
        primary_stack=False,
        mini_stack=False,
        rb_dst_favorite=False,
        ban_underdog_rbs=False,
    )
    on_bytes = on.last_projected_frame.to_csv(index=False).encode("utf-8")
    off_bytes = off.last_projected_frame.to_csv(index=False).encode("utf-8")
    assert on_bytes == off_bytes
    assert on.last_projected_frame["Projection"].tolist() == off.last_projected_frame["Projection"].tolist()
    # The underdog filter removes runners from the solver only.
    banned, _ = _large(3, ban_underdog_rbs=True, underdog_margin=7)
    banned.set_vegas_spreads({"NYJ": 7, "SF": 6})
    # Spreads are applied at solve time; regenerate so the filter runs.
    banned.set_lineup_count(3)
    banned.generate_lineups()
    assert banned.last_projected_frame.to_csv(index=False).encode("utf-8") == off_bytes
    header = lineups_to_dk_upload_csv(on_lineups).splitlines()[0].split(",")
    assert header == CLASSIC_UPLOAD_COLUMNS


def test_cash_and_showdown_seed_42_match_main():
    classic = parse_dk_csv(MOCK_CSV)
    cash = NFLClassicOptimizer()
    cash.load_from_dataframe(classic)
    apply_preset(cash, ContestPreset.CLASSIC_CASH, jitter_seed=42)
    assert cash.primary_stack is False
    assert cash.mini_stack is False
    assert cash.rb_dst_favorite is False
    assert cash.ban_underdog_rbs is False
    assert _ids(cash.generate_lineups()) == [MAIN_CASH_IDS]

    showdown = NFLShowdownOptimizer()
    showdown.load_from_dataframe(parse_dk_csv(MOCK_SHOWDOWN))
    apply_preset(showdown, ContestPreset.SHOWDOWN_CASH, jitter_seed=42)
    assert _ids(showdown.generate_lineups()) == [MAIN_SHOWDOWN_IDS]


def test_spread_edges_for_favorite_and_underdog():
    assert team_is_favorite({"WAS": -7}, "WSH", 7) is True
    assert team_is_favorite({"WAS": -6}, "WSH", 7) is False
    assert team_is_favorite({"WAS": -8}, "WAS", 7) is True
    assert team_is_favorite({}, "WAS", 7) is False
    assert team_is_favorite({"WAS": None}, "WAS", 7) is False
    assert team_is_underdog({"JAC": 7}, "JAX", 7) is True
    assert team_is_underdog({"JAC": 6}, "JAX", 7) is False
    assert team_is_underdog({"JAC": 8}, "JAX", 7) is True
    assert team_is_underdog({}, "JAX", 7) is False
    assert team_is_underdog({"JAX": None}, "JAX", 7) is False


def _edge_pool() -> list[dict]:
    """One game of fillers plus three defenses whose spreads sit on the edges."""
    game = _game("DAL", "NYG")
    other = _game("BUF", "KC")
    phi = _game("PHI", "TB")
    return [
        _row("QB", "Dak Prescott", 1, "DAL", 5000, 20, game),
        _row("RB", "Tony Pollard", 2, "DAL", 4000, 5, game),
        _row("WR", "CeeDee Lamb", 3, "DAL", 4000, 12, game),
        _row("WR", "Brandin Cooks", 4, "DAL", 3000, 8, game),
        _row("WR", "WanDale Robinson", 5, "NYG", 3000, 7, game),
        _row("TE", "Jake Ferguson", 6, "DAL", 3000, 6, game),
        _row("RB", "James Cook", 10, "BUF", 5000, 12, other),
        _row("DST", "Bills", 11, "BUF", 3000, 15, other),
        _row("RB", "Isiah Pacheco", 12, "KC", 5000, 13, other),
        _row("DST", "Chiefs", 13, "KC", 3000, 40, other),
        _row("WR", "Xavier Worthy", 14, "KC", 3000, 4, other),
        _row("RB", "Saquon Barkley", 15, "PHI", 5000, 14, phi),
        _row("DST", "Eagles", 16, "PHI", 3000, 60, phi),
        _row("WR", "AJ Brown", 17, "PHI", 3000, 4, phi),
        _row("TE", "Dallas Goedert", 18, "PHI", 2500, 3, phi),
    ]


def test_favorite_dst_uses_exact_margin_and_rejects_one_point_inside_and_a_missing_spread():
    spreads = {"BUF": -7, "KC": -6}  # PHI is missing on purpose
    settings = ConstructionSettings(rb_dst_favorite=True, favorite_margin=7)
    optimizer, lineups, pool = _solve(_edge_pool(), settings=settings, spreads=spreads)
    assert len(lineups) == 1
    lineup = lineups[0]
    assert lineup.loc[lineup["Position"] == "DST", "Team"].iloc[0] == "BUF"
    assert "James Cook" in set(lineup["Name"])
    assert "Chiefs" not in set(lineup["Name"])
    assert "Eagles" not in set(lineup["Name"])
    scored = assess_lineup(lineup, settings, pool=pool, spreads=spreads)
    assert scored.failures == ()
    report = optimizer.last_construction_report
    assert report is None or RULE_FAVORITE not in report.message

    # One point inside, and a missing spread, are the only defenses here.
    inside = ConstructionSettings(rb_dst_favorite=True, favorite_margin=7)
    bare_rows = [row for row in _edge_pool() if row["TeamAbbrev"] != "BUF"]
    named, named_lineups, _ = _solve(bare_rows, settings=inside, spreads={"KC": -6})
    assert named_lineups
    assert named.last_construction_report is not None
    assert RULE_FAVORITE in named.last_construction_report.message
    assert "missing spread" in named.last_construction_report.message
    # The highest defense is still rostered. The rule was named, not dropped quietly.
    assert named_lineups[0].loc[named_lineups[0]["Position"] == "DST", "Team"].iloc[0] == "PHI"


def test_underdog_rb_excludes_the_exact_margin_and_keeps_one_point_inside_and_a_missing_spread():
    game = _game("DAL", "NYG")
    buf = _game("BUF", "KC")
    phi = _game("PHI", "TB")
    rows = [
        _row("QB", "Dak Prescott", 1, "DAL", 5000, 20, game),
        _row("WR", "CeeDee Lamb", 3, "DAL", 4000, 12, game),
        _row("WR", "Brandin Cooks", 4, "DAL", 3000, 8, game),
        _row("WR", "WanDale Robinson", 5, "NYG", 3000, 7, game),
        _row("TE", "Jake Ferguson", 6, "DAL", 3000, 6, game),
        _row("DST", "Cowboys", 7, "DAL", 3000, 8, game),
        _row("RB", "James Cook", 10, "BUF", 5000, 50, buf),  # spread +7, excluded
        _row("RB", "Isiah Pacheco", 12, "KC", 5000, 30, buf),  # spread +6, kept
        _row("WR", "Xavier Worthy", 14, "KC", 3000, 4, buf),
        _row("RB", "Saquon Barkley", 15, "PHI", 5000, 20, phi),  # spread missing, kept
        _row("WR", "AJ Brown", 17, "PHI", 3000, 4, phi),
        _row("DST", "Eagles", 16, "PHI", 2500, 1, phi),
    ]
    spreads = {"BUF": 7, "KC": 6}
    on = ConstructionSettings(ban_underdog_rbs=True, underdog_margin=7)
    optimizer, lineups, pool = _solve(rows, settings=on, spreads=spreads)
    names = set(lineups[0]["Name"])
    assert "James Cook" not in names
    assert "Isiah Pacheco" in names
    assert "Saquon Barkley" in names
    assert assess_lineup(lineups[0], on, pool=pool, spreads=spreads).failures == ()
    on_bytes = optimizer.last_projected_frame.to_csv(index=False).encode("utf-8")

    off = ConstructionSettings()
    plain, plain_lineups, _ = _solve(rows, settings=off, spreads=spreads)
    plain_names = set(plain_lineups[0]["Name"])
    assert "James Cook" in plain_names
    assert plain.last_projected_frame.to_csv(index=False).encode("utf-8") == on_bytes


def test_primary_stack_counts_dst_and_can_require_the_opposing_wr1():
    game = _game("KC", "BUF")
    other = _game("PHI", "DAL")
    rows = [
        _row("QB", "Patrick Mahomes", 1, "KC", 7000, 40, game),
        _row("WR", "Xavier Worthy", 2, "KC", 5000, 30, game),
        _row("TE", "Travis Kelce", 3, "KC", 5000, 30, game),
        _row("WR", "Rashee Rice", 4, "KC", 4500, 28, game),
        _row("RB", "James Cook", 5, "BUF", 5000, 35, game),
        _row("WR", "Khalil Shakir", 6, "BUF", 8000, 1, game),
        _row("DST", "Bills", 7, "BUF", 3000, 40, game),
        _row("RB", "Saquon Barkley", 8, "PHI", 4000, 4, other),
        _row("WR", "CeeDee Lamb", 9, "DAL", 4000, 4, other),
        _row("WR", "AJ Brown", 10, "PHI", 3500, 4, other),
        _row("WR", "DeVonta Smith", 11, "PHI", 3000, 3, other),
        _row("TE", "Dallas Goedert", 12, "PHI", 3000, 3, other),
        _row("DST", "Eagles", 13, "PHI", 2500, 1, other),
        _row("RB", "Tony Pollard", 14, "DAL", 3000, 2, other),
    ]
    capped = ConstructionSettings(
        primary_stack=True,
        pass_catchers=2,
        bring_backs=1,
        game_min=4,
        game_max=5,
    )
    _, lineups, pool = _solve(rows, settings=capped)
    scored = assess_lineup(lineups[0], capped, pool=pool)
    assert scored.failures == ()
    assert scored.game_players == 5
    assert lineups[0].loc[lineups[0]["Position"] == "DST", "Team"].iloc[0] == "BUF"
    # Bills DST is one of the five. A sixth Chiefs/Bills player does not fit.
    game_teams = {"KC", "BUF"}
    assert int(lineups[0]["Team"].isin(game_teams).sum()) == 5

    open_rule = ConstructionSettings()
    _, open_lineups, _ = _solve(rows, settings=open_rule)
    assert int(open_lineups[0]["Team"].isin(game_teams).sum()) >= 6

    wr1 = ConstructionSettings(
        primary_stack=True,
        pass_catchers=2,
        bring_backs=1,
        game_min=4,
        game_max=4,
        bring_back_wr1=True,
    )
    _, wr1_lineups, wr1_pool = _solve(rows, settings=wr1)
    bring = wr1_lineups[0][wr1_lineups[0]["Team"] == "BUF"]
    bring = bring[bring["Position"].isin(["RB", "WR", "TE"])]
    assert list(bring["Name"]) == ["Khalil Shakir"]
    assert assess_lineup(wr1_lineups[0], wr1, pool=wr1_pool).failures == ()


def test_wr1_is_the_highest_salary_not_the_highest_projection():
    other = _game("PHI", "DAL")
    rows = [
        _row("QB", "Patrick Mahomes", 1, "WAS", 6000, 30, _game("WSH", "NYG")),
        _row("WR", "Terry McLaurin", 2, "WAS", 5000, 20, _game("WSH", "NYG")),
        _row("TE", "Zach Ertz", 3, "WAS", 4000, 12, _game("WSH", "NYG")),
        _row("RB", "Brian Robinson", 4, "NYG", 4500, 40, _game("WSH", "NYG")),
        _row("WR", "Malik Nabers", 5, "NYG", 7000, 2, _game("WSH", "NYG")),
        _row("DST", "Giants", 6, "NYG", 3000, 5, _game("WSH", "NYG")),
        _row("RB", "Saquon Barkley", 7, "PHI", 4000, 6, other),
        _row("RB", "Tony Pollard", 8, "DAL", 3500, 5, other),
        _row("WR", "AJ Brown", 9, "PHI", 4000, 8, other),
        _row("WR", "CeeDee Lamb", 10, "DAL", 4000, 8, other),
        _row("WR", "DeVonta Smith", 11, "PHI", 3000, 4, other),
        _row("TE", "Dallas Goedert", 12, "PHI", 3000, 4, other),
        _row("DST", "Eagles", 13, "PHI", 2500, 3, other),
    ]
    # The team code on the player is WAS. The game text says WSH. Both are the same club.
    settings = ConstructionSettings(
        primary_stack=True,
        pass_catchers=2,
        bring_backs=1,
        game_min=4,
        game_max=4,
        bring_back_wr1=True,
    )
    _, lineups, pool = _solve(rows, settings=settings)
    assert "Malik Nabers" in set(lineups[0]["Name"])
    assert "Brian Robinson" not in set(lineups[0]["Name"])
    assert assess_lineup(lineups[0], settings, pool=pool).failures == ()


def test_mini_stack_is_two_offensive_players_outside_the_quarterback_game():
    qb_game = _game("KC", "BUF")
    pair = _game("PHI", "DAL")
    lone = _game("BAL", "CIN")
    rows = [
        _row("QB", "Patrick Mahomes", 1, "KC", 6000, 30, qb_game),
        _row("WR", "Xavier Worthy", 2, "KC", 4000, 15, qb_game),
        _row("TE", "Travis Kelce", 3, "KC", 4000, 14, qb_game),
        _row("RB", "James Cook", 4, "BUF", 4000, 12, qb_game),
        _row("DST", "Bills", 5, "BUF", 2500, 4, qb_game),
        _row("RB", "Saquon Barkley", 6, "PHI", 5000, 10, pair),
        _row("WR", "CeeDee Lamb", 7, "DAL", 5000, 10, pair),
        _row("RB", "Derrick Henry", 8, "BAL", 5500, 18, lone),
        _row("DST", "Ravens", 9, "BAL", 3000, 16, lone),
        _row("WR", "AJ Brown", 10, "PHI", 3500, 6, pair),
        _row("WR", "DeVonta Smith", 11, "PHI", 3000, 5, pair),
        _row("TE", "Mark Andrews", 12, "BAL", 3000, 5, lone),
        _row("WR", "Zay Flowers", 13, "BAL", 3000, 4, lone),
        _row("DST", "Eagles", 14, "PHI", 2200, 2, pair),
    ]
    forced = ConstructionSettings(mini_stack=True, mini_count=1)
    _, lineups, pool = _solve(rows, settings=forced)
    scored = assess_lineup(lineups[0], forced, pool=pool)
    assert scored.failures == ()
    assert scored.mini_stacks >= 1
    # Henry plus the Ravens defense is not the stack. Some other game has two offensive players.
    outside = lineups[0][~lineups[0]["Team"].isin(["KC", "BUF"])]
    offensive = outside[outside["Position"].isin(["QB", "RB", "WR", "TE"])]
    assert offensive.groupby("Team").size().max() >= 1

    hand = pd.DataFrame(
        [
            _row("QB", "Patrick Mahomes", 1, "KC", 1, 1, qb_game),
            _row("RB", "Derrick Henry", 8, "BAL", 1, 1, lone),
            _row("DST", "Ravens", 9, "BAL", 1, 1, lone),
        ]
    )
    missed = assess_lineup(hand, forced, pool=pd.DataFrame(rows))
    assert missed.mini_stacks == 0
    assert missed.failures


def test_impossible_game_max_is_named_and_lineups_are_still_built():
    messages = construction_problem_messages(
        ConstructionSettings(
            primary_stack=True,
            pass_catchers=2,
            bring_backs=1,
            game_min=4,
            game_max=3,
        )
    )
    assert messages
    assert RULE_PRIMARY in messages[0]
    assert "max is 3" in messages[0]
    assert "need 4" in messages[0]

    game = _game("KC", "BUF")
    other = _game("PHI", "DAL")
    rows = [
        _row("QB", "Patrick Mahomes", 1, "KC", 6000, 30, game),
        _row("WR", "Xavier Worthy", 2, "KC", 4000, 12, game),
        _row("TE", "Travis Kelce", 3, "KC", 4000, 11, game),
        _row("RB", "James Cook", 4, "BUF", 4000, 10, game),
        _row("DST", "Bills", 5, "BUF", 2500, 4, game),
        _row("RB", "Saquon Barkley", 6, "PHI", 4000, 8, other),
        _row("RB", "Tony Pollard", 7, "DAL", 3000, 5, other),
        _row("WR", "AJ Brown", 8, "PHI", 3500, 7, other),
        _row("WR", "CeeDee Lamb", 9, "DAL", 3500, 7, other),
        _row("WR", "DeVonta Smith", 10, "PHI", 3000, 4, other),
        _row("TE", "Dallas Goedert", 11, "PHI", 2800, 4, other),
        _row("DST", "Eagles", 12, "PHI", 2200, 3, other),
    ]
    settings = ConstructionSettings(
        primary_stack=True, pass_catchers=2, bring_backs=1, game_min=4, game_max=3
    )
    optimizer, lineups, _ = _solve(rows, settings=settings)
    assert len(lineups) == 1
    assert optimizer.last_construction_report is not None
    assert "need 4" in optimizer.last_construction_report.message
    plain, plain_lineups, _ = _solve(rows, settings=ConstructionSettings())
    assert _ids(lineups) == _ids(plain_lineups)
    assert plain.last_projected_frame.to_csv(index=False).encode("utf-8") == (
        optimizer.last_projected_frame.to_csv(index=False).encode("utf-8")
    )


def test_a_primary_stack_the_pool_cannot_afford_is_named_instead_of_returning_nothing():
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
    settings = ConstructionSettings(
        primary_stack=True, pass_catchers=2, bring_backs=1, game_min=4, game_max=5
    )
    optimizer, lineups, _ = _solve(rows, settings=settings)
    assert len(lineups) == 1
    assert "Patrick Mahomes" not in set(lineups[0]["Name"])
    assert optimizer.last_construction_report is not None
    assert RULE_PRIMARY in optimizer.last_construction_report.message


def _classic_pool(*rows) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _message(optimizer) -> str:
    report = optimizer.last_construction_report
    return "" if report is None else report.message


def test_ownership_cap_names_missing_data_and_leaves_lineups_unchanged():
    frame = parse_dk_csv(MOCK_CSV)
    off = _quiet()
    off.load_from_dataframe(frame)
    off.max_cumulative_ownership = None
    off.set_lineup_count(1)
    plain = off.generate_lineups()

    missing = _quiet()
    missing.load_from_dataframe(frame)
    missing.max_cumulative_ownership = 1.25
    missing.set_lineup_count(1)
    capped = missing.generate_lineups()
    assert _ids(capped) == _ids(plain)
    assert OWNERSHIP_CAP_NOT_APPLIED in _message(missing)
    assert "partial ownership data" not in _message(missing)

    complete = frame.copy()
    complete["Ownership"] = 0.01
    complete_opt = _quiet()
    complete_opt.load_from_dataframe(complete)
    complete_opt.max_cumulative_ownership = 1.25
    complete_opt.set_lineup_count(1)
    complete_opt.generate_lineups()
    assert OWNERSHIP_CAP_NOT_APPLIED not in _message(complete_opt)


def test_complete_ownership_still_applies_the_cap():
    """A full ownership column keeps the cap, and a tight cap changes the lineup."""
    game = _game("KC", "BUF")
    other = _game("PHI", "DAL")
    rows = [
        _row("QB", "Patrick Mahomes", 1, "KC", 7000, 40, game),
        _row("QB", "Josh Allen", 2, "BUF", 6000, 10, game),
        _row("RB", "Isiah Pacheco", 3, "KC", 5000, 12, game),
        _row("RB", "James Cook", 4, "BUF", 5000, 12, game),
        _row("WR", "Xavier Worthy", 5, "KC", 4000, 10, game),
        _row("WR", "Rashee Rice", 6, "KC", 4000, 10, game),
        _row("WR", "Khalil Shakir", 7, "BUF", 4000, 10, game),
        _row("TE", "Travis Kelce", 8, "KC", 4000, 10, game),
        _row("WR", "AJ Brown", 9, "PHI", 4000, 8, other),
        _row("RB", "Saquon Barkley", 10, "PHI", 5000, 8, other),
        _row("DST", "Eagles", 11, "PHI", 3000, 6, other),
    ]
    frame = _classic_pool(*rows)
    frame["Ownership"] = 0.01
    frame.loc[frame["Name"] == "Patrick Mahomes", "Ownership"] = 0.9

    def _run(cap):
        optimizer = _quiet()
        optimizer.load_from_dataframe(frame)
        optimizer.max_cumulative_ownership = cap
        optimizer.set_lineup_count(1)
        return optimizer, optimizer.generate_lineups()

    open_opt, open_lineups = _run(None)
    tight_opt, tight_lineups = _run(0.5)
    assert "Patrick Mahomes" in set(open_lineups[0]["Name"])
    assert "Patrick Mahomes" not in set(tight_lineups[0]["Name"])
    assert OWNERSHIP_CAP_NOT_APPLIED not in _message(tight_opt)
    assert "partial ownership data" not in _message(tight_opt)
    assert OWNERSHIP_CAP_NOT_APPLIED not in _message(open_opt)


def _legacy_ownership_cap(self, pydfs_optimizer) -> None:
    """c56daa7: apply the cap whenever anyone has ownership, and say nothing."""
    self._ownership_cap_note = None
    if self.max_cumulative_ownership is None:
        return
    pool = list(pydfs_optimizer.player_pool.filtered_players)
    owned = [player for player in pool if player.projected_ownership is not None]
    if not owned:
        return
    avg_cap = float(self.max_cumulative_ownership) / float(len(self.roster_slots))
    pydfs_optimizer.set_projected_ownership(max_projected_ownership=avg_cap)


def _solve_ownership(frame, cap, *, legacy: bool = False):
    optimizer = _quiet()
    optimizer.load_from_dataframe(frame)
    optimizer.max_cumulative_ownership = cap
    optimizer.set_lineup_count(1)
    if legacy:
        optimizer._apply_ownership_cap = _legacy_ownership_cap.__get__(
            optimizer, type(optimizer)
        )
    return optimizer, optimizer.generate_lineups()


def test_partial_ownership_applies_the_cap_and_names_the_count():
    """Players with a number are capped. Players without one are not.

    The lineup ids match the c56daa7 apply path. Only the warning is new.
    """
    game = _game("KC", "BUF")
    other = _game("PHI", "DAL")
    rows = [
        _row("QB", "Patrick Mahomes", 1, "KC", 7000, 40, game),
        _row("QB", "Josh Allen", 2, "BUF", 6000, 18, game),
        _row("RB", "Isiah Pacheco", 3, "KC", 5000, 12, game),
        _row("RB", "James Cook", 4, "BUF", 5000, 12, game),
        _row("WR", "Xavier Worthy", 5, "KC", 4000, 10, game),
        _row("WR", "Rashee Rice", 6, "KC", 4000, 10, game),
        _row("WR", "Khalil Shakir", 7, "BUF", 4000, 10, game),
        _row("TE", "Travis Kelce", 8, "KC", 4000, 10, game),
        _row("WR", "AJ Brown", 9, "PHI", 4000, 8, other),
        _row("RB", "Saquon Barkley", 10, "PHI", 5000, 8, other),
        _row("DST", "Eagles", 11, "PHI", 3000, 6, other),
    ]
    frame = _classic_pool(*rows)
    # One owned player. Everyone else is missing, so coverage is under 90%.
    frame["Ownership"] = pd.NA
    frame.loc[frame["Name"] == "Patrick Mahomes", "Ownership"] = 0.8

    open_opt, open_lineups = _solve_ownership(frame, None)
    current, current_lineups = _solve_ownership(frame, 0.5)
    legacy, legacy_lineups = _solve_ownership(frame, 0.5, legacy=True)

    assert "Patrick Mahomes" in set(open_lineups[0]["Name"])
    assert "Patrick Mahomes" not in set(current_lineups[0]["Name"])
    assert "Josh Allen" in set(current_lineups[0]["Name"])
    assert _ids(current_lineups) == _ids(legacy_lineups)
    assert _message(legacy) == ""
    text = _message(current)
    assert text == partial_ownership_message(1, len(frame))
    assert text == "Ownership cap applied to 1 of 11 players (partial ownership data)"
    assert OWNERSHIP_CAP_NOT_APPLIED not in text
    assert _message(open_opt) == ""


def _window_slate():
    """Ten games. Three quarterbacks sit in the 7–9.5 window; one of them is locked."""
    rows = []
    spreads = {}
    pairs = [
        ("KC", "BUF", -8.0),
        ("PHI", "DAL", -7.0),
        ("BAL", "CIN", -9.5),
        ("DET", "GB", -6.5),
        ("SF", "SEA", -10.0),
        ("MIA", "IND", 3.0),
        ("TB", "ATL", 0.0),
        ("LAC", "DEN", -3.0),
        ("MIN", "CHI", None),
        ("NYJ", "NE", -1.0),
    ]
    for index, (away, home, spread) in enumerate(pairs, start=1):
        game = _game(away, home)
        rows.append(_row("QB", f"QB {away}", 1000 + index, away, 6000, 30 - index, game))
        rows.append(_row("RB", f"RB {away}", 2000 + index, away, 5000, 12, game))
        rows.append(_row("RB", f"RB {home}", 2100 + index, home, 4500, 10, game))
        rows.append(_row("WR", f"WR {away}", 3000 + index, away, 4000, 9, game))
        rows.append(_row("WR", f"WR {home}", 3100 + index, home, 3800, 8, game))
        rows.append(_row("TE", f"TE {away}", 4000 + index, away, 3000, 6, game))
        rows.append(_row("DST", f"DST {home}", 5000 + index, home, 2500, 5, game))
        if spread is not None:
            spreads[away] = spread
            spreads[home] = -spread
    return rows, spreads


def test_qb_favorite_window_drops_unlocked_qbs_and_keeps_a_locked_one():
    rows, spreads = _window_slate()
    settings = ConstructionSettings(
        ban_qb_favorite_window=True, qb_favorite_low=7.0, qb_favorite_high=9.5
    )
    optimizer, lineups, pool = _solve(rows, settings=settings, spreads=spreads, n=4)
    assert len(lineups) == 4
    window_teams = {"KC", "PHI", "BAL"}
    for lineup in lineups:
        quarterbacks = lineup[lineup["Position"] == "QB"]
        for _, quarterback in quarterbacks.iterrows():
            if str(quarterback["Team"]) in window_teams:
                assert str(quarterback["ID"]) in optimizer.locked_player_ids
    # Lock the 8-point favorite. He is the best quarterback, so he is used.
    locked = _quiet()
    locked.load_from_dataframe(pd.DataFrame(rows))
    locked.ban_qb_favorite_window = True
    locked.set_locked_players({"1001"})
    locked.set_vegas_spreads(spreads)
    locked.set_lineup_count(1)
    locked_lineup = locked.generate_lineups()[0]
    assert "QB KC" in set(locked_lineup["Name"])
    assert assess_lineup(
        locked_lineup,
        settings,
        pool=pool,
        spreads=spreads,
        locked_ids={"1001"},
    ).failures == ()


def test_qb_favorite_window_with_no_spreads_is_named_and_lineups_match():
    rows, _spreads = _window_slate()
    on = ConstructionSettings(ban_qb_favorite_window=True)
    off = ConstructionSettings()
    optimizer, lineups, _ = _solve(rows, settings=on, spreads={}, n=2)
    plain, plain_lineups, _ = _solve(rows, settings=off, spreads={}, n=2)
    assert _ids(lineups) == _ids(plain_lineups)
    assert QB_WINDOW_NOT_APPLIED in _message(optimizer)
    assert RULE_QB_WINDOW not in _message(plain)


def test_dst_salary_cap_keeps_only_the_favorite_pairing_and_locks():
    game = _game("KC", "BUF")
    other = _game("PHI", "DAL")
    rows = [
        _row("QB", "Patrick Mahomes", 1, "KC", 6000, 20, game),
        _row("RB", "Isiah Pacheco", 2, "KC", 5000, 15, game),
        _row("WR", "Xavier Worthy", 3, "KC", 4000, 10, game),
        _row("WR", "Rashee Rice", 4, "KC", 3500, 9, game),
        _row("TE", "Travis Kelce", 5, "KC", 4000, 8, game),
        _row("WR", "Khalil Shakir", 6, "BUF", 3000, 6, game),
        _row("RB", "James Cook", 7, "BUF", 4000, 8, game),
        # Over the cap, and the only favorite DST. Legal only with the Chiefs RB.
        _row("DST", "Chiefs", 8, "KC", 4000, 20, game),
        # Over the cap and not a favorite. Must stay out.
        _row("DST", "Bills", 9, "BUF", 4500, 30, game),
        _row("RB", "Saquon Barkley", 10, "PHI", 5000, 10, other),
        _row("WR", "AJ Brown", 11, "PHI", 4000, 8, other),
        _row("WR", "CeeDee Lamb", 12, "DAL", 4000, 8, other),
        _row("TE", "Dallas Goedert", 13, "DAL", 3000, 5, other),
        # Under the cap, but not favored, so the favorite rule bans it.
        _row("DST", "Eagles", 14, "PHI", 3000, 4, other),
    ]
    spreads = {"KC": -10, "BUF": 10, "PHI": 3, "DAL": -3}
    settings = ConstructionSettings(
        rb_dst_favorite=True,
        favorite_margin=7,
        max_dst_salary=3400,
    )
    optimizer, lineups, pool = _solve(rows, settings=settings, spreads=spreads)
    assert lineups
    dst = lineups[0][lineups[0]["Position"] == "DST"].iloc[0]
    assert dst["Team"] == "KC"
    assert int(dst["Salary"]) > 3400
    assert "Isiah Pacheco" in set(lineups[0]["Name"])
    assert "Bills" not in set(lineups[0]["Name"])
    assert assess_lineup(
        lineups[0], settings, pool=pool, spreads=spreads
    ).failures == ()

    # Favorite rule off: the expensive DST is removed, and the cheap one is used.
    plain = ConstructionSettings(max_dst_salary=3400)
    _, cheap, _ = _solve(rows, settings=plain, spreads=spreads)
    cheap_dst = cheap[0][cheap[0]["Position"] == "DST"].iloc[0]
    assert int(cheap_dst["Salary"]) <= 3400
    assert cheap_dst["Team"] != "KC"

    # A locked expensive DST still appears.
    locked = _quiet()
    locked.load_from_dataframe(pd.DataFrame(rows))
    locked.max_dst_salary = 3400
    locked.set_locked_players({"9"})
    locked.set_vegas_spreads(spreads)
    locked.set_lineup_count(1)
    locked_lineup = locked.generate_lineups()[0]
    assert "9" in set(locked_lineup["ID"].astype(str))
    assert "BUF" in set(locked_lineup.loc[locked_lineup["Position"] == "DST", "Team"])


def test_dst_salary_cap_is_dropped_when_it_would_empty_the_pool():
    game = _game("KC", "BUF")
    other = _game("PHI", "DAL")
    rows = [
        _row("QB", "Patrick Mahomes", 1, "KC", 6000, 20, game),
        _row("RB", "Isiah Pacheco", 2, "KC", 5000, 12, game),
        _row("RB", "James Cook", 3, "BUF", 5000, 12, game),
        _row("WR", "Xavier Worthy", 4, "KC", 4000, 10, game),
        _row("WR", "Rashee Rice", 5, "KC", 3500, 9, game),
        _row("WR", "Khalil Shakir", 6, "BUF", 3000, 8, game),
        _row("TE", "Travis Kelce", 7, "KC", 3000, 7, game),
        _row("WR", "AJ Brown", 8, "PHI", 4000, 8, other),
        _row("DST", "Chiefs", 9, "KC", 4000, 12, game),
        _row("DST", "Eagles", 10, "PHI", 3800, 8, other),
    ]
    settings = ConstructionSettings(max_dst_salary=3400)
    optimizer, lineups, _ = _solve(rows, settings=settings, spreads={})
    assert len(lineups) == 1
    assert RULE_DST_SALARY in _message(optimizer)
    assert "not applied" in _message(optimizer)
    # The cap was dropped, so a DST over $3,400 can still be rostered.
    assert int(lineups[0].loc[lineups[0]["Position"] == "DST", "Salary"].iloc[0]) > 3400


def _sea_cap_slate():
    """A $3,700 Seahawks DST favored by 7, plus a Chiefs DST under $3,500."""
    game = _game("SEA", "ARI")
    other = _game("KC", "BUF")
    rows = [
        _row("QB", "Sam Darnold", 1, "SEA", 6000, 22, game),
        _row("RB", "Kenneth Walker", 2, "SEA", 6400, 16, game),
        _row("WR", "Jaxon Smith-Njigba", 3, "SEA", 7000, 18, game),
        _row("WR", "Cooper Kupp", 4, "SEA", 4500, 10, game),
        _row("TE", "AJ Barner", 5, "SEA", 3500, 8, game),
        _row("WR", "Marvin Harrison", 6, "ARI", 5500, 12, game),
        _row("RB", "James Conner", 7, "ARI", 5000, 9, game),
        _row("DST", "Seahawks", 8, "SEA", 3700, 20, game),
        _row("QB", "Patrick Mahomes", 9, "KC", 7000, 24, other),
        _row("RB", "Isiah Pacheco", 10, "KC", 5600, 12, other),
        _row("WR", "Xavier Worthy", 11, "KC", 5000, 11, other),
        _row("WR", "Rashee Rice", 12, "KC", 4800, 10, other),
        _row("TE", "Travis Kelce", 13, "KC", 4500, 9, other),
        _row("RB", "James Cook", 14, "BUF", 6000, 14, other),
        _row("WR", "Khalil Shakir", 15, "BUF", 4000, 8, other),
        _row("DST", "Chiefs", 16, "KC", 2800, 6, other),
    ]
    spreads = {"SEA": -7, "ARI": 7, "KC": -3, "BUF": 3}
    return rows, spreads


def _dst_report(lineups, settings, pool, spreads, locked_ids=None) -> str:
    scored = assess_lineup(
        lineups[0], settings, pool=pool, spreads=spreads, locked_ids=locked_ids
    )
    frame = construction_check_frame(lineups, settings, pool=pool, spreads=spreads)
    return f"{scored.dst_salary_text} | {frame['DST salary'].iloc[0]}"


def test_favorite_exemption_allows_the_over_cap_rb_dst_and_marks_it_exempt():
    rows, spreads = _sea_cap_slate()
    settings = ConstructionSettings(
        rb_dst_favorite=True,
        favorite_margin=7,
        max_dst_salary=3500,
        exempt_favorite_dst_salary=True,
    )
    optimizer, lineups, pool = _solve(rows, settings=settings, spreads=spreads)
    assert lineups
    dst = lineups[0][lineups[0]["Position"] == "DST"].iloc[0]
    assert dst["Team"] == "SEA"
    assert int(dst["Salary"]) == 3700
    assert "Kenneth Walker" in set(lineups[0]["Name"])
    assert "Chiefs" not in set(lineups[0]["Name"])
    report = _dst_report(lineups, settings, pool, spreads)
    assert "SEA exempt" in report
    assert assess_lineup(
        lineups[0], settings, pool=pool, spreads=spreads
    ).failures == ()
    assert optimizer.last_construction_report is None or (
        "exempt" not in optimizer.last_construction_report.message
    )


def test_strict_dst_cap_rejects_an_unlocked_favorite_pairing_and_omits_exempt():
    rows, spreads = _sea_cap_slate()
    settings = ConstructionSettings(
        rb_dst_favorite=True,
        favorite_margin=7,
        max_dst_salary=3500,
        exempt_favorite_dst_salary=False,
    )
    optimizer, lineups, pool = _solve(rows, settings=settings, spreads=spreads)
    assert lineups
    dst = lineups[0][lineups[0]["Position"] == "DST"].iloc[0]
    assert dst["Team"] != "SEA"
    assert int(dst["Salary"]) <= 3500
    assert "Seahawks" not in set(lineups[0]["Name"])
    applied = optimizer.construction_settings()
    if optimizer.last_construction_report is not None:
        applied = optimizer.last_construction_report.applied
    report = _dst_report(lineups, applied, pool, spreads)
    assert "exempt" not in report
    assert "exempt" not in _message(optimizer)

    # A lock still keeps the expensive favorite. The report does not call it exempt.
    locked = _quiet()
    locked.load_from_dataframe(pd.DataFrame(rows))
    locked.rb_dst_favorite = True
    locked.favorite_margin = 7
    locked.max_dst_salary = 3500
    locked.exempt_favorite_dst_salary = False
    locked.set_locked_players({"8"})
    locked.set_vegas_spreads(spreads)
    locked.set_lineup_count(1)
    locked_lineup = locked.generate_lineups()[0]
    assert "8" in set(locked_lineup["ID"].astype(str))
    assert "SEA" in set(locked_lineup.loc[locked_lineup["Position"] == "DST", "Team"])
    scored = assess_lineup(
        locked_lineup,
        locked.construction_settings(),
        pool=locked.last_projected_frame,
        spreads=spreads,
        locked_ids={"8"},
    )
    assert scored.failures == ()
    assert scored.dst_salary_text == "SEA"
    assert "exempt" not in scored.dst_salary_text


def test_strict_dst_cap_is_dropped_when_the_only_dst_is_an_over_cap_favorite():
    rows, spreads = _sea_cap_slate()
    only_sea = [row for row in rows if row["TeamAbbrev"] != "KC" or row["Position"] != "DST"]
    settings = ConstructionSettings(
        rb_dst_favorite=True,
        favorite_margin=7,
        max_dst_salary=3500,
        exempt_favorite_dst_salary=False,
    )
    optimizer, lineups, pool = _solve(only_sea, settings=settings, spreads=spreads)
    assert len(lineups) == 1
    assert RULE_DST_SALARY in _message(optimizer)
    assert "No DST is at or under $3,500, so the cap was not applied." in _message(optimizer)
    assert "exempt" not in _message(optimizer)
    applied = optimizer.last_construction_report.applied
    assert applied.max_dst_salary is None
    report = _dst_report(lineups, applied, pool, spreads)
    assert report.startswith("Off")
    assert "exempt" not in report


def _compared(preset, actual):
    return {
        setting: (default, value)
        for setting, default, value in format_settings_comparison(preset, actual)
    }


def test_settings_table_shows_the_dst_salary_exemption_when_active_or_changed():
    large = get_preset_config(ContestPreset.CLASSIC_LARGE_GPP)
    same = config_with_overrides(
        large, lineup_count=large.default_lineup_count, overrides={}
    )
    assert _compared(large, same)["DST salary exemption"] == (
        "On — favorite RB + DST",
        "On — favorite RB + DST",
    )
    strict = config_with_overrides(
        large,
        lineup_count=large.default_lineup_count,
        overrides={"exempt_favorite_dst_salary": False},
    )
    assert _compared(large, strict)["DST salary exemption"] == (
        "On — favorite RB + DST",
        "Off",
    )
    assert _compared(large, strict)["Max DST salary"] == ("$3,400", "$3,400")
    cleared = config_with_overrides(
        large,
        lineup_count=large.default_lineup_count,
        overrides={"max_dst_salary": None},
    )
    assert _compared(large, cleared)["DST salary exemption"] == (
        "On — favorite RB + DST",
        "Off",
    )
    assert _compared(large, cleared)["Max DST salary"] == ("$3,400", "Off")

    cash = get_preset_config(ContestPreset.CLASSIC_CASH)
    assert dict(format_preset_summary(cash))["DST salary exemption"] == "Off"
    opted_in = config_with_overrides(
        cash,
        lineup_count=1,
        overrides={"max_dst_salary": 3500, "exempt_favorite_dst_salary": True},
    )
    assert _compared(cash, opted_in)["DST salary exemption"] == (
        "Off",
        "On — favorite RB + DST",
    )


def test_apply_preset_copies_the_dst_salary_exemption():
    large = NFLClassicOptimizer()
    apply_preset(large, ContestPreset.CLASSIC_LARGE_GPP, jitter_seed=42)
    assert large.exempt_favorite_dst_salary is True
    assert large.max_dst_salary == 3400
    for preset in (
        ContestPreset.CLASSIC_CASH,
        ContestPreset.CLASSIC_SMALL_GPP,
    ):
        optimizer = NFLClassicOptimizer()
        apply_preset(optimizer, preset, jitter_seed=42)
        assert optimizer.exempt_favorite_dst_salary is False
        assert optimizer.max_dst_salary is None


EXEMPT_LABEL = "Exempt RB + DST favorite pairings from Max DST salary"


def _exempt_box(app):
    return next(item for item in app.checkbox if item.label == EXEMPT_LABEL)


def _widget_disabled(widget) -> bool:
    if hasattr(widget, "disabled"):
        return bool(widget.disabled)
    proto = widget.proto
    return bool(getattr(proto, "disabled", False))


def _sidebar_labels(app) -> list[str]:
    """Widget labels in sidebar document order."""
    labels: list[str] = []

    def walk(node) -> None:
        label = getattr(node, "label", None)
        if isinstance(label, str) and label:
            labels.append(label)
        children = getattr(node, "children", None)
        if isinstance(children, dict):
            for key in sorted(children):
                walk(children[key])

    walk(app.sidebar)
    return labels


def _salary_input(app):
    return next(item for item in app.number_input if item.label == "Max DST salary")


def _settings_frame(app) -> pd.DataFrame:
    for frame in app.dataframe:
        value = getattr(frame, "value", None)
        if isinstance(value, pd.DataFrame) and "Setting" in getattr(value, "columns", []):
            return value
    raise AssertionError("settings comparison table was not rendered")


def _preset_select(app):
    return next(item for item in app.selectbox if item.label == "Contest Preset")


def test_sidebar_exemption_follows_the_preset_and_the_salary_cap():
    """Large-Field GPP starts checked. A blank cap disables the box. Presets keep their own value."""
    from unittest.mock import patch

    app_test = pytest.importorskip("streamlit.testing.v1")
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    with patch("src.weather.fetch_slate_weather", return_value={}), patch(
        "src.vegas_cache.fetch_vegas_lines", return_value={}
    ):
        app = app_test.AppTest.from_file(str(app_path), default_timeout=120)
        app.session_state["contest_format"] = "classic"
        app.session_state["contest_preset"] = ContestPreset.CLASSIC_LARGE_GPP.value
        app.run()
        assert not app.exception, app.exception

        box = _exempt_box(app)
        salary = _salary_input(app)
        assert box.value is True
        assert _widget_disabled(box) is False
        assert int(salary.value) == 3400
        table = _settings_frame(app).set_index("Setting")
        assert table.loc["DST salary exemption", "Preset default"] == "On — favorite RB + DST"
        assert table.loc["DST salary exemption", "Actual"] == "On — favorite RB + DST"

        # The checkbox is the sidebar control directly under Max DST salary.
        labels = _sidebar_labels(app)
        salary_at = labels.index("Max DST salary")
        assert labels[salary_at + 1] == EXEMPT_LABEL

        box.set_value(False).run()
        assert not app.exception, app.exception
        assert _exempt_box(app).value is False
        table = _settings_frame(app).set_index("Setting")
        assert table.loc["DST salary exemption", "Actual"] == "Off"
        assert table.loc["Max DST salary", "Actual"] == "$3,400"
        assert any(
            "DST salary exemption" in str(getattr(item, "value", ""))
            for item in app.info
        )

        # Each preset keeps its own cap and checkbox. Cash starts with the cap blank.
        _exempt_box(app).set_value(True).run()
        _preset_select(app).set_value(ContestPreset.CLASSIC_CASH.value).run()
        assert not app.exception, app.exception
        cash_box = _exempt_box(app)
        assert cash_box.value is False
        assert _widget_disabled(cash_box) is True
        assert _salary_input(app).value is None
        cash_table = _settings_frame(app).set_index("Setting")
        assert cash_table.loc["DST salary exemption", "Preset default"] == "Off"
        assert cash_table.loc["DST salary exemption", "Actual"] == "Off"
        assert cash_table.loc["Max DST salary", "Actual"] == "Off"

        # A salary on this preset enables the box and leaves it unchecked.
        _salary_input(app).set_value(3500).run()
        assert not app.exception, app.exception
        cash_ready = _exempt_box(app)
        assert int(_salary_input(app).value) == 3500
        assert _widget_disabled(cash_ready) is False
        assert cash_ready.value is False
        cash_table = _settings_frame(app).set_index("Setting")
        assert cash_table.loc["DST salary exemption", "Actual"] == "Off"
        assert cash_table.loc["Max DST salary", "Actual"] == "$3,500"

        _preset_select(app).set_value(ContestPreset.CLASSIC_SMALL_GPP.value).run()
        assert not app.exception, app.exception
        small_box = _exempt_box(app)
        assert small_box.value is False
        assert _widget_disabled(small_box) is True
        assert _salary_input(app).value is None

        _preset_select(app).set_value(ContestPreset.CLASSIC_LARGE_GPP.value).run()
        assert not app.exception, app.exception
        restored = _exempt_box(app)
        assert int(_salary_input(app).value) == 3400
        assert _widget_disabled(restored) is False
        assert restored.value is True
        table = _settings_frame(app).set_index("Setting")
        assert table.loc["DST salary exemption", "Actual"] == "On — favorite RB + DST"
        assert table.loc["Max DST salary", "Actual"] == "$3,400"

        # Cash still has the salary typed above, and its checkbox is still off.
        _preset_select(app).set_value(ContestPreset.CLASSIC_CASH.value).run()
        assert not app.exception, app.exception
        cash_again = _exempt_box(app)
        assert int(_salary_input(app).value) == 3500
        assert _widget_disabled(cash_again) is False
        assert cash_again.value is False


def _share_slate():
    """Six games. Each quarterback's WR1 is expensive and low-scoring."""
    rows = []
    pairs = [
        ("KC", "BUF"),
        ("PHI", "DAL"),
        ("BAL", "CIN"),
        ("DET", "GB"),
        ("SF", "SEA"),
        ("MIA", "IND"),
    ]
    for index, (away, home) in enumerate(pairs, start=1):
        game = _game(away, home)
        rows.append(_row("QB", f"QB {away}", 1000 + index, away, 6000, 25 - index, game))
        rows.append(_row("RB", f"RB1 {away}", 2000 + index, away, 8000, 4, game))
        rows.append(_row("RB", f"RB {away}", 2100 + index, away, 4500, 14, game))
        rows.append(_row("RB", f"RB {home}", 2200 + index, home, 4200, 11, game))
        # Highest salary WR, poor projection. This is WR1.
        rows.append(_row("WR", f"WR1 {away}", 3000 + index, away, 7000, 1, game))
        rows.append(_row("WR", f"WR {away}", 3100 + index, away, 4000, 16, game))
        rows.append(_row("WR", f"WR1 {home}", 3200 + index, home, 6800, 1, game))
        rows.append(_row("WR", f"WR {home}", 3300 + index, home, 3900, 13, game))
        rows.append(_row("TE", f"TE {away}", 4000 + index, away, 3000, 7, game))
        rows.append(_row("DST", f"DST {home}", 5000 + index, home, 2500, 5, game))
    return rows


def test_own_wr1_and_bring_back_shares_hold_with_exposure_caps():
    rows = _share_slate()
    frame = pd.DataFrame(rows)
    total = 6
    share = 0.5
    needed = appearances_needed(share, total)
    optimizer = _quiet()
    optimizer.load_from_dataframe(frame)
    optimizer.primary_stack = True
    optimizer.primary_pass_catchers = 2
    optimizer.primary_bring_backs = 1
    optimizer.primary_game_min = 4
    optimizer.primary_game_max = 6
    optimizer.max_exposure = 0.50
    optimizer.slate_aware_gpp = True
    optimizer.require_wr_in_stack = True
    optimizer.set_qb_stack(True, pass_catchers=2, bring_back=True, bring_back_position="SKILL")
    optimizer.set_lineup_count(total)
    lineups = optimize_preference_shares(
        optimizer,
        total,
        own_wr1_share=share,
        bring_back_share=share,
    )
    assert len(lineups) == total
    pool = optimizer.last_projected_frame
    own_hits = sum(1 for lineup in lineups if lineup_includes_own_wr1(lineup, pool))
    bring_hits = sum(1 for lineup in lineups if lineup_bring_back_is_wr1_or_rb1(lineup, pool))
    assert own_hits >= needed
    assert bring_hits >= needed
    assert RULE_OWN_WR1 not in _message(optimizer)
    assert RULE_BRING_TOP not in _message(optimizer)
    player_cap = appearances_allowed(0.50, total)
    counts: dict[str, int] = {}
    for lineup in lineups:
        for player_id in lineup["ID"].astype(str):
            counts[player_id] = counts.get(player_id, 0) + 1
    assert counts
    assert max(counts.values()) <= player_cap
    stacks = team_stack_counts(lineups, normalize_stack_spec(["QB", "WR", ("WR", "TE")]))
    stack_cap = appearances_allowed(0.40, total)
    assert stacks
    assert max(stacks.values()) <= stack_cap


def test_share_shortfall_is_named_and_lineups_are_still_built():
    game = _game("KC", "BUF")
    other = _game("PHI", "DAL")
    rows = [
        _row("QB", "Patrick Mahomes", 1, "KC", 6000, 30, game),
        _row("WR", "WR1", 2, "KC", 45000, 1, game),
        _row("WR", "Cheap A", 3, "KC", 3000, 12, game),
        _row("WR", "Cheap B", 4, "KC", 3000, 11, game),
        _row("TE", "Travis Kelce", 5, "KC", 3000, 8, game),
        _row("RB", "James Cook", 6, "BUF", 4000, 10, game),
        _row("RB", "Isiah Pacheco", 7, "KC", 4000, 9, game),
        _row("WR", "Khalil Shakir", 8, "BUF", 3000, 7, game),
        _row("WR", "AJ Brown", 9, "PHI", 3000, 7, other),
        _row("RB", "Saquon Barkley", 10, "PHI", 4000, 8, other),
        _row("DST", "Eagles", 11, "PHI", 2500, 4, other),
    ]
    optimizer = _quiet()
    optimizer.load_from_dataframe(pd.DataFrame(rows))
    optimizer.set_lineup_count(2)
    lineups = optimize_preference_shares(optimizer, 2, own_wr1_share=1.0)
    assert len(lineups) == 2
    pool = optimizer.last_projected_frame
    assert sum(1 for lineup in lineups if lineup_includes_own_wr1(lineup, pool)) == 0
    assert RULE_OWN_WR1 in _message(optimizer)
    assert "2 were requested" in _message(optimizer)


def test_bring_back_share_accepts_wr1_or_rb1():
    game = _game("KC", "BUF")
    other = _game("PHI", "DAL")
    rows = [
        _row("QB", "Patrick Mahomes", 1, "KC", 6000, 25, game),
        _row("WR", "Xavier Worthy", 2, "KC", 5000, 15, game),
        _row("TE", "Travis Kelce", 3, "KC", 4000, 12, game),
        _row("WR", "Rashee Rice", 4, "KC", 3500, 10, game),
        # Opposing RB1, best bring-back projection.
        _row("RB", "James Cook", 5, "BUF", 7000, 18, game),
        # Opposing WR1, poor projection.
        _row("WR", "Khalil Shakir", 6, "BUF", 8000, 1, game),
        # A cheaper opposing WR the solver would take without the share.
        _row("WR", "Keon Coleman", 7, "BUF", 3000, 14, game),
        _row("DST", "Bills", 8, "BUF", 2500, 4, game),
        _row("RB", "Saquon Barkley", 9, "PHI", 4000, 8, other),
        _row("RB", "Tony Pollard", 10, "DAL", 3500, 6, other),
        _row("WR", "AJ Brown", 11, "PHI", 4000, 8, other),
        _row("WR", "CeeDee Lamb", 12, "DAL", 4000, 8, other),
        _row("TE", "Dallas Goedert", 13, "PHI", 3000, 5, other),
        _row("DST", "Eagles", 14, "PHI", 2200, 2, other),
    ]
    settings = ConstructionSettings(
        primary_stack=True,
        pass_catchers=2,
        bring_backs=1,
        game_min=4,
        game_max=4,
        bring_back_top=True,
    )
    _, lineups, pool = _solve(rows, settings=settings)
    bring = lineups[0][lineups[0]["Team"] == "BUF"]
    bring = bring[bring["Position"].isin(["RB", "WR", "TE"])]
    # The Bills DST uses one of the four game spots, so one bring-back fits.
    assert set(bring["Name"]) <= {"James Cook", "Khalil Shakir"}
    assert set(bring["Name"]) & {"James Cook", "Khalil Shakir"}
    assert lineup_bring_back_is_wr1_or_rb1(lineups[0], pool)


def test_zero_share_matches_one_generate_call():
    rows = _share_slate()
    frame = pd.DataFrame(rows)

    def _build():
        optimizer = _quiet()
        optimizer.load_from_dataframe(frame)
        optimizer.set_lineup_count(2)
        return optimizer

    direct = _build().generate_lineups()
    shared = optimize_preference_shares(_build(), 2, own_wr1_share=0, bring_back_share=0)
    assert _ids(shared) == _ids(direct)
