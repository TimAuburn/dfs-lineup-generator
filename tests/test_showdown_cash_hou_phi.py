"""HOU @ PHI Showdown Cash: legal optimum, no hidden drops of Bigsby or Schultz."""

from __future__ import annotations

from itertools import combinations

import pandas as pd
import pytest

from src.optimizer import NFLShowdownOptimizer
from src.presets import ContestPreset, apply_preset, format_preset_summary, get_preset_config


GAME = "HOU@PHI 12/24/2026 08:15PM ET"

# Flex salary and Sleeper projection from the Dec 24, 2026 HOU @ PHI report.
# Stroud / Smith / Collins use the salary-snapshot weekly numbers that reproduce
# the reported 70.64 captain-boosted total for the Lemon + Elliott + Jordan build.
PLAYERS = (
    ("QB", "C.J. Stroud", "HOU", 10400, 16.19, 1),
    ("WR", "Nico Collins", "HOU", 9800, 12.47, 1),
    ("RB", "Woody Marks", "HOU", 8200, 9.32, 1),
    ("TE", "Dalton Schultz", "HOU", 4200, 6.34, 1),
    ("K", "Ka'imi Fairbairn", "HOU", 5400, 8.36, 1),
    ("DST", "Texans", "HOU", 6400, 9.12, None),
    ("RB", "Jawhar Jordan", "HOU", 2400, 9.83, None),
    ("WR", "Xavier Hutchinson", "HOU", 5800, 5.20, 2),
    ("QB", "Tanner McKee", "PHI", 8400, 10.72, 1),
    ("WR", "DeVonta Smith", "PHI", 10000, 12.23, 1),
    ("RB", "Tank Bigsby", "PHI", 7600, 10.45, 1),
    ("WR", "Makai Lemon", "PHI", 7000, 5.84, 2),
    ("K", "Jake Elliott", "PHI", 5000, 5.99, 1),
    ("RB", "AJ Dillon", "PHI", 4600, 5.66, 2),
    ("QB", "Davis Mills", "HOU", 6000, 4.10, 2),
)


def _pair(pos, name, flex_id, team, salary, fppg, depth) -> list[dict]:
    rows = []
    for slot, pid, listed in (
        ("CPT", flex_id + 1, int(round(salary * 1.5))),
        ("FLEX", flex_id, salary),
    ):
        row = {
            "Position": pos,
            "Name": name,
            "ID": str(pid),
            "Roster Position": slot,
            "RosterSlot": slot,
            "Salary": listed,
            "Game Info": GAME,
            "TeamAbbrev": team,
            "AvgPointsPerGame": fppg,
            "Projection": fppg,
            "Injury": "",
        }
        if depth is not None:
            row["DepthOrder"] = depth
            row["DepthPosition"] = pos
        rows.append(row)
    return rows


def hou_phi_pool() -> pd.DataFrame:
    rows = []
    for index, (pos, name, team, salary, fppg, depth) in enumerate(PLAYERS):
        rows += _pair(pos, name, 1000 + index * 10, team, salary, fppg, depth)
    return pd.DataFrame(rows)


def _solve(*, confirm=True, core=True):
    optimizer = NFLShowdownOptimizer()
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.load_from_dataframe(hou_phi_pool())
    apply_preset(optimizer, ContestPreset.SHOWDOWN_CASH, lineup_count=1, jitter_seed=42)
    optimizer.require_starting_core = bool(core)
    if confirm:
        optimizer.set_confirmed_quarterbacks(
            [("C.J. Stroud", "HOU"), ("Tanner McKee", "PHI")]
        )
    optimizer.set_lineup_count(1)
    return optimizer, optimizer.generate_lineups()[0]


def _flex_row(name: str) -> dict:
    for pos, player, team, salary, fppg, _depth in PLAYERS:
        if player == name:
            return {
                "name": player,
                "pos": pos,
                "team": team,
                "salary": salary,
                "proj": fppg,
            }
    raise KeyError(name)


def _lineup_salary(captain: str, flex: tuple[str, ...]) -> int:
    total = int(round(_flex_row(captain)["salary"] * 1.5))
    return total + sum(_flex_row(name)["salary"] for name in flex)


def _lineup_projection(captain: str, flex: tuple[str, ...]) -> float:
    total = _flex_row(captain)["proj"] * 1.5
    return total + sum(_flex_row(name)["proj"] for name in flex)


def _legal_cash_lineups(*, core: bool) -> list[tuple[float, int, str, tuple[str, ...]]]:
    names = [player[1] for player in PLAYERS]
    legal = []
    for roster in combinations(names, 6):
        teams = {_flex_row(name)["team"] for name in roster}
        if teams != {"HOU", "PHI"}:
            continue
        for captain in roster:
            info = _flex_row(captain)
            if info["pos"] not in {"QB", "RB", "WR"}:
                continue
            if info["salary"] < 8_000:
                continue
            flex = tuple(name for name in roster if name != captain)
            if any(_flex_row(name)["salary"] < 3_500 for name in flex):
                continue
            if any(_flex_row(name)["pos"] == "DST" for name in roster):
                continue
            if sum(_flex_row(name)["pos"] == "K" for name in roster) > 1:
                continue
            if sum(_flex_row(name)["salary"] < 4_500 for name in roster) > 1:
                continue
            rb_counts: dict[str, int] = {}
            for name in roster:
                row = _flex_row(name)
                if row["pos"] == "RB":
                    rb_counts[row["team"]] = rb_counts.get(row["team"], 0) + 1
            if rb_counts and max(rb_counts.values()) > 1:
                continue
            hou = sum(_flex_row(name)["team"] == "HOU" for name in roster)
            if hou > 5 or hou < 1:
                continue
            if any(
                _flex_row(name)["pos"] == "QB"
                and name not in {"C.J. Stroud", "Tanner McKee"}
                for name in roster
            ):
                continue
            if core:
                needed = {"C.J. Stroud", "Tanner McKee", "Woody Marks", "Tank Bigsby"}
                if not needed <= set(roster):
                    continue
            salary = _lineup_salary(captain, flex)
            if not 49_600 <= salary <= 50_000:
                continue
            legal.append((_lineup_projection(captain, flex), salary, captain, flex))
    legal.sort(reverse=True)
    return legal


def test_showdown_cash_summary_surfaces_dst_flex_floor_and_cheap_cap():
    rows = dict(format_preset_summary(get_preset_config(ContestPreset.SHOWDOWN_CASH)))
    assert rows["DST"] == "Banned"
    assert rows["Flex floor"] == "$3,500"
    assert rows["Players under $4,500"] == "At most 1"
    assert rows["Starting core"] == "Both starting QBs and RBs"
    cash = get_preset_config(ContestPreset.SHOWDOWN_CASH)
    assert cash.ban_dst is True
    assert cash.flex_min_salary == 3_500
    assert cash.max_below_salary_players == 1
    assert cash.min_players_per_team_enabled is False


def test_reported_lemon_elliott_jordan_build_matches_70_64_but_is_illegal():
    captain = "C.J. Stroud"
    flex = (
        "DeVonta Smith",
        "Nico Collins",
        "Makai Lemon",
        "Jake Elliott",
        "Jawhar Jordan",
    )
    assert _lineup_salary(captain, flex) == 49_800
    assert _lineup_projection(captain, flex) == pytest.approx(70.645)
    # Jordan is $2,400, under the cash FLEX floor of $3,500.
    assert _flex_row("Jawhar Jordan")["salary"] < 3_500


def test_build_a_bigsby_schultz_is_blocked_by_flex_floor_and_cheap_cap():
    captain = "C.J. Stroud"
    flex = (
        "DeVonta Smith",
        "Nico Collins",
        "Tank Bigsby",
        "Dalton Schultz",
        "Jawhar Jordan",
    )
    assert _lineup_salary(captain, flex) == 49_600
    cheap = [
        name
        for name in (captain, *flex)
        if _flex_row(name)["salary"] < 4_500
    ]
    assert set(cheap) == {"Dalton Schultz", "Jawhar Jordan"}
    assert _flex_row("Jawhar Jordan")["salary"] < 3_500
    teams = [_flex_row(name)["team"] for name in (captain, *flex)]
    assert teams.count("HOU") == 4
    assert teams.count("PHI") == 2


def test_build_b_texans_dst_fairbairn_is_blocked_by_dst_ban_and_flex_floor():
    captain = "C.J. Stroud"
    flex = (
        "DeVonta Smith",
        "Nico Collins",
        "Texans",
        "Ka'imi Fairbairn",
        "Jawhar Jordan",
    )
    assert _lineup_salary(captain, flex) == 49_600
    assert _flex_row("Texans")["pos"] == "DST"
    assert get_preset_config(ContestPreset.SHOWDOWN_CASH).ban_dst is True
    assert _flex_row("Jawhar Jordan")["salary"] < 3_500
    teams = [_flex_row(name)["team"] for name in (captain, *flex)]
    assert teams.count("HOU") == 5
    assert teams.count("PHI") == 1


def test_showdown_cash_keeps_bigsby_and_schultz_and_confirmed_mckee():
    optimizer, _lineup = _solve(confirm=True, core=True)
    kept = optimizer._without_backup_quarterbacks(hou_phi_pool())
    assert set(kept.loc[kept["Name"].eq("Tanner McKee"), "RosterSlot"]) == {"CPT", "FLEX"}
    players = optimizer._players_for_optimize()
    names = {player.full_name for player in players}
    assert "Tank Bigsby" in names
    assert "Dalton Schultz" in names
    built = optimizer._build_optimizer(players)
    removed_ids = {player.id for player in built.player_pool.removed_players}
    remaining = [
        player
        for player in built.player_pool.all_players
        if player.id not in removed_ids
    ]
    remaining_flex = {
        player.last_name
        for player in remaining
        if "FLEX" in player.positions
    }
    remaining_names = {player.full_name for player in remaining}
    assert "Bigsby" in remaining_flex
    assert "Schultz" in remaining_flex
    assert "McKee" in remaining_flex
    assert "Jordan" not in remaining_flex
    assert "Texans" not in remaining_names
    assert not any(player.last_name == "Texans" or player.full_name == "Texans" for player in remaining)


def test_showdown_cash_selects_the_true_optimal_legal_hou_phi_lineup():
    legal = _legal_cash_lineups(core=True)
    assert legal, "expected at least one legal Showdown Cash lineup"
    best_proj, best_salary, best_cpt, best_flex = legal[0]
    optimizer, lineup = _solve(confirm=True, core=True)
    solved = set(lineup["Name"])
    expected = {best_cpt, *best_flex}
    assert solved == expected
    solved_proj = float(lineup["Projection"].sum())
    assert solved_proj == pytest.approx(best_proj)
    salary = int(lineup.attrs.get("salary", lineup["Salary"].sum()))
    assert salary == best_salary
    assert "Jawhar Jordan" not in solved
    assert "Texans" not in solved
    assert "Davis Mills" not in solved
    # Hidden-drop check: Bigsby and Schultz were eligible, so a higher legal
    # build that uses them must beat Lemon + Elliott when that swap is legal.
    lemon_swap = [
        item
        for item in legal
        if {"Tank Bigsby", "Dalton Schultz"} <= {item[2], *item[3]}
    ]
    lemon_elliott = [
        item
        for item in legal
        if {"Makai Lemon", "Jake Elliott"} <= {item[2], *item[3]}
    ]
    if lemon_swap and lemon_elliott:
        assert lemon_swap[0][0] >= lemon_elliott[0][0]
        assert best_proj >= lemon_swap[0][0] - 1e-9
    assert optimizer.ban_dst is True
    assert optimizer.flex_min_salary == 3_500
