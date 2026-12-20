"""Locks stay in every lineup. Exposure caps do not remove them.

A lock is 100% exposure. Player caps, the kicker cap, team-stack exposure,
and a later salary or portfolio-share batch must not drop it. A real roster
limit still stops short, and the lineups that were built keep the lock.
"""

from __future__ import annotations

import pandas as pd

from src.optimizer import (
    NFLClassicOptimizer,
    NFLShowdownOptimizer,
    optimize_preference_shares,
    optimize_tiered_salaries,
)
from src.portfolio import appearances_allowed, exposure_counts, person_key, team_stack_counts, normalize_stack_spec

STACK = normalize_stack_spec(["QB", "WR", ("WR", "TE")])
PAIRS = (
    ("CIN", "CLE"),
    ("DET", "GB"),
    ("KC", "BUF"),
    ("PHI", "DAL"),
    ("SF", "SEA"),
    ("BAL", "PIT"),
    ("MIA", "NYJ"),
    ("LAR", "ARI"),
    ("HOU", "IND"),
    ("TB", "ATL"),
)


def _game(away: str, home: str) -> str:
    return f"{away}@{home} 12/06/2026 01:00PM ET"


def _row(pos, name, pid, team, salary, fppg, info) -> dict:
    roster = pos if pos in {"QB", "DST"} else f"{pos}/FLEX"
    return {
        "Position": pos,
        "Name + ID": f"{name} ({pid})",
        "Name": name,
        "ID": str(pid),
        "Roster Position": roster,
        "Salary": int(salary),
        "Game Info": info,
        "TeamAbbrev": team,
        "AvgPointsPerGame": fppg,
        "Projection": fppg,
    }


def _classic_slate() -> pd.DataFrame:
    """Ten games, so the large-field stack cap is 40% and overlap stays at 5.

    Salaries land in both tiered windows. CIN's quarterback and WR1 are the
    best stack, which is what a lock has to keep after the cap would move on.
    """
    rows = []
    pid = 1
    for index, (away, home) in enumerate(PAIRS):
        info = _game(away, home)
        qb_points = 40 if away == "CIN" else 22 - index * 0.4
        wr_points = 28 if away == "CIN" else 12
        wr_salary = 7800 if away == "CIN" else 5600
        rows.append(_row("QB", f"QB {away}", pid, away, 6800 + (index % 5) * 100, qb_points, info))
        pid += 1
        rows.append(_row("RB", f"RB1 {away}", pid, away, 6400, 15, info))
        pid += 1
        rows.append(_row("RB", f"RB2 {away}", pid, away, 5200, 11, info))
        pid += 1
        rows.append(_row("WR", f"WR1 {away}", pid, away, wr_salary, wr_points, info))
        pid += 1
        rows.append(_row("WR", f"WR2 {away}", pid, away, 4900, 10, info))
        pid += 1
        rows.append(_row("WR", f"WR3 {away}", pid, away, 3900 + index * 100, 8, info))
        pid += 1
        rows.append(_row("TE", f"TE {away}", pid, away, 3600, 7, info))
        pid += 1
        rows.append(_row("RB", f"RB1 {home}", pid, home, 5800, 13, info))
        pid += 1
        rows.append(_row("RB", f"RB2 {home}", pid, home, 4500 + (index % 4) * 100, 9, info))
        pid += 1
        rows.append(_row("WR", f"WR1 {home}", pid, home, 5400, 11, info))
        pid += 1
        rows.append(_row("WR", f"WR2 {home}", pid, home, 4200 + index * 100, 8, info))
        pid += 1
        rows.append(_row("TE", f"TE {home}", pid, home, 3400, 6, info))
        pid += 1
        rows.append(_row("DST", f"DST {home}", pid, home, 2800 + (index % 3) * 100, 6, info))
        pid += 1
        rows.append(_row("DST", f"DST {away}", pid, away, 2600, 5, info))
        pid += 1
    return pd.DataFrame(rows)


def _id(frame: pd.DataFrame, name: str) -> str:
    return str(frame.loc[frame["Name"] == name, "ID"].iloc[0])


def _classic(*locks: str, exposure: float = 50, repeating: int = 5) -> NFLClassicOptimizer:
    frame = _classic_slate()
    optimizer = NFLClassicOptimizer()
    optimizer.load_from_dataframe(frame)
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.position_jitter_sds = None
    optimizer.jitter_seed = 42
    optimizer.slate_aware_gpp = True
    optimizer.require_wr_in_stack = True
    optimizer.set_qb_stack(True, pass_catchers=2, bring_back=False)
    optimizer.set_max_repeating_players(repeating)
    optimizer.set_exposure_limits(max_exposure_pct=exposure)
    optimizer.set_locked_players([_id(frame, name) for name in locks])
    return optimizer


def _ids(lineup: pd.DataFrame) -> set[str]:
    return set(lineup["ID"].astype(str))


def _qb_name(lineup: pd.DataFrame) -> str:
    quarterbacks = lineup.loc[lineup["Position"].astype(str).str.split("/").str[0] == "QB"]
    return str(quarterbacks.iloc[0]["Name"])


def test_large_field_tiered_build_keeps_a_locked_qb_and_wr():
    """20 lineups, 40% team stacks, 50% players, tiered salary. Both locks stay.

    This is the Large-Field GPP exposure setup. The stack cap allows the
    quarterback's team in 8 lineups. The player cap allows each player in 10.
    Lineups after that used to drop both locks and pivot to another quarterback.
    """
    frame = _classic_slate()
    qb_id = _id(frame, "QB CIN")
    wr_id = _id(frame, "WR1 CIN")
    optimizer = _classic("QB CIN", "WR1 CIN")
    lineups = optimize_tiered_salaries(
        optimizer,
        20,
        leave_money_ratio=0.40,
        standard_cap=50_000,
        discount_cap=49_700,
        discount_floor=49_200,
    )
    assert optimizer.last_game_count > 4
    assert optimizer.last_stack_exposure == 0.40
    assert optimizer.last_overlap_cap == 5
    assert len(lineups) == 20
    assert optimizer.last_shortfall is None
    salaries = [int(lineup.attrs["salary"]) for lineup in lineups]
    assert all(49_800 <= salary <= 50_000 for salary in salaries[:12])
    assert all(49_200 <= salary <= 49_700 for salary in salaries[12:])
    for lineup in lineups:
        ids = _ids(lineup)
        assert qb_id in ids
        assert wr_id in ids
        assert _qb_name(lineup) == "QB CIN"
    counts = exposure_counts(lineups)
    assert counts[person_key("QB CIN", "CIN")] == 20
    assert counts[person_key("WR1 CIN", "CIN")] == 20
    unlocked = {
        key: count
        for key, count in counts.items()
        if key not in {person_key("QB CIN", "CIN"), person_key("WR1 CIN", "CIN")}
    }
    assert unlocked
    assert max(unlocked.values()) <= appearances_allowed(0.50, 20)
    stacks = team_stack_counts(lineups, STACK)
    assert stacks["CIN"] == 20
    assert all(count <= appearances_allowed(0.40, 20) for team, count in stacks.items() if team != "CIN")


def test_later_tier_keeps_a_locked_qb_instead_of_shortfalling_on_team_stacks():
    """The discount batch still has the locked quarterback.

    Forty percent of 6 lineups is 2 stacks. The second salary tier used to
    remove that quarterback, or stop, once the first tier had spent the cap.
    """
    frame = _classic_slate()
    qb_id = _id(frame, "QB CIN")
    # Player exposure is uncapped here. The 20-lineup test covers that cap.
    # This one is only the team-stack cap across the two salary tiers.
    optimizer = _classic("QB CIN", exposure=100)
    lineups = optimize_tiered_salaries(
        optimizer,
        6,
        leave_money_ratio=0.50,
        standard_cap=50_000,
        discount_cap=49_700,
        discount_floor=49_200,
    )
    assert len(lineups) == 6
    assert optimizer.last_shortfall is None
    assert optimizer.last_stack_exposure == 0.40
    salaries = [int(lineup.attrs["salary"]) for lineup in lineups]
    assert all(49_800 <= salary <= 50_000 for salary in salaries[:3])
    assert all(49_200 <= salary <= 49_700 for salary in salaries[3:])
    for lineup in lineups:
        assert qb_id in _ids(lineup)
        assert _qb_name(lineup) == "QB CIN"
    message = "" if optimizer.last_shortfall is None else optimizer.last_shortfall.message
    assert "Team stack exposure" not in message


def test_locked_wr_stays_through_tiers_and_does_not_exempt_the_team_stack():
    """A locked wide receiver is not a quarterback, so his team stack stays capped."""
    frame = _classic_slate()
    wr_id = _id(frame, "WR1 CIN")
    optimizer = _classic("WR1 CIN")
    lineups = optimize_tiered_salaries(
        optimizer,
        6,
        leave_money_ratio=0.50,
        standard_cap=50_000,
        discount_cap=49_700,
        discount_floor=49_200,
    )
    assert len(lineups) == 6
    assert optimizer.last_shortfall is None
    for lineup in lineups:
        assert wr_id in _ids(lineup)
    counts = exposure_counts(lineups)
    assert counts[person_key("WR1 CIN", "CIN")] == 6
    others = {
        key: count
        for key, count in counts.items()
        if key != person_key("WR1 CIN", "CIN")
    }
    assert max(others.values()) <= appearances_allowed(0.50, 6)
    stacks = team_stack_counts(lineups, STACK)
    assert stacks.get("CIN", 0) <= appearances_allowed(0.40, 6)


def test_locked_dst_ignores_a_tight_player_cap():
    frame = _classic_slate()
    dst_id = _id(frame, "DST CIN")
    optimizer = _classic("DST CIN", exposure=25, repeating=8)
    optimizer.slate_aware_gpp = False
    optimizer.set_qb_stack(False)
    lineups = optimizer.generate_lineups(4)
    assert len(lineups) == 4
    assert optimizer.last_shortfall is None
    for lineup in lineups:
        assert dst_id in _ids(lineup)
    assert exposure_counts(lineups)[person_key("DST CIN", "CIN", "DST")] == 4


def test_preference_share_batches_keep_a_locked_running_back():
    """The bring-back and WR1 batches are separate solves. The lock survives both."""
    frame = _classic_slate()
    rb_id = _id(frame, "RB1 CIN")
    optimizer = _classic("RB1 CIN", exposure=50, repeating=7)
    optimizer.slate_aware_gpp = False
    optimizer.set_qb_stack(True, pass_catchers=1, bring_back=False)
    optimizer.require_wr_in_stack = False
    lineups = optimize_preference_shares(
        optimizer,
        4,
        own_wr1_share=0.5,
        bring_back_share=0.0,
        tiered=False,
    )
    assert len(lineups) == 4
    assert optimizer.last_shortfall is None
    for lineup in lineups:
        assert rb_id in _ids(lineup)
    assert exposure_counts(lineups)[person_key("RB1 CIN", "CIN")] == 4


def test_a_real_limit_stops_short_and_does_not_drop_the_lock():
    """A second lineup exists only if the lock is ignored. It is not built.

    The locked receiver fits one roster. Another full roster does not fit
    beside that salary. Fifty percent of two lineups would drop the receiver
    after the first lineup. The export stops at one instead.
    """
    info = _game("KC", "BUF")
    cheap = _game("SF", "SEA")
    alt_one = _game("PHI", "DAL")
    alt_two = _game("LAR", "ARI")
    rows = [
        _row("WR", "Star", 1, "KC", 15000, 40, info),
        _row("QB", "KC QB", 2, "KC", 4300, 10, info),
        _row("RB", "KC RB", 3, "KC", 4300, 10, info),
        _row("RB", "BUF RB", 4, "BUF", 4300, 10, info),
        _row("WR", "KC WR", 5, "KC", 4300, 10, info),
        _row("WR", "SEA WR", 6, "SEA", 4300, 10, cheap),
        _row("TE", "SF TE", 7, "SF", 4300, 10, cheap),
        _row("RB", "SF Flex", 8, "SF", 4300, 10, cheap),
        _row("DST", "49ers", 9, "SF", 4300, 10, cheap),
    ]
    for index, (pos, name, team, game_info) in enumerate(
        (
            ("QB", "PHI QB", "PHI", alt_one),
            ("RB", "PHI RB", "PHI", alt_one),
            ("RB", "DAL RB", "DAL", alt_one),
            ("WR", "PHI WR", "PHI", alt_one),
            ("WR", "LAR WR", "LAR", alt_two),
            ("WR", "ARI WR", "ARI", alt_two),
            ("TE", "LAR TE", "LAR", alt_two),
            ("RB", "ARI Flex", "ARI", alt_two),
            ("DST", "Rams", "LAR", alt_two),
        ),
        start=10,
    ):
        rows.append(_row(pos, name, index, team, 5000, 18, game_info))
    optimizer = NFLClassicOptimizer()
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.set_qb_stack(enabled=False)
    optimizer.set_max_salary_cap(50_000)
    optimizer.load_from_dataframe(pd.DataFrame(rows))
    optimizer.set_exposure_limits(max_exposure_pct=50)
    optimizer.set_locked_players(["1"])
    optimizer.set_max_repeating_players(None)
    lineups = optimizer.generate_lineups(2)
    assert len(lineups) == 1
    assert "1" in _ids(lineups[0])
    assert "Star" in {str(name).strip() for name in lineups[0]["Name"]}
    assert "PHI QB" not in {str(name).strip() for name in lineups[0]["Name"]}
    shortfall = optimizer.last_shortfall
    assert shortfall is not None
    assert shortfall.requested == 2
    assert shortfall.built == 1
    assert "forces that player into every lineup" not in shortfall.message


def _showdown_pair(pos, name, flex_id, team, salary, fppg) -> list[dict]:
    info = _game("GB", "CHI")
    flex = _row(pos, name, flex_id, team, salary, fppg, info)
    flex["Roster Position"] = "FLEX"
    captain = _row(pos, name, flex_id + 1, team, int(round(salary * 1.5)), fppg, info)
    captain["Roster Position"] = "CPT"
    captain["Name + ID"] = f"{name} ({flex_id + 1})"
    return [captain, flex]


def _showdown_pool() -> pd.DataFrame:
    rows = []
    rows += _showdown_pair("QB", "Jordan Love", 100, "GB", 8000, 24)
    rows += _showdown_pair("WR", "Romeo Doubs", 110, "GB", 6200, 16)
    rows += _showdown_pair("WR", "Christian Watson", 120, "GB", 5400, 12)
    rows += _showdown_pair("RB", "Josh Jacobs", 130, "GB", 7000, 15)
    rows += _showdown_pair("TE", "Tucker Kraft", 140, "GB", 4800, 10)
    rows += _showdown_pair("K", "Brandon McManus", 150, "GB", 4000, 8)
    rows += _showdown_pair("DST", "Packers", 160, "GB", 3600, 7)
    rows += _showdown_pair("QB", "Caleb Williams", 200, "CHI", 7600, 18)
    rows += _showdown_pair("WR", "DJ Moore", 210, "CHI", 6400, 14)
    rows += _showdown_pair("WR", "Rome Odunze", 220, "CHI", 5200, 11)
    rows += _showdown_pair("RB", "D'Andre Swift", 230, "CHI", 5800, 12)
    rows += _showdown_pair("TE", "Cole Kmet", 240, "CHI", 4200, 8)
    rows += _showdown_pair("K", "Cairo Santos", 250, "CHI", 3800, 7)
    return pd.DataFrame(rows)


def _showdown(locked_ids, *, exposure=25, kicker=0.10) -> NFLShowdownOptimizer:
    optimizer = NFLShowdownOptimizer()
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.load_from_dataframe(_showdown_pool())
    optimizer.configure_showdown_rules(
        min_salary_cap=20_000,
        max_salary_cap=50_000,
        min_teams=2,
        game_script_correlation=False,
        max_kickers=1,
        max_k_dst_combined=None,
        allow_kicker_captain=False,
        ban_k_dst_captain=True,
        ban_dst=False,
        flex_min_salary=1_200,
    )
    optimizer.set_max_repeating_players(5)
    optimizer.set_exposure_limits(max_exposure_pct=exposure)
    optimizer.kicker_max_exposure = kicker
    optimizer.set_locked_players(locked_ids)
    return optimizer


def test_showdown_kicker_lock_ignores_the_kicker_cap_and_the_player_cap():
    """10% of 4 lineups allows one unlocked kicker. A locked kicker is still in all four."""
    optimizer = _showdown(["150"], exposure=75, kicker=0.10)
    lineups = optimizer.generate_lineups(4)
    assert len(lineups) == 4
    assert optimizer.last_shortfall is None
    for lineup in lineups:
        assert "150" in _ids(lineup)
        assert "Brandon McManus" in set(lineup["Name"])
    counts = exposure_counts(lineups)
    assert counts[person_key("Brandon McManus", "GB", "K")] == 4
    message = "" if optimizer.last_shortfall is None else optimizer.last_shortfall.message
    assert "forces that player into every lineup" not in message


def test_showdown_flex_and_dst_locks_ignore_a_tight_player_cap():
    """Lock the FLEX row, not the captain row. Both the receiver and the defense stay."""
    receiver = _showdown(["110"], exposure=75, kicker=None)
    receiver_lineups = receiver.generate_lineups(4)
    assert len(receiver_lineups) == 4
    assert receiver.last_shortfall is None
    for lineup in receiver_lineups:
        assert "110" in _ids(lineup)
        flex = lineup.loc[lineup["Slot"] == "FLEX"]
        assert "Romeo Doubs" in set(flex["Name"])

    defense = _showdown(["160"], exposure=75, kicker=None)
    defense.ban_k_dst_captain = True
    defense_lineups = defense.generate_lineups(4)
    assert len(defense_lineups) == 4
    assert defense.last_shortfall is None
    for lineup in defense_lineups:
        assert "160" in _ids(lineup)
        assert "Packers" in {str(name).strip() for name in lineup["Name"]}
