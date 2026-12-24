"""Confirmed starting QBs stay eligible under the Showdown 12.0-point cutoff."""

from __future__ import annotations

import pandas as pd

from src.optimizer import (
    NFLClassicOptimizer,
    NFLShowdownOptimizer,
    drop_backup_players,
    quarterbacks_removed_under_projection_floor,
)
from src.presets import ContestPreset, apply_preset


def _pair(pos, name, flex_id, team, salary, fppg) -> list[dict]:
    rows = []
    for slot, pid, listed in (
        ("CPT", flex_id + 1, int(round(salary * 1.5))),
        ("FLEX", flex_id, salary),
    ):
        rows.append(
            {
                "Position": pos,
                "Name": name,
                "ID": str(pid),
                "Roster Position": slot,
                "RosterSlot": slot,
                "Salary": listed,
                "Game Info": "HOU@PHI 12/24/2026 08:15PM ET",
                "TeamAbbrev": team,
                "AvgPointsPerGame": fppg,
                "Projection": fppg,
            }
        )
    return rows


def _pool() -> pd.DataFrame:
    rows = []
    rows += _pair("QB", "C.J. Stroud", 100, "HOU", 10400, 16.19)
    rows += _pair("QB", "Davis Mills", 110, "HOU", 6000, 4.10)
    rows += _pair("QB", "Tanner McKee", 200, "PHI", 8400, 10.72)
    rows += _pair("QB", "Cole Payton", 210, "PHI", 6000, 3.50)
    rows += _pair("RB", "Woody Marks", 120, "HOU", 8200, 9.32)
    rows += _pair("WR", "Nico Collins", 130, "HOU", 9800, 12.47)
    rows += _pair("TE", "Dalton Schultz", 140, "HOU", 4200, 6.34)
    rows += _pair("WR", "DeVonta Smith", 220, "PHI", 10000, 12.23)
    rows += _pair("RB", "Tank Bigsby", 230, "PHI", 7600, 10.45)
    rows += _pair("WR", "Makai Lemon", 240, "PHI", 7000, 5.84)
    rows += _pair("K", "Jake Elliott", 250, "PHI", 5000, 5.99)
    return pd.DataFrame(rows)


def test_confirmed_mckee_under_12_stays_on_cpt_and_flex_rows():
    pool = _pool()
    optimizer = NFLShowdownOptimizer()
    optimizer.load_from_dataframe(pool)
    optimizer.set_confirmed_quarterbacks(
        [("C.J. Stroud", "HOU"), ("Tanner McKee", "PHI")]
    )
    kept = optimizer._without_backup_quarterbacks(pool)
    mckee = kept.loc[kept["Name"].eq("Tanner McKee")]
    assert set(mckee["RosterSlot"]) == {"CPT", "FLEX"}
    assert list(mckee["Projection"]) == [10.72, 10.72]
    removed = quarterbacks_removed_under_projection_floor(
        pool,
        [("C.J. Stroud", "HOU"), ("Tanner McKee", "PHI")],
    )
    assert "Tanner McKee" not in removed
    assert "Davis Mills" in removed
    assert "Cole Payton" in removed
    assert "C.J. Stroud" not in removed


def test_non_confirmed_qbs_under_12_are_still_removed():
    pool = _pool()
    optimizer = NFLShowdownOptimizer()
    optimizer.load_from_dataframe(pool)
    kept = optimizer._without_backup_quarterbacks(pool)
    names = set(kept.loc[kept["Position"].eq("QB"), "Name"])
    assert "Tanner McKee" not in names
    assert "Davis Mills" not in names
    assert "Cole Payton" not in names
    assert "C.J. Stroud" in names
    removed = quarterbacks_removed_under_projection_floor(pool)
    assert set(removed) == {"Tanner McKee", "Davis Mills", "Cole Payton"}


def test_confirmed_mckee_can_enter_the_showdown_optimize_pool():
    pool = _pool()
    optimizer = NFLShowdownOptimizer()
    optimizer.jitter_pct = (0.0, 0.0)
    optimizer.load_from_dataframe(pool)
    apply_preset(optimizer, ContestPreset.SHOWDOWN_CASH, lineup_count=1, jitter_seed=42)
    optimizer.set_confirmed_quarterbacks(
        [("C.J. Stroud", "HOU"), ("Tanner McKee", "PHI")]
    )
    optimizer.require_starting_core = False
    players = optimizer._players_for_optimize()
    mckee_slots = {
        next(iter(player.positions))
        for player in players
        if player.full_name == "Tanner McKee"
    }
    assert mckee_slots == {"CPT", "FLEX"}
    lineup = optimizer.generate_lineups()[0]
    assert "Davis Mills" not in set(lineup["Name"])
    assert "Cole Payton" not in set(lineup["Name"])


def test_classic_has_no_12_point_qb_cutoff_and_keeps_a_low_projection_starter():
    game = "HOU@PHI 12/24/2026 08:15PM ET"

    def row(pid, name, pos, team, salary, proj, order, slot):
        return {
            "ID": str(pid),
            "Name": name,
            "Position": pos,
            "Roster Position": pos if pos != "DST" else "DST",
            "TeamAbbrev": team,
            "Salary": salary,
            "Game Info": game,
            "AvgPointsPerGame": proj,
            "Projection": proj,
            "Injury": "",
            "DepthOrder": order,
            "DepthPosition": slot,
        }

    pool = pd.DataFrame(
        [
            row(1, "Tanner McKee", "QB", "PHI", 5400, 10.72, 1, "QB"),
            row(2, "Cole Payton", "QB", "PHI", 4500, 18.00, 2, "QB"),
            row(3, "C.J. Stroud", "QB", "HOU", 6200, 16.19, 1, "QB"),
            row(4, "Tank Bigsby", "RB", "PHI", 5600, 10.45, 1, "RB"),
            row(5, "Woody Marks", "RB", "HOU", 5800, 9.32, 1, "RB"),
            row(6, "DeVonta Smith", "WR", "PHI", 7000, 12.23, 1, "LWR"),
            row(7, "Nico Collins", "WR", "HOU", 6800, 12.47, 1, "RWR"),
            row(8, "Makai Lemon", "WR", "PHI", 5200, 5.84, 2, "SWR"),
            row(9, "Dalton Schultz", "TE", "HOU", 4200, 6.34, 1, "TE"),
            row(10, "Texans", "DST", "HOU", 2800, 9.12, None, ""),
        ]
    )
    kept = set(drop_backup_players(pool)["Name"])
    assert "Tanner McKee" in kept
    assert "Cole Payton" not in kept
    optimizer = NFLClassicOptimizer()
    optimizer.load_from_dataframe(pool)
    # Classic trims backups by depth chart. It has no 12.0-point QB cutoff.
    assert not hasattr(optimizer, "_without_backup_quarterbacks")
