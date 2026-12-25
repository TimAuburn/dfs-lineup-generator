"""Wrappers around pydfs-lineup-optimizer for DraftKings NFL Classic and Showdown."""

from __future__ import annotations

import contextvars
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from pulp import LpStatusInfeasible, LpStatusOptimal
from pydfs_lineup_optimizer import Player, Site, Sport, get_optimizer
from pydfs_lineup_optimizer.exceptions import GenerateLineupException
from pydfs_lineup_optimizer.lineup import Lineup
from pydfs_lineup_optimizer.player import GameInfo, LineupPlayer
from pydfs_lineup_optimizer.rules import OptimizerRule
from pydfs_lineup_optimizer.settings import LineupPosition
from pydfs_lineup_optimizer.solvers.constants import SolverSign
from pydfs_lineup_optimizer.solvers.exceptions import SolverInfeasibleSolutionException
from pydfs_lineup_optimizer.solvers.pulp_solver import PuLPSolver
from pydfs_lineup_optimizer.stacks import PlayersGroup, PositionsStack

from .cash_rules import (
    PassCatcherCapSettings,
    PassCatcherTeamRule,
    SameTeamQbRbRule,
    pass_catcher_cause,
    qb_rb_cause,
)
from .identity import install_person_uniqueness
from .lineup_rules import (
    OWNERSHIP_CAP_NOT_APPLIED,
    OWNERSHIP_COVERAGE_MIN,
    partial_ownership_message,
    ConstructionSettings,
    defenses_over_salary,
    dropped_rule_message,
    dst_cap_exempt_ids,
    dst_cap_leaves_a_defense,
    dst_salary_drop_message,
    install_construction_rule,
    lineup_bring_back_is_wr1_or_rb1,
    lineup_includes_own_wr1,
    normalize_spreads,
    plan_construction,
    quarterbacks_in_favorite_window,
    report_from_messages,
    share_shortfall_message,
    underdog_running_backs,
    verify_lineups,
    RULE_BRING_TOP,
    RULE_OWN_WR1,
)
from .names import player_person_key
from .parser import drop_inactive_players, is_inactive_injury, parse_dk_csv
from .player_groups import (
    PlayerGroupRule,
    active_rules,
    infeasible_group_message,
    install_no_same_team_rbs,
    install_player_group_rules,
    validate_player_groups,
)
from .portfolio import (
    PortfolioIdentityRule,
    PortfolioMinExposureRule,
    PortfolioRuleState,
    PortfolioShortfall,
    appearances_allowed,
    appearances_needed,
    batch_team_stack_exposures,
    classic_roster_slots,
    evaluate_min_exposure,
    exposure_counts,
    min_force_groups,
    showdown_roster_slots,
    solver_rate_for_remaining,
    explain_shortfall,
    exposure_report_csv,
    exposure_report_frame,
    lineup_identities,
    normalize_stack_spec,
    person_key,
    position_tokens,
    team_stack_counts,
)
from .showdown_rules import (
    RULE_MIN_PER_TEAM,
    RULE_NO_K_DST_CAPTAIN,
    RULE_SALARY_FLOOR,
    captain_lock_causes,
    cash_captain_ineligible_causes,
    minimum_spend,
    resolve_salary_bounds,
    MIN_PLAYERS_PER_TEAM_MAX,
    MIN_PLAYERS_PER_TEAM_MIN,
    MinPlayersPerTeamRule,
    roster_supply_cause,
    shortfall_message,
    slate_salary_cap,
    team_minimum_fit_cause,
    team_split_block_message,
    team_split_cause,
    team_split_supply_cause,
    AllowedTeamSplitsRule,
    canonical_team_splits,
    stored_team_split,
)
from .classic_flex import order_classic_flex
from .presets import ContestFormat
from .showdown_order import order_showdown_roster

DK_SALARY_CAP = 50_000
# Full-cap tier in portfolio salary diversification (leave at most $200).
STANDARD_TIER_FLOOR = 49_800
# Sidebar salary inputs move in $100 steps. The discount tier sits $100 under
# the standard minimum so the two windows never overlap.
TIERED_SALARY_STEP = 100
TIERED_SALARY_INPUT_MIN = 40_000
CLASSIC_ROSTER_SLOTS = ("QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX", "DST")
SHOWDOWN_ROSTER_SLOTS = ("CPT", "FLEX", "FLEX", "FLEX", "FLEX", "FLEX")
# Backward-compatible alias used by the UI / older imports.
ROSTER_SLOTS = CLASSIC_ROSTER_SLOTS

# Default seed for projection jitter. Pass ``jitter_seed=None`` for non-deterministic draws.
DEFAULT_JITTER_SEED = 42

SKILL_POSITIONS = ("RB", "WR", "TE")
PASS_CATCHERS = ("WR", "TE")
BRING_BACK_POSITIONS = frozenset({"WR", "TE", "SKILL"})
# DraftKings FLEX accepts RB, WR, or TE. Large-field defaults drop TE.
FLEX_POSITIONS = frozenset({"RB", "WR", "TE"})
# Large-field GPP: short slates cannot share as many players as a main slate.
SMALL_SLATE_GAME_LIMIT = 10
SMALL_SLATE_REPEATING_CAP = 4
SHORT_SLATE_GAME_LIMIT = 4
SHORT_SLATE_STACK_EXPOSURE = 0.30
DEFAULT_STACK_EXPOSURE = 0.40
# Captain-QB FLEX quota is WR and TE only. RB, K, and DST do not count.
CPT_QB_PASS_CATCHER_POSITIONS = frozenset({"WR", "TE"})
_NOT_CPT_QB_PASS_CATCHERS = frozenset({"K", "DST", "DEF", "RB", "QB"})
# Opposing FLEX piece required with a Captain QB.
QB_BRING_BACK_POSITIONS = frozenset({"WR", "TE", "RB"})
# Captain is a skill spot unless a low-total slate explicitly allows a kicker.
CAPTAIN_POSITIONS = frozenset({"QB", "RB", "WR", "TE"})
# Cash classic: no sub-$4,200 WR/RB/TE unless the user locks that player in.
CASH_SKILL_MIN_SALARY = 4_200
CASH_SKILL_POSITIONS = frozenset({"RB", "WR", "TE"})
# Showdown cash spends the cap and captains a high-salary QB, RB, or WR.
SHOWDOWN_CASH_MIN_SALARY = 49_600
SHOWDOWN_CASH_CAPTAIN_POSITIONS = frozenset({"QB", "RB", "WR"})
SHOWDOWN_CASH_CAPTAIN_MIN_SALARY = 8_000
SHOWDOWN_CASH_FLEX_MIN_SALARY = 3_500
# At most one rostered player may be priced under this. Stops a stars-and-scrubs cash build.
SHOWDOWN_CASH_BELOW_SALARY = 4_500
SHOWDOWN_CASH_MAX_BELOW_SALARY = 1
# Every Showdown lineup: no near-zero projections, and no sub-$1,200 FLEX punt.
SHOWDOWN_MIN_PROJECTION = 1.0
SHOWDOWN_FLEX_MIN_SALARY = 1_200
# Showdown backup QBs (Cooper Rush at 5.1) stay out of CPT and FLEX.
SHOWDOWN_QB_MIN_PROJECTION = 12.0


def _parse_game_info(
    raw: object,
    cache: dict,
) -> Optional[GameInfo]:
    """Parse DK Game Info and reuse one GameInfo instance per matchup."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text in {"In Progress", "Final"}:
        key = (None, None)
        if key not in cache:
            cache[key] = GameInfo(
                home_team=None, away_team=None, starts_at=None, game_started=True
            )
        return cache[key]
    try:
        teams, _date, _time, _tz = text.rsplit(" ", 3)
        away_team, home_team = teams.split("@")
        key = (home_team, away_team)
    except ValueError:
        return None
    if key not in cache:
        cache[key] = GameInfo(home_team=home_team, away_team=away_team, starts_at=None)
    return cache[key]


def _split_name(full_name: str) -> tuple[str, str]:
    parts = str(full_name).strip().split(maxsplit=1)
    if not parts:
        return "", ""
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], parts[1]


def _position_tokens(value: object) -> set[str]:
    """Football positions from a slot label such as ``WR`` or ``RB/FLEX``."""
    tokens = set()
    for part in str(value).split("/"):
        token = part.strip().upper()
        if token and token not in {"FLEX", "CPT", "UTIL"}:
            tokens.add(token)
    return tokens


def _confirmed_quarterback_keys(
    players: Optional[Sequence[Tuple[str, str]]],
) -> Optional[set[Tuple[str, str]]]:
    """Normalized (name, team) keys. ``None`` means the name filter is off."""
    if players is None:
        return None
    return {person_key(name, team, "QB") for name, team in players}


def quarterbacks_removed_under_projection_floor(
    pool: pd.DataFrame,
    confirmed_quarterbacks: Optional[Sequence[Tuple[str, str]]] = None,
) -> List[str]:
    """Quarterbacks the 12.0-point Showdown cutoff removes.

    A quarterback listed in ``confirmed_quarterbacks`` stays eligible even
    when the weekly projection is under 12.0. A starter-fallback average is
    also kept. Classic does not use this cutoff.
    """
    if pool is None or pool.empty or "Position" not in pool.columns or "Name" not in pool.columns:
        return []
    drop = _quarterback_projection_floor_drop_mask(pool, confirmed_quarterbacks)
    if drop is None or not bool(drop.any()):
        return []
    names = pool.loc[drop, "Name"].astype(str).str.strip()
    return list(dict.fromkeys(name for name in names if name))


def _quarterback_projection_floor_drop_mask(
    pool: pd.DataFrame,
    confirmed_quarterbacks: Optional[Sequence[Tuple[str, str]]] = None,
) -> Optional[pd.Series]:
    """True on Showdown QB rows the 12.0 cutoff removes. ``None`` if the pool cannot be scored."""
    if pool.empty or "Position" not in pool.columns:
        return None
    proj_col = "Projection" if "Projection" in pool.columns else "AvgPointsPerGame"
    if proj_col not in pool.columns:
        return None
    projection = pd.to_numeric(pool[proj_col], errors="coerce")
    is_qb = pool["Position"].map(lambda value: "QB" in _position_tokens(value))
    if "StarterFallback" in pool.columns:
        starter_fallback = pool["StarterFallback"].fillna(False).astype(bool)
    else:
        starter_fallback = pd.Series(False, index=pool.index)
    drop = is_qb & (projection < SHOWDOWN_QB_MIN_PROJECTION) & ~starter_fallback
    confirmed = _confirmed_quarterback_keys(confirmed_quarterbacks)
    if confirmed is None or "TeamAbbrev" not in pool.columns:
        return drop
    is_confirmed = pd.Series(
        [
            person_key(name, team, "QB") in confirmed
            for name, team in zip(pool["Name"], pool["TeamAbbrev"])
        ],
        index=pool.index,
    )
    return drop & ~is_confirmed


def unique_quarterbacks(df: pd.DataFrame) -> pd.DataFrame:
    """One row per quarterback. Projection is the Sleeper weekly number when present."""
    empty = pd.DataFrame(columns=["Name", "TeamAbbrev", "Projection", "DepthOrder"])
    if df is None or df.empty or "Position" not in df.columns or "Name" not in df.columns:
        return empty
    is_qb = df["Position"].map(lambda value: "QB" in _position_tokens(value))
    qbs = df.loc[is_qb].copy()
    if qbs.empty or "TeamAbbrev" not in qbs.columns:
        return empty
    proj_col = "Projection" if "Projection" in qbs.columns else "AvgPointsPerGame"
    if proj_col not in qbs.columns:
        return empty
    qbs["Name"] = qbs["Name"].astype(str).str.strip()
    qbs["TeamAbbrev"] = qbs["TeamAbbrev"].astype(str).str.strip().str.upper()
    qbs["_person"] = [
        person_key(name, team, "QB")
        for name, team in zip(qbs["Name"], qbs["TeamAbbrev"])
    ]
    listed = pd.to_numeric(qbs[proj_col], errors="coerce")
    if "Sleeper" in qbs.columns:
        sleeper = pd.to_numeric(qbs["Sleeper"], errors="coerce")
        qbs["Projection"] = sleeper.where(sleeper.notna(), listed)
    else:
        sleeper = pd.Series(pd.NA, index=qbs.index, dtype="Float64")
        qbs["Projection"] = listed
    if "DepthOrder" in qbs.columns:
        charted = pd.to_numeric(qbs["DepthOrder"], errors="coerce").notna()
    else:
        charted = pd.Series(False, index=qbs.index)
    if "StarterFallback" in qbs.columns:
        starter_fallback = qbs["StarterFallback"].fillna(False).astype(bool)
    else:
        starter_fallback = pd.Series(False, index=qbs.index)
    # Depth-chart QBs with no weekly number are 0, except a confirmed starter
    # whose salary-file average is the explicit fallback.
    qbs.loc[charted & sleeper.isna() & ~starter_fallback, "Projection"] = 0.0
    qbs["Projection"] = pd.to_numeric(qbs["Projection"], errors="coerce").fillna(0.0)
    # When one CPT/FLEX row has a Sleeper number, ignore the other row's DK average.
    if "Sleeper" in qbs.columns:
        has_sleeper = (
            sleeper.notna()
            .groupby(qbs["_person"])
            .transform("any")
        )
        qbs.loc[has_sleeper.to_numpy() & sleeper.isna().to_numpy(), "Projection"] = pd.NA
        qbs["Projection"] = pd.to_numeric(qbs["Projection"], errors="coerce")
    if "DepthOrder" in qbs.columns:
        qbs["DepthOrder"] = pd.to_numeric(qbs["DepthOrder"], errors="coerce")
    else:
        qbs["DepthOrder"] = pd.Series(pd.NA, index=qbs.index, dtype="Float64")
    if "DepthPosition" in qbs.columns:
        depth_pos = qbs["DepthPosition"].astype(str).str.strip().str.upper()
        qbs.loc[~depth_pos.eq("QB"), "DepthOrder"] = pd.NA
    grouped = (
        qbs.groupby("_person", as_index=False)
        .agg(
            Name=("Name", "first"),
            TeamAbbrev=("TeamAbbrev", "first"),
            Projection=("Projection", "max"),
            DepthOrder=("DepthOrder", "min"),
        )
        .sort_values(["Projection", "Name"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return grouped


def quarterback_label(name: str, team: str, projection: float) -> str:
    """Dropdown label for one quarterback."""
    return f"{name} ({team}) — {float(projection):.2f}"


def default_starting_quarterbacks(
    df: pd.DataFrame,
    *,
    limit: int = 2,
) -> List[Tuple[str, str]]:
    """Depth-chart QB1 on each team, otherwise the highest Sleeper projection.

    A Showdown slate is one game, so this is one starter from each team.
    The points used to break ties are the Sleeper weekly number when present.
    """
    qbs = unique_quarterbacks(df)
    if qbs.empty:
        return []
    ranked = qbs.copy()
    depth = pd.to_numeric(ranked["DepthOrder"], errors="coerce")
    ranked["_starter"] = depth.eq(1)
    leaders = (
        ranked.sort_values(
            ["_starter", "Projection", "Name"],
            ascending=[False, False, True],
        )
        .drop_duplicates("TeamAbbrev", keep="first")
        .sort_values(["Projection", "Name"], ascending=[False, True])
        .head(max(0, int(limit)))
    )
    return [(str(row.Name), str(row.TeamAbbrev)) for row in leaders.itertuples(index=False)]


def starting_showdown_core(
    pool: pd.DataFrame,
    confirmed_quarterbacks: Optional[Sequence[Tuple[str, str]]] = None,
) -> List[Tuple[str, str]]:
    """Starting quarterback and running back on each team, as ``(name, team)``.

    A confirmed quarterback list replaces the depth-chart quarterbacks. A
    running back is the depth-chart RB1, or the highest projection when the
    chart is missing.
    """
    if pool is None or pool.empty or "Name" not in pool.columns or "TeamAbbrev" not in pool.columns:
        return []
    people = _one_row_per_player(pool)
    if people.empty or "Position" not in people.columns:
        return []
    keys: List[Tuple[str, str]] = []
    keys.extend(_starters_at(people, "QB", confirmed_quarterbacks))
    keys.extend(_starters_at(people, "RB", None))
    return keys


def _one_row_per_player(pool: pd.DataFrame) -> pd.DataFrame:
    frame = pool.copy()
    if "RosterSlot" in frame.columns:
        flex = frame["RosterSlot"].astype(str).str.strip().str.upper() != "CPT"
        if bool(flex.any()):
            frame = frame.loc[flex].copy()
    frame["Name"] = frame["Name"].astype(str).str.strip()
    frame["TeamAbbrev"] = frame["TeamAbbrev"].astype(str).str.strip().str.upper()
    positions = frame["Position"] if "Position" in frame.columns else [None] * len(frame)
    frame["_person"] = [
        person_key(name, team, position)
        for name, team, position in zip(frame["Name"], frame["TeamAbbrev"], positions)
    ]
    return frame.drop_duplicates("_person", keep="first").drop(columns="_person")


def _starters_at(
    people: pd.DataFrame,
    position: str,
    confirmed: Optional[Sequence[Tuple[str, str]]],
) -> List[Tuple[str, str]]:
    positions = people["Position"].map(lambda value: position in _position_tokens(value))
    group = people.loc[positions].copy()
    if group.empty:
        return []
    if confirmed is not None and position == "QB":
        allowed = {person_key(name, team, "QB") for name, team in confirmed}
        keys = [
            (str(row.Name).strip(), str(row.TeamAbbrev).strip().upper())
            for row in group.itertuples(index=False)
            if person_key(row.Name, row.TeamAbbrev, "QB") in allowed
        ]
        return list(dict.fromkeys(keys))
    chosen: List[Tuple[str, str]] = []
    for _, team_rows in group.groupby("TeamAbbrev", sort=False):
        starter = _depth_leader(team_rows, position)
        if starter is None:
            starter = _highest_projection(team_rows)
        if starter is None:
            continue
        chosen.append((str(starter["Name"]).strip(), str(starter["TeamAbbrev"]).strip().upper()))
    return chosen


def _depth_leader(team_rows: pd.DataFrame, position: str) -> Optional[pd.Series]:
    if "DepthOrder" not in team_rows.columns:
        return None
    depth = pd.to_numeric(team_rows["DepthOrder"], errors="coerce")
    charted = team_rows.loc[depth.notna()].copy()
    if charted.empty:
        return None
    if "DepthPosition" in charted.columns:
        slot = charted["DepthPosition"].astype(str).str.strip().str.upper()
        matched = charted.loc[slot.eq(position) | slot.str.startswith(position)]
        if not matched.empty:
            charted = matched
    order = pd.to_numeric(charted["DepthOrder"], errors="coerce")
    leaders = charted.loc[order == order.min()]
    return _highest_projection(leaders)


def _highest_projection(rows: pd.DataFrame) -> Optional[pd.Series]:
    if rows is None or rows.empty:
        return None
    column = "Projection" if "Projection" in rows.columns else "AvgPointsPerGame"
    if column not in rows.columns:
        return rows.iloc[0]
    ranked = rows.copy()
    ranked["_proj"] = pd.to_numeric(ranked[column], errors="coerce").fillna(0)
    ranked = ranked.sort_values(["_proj", "Name"], ascending=[False, True])
    return ranked.iloc[0]


def _player_positions(player: Player) -> set[str]:
    tokens: set[str] = set()
    for pos in player.positions:
        tokens.update(_position_tokens(pos))
    return tokens


def _football_position_set(player: Player) -> frozenset[str]:
    """Football positions for one solver row. Captain and flex labels are not positions."""
    tokens: set[str] = set()
    for pos in getattr(player, "original_positions", None) or ():
        tokens.update(position_tokens(pos))
    if tokens:
        return frozenset(tokens)
    for pos in player.positions:
        tokens.update(position_tokens(pos))
    return frozenset(tokens)


def _opponent_team(player: Player) -> Optional[str]:
    """The other team in this player's game, when Game Info parsed."""
    info = getattr(player, "game_info", None)
    if info is None or not info.home_team or not info.away_team:
        return None
    if player.team == info.home_team:
        return str(info.away_team)
    if player.team == info.away_team:
        return str(info.home_team)
    return None


def count_slate_games(players: Sequence[Player]) -> int:
    """Unique parsed matchups on the slate."""
    games = set()
    for player in players:
        info = getattr(player, "game_info", None)
        if info is None or not info.home_team or not info.away_team:
            continue
        games.add((str(info.home_team), str(info.away_team)))
    return len(games)


def overlap_cap_for_slate(
    configured: Optional[int],
    n_games: int,
    slate_aware: bool,
    overlap_clamp: Optional[bool] = None,
) -> Optional[int]:
    """Cap shared players at 4 on slates with fewer than 10 games.

    ``overlap_clamp`` defaults to ``slate_aware`` so existing callers keep the
    combined short-slate behavior. Passing it separately lets the 4-player
    clamp turn off without changing the stack-exposure rule.
    """
    if configured is None:
        return None
    cap = int(configured)
    clamp = bool(slate_aware) if overlap_clamp is None else bool(overlap_clamp)
    if clamp and int(n_games) < SMALL_SLATE_GAME_LIMIT:
        return min(cap, SMALL_SLATE_REPEATING_CAP)
    return cap


def stack_exposure_for_slate(
    n_games: int,
    slate_aware: bool,
    short_slate_cap: Optional[bool] = None,
) -> Optional[float]:
    """Limit how often one team's double stack can repeat across the batch.

    ``short_slate_cap`` defaults to ``slate_aware``. When the cap is on, a
    slate with 4 games or fewer uses 30% and a larger slate uses 40%. When
    the cap is off, there is no per-team stack exposure limit.
    """
    cap_on = bool(slate_aware) if short_slate_cap is None else bool(short_slate_cap)
    if not cap_on:
        return None
    if int(n_games) <= SHORT_SLATE_GAME_LIMIT:
        return SHORT_SLATE_STACK_EXPOSURE
    return DEFAULT_STACK_EXPOSURE


def slate_overlap_clamp_enabled(optimizer) -> bool:
    """True when this optimizer applies the short-slate 4-player overlap clamp."""
    flag = getattr(optimizer, "short_slate_overlap_clamp", None)
    if flag is None:
        return bool(getattr(optimizer, "slate_aware_gpp", False))
    return bool(flag)


def slate_stack_cap_enabled(optimizer) -> bool:
    """True when this optimizer applies the per-team stack exposure cap."""
    flag = getattr(optimizer, "short_slate_stack_cap", None)
    if flag is None:
        return bool(getattr(optimizer, "slate_aware_gpp", False))
    return bool(flag)


def validate_standard_tier_floor(
    floor: int,
    standard_cap: int = DK_SALARY_CAP,
) -> int:
    """Return ``floor`` when it is a usable standard-tier salary minimum."""
    floor = int(floor)
    standard_cap = int(standard_cap)
    if floor < 0:
        raise ValueError("standard tier floor cannot be negative")
    if floor > standard_cap:
        raise ValueError(
            f"standard tier floor ${floor:,} cannot exceed the standard cap "
            f"${standard_cap:,}"
        )
    return floor


@dataclass(frozen=True)
class TieredSalaryRanges:
    """Spend windows derived from the two tiered-salary inputs."""

    standard_min: int
    standard_max: int
    discount_min: int
    discount_max: int


def derive_tiered_salary_ranges(
    standard_min: int,
    discount_min: int,
    *,
    salary_cap: int = DK_SALARY_CAP,
    input_min: int = TIERED_SALARY_INPUT_MIN,
    step: int = TIERED_SALARY_STEP,
) -> TieredSalaryRanges:
    """Turn standard/discount minimums into legal, non-overlapping spend windows.

    Standard lineups spend ``[standard_min, salary_cap]``. Discount lineups
    spend ``[discount_min, standard_min - step]``. Values outside the salary
    bounds are clamped so ``discount_min`` can never exceed the discount
    ceiling, including when a caller passes ``discount_min > standard_min``.
    """
    salary_cap = int(salary_cap)
    input_min = int(input_min)
    step = max(1, int(step))
    standard_min = min(max(int(standard_min), input_min), salary_cap)
    discount_max = standard_min - step
    # Keep the discount ceiling inside the same input bounds as the widgets.
    discount_max = min(max(discount_max, input_min), salary_cap)
    discount_min = min(max(int(discount_min), input_min), discount_max)
    return TieredSalaryRanges(
        standard_min=standard_min,
        standard_max=salary_cap,
        discount_min=discount_min,
        discount_max=discount_max,
    )


def clamp_discount_salary_window(
    discount_floor: int,
    discount_cap: int,
    *,
    salary_cap: int = DK_SALARY_CAP,
) -> Tuple[int, int]:
    """Keep a discount window legal when a caller still passes an explicit cap."""
    salary_cap = int(salary_cap)
    discount_cap = min(int(discount_cap), salary_cap)
    discount_floor = min(int(discount_floor), discount_cap)
    return discount_floor, discount_cap


def resolve_tiered_salary_windows(
    standard_floor: int,
    discount_floor: int,
    discount_cap: int,
    *,
    standard_cap: int = DK_SALARY_CAP,
) -> Tuple[int, int, int]:
    """Return ``(standard_floor, discount_floor, discount_cap)`` with min ≤ max.

    Explicit discount caps from older callers stay in place. A discount floor
    above ``standard_floor - 100`` is pulled back onto the derived discount
    ceiling so the solver never sees ``Min salary greater than max budget``.
    """
    standard_cap = int(standard_cap)
    standard_floor = validate_standard_tier_floor(standard_floor, standard_cap)
    discount_floor, discount_cap = clamp_discount_salary_window(
        discount_floor,
        discount_cap,
        salary_cap=standard_cap,
    )
    if int(discount_floor) > int(standard_floor) - TIERED_SALARY_STEP:
        derived = derive_tiered_salary_ranges(
            standard_floor,
            discount_floor,
            salary_cap=standard_cap,
        )
        discount_cap = min(int(discount_cap), derived.discount_max)
        discount_floor, discount_cap = clamp_discount_salary_window(
            derived.discount_min,
            discount_cap,
            salary_cap=standard_cap,
        )
    return standard_floor, discount_floor, discount_cap


def format_tiered_salary_caption(
    standard_n: int,
    discount_n: int,
    ranges: TieredSalaryRanges,
) -> str:
    """Caption under the two salary fields, omitting a tier with zero lineups."""
    parts: List[str] = []
    standard_n = int(standard_n)
    discount_n = int(discount_n)
    if standard_n:
        label = "lineup" if standard_n == 1 else "lineups"
        parts.append(
            f"{standard_n} {label} at ${int(ranges.standard_min):,}–${int(ranges.standard_max):,}"
        )
    if discount_n:
        label = "lineup" if discount_n == 1 else "lineups"
        parts.append(
            f"{discount_n} {label} at ${int(ranges.discount_min):,}–${int(ranges.discount_max):,}"
        )
    return "; ".join(parts)


# Game-script portfolios share at most this many players across every bucket.
GAME_SCRIPT_MAX_REPEATING = 4
GAME_SCRIPT_FLEX = ("RB", "WR")


@dataclass(frozen=True)
class GameScriptBucket:
    """One matchup's share of a Classic portfolio."""

    game: str
    lineups: int
    salary_cap: int


def games_from_pool(pool: Optional[pd.DataFrame]) -> List[str]:
    """Distinct ``AWAY@HOME`` labels in first-seen order."""
    if pool is None or pool.empty or "Game Info" not in pool.columns:
        return []
    labels: List[str] = []
    seen = set()
    cache: Dict[str, Optional[GameInfo]] = {}
    for raw in pool["Game Info"].tolist():
        info = _parse_game_info(raw, cache)
        if info is None or not info.away_team or not info.home_team:
            continue
        label = f"{info.away_team}@{info.home_team}"
        if label in seen:
            continue
        seen.add(label)
        labels.append(label)
    return labels


def even_lineup_counts(n_games: int, total: int) -> List[int]:
    """Split ``total`` across games. Remainder lands on the first games."""
    n_games = int(n_games)
    total = max(0, int(total))
    if n_games < 1:
        return []
    base, extra = divmod(total, n_games)
    return [base + (1 if index < extra else 0) for index in range(n_games)]


def _teams_in_game(game: str) -> Tuple[str, str]:
    parts = str(game).split("@")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"game label must look like AWAY@HOME, got {game!r}")
    return parts[0].strip().upper(), parts[1].strip().upper()


def _players_still_in_pool(optimizer, players: Sequence[Player]) -> List[Player]:
    """Players that have not already been removed from this pydfs pool."""
    removed = {
        str(getattr(player, "id", ""))
        for player in optimizer.player_pool.removed_players
    }
    return [player for player in players if str(player.id) not in removed]


def _without_outside_quarterbacks(
    players: Sequence[Player], teams: Tuple[str, str]
) -> List[Player]:
    """Drop quarterbacks who are not in this matchup. Everyone else stays."""
    allowed = {team.upper() for team in teams}
    kept: List[Player] = []
    for player in players:
        if "QB" in _player_positions(player) and str(player.team).upper() not in allowed:
            continue
        kept.append(player)
    return kept


def _lineups_for_overlap(
    frames: Sequence[pd.DataFrame], players: Sequence[Player]
) -> List[Lineup]:
    """Rebuild prior lineups from this bucket's pool so overlap can cross games.

    Players missing from the pool (the other game's quarterback) are skipped.
    They cannot be rostered here, so leaving them out of the cap does not
    let the remaining players overlap more than the limit.
    """
    by_id = {str(player.id): player for player in players}
    built: List[Lineup] = []
    for frame in frames:
        if frame is None or frame.empty or "ID" not in frame.columns:
            continue
        slots = (
            frame["Slot"].astype(str).tolist()
            if "Slot" in frame.columns
            else ["UTIL"] * len(frame)
        )
        chosen: List[LineupPlayer] = []
        for player_id, slot in zip(frame["ID"].astype(str).tolist(), slots):
            player = by_id.get(player_id)
            if player is None:
                continue
            chosen.append(LineupPlayer(player, slot))
        if chosen:
            built.append(Lineup(chosen))
    return built


def _is_locked(value: object) -> bool:
    if value is None or (isinstance(value, str) and not value.strip()):
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return bool(value)


def ownership_cap_plan(players: Sequence[object]) -> tuple[bool, Optional[str]]:
    """Whether to apply the cumulative cap, and the report line if any.

    No ownership at all leaves the cap off. Coverage above zero and under 90%
    applies the cap to the players who have a number, which is what the solver
    did before the warning existed. Coverage of 90% or more applies the cap
    with no message. An empty pool applies nothing.
    """
    roster = list(players)
    total = len(roster)
    if total <= 0:
        return False, None
    owned = sum(
        1
        for player in roster
        if getattr(player, "projected_ownership", None) is not None
    )
    if owned <= 0:
        return False, OWNERSHIP_CAP_NOT_APPLIED
    if owned / total < OWNERSHIP_COVERAGE_MIN:
        return True, partial_ownership_message(owned, total)
    return True, None


def _ownership_fraction(raw: object) -> Optional[float]:
    """Normalize ownership values to a 0–1 fraction. Returns None if missing/invalid."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        text = str(raw).strip().replace("%", "")
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            return None
    if value < 0:
        return None
    # Treat values > 1 as percentage points (e.g. 12.5 → 0.125).
    if value > 1.0:
        value = value / 100.0
    return value


def _player_max_exposure_rates(frame: Optional[pd.DataFrame]) -> Dict[tuple, float]:
    """Person key to an explicit Max Exp % fraction. Blank cells are omitted."""
    found: Dict[tuple, float] = {}
    if frame is None or frame.empty or "MaxExposure" not in frame.columns or "Name" not in frame.columns:
        return found
    team_col = "TeamAbbrev" if "TeamAbbrev" in frame.columns else "Team"
    teams = frame[team_col] if team_col in frame.columns else [""] * len(frame)
    positions = frame["Position"] if "Position" in frame.columns else [None] * len(frame)
    for name, team, position, raw in zip(frame["Name"], teams, positions, frame["MaxExposure"]):
        rate = _ownership_fraction(raw)
        if rate is None:
            continue
        key = person_key(name, team, position)
        if key[0]:
            found[key] = min(1.0, max(0.0, float(rate)))
    return found


def _lock_max_exposure_note(frame: Optional[pd.DataFrame]) -> Optional[str]:
    """Lock wins over Max Exp % below 100. The note names the players."""
    if frame is None or frame.empty or "Lock" not in frame.columns or "MaxExposure" not in frame.columns:
        return None
    names: List[str] = []
    seen = set()
    team_col = "TeamAbbrev" if "TeamAbbrev" in frame.columns else "Team"
    teams = frame[team_col] if team_col in frame.columns else [""] * len(frame)
    positions = frame["Position"] if "Position" in frame.columns else [None] * len(frame)
    for name, team, position, lock, raw in zip(
        frame["Name"], teams, positions, frame["Lock"], frame["MaxExposure"]
    ):
        locked = lock is True or str(lock).strip().casefold() in {"1", "true", "yes", "y"}
        if not locked:
            continue
        rate = _ownership_fraction(raw)
        if rate is None or float(rate) >= 1.0 - 1e-12:
            continue
        key = person_key(name, team, position)
        if not key[0] or key in seen:
            continue
        seen.add(key)
        names.append(str(name).strip() or key[0])
    if not names:
        return None
    listed = names[0] if len(names) == 1 else ", ".join(names)
    verb = "is" if len(names) == 1 else "are"
    return (
        f"{listed} {verb} locked, so Max Exp % below 100 does not drop the lock. "
        "Locked players stay in every generated lineup."
    )


def apply_projection_jitter(
    df: pd.DataFrame,
    *,
    jitter_pct: Optional[Tuple[float, float]] = None,
    position_jitter_sds: Optional[Dict[str, float]] = None,
    seed: Optional[int] = DEFAULT_JITTER_SEED,
    projection_col: str = "Projection",
) -> pd.DataFrame:
    """
    Return a copy of ``df`` with projection noise applied.

    Seed behavior
    -------------
    * ``seed=42`` (default): reproducible jitter across runs.
    * ``seed=<int>``: reproducible with that seed.
    * ``seed=None``: non-deterministic (fresh entropy each call).

    Noise modes
    -----------
    * ``position_jitter_sds``: Gaussian noise N(0, sd_pos) as a fraction of projection
      (used by Large-Field GPP). Falls back to the midpoint of ``jitter_pct`` when a
      position is missing from the map.
    * else ``jitter_pct=(lo, hi)``: each player gets a signed uniform multiplier in
      ``[lo, hi]`` (Cash uses ``(0.0, 0.0)`` for a pure deterministic solve).
    """
    out = df.copy()
    if projection_col not in out.columns:
        raise KeyError(f"Missing projection column: {projection_col}")

    use_gaussian = bool(position_jitter_sds)
    use_uniform = bool(jitter_pct) and not use_gaussian
    if not use_gaussian and not use_uniform:
        return out
    if jitter_pct is not None and jitter_pct == (0.0, 0.0) and not use_gaussian:
        return out

    rng = np.random.default_rng(seed)
    base = pd.to_numeric(out[projection_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    noise = np.zeros(len(out), dtype=float)

    if use_gaussian:
        assert position_jitter_sds is not None
        fallback = 0.15
        if jitter_pct is not None:
            fallback = (float(jitter_pct[0]) + float(jitter_pct[1])) / 2.0
        positions = out["Position"].astype(str).str.upper() if "Position" in out.columns else pd.Series([""] * len(out))
        for i, pos in enumerate(positions):
            primary = str(pos).split("/")[0].strip().upper()
            sd = float(position_jitter_sds.get(primary, fallback))
            noise[i] = float(rng.normal(0.0, sd))
    else:
        assert jitter_pct is not None
        lo, hi = float(jitter_pct[0]), float(jitter_pct[1])
        if lo == 0.0 and hi == 0.0:
            return out
        magnitude = rng.uniform(lo, hi, size=len(out))
        sign = rng.choice(np.array([-1.0, 1.0]), size=len(out))
        noise = magnitude * sign

    out[projection_col] = np.maximum(base * (1.0 + noise), 0.0)
    return out


def dataframe_to_players(
    df: pd.DataFrame,
    *,
    contest_format: ContestFormat = ContestFormat.CLASSIC,
    min_exposure: Optional[float] = None,
    max_exposure: Optional[float] = None,
) -> List[Player]:
    """Convert a parsed player-pool DataFrame into pydfs ``Player`` objects."""
    players: List[Player] = []
    game_cache: dict = {}
    for _, row in df.iterrows():
        first, last = _split_name(row["Name"])
        projection = float(row["Projection"] if "Projection" in df.columns else row["AvgPointsPerGame"])
        game_raw = row["Game Info"] if "Game Info" in df.columns else None
        injured = bool(
            "Injury" in df.columns and is_inactive_injury(row.get("Injury", ""))
        )
        ownership = None
        for col in ("Ownership", "Projected Ownership", "Own%", "Own"):
            if col in df.columns:
                ownership = _ownership_fraction(row[col])
                if ownership is not None:
                    break

        if contest_format is ContestFormat.SHOWDOWN:
            roster_pos = str(row.get("Roster Position", row.get("Position", "FLEX"))).strip().upper()
            slot = "CPT" if roster_pos == "CPT" else "FLEX"
            football_pos = str(row["Position"]).split("/")[0].strip().upper()
            if football_pos in {"CPT", "FLEX"}:
                # Fallback when Position only carries the slot label.
                football_pos = str(row.get("FootballPosition", "FLEX")).split("/")[0].strip().upper()
            fppg = projection * (1.5 if slot == "CPT" else 1.0)
            players.append(
                Player(
                    str(row["ID"]),
                    first,
                    last,
                    [slot],
                    str(row["TeamAbbrev"]),
                    float(row["Salary"]),
                    fppg,
                    game_info=_parse_game_info(game_raw, game_cache),
                    min_exposure=min_exposure,
                    max_exposure=max_exposure,
                    projected_ownership=ownership,
                    is_injured=injured,
                    original_positions=[football_pos] if football_pos else None,
                )
            )
        else:
            players.append(
                Player(
                    str(row["ID"]),
                    first,
                    last,
                    [str(row["Position"])],
                    str(row["TeamAbbrev"]),
                    float(row["Salary"]),
                    projection,
                    game_info=_parse_game_info(game_raw, game_cache),
                    min_exposure=min_exposure,
                    max_exposure=max_exposure,
                    projected_ownership=ownership,
                    is_injured=injured,
                )
            )
    return players


class BaseNFLOptimizer:
    """Shared load / exposure / jitter / format helpers."""

    contest_format: str = ContestFormat.CLASSIC.value
    roster_slots: Sequence[str] = CLASSIC_ROSTER_SLOTS
    site = Site.DRAFTKINGS
    sport = Sport.FOOTBALL
    salary_cap: int = DK_SALARY_CAP

    def __init__(self) -> None:
        self._players: List[Player] = []
        self._player_df: Optional[pd.DataFrame] = None
        self.lineup_count: int = 1
        self.min_exposure: Optional[float] = None
        self.max_exposure: Optional[float] = None
        self.max_repeating_players: Optional[int] = None
        self.exclude_vs_dst: bool = False
        self.max_cumulative_ownership: Optional[float] = None
        self.jitter_pct: Optional[Tuple[float, float]] = None
        self.position_jitter_sds: Optional[Dict[str, float]] = None
        self.jitter_seed: Optional[int] = DEFAULT_JITTER_SEED
        self.min_salary_cap: Optional[int] = None
        self.max_salary_cap: Optional[int] = None
        # Full-cap tier floor. Generate reads this when tiered salary is on.
        self.standard_tier_floor: int = STANDARD_TIER_FLOOR
        # Drop OUT / IR / Doubtful players. Questionable players stay eligible.
        self.exclude_inactive: bool = True
        # Player IDs the user forced into the lineup. Salary floors skip these.
        self.locked_player_ids: set[str] = set()
        # None leaves the tight-end count uncapped. Classic presets set this to 1.
        self.max_tes: Optional[int] = None
        self._ownership_cap_note: Optional[str] = None
        # Set by a multi-batch portfolio (tiers or game scripts). None means
        # this generate() call is the whole exported set.
        self.portfolio_size: Optional[int] = None
        self.portfolio_lineups: Optional[List[pd.DataFrame]] = None
        self._inside_portfolio: bool = False
        self.last_shortfall = None
        self.last_min_report = None
        self._min_targets: Dict[tuple, int] = {}
        self._min_allowed: Dict[tuple, Optional[int]] = {}
        self._min_positions: Dict[tuple, frozenset] = {}
        self._min_names: Dict[tuple, str] = {}
        self._min_teams: Dict[tuple, str] = {}
        self._min_position_labels: Dict[tuple, str] = {}
        self._min_priority: Dict[tuple, float] = {}
        self._min_slot_defs: tuple = ()
        self._solver_constraint_notes: List[str] = []
        # Jittered pool captured before lineup rules run. Rules do not edit it.
        self.last_projected_frame: Optional[pd.DataFrame] = None
        # Optional UI hook. None leaves generation unchanged. The argument is
        # how many lineups this portfolio has produced in the current attempt.
        self.on_lineup_progress: Optional[Callable[[int], None]] = None
        # Set when a lock is kept even though Max Exp % is below 100.
        self.last_lock_exposure_note: Optional[str] = None
        # Capacity attribution turns per-player Max Exp % off with the global cap.
        self._ignore_player_max_exposure: bool = False
        # Empty / off leaves every seed-42 solve on the previous model.
        self.player_groups: tuple[PlayerGroupRule, ...] = ()
        self.no_same_team_rbs: bool = False

    def set_player_groups(self, rules: Optional[Sequence[PlayerGroupRule]]) -> None:
        """Replace the player-group rules. Empty clears them."""
        self.player_groups = tuple(rules or ())

    def _apply_player_groups(self, optimizer) -> None:
        """Cap named player groups inside the solve. Projections are not edited."""
        install_player_group_rules(optimizer, self.player_groups)

    def _player_group_block_message(self) -> Optional[str]:
        """Pre-solve conflict text, or None when the active groups can still run."""
        rules = active_rules(self.player_groups)
        if not rules and not bool(getattr(self, "no_same_team_rbs", False)):
            return None
        pool = self._player_df
        report = validate_player_groups(
            rules,
            pool,
            locked_ids=self.locked_player_ids,
        )
        if report.errors:
            return " ".join(report.errors)
        return None

    def _player_group_infeasible_message(self) -> Optional[str]:
        rules = active_rules(self.player_groups)
        no_same = bool(getattr(self, "no_same_team_rbs", False))
        if not rules and not no_same:
            return None
        return infeasible_group_message(rules, no_same_team_rbs=no_same)

    def set_locked_players(self, player_ids: Optional[Sequence[str]]) -> None:
        """Force these player IDs into the lineup. Empty clears the locks."""
        self.locked_player_ids = {str(player_id) for player_id in (player_ids or [])}

    def load_from_csv(self, path: Union[str, Path]) -> pd.DataFrame:
        df = parse_dk_csv(path, contest_format=ContestFormat(self.contest_format))
        return self.load_from_dataframe(df)

    def set_exclude_inactive(self, exclude: bool) -> None:
        """When true, players who will not play are removed before the solve."""
        self.exclude_inactive = bool(exclude)

    def load_from_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        pool = df.copy()
        if self.exclude_inactive:
            pool = drop_inactive_players(pool)
            if pool.empty:
                raise RuntimeError(
                    "No active players left after excluding players who will not play."
                )
        self._player_df = pool
        self._players = dataframe_to_players(
            self._player_df,
            contest_format=ContestFormat(self.contest_format),
            # The portfolio rule counts a person once. pydfs would round a
            # global minimum separately for a captain row and a flex row.
            min_exposure=None,
            max_exposure=self.max_exposure,
        )
        return self._player_df

    def set_lineup_count(self, n: int) -> None:
        if not 1 <= int(n) <= 150:
            raise ValueError("lineup_count must be between 1 and 150")
        self.lineup_count = int(n)

    def set_exposure_limits(
        self,
        min_exposure_pct: Optional[float] = None,
        max_exposure_pct: Optional[float] = None,
    ) -> None:
        """Set global min/max player exposure as percentages (0–100)."""
        self.min_exposure = None if min_exposure_pct is None else float(min_exposure_pct) / 100.0
        self.max_exposure = None if max_exposure_pct is None else float(max_exposure_pct) / 100.0
        if self.min_exposure is not None and not 0.0 <= self.min_exposure <= 1.0:
            raise ValueError("min exposure must be between 0 and 100")
        if self.max_exposure is not None and not 0.0 <= self.max_exposure <= 1.0:
            raise ValueError("max exposure must be between 0 and 100")
        if (
            self.min_exposure is not None
            and self.max_exposure is not None
            and self.min_exposure > self.max_exposure
        ):
            raise ValueError("min exposure cannot exceed max exposure")
        if self._player_df is not None:
            self.load_from_dataframe(self._player_df)

    def set_max_repeating_players(self, n: Optional[int]) -> None:
        if n is not None and n < 0:
            raise ValueError("max_repeating_players must be >= 0")
        self.max_repeating_players = n

    def set_min_salary_cap(self, min_salary: Optional[int]) -> None:
        """Minimum roster salary. ``None`` removes the floor."""
        if min_salary is None:
            self.min_salary_cap = None
            return
        value = int(min_salary)
        if value < 0:
            raise ValueError("min salary cap must be >= 0")
        self.min_salary_cap = value

    def set_max_salary_cap(self, max_salary: Optional[int]) -> None:
        """Maximum roster salary (solver budget). ``None`` uses the site cap."""
        if max_salary is None:
            self.max_salary_cap = None
            return
        value = int(max_salary)
        if value <= 0:
            raise ValueError("max salary cap must be positive")
        self.max_salary_cap = value

    def _apply_salary_caps(self, pydfs_optimizer) -> None:
        """Push the current salary window onto a pydfs optimizer."""
        if self.max_salary_cap is not None:
            pydfs_optimizer.settings.budget = int(self.max_salary_cap)
        if self.min_salary_cap is not None:
            pydfs_optimizer.set_min_salary_cap(float(self.min_salary_cap))

    def _apply_injury_filter(self, pydfs_optimizer) -> None:
        """Keep injured players only when the user has chosen to include them."""
        pydfs_optimizer.player_pool.with_injured = not self.exclude_inactive

    def _apply_locked_players(self, optimizer) -> None:
        """Force user-locked players in after salary floors have removed punts."""
        if not self.locked_player_ids:
            return
        removed = optimizer.player_pool.removed_players
        for player_id in self.locked_player_ids:
            player = optimizer.player_pool.get_player_by_id(player_id)
            if player is None or player in removed:
                continue
            # pydfs stops forcing a lock once max exposure is reached, and it
            # refuses a lock whose max is 0. A lock is every lineup.
            player.max_exposure = 1.0
            if player in optimizer.player_pool.locked_players:
                continue
            optimizer.player_pool.lock_player(player)

    def _apply_te_limit(self, optimizer, players: Sequence[Player]) -> None:
        """Cap tight ends in one lineup. Locked tight ends are never removed.

        The group counts roster rows. Showdown captain and flex of the same
        person are two rows, and person uniqueness already keeps one of them.
        A lock past the cap is refused before the solve, with the locks left
        in place, instead of dropping one to make the model feasible.
        """
        cap = self.max_tes
        if cap is None:
            return
        limit = int(cap)
        if limit < 1:
            raise ValueError("Max TEs must be at least 1, or Off.")
        active = _players_still_in_pool(optimizer, players)
        tight = [player for player in active if "TE" in _football_position_set(player)]
        locked_ids = {str(player_id) for player_id in self.locked_player_ids}
        locked_names: List[str] = []
        seen: set[tuple] = set()
        for player in tight:
            if str(player.id) not in locked_ids:
                continue
            key = player_person_key(player)
            if key in seen:
                continue
            seen.add(key)
            locked_names.append(str(player.full_name).strip() or str(player.id))
        if len(seen) > limit:
            listed = ", ".join(locked_names)
            raise RuntimeError(
                f"Max TEs is {limit}, but {len(seen)} tight ends are locked ({listed}). "
                "Unlock a tight end or raise Max TEs. No locked player was removed."
            )
        people = {player_person_key(player) for player in tight}
        if len(people) <= limit:
            return
        optimizer.add_players_group(PlayersGroup(tight, max_from_group=limit))

    def _exposure_lock_keys(self, players: Sequence[Player]) -> set:
        """People a lock keeps at 100% exposure.

        Showdown captain and flex rows share one key, so a lock on either
        row covers the person. Captain locks are included even when the
        captain row is the only id stored.
        """
        keys = set(getattr(self, "_captain_lock_keys", ()) or ())
        locked_ids = self.locked_player_ids
        if not locked_ids:
            return keys
        for player in players:
            if str(player.id) not in locked_ids:
                continue
            key = player_person_key(player)
            if key[0]:
                keys.add(key)
        frame = self._player_df
        if frame is None or frame.empty or "ID" not in getattr(frame, "columns", ()):
            return keys
        team_col = "TeamAbbrev" if "TeamAbbrev" in frame.columns else "Team"
        for _, row in frame.iterrows():
            if str(row.get("ID")) not in locked_ids:
                continue
            key = person_key(
                row.get("Name"),
                row.get(team_col) if team_col in frame.columns else "",
                row.get("Position"),
            )
            if key[0]:
                keys.add(key)
        return keys

    def _locked_quarterback_teams(self, players: Sequence[Player]) -> set[str]:
        """Teams whose quarterback is locked. The stack cap does not apply."""
        locked_ids = self.locked_player_ids
        if not locked_ids:
            return set()
        teams: set[str] = set()
        for player in players:
            if str(player.id) not in locked_ids:
                continue
            positions = _player_positions(player) | set(_football_position_set(player))
            if "QB" not in positions:
                continue
            team = str(player.team or "").strip()
            if team:
                teams.add(team)
        return teams

    def _locked_quarterback_teams_from_pool(self) -> Tuple[str, ...]:
        """Locked quarterback teams, read from the salary pool."""
        frame = self._player_df
        locked = self.locked_player_ids
        if frame is None or frame.empty or not locked or "ID" not in frame.columns:
            return ()
        team_col = "TeamAbbrev" if "TeamAbbrev" in frame.columns else "Team"
        found: List[str] = []
        for _, row in frame.iterrows():
            if str(row.get("ID")) not in locked:
                continue
            position = str(row.get("Position") or "").split("/")[0].strip().upper()
            if position != "QB":
                continue
            team = str(row.get(team_col) or "").strip()
            if team and team not in found:
                found.append(team)
        return tuple(found)

    def _players_for_optimize(self) -> List[Player]:
        if self._player_df is None or not self._players:
            raise RuntimeError("No players loaded. Call load_from_csv or load_from_dataframe first.")
        jittered = apply_projection_jitter(
            self._player_df,
            jitter_pct=self.jitter_pct,
            position_jitter_sds=self.position_jitter_sds,
            seed=self.jitter_seed,
        )
        self.last_projected_frame = jittered.copy()
        return dataframe_to_players(
            jittered,
            contest_format=ContestFormat(self.contest_format),
            min_exposure=None,
            max_exposure=self.max_exposure,
        )

    def _apply_ownership_cap(self, optimizer) -> None:
        """Cumulative ownership ≤ cap / roster size, when any ownership exists.

        pydfs only counts players who have a number, which is the same rule as
        before the warning. No ownership at all leaves the cap off and names
        that. A partial pool still applies the cap and names the count.
        Coverage of 90% or more applies the cap with no message.
        """
        self._ownership_cap_note = None
        if self.max_cumulative_ownership is None:
            return
        pool = list(optimizer.player_pool.filtered_players)
        if not pool:
            return
        apply, note = ownership_cap_plan(pool)
        if note is not None:
            self._ownership_cap_note = note
        if not apply:
            return
        roster_size = len(self.roster_slots)
        # pydfs enforces average ownership ≤ max_projected_ownership.
        avg_cap = float(self.max_cumulative_ownership) / float(roster_size)
        optimizer.set_projected_ownership(max_projected_ownership=avg_cap)

    def _apply_exclude_vs_dst(self, optimizer) -> None:
        if not self.exclude_vs_dst:
            return
        if not optimizer.player_pool.games:
            return
        optimizer.restrict_positions_for_opposing_team(
            ["DST"],
            list(SKILL_POSITIONS),
            max_allowed=0,
        )

    def _game_info_by_id(self) -> dict[str, object]:
        pool = self._player_df
        if pool is None or pool.empty or "ID" not in pool.columns or "Game Info" not in pool.columns:
            return {}
        return {
            str(player_id): game
            for player_id, game in zip(pool["ID"].tolist(), pool["Game Info"].tolist())
        }

    def format_lineup(self, lineup) -> pd.DataFrame:
        """Format a pydfs Lineup as a roster DataFrame."""
        classic = ContestFormat(self.contest_format) is ContestFormat.CLASSIC
        game_by_id = self._game_info_by_id() if classic else {}
        rows = []
        for player in lineup.lineup:
            football_pos = (
                "/".join(player.original_positions)
                if getattr(player, "original_positions", None)
                else "/".join(player.positions)
            )
            row = {
                "Slot": player.lineup_position,
                "ID": player.id,
                "Name": player.full_name,
                "Name + ID": f"{player.full_name} ({player.id})",
                "Position": football_pos,
                "Team": player.team,
                "Salary": int(player.salary),
                "Projection": float(player.fppg),
                "Opponent": _opponent_team(player) or "",
            }
            if classic:
                row["Game Info"] = game_by_id.get(str(player.id), "")
            rows.append(row)
        df = pd.DataFrame(rows)
        spent = int(lineup.salary_costs)
        df.attrs["salary"] = spent
        df.attrs["projection"] = float(lineup.fantasy_points_projection)
        df.attrs["salary_remaining"] = int(self.salary_cap) - spent
        if classic:
            df = order_classic_flex(df)
        return df

    def _prior_frames(self, existing: Optional[Sequence[pd.DataFrame]]) -> List[pd.DataFrame]:
        if existing is not None:
            return [frame for frame in existing if frame is not None]
        stored = self.portfolio_lineups or []
        return [frame for frame in stored if frame is not None]

    def _active_overlap_cap(self) -> Optional[int]:
        """Overlap cap for this format after slate tightening, if any."""
        if ContestFormat(self.contest_format) is ContestFormat.CLASSIC:
            return getattr(self, "last_overlap_cap", self.max_repeating_players)
        return self.max_repeating_players

    def _arm_portfolio_rule(
        self,
        pydfs_optimizer,
        players: Sequence[Player],
        prior_frames: Sequence[pd.DataFrame],
        batch_size: int,
        *,
        relax_min: bool = False,
        skip_min: Optional[Sequence[tuple]] = None,
        use_min_groups: bool = True,
    ) -> None:
        """Add identity limits when pydfs would count the wrong player or batch.

        ``relax_min`` keeps the max and overlap rules and adds no minimum
        constraint. A reserved set that cannot be rostered uses that path for
        the rest of the batch.
        """
        portfolio_size = int(self.portfolio_size or batch_size)
        overlap = self._active_overlap_cap()
        showdown = ContestFormat(self.contest_format) is ContestFormat.SHOWDOWN
        exposure = self.max_exposure
        kicker = getattr(self, "kicker_max_exposure", None)
        player_rates = self._player_max_rates()
        enforce_overlap = overlap is not None and (showdown or int(overlap) < 1)
        # Every batch, including the first tier and a single Classic solve.
        # pydfs allows one extra lineup when the percentage is not a whole number.
        # A blank Max Exp % leaves this equal to the global cap alone.
        enforce_exposure = exposure is not None or bool(player_rates)
        enforce_kicker = bool(showdown and kicker is not None)
        self._note_min_pool(pydfs_optimizer, portfolio_size)
        min_remaining, min_groups = self._min_batch_state(
            pydfs_optimizer,
            prior_frames,
            portfolio_size,
            skip_min=skip_min or (),
        )
        if not use_min_groups:
            min_groups = ()
        enforce_min = (not relax_min) and any(count > 0 for count in min_remaining.values())
        if not (enforce_overlap or enforce_exposure or enforce_kicker or enforce_min or relax_min):
            return
        allowance: Dict[tuple, int] = {}
        default_allowed = (
            appearances_allowed(exposure, portfolio_size) if exposure is not None else None
        )
        locked_keys = self._exposure_lock_keys(players)
        if player_rates:
            for player in players:
                key = player_person_key(player)
                if not key[0] or key in allowance:
                    continue
                allowed = self._person_allowed_appearances(
                    key,
                    portfolio_size,
                    default_allowed,
                    player_rates,
                )
                if allowed is not None:
                    allowance[key] = allowed
        if enforce_kicker:
            kicker_allowed = appearances_allowed(float(kicker), portfolio_size)
            for player in players:
                positions = set(getattr(player, "original_positions", None) or ())
                if "K" not in positions and "K" not in _player_positions(player):
                    continue
                key = player_person_key(player)
                if key in locked_keys:
                    continue
                current = allowance.get(key, default_allowed)
                if current is None:
                    allowance[key] = kicker_allowed
                else:
                    allowance[key] = min(int(current), kicker_allowed)
        used: Dict[tuple, int] = {}
        history = []
        for frame in prior_frames:
            identities = lineup_identities(frame)
            history.append(set(identities))
            for key in identities:
                used[key] = used.get(key, 0) + 1
        if locked_keys and (enforce_exposure or enforce_kicker):
            # A lock fills every lineup. Player, kicker, and cross-batch caps
            # must not ban that person, or the lock and the cap contradict.
            for player in players:
                key = player_person_key(player)
                if key in locked_keys:
                    allowance[key] = int(portfolio_size)
        if enforce_exposure or enforce_kicker:
            self._tighten_solver_exposure(
                players,
                used,
                batch_size,
                portfolio_size,
                default_allowed if exposure is not None else None,
                kicker if enforce_kicker else None,
                locked_keys,
                player_rates,
            )
        prior_count = len(prior_frames)
        pydfs_optimizer._portfolio_limits = PortfolioRuleState(
            portfolio_size=portfolio_size,
            overlap_cap=None if overlap is None else int(overlap),
            enforce_overlap=enforce_overlap,
            default_allowed=default_allowed if (exposure is not None or enforce_kicker) else None,
            allowance=allowance,
            prior_used=used,
            prior_history=history,
            min_remaining={} if relax_min else min_remaining,
            min_groups=() if relax_min else min_groups,
            min_after=max(0, portfolio_size - prior_count - int(batch_size)),
            min_batch=int(batch_size),
            min_relax=bool(relax_min),
            min_priority=dict(self._min_priority),
            min_roster=len(self._min_roster_slots()),
        )
        if enforce_overlap or enforce_exposure or enforce_kicker:
            pydfs_optimizer.add_new_rule(PortfolioIdentityRule)
        if enforce_min or relax_min:
            pydfs_optimizer.add_new_rule(PortfolioMinExposureRule)

    def _tighten_solver_exposure(
        self,
        players: Sequence[Player],
        used: Dict[tuple, int],
        batch_size: int,
        portfolio_size: int,
        default_allowed: Optional[int],
        kicker_rate: Optional[float],
        locked_keys: Optional[set] = None,
        player_rates: Optional[Mapping[tuple, float]] = None,
    ) -> None:
        """Set each player's pydfs rate so that strategy cannot beat the floor.

        The identity rule is the combined captain/flex count. This fraction
        stops a single row, and the first batch, from using pydfs's extra lineup.
        A locked player stays at 100%. pydfs would otherwise drop the lock
        once the batch rate is reached. An explicit Max Exp % replaces the
        global cap for that person, including a looser cap.
        """
        kicker_allowed = (
            None
            if kicker_rate is None
            else appearances_allowed(float(kicker_rate), portfolio_size)
        )
        rates = dict(player_rates or {})
        exempt = locked_keys if locked_keys is not None else self._exposure_lock_keys(players)
        for player in players:
            key = player_person_key(player)
            if key in exempt or str(player.id) in self.locked_player_ids:
                player.max_exposure = 1.0
                continue
            remaining_caps: List[int] = []
            person_allowed = self._person_allowed_appearances(
                key,
                portfolio_size,
                default_allowed,
                rates,
            )
            if person_allowed is not None:
                remaining_caps.append(int(person_allowed) - int(used.get(key, 0)))
            elif default_allowed is not None:
                remaining_caps.append(int(default_allowed) - int(used.get(key, 0)))
            if kicker_allowed is not None and self._player_is_kicker(player):
                remaining_caps.append(int(kicker_allowed) - int(used.get(key, 0)))
            if not remaining_caps:
                continue
            rate = solver_rate_for_remaining(min(remaining_caps), batch_size)
            current = player.max_exposure
            if key in rates:
                # Captain % and the kicker cap may already be tighter than the
                # global load. Do not raise those. A looser Max Exp % may raise
                # a player who still has the global rate.
                if (
                    current is not None
                    and (
                        self.max_exposure is None
                        or abs(float(current) - float(self.max_exposure)) > 1e-9
                    )
                    and float(current) < rate
                ):
                    continue
                player.max_exposure = rate
                continue
            if current is None or current > rate:
                player.max_exposure = rate

    @staticmethod
    def _player_is_kicker(player: Player) -> bool:
        positions = set(getattr(player, "original_positions", None) or ())
        if "K" in positions or "K" in _player_positions(player):
            return True
        return False

    def _note_lineup_progress(self, built: int) -> None:
        """Report a lineup as it is yielded. The solver result is unchanged."""
        callback = self.on_lineup_progress
        if callback is None:
            return
        callback(int(built))

    def _consume_lineups(self, pydfs_optimizer, count: int, players: Sequence[Player], prior_frames: Sequence[pd.DataFrame]):
        """Run one pydfs batch. A partial result is kept; an empty one is raised.

        When a minimum makes the next lineup infeasible, that minimum is
        relaxed for the rest of this batch and the solve continues. Later
        batches still reserve whatever appearances remain. A max is not raised.
        """
        saved_max = [(player, player.max_exposure) for player in players]
        self._arm_portfolio_rule(pydfs_optimizer, players, prior_frames, count)
        exclude = self._overlap_exclude(pydfs_optimizer, prior_frames)
        raw = []
        remaining = int(count)
        relaxed = False
        self._solver_constraint_notes = []
        while remaining > 0:
            if _capacity_deadline_reached():
                break
            produced = []
            try:
                for lineup in pydfs_optimizer.optimize(
                    remaining,
                    max_exposure=self.max_exposure,
                    exclude_lineups=exclude,
                ):
                    produced.append(lineup)
                    self._note_lineup_progress(len(prior_frames) + len(raw) + len(produced))
                    if _capacity_deadline_reached():
                        break
                raw.extend(produced)
                break
            except GenerateLineupException as exc:
                self._solver_constraint_notes = list(getattr(exc, "invalid_constraints", []) or [])
                raw.extend(produced)
                if capacity_timed_out():
                    break
                remaining = int(count) - len(raw)
                if relaxed or remaining <= 0 or not self._min_targets:
                    if not raw:
                        raise
                    break
                relaxed = True
                partial = [self.format_lineup(lineup) for lineup in raw]
                carried = list(prior_frames) + partial
                raw.extend(
                    self._consume_min_line_by_line(
                        pydfs_optimizer,
                        players,
                        carried,
                        remaining,
                        saved_max,
                    )
                )
                break
        if len(raw) >= int(count):
            self._solver_constraint_notes = []
        return raw

    def _consume_min_line_by_line(
        self,
        pydfs_optimizer,
        players: Sequence[Player],
        prior_frames: Sequence[pd.DataFrame],
        count: int,
        saved_max: Sequence[tuple],
    ):
        """Place each remaining lineup, dropping one reserved player at a time.

        A reserved set that does not fit is reduced by the lowest projection
        first. Players who still fit stay reserved. The whole minimum is
        dropped only when no reserved player can be added to that lineup.
        """
        built = []
        carried = list(prior_frames)
        for _ in range(int(count)):
            skipped: List[tuple] = []
            use_groups = True
            placed = False
            while not placed:
                for player, rate in saved_max:
                    player.max_exposure = rate
                self._arm_portfolio_rule(
                    pydfs_optimizer,
                    players,
                    carried,
                    1,
                    skip_min=skipped,
                    use_min_groups=use_groups,
                )
                exclude = self._overlap_exclude(
                    pydfs_optimizer,
                    carried,
                    include_uniqueness=True,
                )
                try:
                    lineup = next(
                        pydfs_optimizer.optimize(
                            1,
                            max_exposure=self.max_exposure,
                            exclude_lineups=exclude,
                        )
                    )
                except GenerateLineupException as exc:
                    self._solver_constraint_notes = list(
                        getattr(exc, "invalid_constraints", []) or []
                    )
                    state = getattr(pydfs_optimizer, "_portfolio_limits", None)
                    if use_groups and state is not None and state.min_groups:
                        use_groups = False
                        continue
                    forced = []
                    if state is not None and not state.min_relax:
                        left = 1 + int(state.min_after)
                        forced = [
                            key
                            for key, need in state.min_remaining.items()
                            if int(need) >= left and key not in skipped
                        ]
                        # Overflow locks are not only the deadline set. Drop the
                        # lowest projection still being required.
                        if not forced:
                            forced = [
                                key
                                for key, need in state.min_remaining.items()
                                if int(need) > 0 and key not in skipped
                            ]
                    if forced:
                        skipped.append(self._lowest_projection_identity(players, forced))
                        continue
                    for player, rate in saved_max:
                        player.max_exposure = rate
                    self._arm_portfolio_rule(
                        pydfs_optimizer,
                        players,
                        carried,
                        1,
                        relax_min=True,
                    )
                    exclude = self._overlap_exclude(
                        pydfs_optimizer,
                        carried,
                        include_uniqueness=True,
                    )
                    try:
                        lineup = next(
                            pydfs_optimizer.optimize(
                                1,
                                max_exposure=self.max_exposure,
                                exclude_lineups=exclude,
                            )
                        )
                    except GenerateLineupException as inner:
                        self._solver_constraint_notes = list(
                            getattr(inner, "invalid_constraints", []) or []
                        )
                        return built
                built.append(lineup)
                carried.append(self.format_lineup(lineup))
                self._note_lineup_progress(len(carried))
                placed = True
        return built

    def _lowest_projection_identity(self, players: Sequence[Player], keys: Sequence[tuple]) -> tuple:
        wanted = set(keys)
        best_key = next(iter(wanted))
        best_score = None
        for player in players:
            key = player_person_key(player)
            if key not in wanted:
                continue
            score = float(player.fppg)
            if "CPT" in getattr(player, "positions", ()):
                score = score / 1.5
            if best_score is None or score < best_score:
                best_score = score
                best_key = key
        return best_key

    def _overlap_exclude(self, pydfs_optimizer, frames: Sequence[pd.DataFrame], *, include_uniqueness: bool = False):
        """Prior lineups passed into pydfs, when this batch has to see them."""
        if not frames:
            return None
        overlap = self._active_overlap_cap()
        classic_overlap = (
            ContestFormat(self.contest_format) is not ContestFormat.SHOWDOWN
            and overlap is not None
            and int(overlap) >= 1
        )
        if not classic_overlap and not include_uniqueness:
            return None
        available = pydfs_optimizer.player_pool.filtered_players
        return _lineups_for_overlap(frames, available) or None

    def _limits_configured(self) -> bool:
        if self.max_exposure is not None or self.min_exposure is not None:
            return True
        if self._active_overlap_cap() is not None:
            return True
        if getattr(self, "last_stack_exposure", None) is not None:
            return True
        if getattr(self, "kicker_max_exposure", None) is not None:
            return True
        if self._player_max_rates():
            return True
        return False

    def _eligible_identities(self) -> List[tuple]:
        frame = self._player_df
        if frame is None or frame.empty or "Name" not in frame.columns:
            return []
        team_col = "TeamAbbrev" if "TeamAbbrev" in frame.columns else "Team"
        found: List[tuple] = []
        seen = set()
        teams = frame[team_col] if team_col in frame.columns else [""] * len(frame)
        positions = frame["Position"] if "Position" in frame.columns else [None] * len(frame)
        for name, team, position in zip(frame["Name"], teams, positions):
            key = person_key(name, team, position)
            if not key[0] or key in seen:
                continue
            seen.add(key)
            found.append(key)
        return found

    def _stack_spec(self) -> Tuple[Tuple[str, ...], ...]:
        if not getattr(self, "enable_qb_stack", False):
            return ()
        return normalize_stack_spec(self._qb_stack_positions())

    def _display_names(self) -> Dict[tuple, str]:
        frame = self._player_df
        names: Dict[tuple, str] = {}
        if frame is None or frame.empty or "Name" not in frame.columns:
            return names
        team_col = "TeamAbbrev" if "TeamAbbrev" in frame.columns else "Team"
        teams = frame[team_col] if team_col in frame.columns else [""] * len(frame)
        positions = frame["Position"] if "Position" in frame.columns else [None] * len(frame)
        for name, team, position in zip(frame["Name"], teams, positions):
            key = person_key(name, team, position)
            names.setdefault(key, str(name).strip())
        return names

    def explain_lineup_shortfall(self, lineups: Sequence[pd.DataFrame], requested: int):
        # Locks are 100% exposure, so a lock is not a conflict with the
        # player cap. A locked quarterback's team is not a stack-cap conflict.
        return explain_shortfall(
            lineups,
            requested=int(requested),
            overlap_cap=self._active_overlap_cap(),
            max_exposure=self.max_exposure,
            stack_exposure=getattr(self, "last_stack_exposure", None),
            stack_spec=self._stack_spec(),
            min_exposure=self.min_exposure,
            eligible=self._eligible_identities(),
            roster_size=len(self.roster_slots),
            locked=tuple(self._exposure_lock_keys(())),
            solver_constraints=self._solver_constraint_notes,
            display_names=self._display_names(),
            stack_exempt_teams=tuple(self._locked_quarterback_teams_from_pool()),
        )

    def _reset_min_tracking(self) -> None:
        self._min_targets = {}
        self._min_allowed = {}
        self._min_positions = {}
        self._min_names = {}
        self._min_teams = {}
        self._min_position_labels = {}
        self._min_priority = {}
        self._min_slot_defs = ()
        self.last_min_report = None

    def _min_roster_slots(self):
        if ContestFormat(self.contest_format) is ContestFormat.SHOWDOWN and hasattr(self, "_captain_positions_allowed"):
            return showdown_roster_slots(self._captain_positions_allowed())
        if ContestFormat(self.contest_format) is ContestFormat.SHOWDOWN:
            return showdown_roster_slots(("QB", "RB", "WR", "TE"))
        return classic_roster_slots(getattr(self, "flex_positions", None))

    def _note_min_pool(self, pydfs_optimizer, portfolio_size: int) -> None:
        """Remember every eligible identity's requested minimum.

        Later batches add players the earlier salary window had removed.
        Players who are never eligible are not given a minimum.
        """
        if self.min_exposure is None or float(self.min_exposure) <= 0.0:
            return
        needed = appearances_needed(self.min_exposure, portfolio_size)
        if needed <= 0:
            return
        self._min_slot_defs = self._min_roster_slots()
        present_players = list(pydfs_optimizer.player_pool.filtered_players)
        locked_keys = self._exposure_lock_keys(present_players)
        for player in present_players:
            key = player_person_key(player)
            if not key[0]:
                continue
            positions = _football_position_set(player)
            score = float(player.fppg)
            if "CPT" in getattr(player, "positions", ()):
                score = score / 1.5
            current_score = self._min_priority.get(key)
            self._min_priority[key] = score if current_score is None else min(current_score, score)
            self._min_targets[key] = needed
            self._min_names.setdefault(key, str(player.full_name).strip())
            self._min_teams.setdefault(key, str(player.team or "").strip().upper())
            self._min_positions[key] = self._min_positions.get(key, frozenset()) | positions
            self._min_position_labels[key] = "/".join(sorted(self._min_positions[key]))
            # A lock is allowed in every lineup. The max must not shrink it.
            if key in locked_keys:
                allowance = None
            else:
                allowance = self._identity_allowance(player, portfolio_size)
            current = self._min_allowed.get(key, allowance)
            if allowance is None:
                self._min_allowed.setdefault(key, None)
            elif current is None:
                self._min_allowed[key] = allowance
            else:
                self._min_allowed[key] = min(int(current), int(allowance))

    def _identity_allowance(self, player: Player, portfolio_size: int) -> Optional[int]:
        """Identity cap from the player max, the global max, and a kicker cap.

        Captain % is not an identity cap. An explicit Max Exp % replaces the
        global max for that person.
        """
        caps: List[int] = []
        key = player_person_key(player)
        allowed = self._person_allowed_appearances(
            key,
            portfolio_size,
            None if self.max_exposure is None else appearances_allowed(self.max_exposure, portfolio_size),
            self._player_max_rates(),
        )
        if allowed is not None:
            caps.append(allowed)
        kicker = getattr(self, "kicker_max_exposure", None)
        if kicker is not None and self._player_is_kicker(player):
            caps.append(appearances_allowed(float(kicker), portfolio_size))
        if not caps:
            return None
        return min(caps)

    def _player_max_rates(self) -> Dict[tuple, float]:
        """Explicit per-player Max Exp % values. Empty when every cell is blank."""
        if getattr(self, "_capacity_singles", False) or getattr(
            self, "_ignore_player_max_exposure", False
        ):
            return {}
        return _player_max_exposure_rates(self._player_df)

    def _person_allowed_appearances(
        self,
        key: tuple,
        portfolio_size: int,
        default_allowed: Optional[int],
        player_rates: Mapping[tuple, float],
    ) -> Optional[int]:
        """Appearances this person may take. ``None`` means no player cap."""
        if key in player_rates:
            return appearances_allowed(player_rates[key], portfolio_size)
        return default_allowed

    def _min_batch_state(
        self,
        pydfs_optimizer,
        prior_frames: Sequence[pd.DataFrame],
        portfolio_size: int,
        skip_min: Sequence[tuple] = (),
    ):
        used = exposure_counts(prior_frames)
        present = {
            player_person_key(player)
            for player in pydfs_optimizer.player_pool.filtered_players
        }
        skipped = set(skip_min)
        remaining: Dict[tuple, int] = {}
        for key, needed in self._min_targets.items():
            if key not in present or key in skipped:
                continue
            still = max(0, int(needed) - int(used.get(key, 0)))
            cap = self._min_allowed.get(key)
            if cap is not None:
                room = max(0, int(cap) - int(used.get(key, 0)))
                still = min(still, room)
            if still > 0:
                remaining[key] = still
        positions = {
            key: self._min_positions.get(key, frozenset())
            for key in remaining
        }
        extra = []
        for attr, token in (
            ("max_kickers", "K"),
            ("max_dst", "DST"),
            ("max_quarterbacks", "QB"),
            ("max_tes", "TE"),
        ):
            value = getattr(self, attr, None)
            if value is not None:
                extra.append((frozenset({token}), int(value)))
        groups = min_force_groups(positions, self._min_roster_slots(), extra)
        return remaining, groups

    def _limit_failure_message(self) -> str:
        parts = []
        if self.last_shortfall is not None and self.last_shortfall.message:
            parts.append(self.last_shortfall.message)
        report = self.last_min_report
        if report is not None and report.message:
            parts.append(report.message)
        construction = getattr(self, "last_construction_report", None)
        if construction is not None and construction.message:
            parts.append(construction.message)
        return " ".join(parts) or "The solver could not build a lineup."

    def _finalize_min_report(self, lineups: Sequence[pd.DataFrame], requested: int) -> None:
        if not self._min_targets or self.min_exposure is None or float(self.min_exposure) <= 0.0:
            self.last_min_report = None
            return
        self.last_min_report = evaluate_min_exposure(
            lineups,
            needed=self._min_targets,
            allowed=self._min_allowed,
            positions=self._min_positions,
            slots=self._min_slot_defs or self._min_roster_slots(),
            requested=int(requested),
            names=self._min_names,
            teams=self._min_teams,
            position_labels=self._min_position_labels,
        )

    def _publish_ownership_note(self) -> None:
        """Attach a skipped ownership cap to the report. Classic finalize does this itself."""
        note = getattr(self, "_ownership_cap_note", None)
        if not note:
            return
        existing = getattr(self, "last_construction_report", None)
        messages = list(existing.messages) if existing is not None else []
        if note in messages:
            return
        messages.append(note)
        applied = existing.applied if existing is not None else ConstructionSettings()
        self.last_construction_report = report_from_messages(messages, applied)

    def _finish_shortfall(self, frames: Sequence[pd.DataFrame], requested: int) -> None:
        if self._inside_portfolio:
            return
        self._finalize_min_report(frames, requested)
        finalize_rules = getattr(self, "_finalize_construction_report", None)
        if finalize_rules is not None:
            finalize_rules(frames)
        if len(frames) >= int(requested):
            self.last_shortfall = None
            return
        self.last_shortfall = self.explain_lineup_shortfall(frames, requested)

    def generate_lineups_table(self, n: Optional[int] = None) -> pd.DataFrame:
        """Generate lineups and return a single multi-lineup summary table."""
        lineups = self.generate_lineups(n=n)
        frames = []
        for idx, lu in enumerate(lineups, start=1):
            frame = lu.copy()
            frame.insert(0, "Lineup", idx)
            frame["LineupSalary"] = lu.attrs.get("salary")
            frame["LineupProjection"] = lu.attrs.get("projection")
            frames.append(frame)
        if not frames:
            return pd.DataFrame(columns=["Lineup", *self.roster_slots])
        return pd.concat(frames, ignore_index=True)

    def generate_lineups(self, n: Optional[int] = None) -> List[pd.DataFrame]:
        raise NotImplementedError


def showdown_lineup_grid(
    lineups: Sequence[pd.DataFrame],
    *,
    salary_cap: int = DK_SALARY_CAP,
) -> pd.DataFrame:
    """One row per Showdown lineup: captain, each flex player, then salary and projection."""
    flex_count = len(SHOWDOWN_ROSTER_SLOTS) - 1
    rows = []
    for index, lineup in enumerate(lineups, start=1):
        lineup = order_showdown_roster(lineup)
        slot = lineup["Slot"].astype(str).str.strip().str.upper()
        captain = lineup.loc[slot.eq("CPT")]
        flex = lineup.loc[~slot.eq("CPT")]
        players = [_showdown_player_label(row) for _, row in flex.iterrows()]
        players = (players + [""] * flex_count)[:flex_count]
        spent = int(lineup.attrs.get("salary", int(lineup["Salary"].sum())))
        if "salary_remaining" in lineup.attrs:
            remaining = int(lineup.attrs["salary_remaining"])
        else:
            remaining = int(salary_cap) - spent
        projection = float(
            lineup.attrs.get("projection", float(lineup["Projection"].sum()))
        )
        row = {
            "Lineup": index,
            "Captain": _showdown_player_label(captain.iloc[0]) if not captain.empty else "",
        }
        row.update({f"FLEX {number}": name for number, name in enumerate(players, start=1)})
        row["Salary"] = spent
        row["Salary Remaining ($)"] = remaining
        row["Projection"] = projection
        rows.append(row)
    columns = [
        "Lineup",
        "Captain",
        *[f"FLEX {number}" for number in range(1, flex_count + 1)],
        "Salary",
        "Salary Remaining ($)",
        "Projection",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


def _showdown_player_label(row: pd.Series) -> str:
    name = str(row.get("Name") or "").strip()
    team = str(row.get("Team") or "").strip()
    if team and team.casefold() != "nan":
        return f"{name} ({team})"
    return name


def drop_backup_players(pool: pd.DataFrame) -> pd.DataFrame:
    """Keep the top Sleeper depth-chart player at each spot.

    Quarterback, running back, tight end, and kicker each keep their
    depth-chart leader. Wide receivers keep the leader at left, right, and
    slot. Defenses stay. When a team has no depth chart, every skill player
    stays except extra quarterbacks, and the highest projection is the one
    who remains.
    """
    if pool.empty or "Position" not in pool.columns or "TeamAbbrev" not in pool.columns:
        return pool
    positions = pool["Position"].map(_fantasy_position)
    if "DepthOrder" not in pool.columns or not pd.to_numeric(pool["DepthOrder"], errors="coerce").notna().any():
        return _one_quarterback_per_team(pool, positions)

    depth_order = pd.to_numeric(pool["DepthOrder"], errors="coerce")
    if "DepthPosition" in pool.columns:
        depth_pos = pool["DepthPosition"].astype(str).str.strip().str.upper()
    else:
        depth_pos = pd.Series("", index=pool.index)
    depth_pos = depth_pos.where(depth_order.notna(), "")
    teams = pool["TeamAbbrev"].astype(str).str.strip().str.upper()
    keep = positions.eq("DST").copy()
    slotted = depth_pos.ne("") & depth_order.notna()
    if slotted.any():
        slotted_frame = pd.DataFrame(
            {
                "_team": teams.loc[slotted],
                "_slot": depth_pos.loc[slotted],
                "_order": depth_order.loc[slotted],
            },
            index=pool.index[slotted],
        )
        for _, group in slotted_frame.groupby(["_team", "_slot"], sort=False):
            best = group["_order"].min()
            keep.loc[group.index[group["_order"] == best]] = True
    unslotted = ~slotted & ~positions.eq("DST")
    for idx in pool.index[unslotted]:
        charted = slotted & teams.eq(teams.loc[idx]) & positions.eq(positions.loc[idx])
        if not bool(charted.any()):
            keep.loc[idx] = True
    return _one_quarterback_per_team(pool.loc[keep].copy(), positions.loc[keep])


def _fantasy_position(value: object) -> str:
    token = str(value or "").split("/")[0].strip().upper()
    if token in {"DEF", "DST"}:
        return "DST"
    if token == "FB":
        return "RB"
    return token


def _one_quarterback_per_team(pool: pd.DataFrame, positions: pd.Series) -> pd.DataFrame:
    """Drop extra quarterbacks on teams that have no Sleeper depth chart."""
    if pool.empty:
        return pool
    is_qb = positions.reindex(pool.index).eq("QB")
    if not bool(is_qb.any()):
        return pool
    if "DepthOrder" in pool.columns:
        depth = pd.to_numeric(pool["DepthOrder"], errors="coerce")
    else:
        depth = pd.Series(pd.NA, index=pool.index, dtype="Float64")
    teams = pool["TeamAbbrev"].astype(str).str.strip().str.upper()
    proj_col = "Projection" if "Projection" in pool.columns else "AvgPointsPerGame"
    if proj_col not in pool.columns:
        return pool
    projection = pd.to_numeric(pool[proj_col], errors="coerce").fillna(0.0)
    drop_indexes: list = []
    quarterbacks = pool.loc[is_qb]
    for _, group_indexes in quarterbacks.groupby(teams.loc[is_qb], sort=False).groups.items():
        indexes = list(group_indexes)
        if depth.loc[indexes].notna().any() or len(indexes) <= 1:
            continue
        best = max(indexes, key=lambda idx: (float(projection.loc[idx]), str(pool.loc[idx, "Name"])))
        drop_indexes.extend(idx for idx in indexes if idx != best)
    if not drop_indexes:
        return pool
    return pool.drop(index=drop_indexes)


class NFLClassicOptimizer(BaseNFLOptimizer):
    """Configurable DraftKings NFL Classic lineup generator."""

    contest_format = ContestFormat.CLASSIC.value
    roster_slots = CLASSIC_ROSTER_SLOTS
    site = Site.DRAFTKINGS

    def __init__(self) -> None:
        super().__init__()
        self.enable_qb_stack: bool = False
        self.stack_pass_catchers: int = 1
        self.enable_bring_back: bool = False
        self.bring_back_position: str = "WR"
        # Double stacks must include a WR. Single stacks stay WR or TE.
        self.require_wr_in_stack: bool = False
        # Short slates tighten overlap and team-stack exposure.
        self.slate_aware_gpp: bool = False
        # None follows slate_aware_gpp so older callers keep the combined rule.
        # True/False is the independent UI toggle.
        self.short_slate_stack_cap: Optional[bool] = None
        self.short_slate_overlap_clamp: Optional[bool] = None
        # Classic drops backup skill players unless this is turned off.
        self.drop_backup_players: bool = True
        # When a construction rule makes the batch infeasible, drop that rule
        # and keep building. Off returns only strictly compliant lineups.
        self.relax_construction: bool = True
        self.last_game_count: int = 0
        self.last_overlap_cap: Optional[int] = None
        self.last_stack_exposure: Optional[float] = None
        # None keeps the DraftKings flex (RB, WR, or TE).
        self.flex_positions: Optional[Tuple[str, ...]] = None
        # None leaves cheap skill players eligible. Cash sets this to $4,200.
        self.min_skill_salary: Optional[int] = None
        # Classic cash. Off on GPP, so those solves stay on the previous model.
        self.pass_catcher_team_cap: bool = False
        self.strict_pass_catcher_cap: bool = False
        # Classic cash. A QB and an RB from the same team cannot share a lineup.
        self.ban_same_team_qb_rb: bool = False
        # Large-field lineup rules. Off leaves the solver on the previous path.
        self.primary_stack: bool = False
        self.primary_pass_catchers: int = 2
        self.primary_bring_backs: int = 1
        self.primary_game_min: int = 4
        self.primary_game_max: int = 5
        self.primary_bring_back_wr1: bool = False
        self.mini_stack: bool = False
        self.mini_stack_count: int = 1
        self.rb_dst_favorite: bool = False
        self.favorite_margin: float = 7.0
        self.ban_underdog_rbs: bool = False
        self.underdog_margin: float = 7.0
        self.ban_qb_favorite_window: bool = False
        self.qb_favorite_low: float = 7.0
        self.qb_favorite_high: float = 9.5
        self.max_dst_salary: Optional[int] = None
        # True keeps the favorite RB + DST salary exception. False is a hard cap.
        self.exempt_favorite_dst_salary: bool = True
        self.own_wr1: bool = False
        self.bring_back_top: bool = False
        self.own_wr1_share: float = 0.0
        self.bring_back_top_share: float = 0.0
        self.vegas_spreads: Dict[str, float] = {}
        self._construction_unmet: List[str] = []
        self._construction_dropped: set[str] = set()
        self._construction_applied: ConstructionSettings = ConstructionSettings()
        self.last_construction_report = None

    def set_vegas_spreads(self, lines: Optional[Mapping[str, object]]) -> None:
        """Store signed spreads for lineup rules. This does not change projections."""
        self.vegas_spreads = normalize_spreads(lines)

    def construction_settings(self) -> ConstructionSettings:
        return ConstructionSettings(
            primary_stack=bool(self.primary_stack),
            pass_catchers=int(self.primary_pass_catchers),
            bring_backs=int(self.primary_bring_backs),
            game_min=int(self.primary_game_min),
            game_max=int(self.primary_game_max),
            bring_back_wr1=bool(self.primary_bring_back_wr1),
            mini_stack=bool(self.mini_stack),
            mini_count=int(self.mini_stack_count),
            rb_dst_favorite=bool(self.rb_dst_favorite),
            favorite_margin=float(self.favorite_margin),
            ban_underdog_rbs=bool(self.ban_underdog_rbs),
            underdog_margin=float(self.underdog_margin),
            ban_qb_favorite_window=bool(self.ban_qb_favorite_window),
            qb_favorite_low=float(self.qb_favorite_low),
            qb_favorite_high=float(self.qb_favorite_high),
            max_dst_salary=(
                None if self.max_dst_salary is None else int(self.max_dst_salary)
            ),
            exempt_favorite_dst_salary=bool(self.exempt_favorite_dst_salary),
            own_wr1=bool(self.own_wr1),
            bring_back_top=bool(self.bring_back_top),
        )

    def _reset_construction_tracking(self) -> None:
        self._construction_unmet = []
        self._construction_dropped = set()
        self._construction_applied = ConstructionSettings()
        self.last_construction_report = None
        self._ownership_cap_note = None

    def _apply_lineup_construction(
        self,
        optimizer,
        players: Sequence[Player],
        *,
        skip: Optional[set[str]] = None,
        record: bool = True,
    ) -> None:
        """Add lineup rules that are still feasible. Projections are not edited."""
        settings = self.construction_settings()
        skipped = set(skip or ())
        if "primary" in skipped:
            settings = replace(settings, primary_stack=False, bring_back_wr1=False)
        if "mini" in skipped:
            settings = replace(settings, mini_stack=False)
        if "favorite" in skipped:
            settings = replace(settings, rb_dst_favorite=False)
        if "dogs" in skipped:
            settings = replace(settings, ban_underdog_rbs=False)
        if "qb_window" in skipped:
            settings = replace(settings, ban_qb_favorite_window=False)
        if "dst_salary" in skipped:
            settings = replace(settings, max_dst_salary=None)
        if "own_wr1" in skipped:
            settings = replace(settings, own_wr1=False)
        if "bring_top" in skipped:
            settings = replace(settings, bring_back_top=False)
        if not settings.any_enabled:
            self._construction_applied = settings
            return
        plan = plan_construction(
            players,
            settings,
            self.vegas_spreads,
            self.locked_player_ids,
        )
        active = _players_still_in_pool(optimizer, players)
        if plan.applied.ban_underdog_rbs:
            for player in underdog_running_backs(
                players,
                self.vegas_spreads,
                plan.applied.underdog_margin,
                self.locked_player_ids,
            ):
                optimizer.player_pool.remove_player(player)
        applied = plan.applied
        if applied.ban_qb_favorite_window:
            for player in quarterbacks_in_favorite_window(
                active,
                self.vegas_spreads,
                applied.qb_favorite_low,
                applied.qb_favorite_high,
                self.locked_player_ids,
            ):
                optimizer.player_pool.remove_player(player)
        if applied.max_dst_salary is not None:
            # The favorite rule already forces a same-team RB whenever this DST
            # is rostered, so leaving the DST in the pool exempts it only in
            # that pairing. The exemption toggle turns that exception off.
            # Every other over-cap DST is removed. Locked DSTs stay either way.
            exempt = dst_cap_exempt_ids(active, applied, self.vegas_spreads)
            if not dst_cap_leaves_a_defense(
                active, int(applied.max_dst_salary), self.locked_player_ids, exempt
            ):
                if record:
                    self._construction_unmet.append(
                        dst_salary_drop_message(int(applied.max_dst_salary))
                    )
                    self._construction_dropped.add("dst_salary")
                applied = replace(applied, max_dst_salary=None)
            else:
                for player in defenses_over_salary(
                    active,
                    int(applied.max_dst_salary),
                    self.locked_player_ids,
                    exempt,
                ):
                    optimizer.player_pool.remove_player(player)
        install_construction_rule(optimizer, applied, self.vegas_spreads)
        plan = replace(plan, applied=applied)
        self._construction_applied = plan.applied
        if record:
            self._construction_unmet.extend(plan.messages)
            self._construction_dropped.update(plan.dropped)

    def _finalize_construction_report(self, frames: Sequence[pd.DataFrame]) -> None:
        applied = self._construction_applied
        if "primary" in self._construction_dropped:
            applied = replace(applied, primary_stack=False, bring_back_wr1=False)
        if "mini" in self._construction_dropped:
            applied = replace(applied, mini_stack=False)
        if "favorite" in self._construction_dropped:
            applied = replace(applied, rb_dst_favorite=False)
        if "dogs" in self._construction_dropped:
            applied = replace(applied, ban_underdog_rbs=False)
        if "qb_window" in self._construction_dropped:
            applied = replace(applied, ban_qb_favorite_window=False)
        if "dst_salary" in self._construction_dropped:
            applied = replace(applied, max_dst_salary=None)
        if "own_wr1" in self._construction_dropped:
            applied = replace(applied, own_wr1=False)
        if "bring_top" in self._construction_dropped:
            applied = replace(applied, bring_back_top=False)
        extras = verify_lineups(
            frames,
            applied,
            pool=self._player_df,
            spreads=self.vegas_spreads,
            locked_ids=self.locked_player_ids,
        )
        notes = []
        ownership = getattr(self, "_ownership_cap_note", None)
        if ownership:
            notes.append(ownership)
        self.last_construction_report = report_from_messages(
            [*self._construction_unmet, *extras, *notes],
            applied,
        )

    def _solve_with_construction(
        self,
        players: Sequence[Player],
        count: int,
        prior: Sequence[pd.DataFrame],
        skip: set[str],
        *,
        record: bool,
    ):
        optimizer = self._build_optimizer(players, skip_rules=skip, record_rules=record)
        return self._consume_lineups(optimizer, count, players, prior)

    def _relax_construction(
        self,
        players: Sequence[Player],
        count: int,
        prior: Sequence[pd.DataFrame],
    ):
        """Build without a rule that made the whole batch infeasible, and name it."""
        requested = self.construction_settings()
        if not requested.any_enabled:
            return None
        order = (
            "own_wr1",
            "bring_top",
            "qb_window",
            "dst_salary",
            "primary",
            "mini",
            "favorite",
            "dogs",
        )
        enabled = {
            "own_wr1": requested.own_wr1,
            "bring_top": requested.bring_back_top,
            "qb_window": requested.ban_qb_favorite_window,
            "dst_salary": requested.max_dst_salary is not None,
            "primary": requested.primary_stack,
            "mini": requested.mini_stack,
            "favorite": requested.rb_dst_favorite,
            "dogs": requested.ban_underdog_rbs,
        }
        active = [
            rule
            for rule in order
            if enabled[rule] and rule not in self._construction_dropped
        ]
        if not active:
            return None
        bare_skip = set(active) | set(self._construction_dropped)
        try:
            bare = self._solve_with_construction(
                players, count, prior, bare_skip, record=False
            )
        except GenerateLineupException:
            return None
        if not bare:
            return None
        kept_skip = set(bare_skip)
        best = bare
        for rule in order:
            if rule not in active:
                continue
            trial_skip = kept_skip - {rule}
            try:
                trial = self._solve_with_construction(
                    players, count, prior, trial_skip, record=False
                )
            except GenerateLineupException:
                trial = []
            if len(trial) < len(best):
                self._construction_unmet.append(dropped_rule_message(rule))
                self._construction_dropped.add(rule)
                continue
            kept_skip = trial_skip
            best = trial
        return best

    def set_qb_stack(
        self,
        enabled: bool = True,
        pass_catchers: int = 1,
        bring_back: bool = False,
        bring_back_position: str = "WR",
    ) -> None:
        """
        Configure QB + WR/TE primary stacking and optional opposing bring-back.

        ``pass_catchers`` is the number of same-team WR/TE stacked with the QB
        (typically 1 or 2). Bring-back forces an opposing player from the
        quarterback's game. ``SKILL`` accepts WR, TE, or RB.
        """
        if pass_catchers < 1:
            raise ValueError("pass_catchers must be at least 1")
        if bring_back_position not in BRING_BACK_POSITIONS:
            raise ValueError("bring_back_position must be WR, TE, or SKILL")
        self.enable_qb_stack = bool(enabled)
        self.stack_pass_catchers = int(pass_catchers)
        self.enable_bring_back = bool(bring_back)
        self.bring_back_position = bring_back_position

    def _qb_stack_positions(self) -> List[Union[str, tuple]]:
        """QB + WR + remaining WR/TE when a double stack must include a WR."""
        if self.require_wr_in_stack and self.stack_pass_catchers >= 2:
            positions: List[Union[str, tuple]] = ["QB", "WR"]
            for _ in range(self.stack_pass_catchers - 1):
                positions.append(("WR", "TE"))
            return positions
        positions = ["QB"]
        for _ in range(self.stack_pass_catchers):
            positions.append(("WR", "TE"))
        return positions

    def _apply_bring_back(self, optimizer, players: List[Player]) -> None:
        """Pair the rostered QB with an opposing skill player from his game."""
        if self.bring_back_position != "SKILL":
            optimizer.force_positions_for_opposing_team(("QB", self.bring_back_position))
            return
        allowed = set(SKILL_POSITIONS)
        for qb in players:
            if "QB" not in _player_positions(qb):
                continue
            opponent = _opponent_team(qb)
            bring_backs = [
                player
                for player in players
                if opponent
                and player.team == opponent
                and _player_positions(player) & allowed
            ]
            if not bring_backs:
                # A lock stays in the pool. Dropping the quarterback here would
                # build later lineups without him.
                if str(qb.id) not in self.locked_player_ids:
                    optimizer.player_pool.remove_player(qb)
                continue
            optimizer.add_players_group(
                PlayersGroup(
                    bring_backs,
                    min_from_group=1,
                    max_from_group=len(bring_backs),
                    depends_on=qb,
                    strict_depend=False,
                )
            )

    def _build_optimizer(
        self,
        players: List[Player],
        *,
        skip_rules=(),
        record_rules: bool = True,
    ):
        optimizer = get_optimizer(self.site, self.sport, solver=_ReportingPuLPSolver)
        install_person_uniqueness(optimizer)
        self._apply_salary_caps(optimizer)
        self._apply_injury_filter(optimizer)
        optimizer.player_pool.load_players(players)
        n_games = count_slate_games(players)
        overlap_clamp = (
            bool(self.slate_aware_gpp)
            if self.short_slate_overlap_clamp is None
            else bool(self.short_slate_overlap_clamp)
        )
        stack_cap = (
            bool(self.slate_aware_gpp)
            if self.short_slate_stack_cap is None
            else bool(self.short_slate_stack_cap)
        )
        overlap_cap = overlap_cap_for_slate(
            self.max_repeating_players,
            n_games,
            self.slate_aware_gpp,
            overlap_clamp=overlap_clamp,
        )
        stack_exposure = stack_exposure_for_slate(
            n_games,
            self.slate_aware_gpp,
            short_slate_cap=stack_cap,
        )
        self.last_game_count = n_games
        self.last_overlap_cap = overlap_cap
        self.last_stack_exposure = stack_exposure
        # pydfs rejects an overlap below 1. Zero is enforced by the portfolio rule.
        if overlap_cap is not None and int(overlap_cap) >= 1:
            optimizer.set_max_repeating_players(overlap_cap)
        if self.enable_qb_stack:
            spec = self._qb_stack_positions()
            per_team = None
            blocked: List[str] = []
            prior = list(getattr(self, "_active_prior_lineups", None) or [])
            batch_size = getattr(self, "_active_batch_size", None) or self.lineup_count
            portfolio_size = self.portfolio_size or batch_size
            exempt_teams = self._locked_quarterback_teams(players)
            if stack_exposure is not None and batch_size and portfolio_size:
                usage = team_stack_counts(prior, normalize_stack_spec(spec))
                teams = sorted({str(player.team) for player in players if player.team})
                per_team, blocked = batch_team_stack_exposures(
                    rate=float(stack_exposure),
                    portfolio_size=int(portfolio_size),
                    batch_size=int(batch_size),
                    prior_counts=usage,
                    teams=teams,
                )
                if exempt_teams:
                    blocked = [team for team in blocked if team not in exempt_teams]
                    for team in exempt_teams:
                        per_team[team] = 1.0
                locked_ids = self.locked_player_ids
                for player in players:
                    if str(player.team) not in blocked or "QB" not in _player_positions(player):
                        continue
                    if str(player.id) in locked_ids:
                        continue
                    optimizer.player_pool.remove_player(player)
            if per_team is not None:
                optimizer.add_stack(
                    PositionsStack(spec, max_exposure_per_team=per_team or None)
                )
            else:
                optimizer.add_stack(
                    PositionsStack(
                        spec,
                        max_exposure=stack_exposure,
                    )
                )
        if self.enable_bring_back:
            self._apply_bring_back(optimizer, players)
        self._apply_flex_positions(optimizer)
        self._apply_skill_salary_floor(optimizer, players)
        self._apply_locked_players(optimizer)
        self._apply_te_limit(optimizer, players)
        self._apply_exclude_vs_dst(optimizer)
        self._apply_ownership_cap(optimizer)
        self._apply_lineup_construction(
            optimizer,
            players,
            skip=set(skip_rules),
            record=record_rules,
        )
        self._apply_pass_catcher_cap(optimizer)
        self._apply_same_team_qb_rb(optimizer)
        self._apply_player_groups(optimizer)
        self._apply_no_same_team_rbs(optimizer)
        return optimizer

    def _apply_no_same_team_rbs(self, optimizer) -> None:
        """Classic: at most one running back from each team. Off adds nothing."""
        install_no_same_team_rbs(optimizer, bool(self.no_same_team_rbs))

    def _apply_pass_catcher_cap(self, optimizer) -> None:
        """Cap same-team WR/TE inside the solve. Projections are not edited."""
        if not self.pass_catcher_team_cap:
            return
        optimizer._pass_catcher_cap = PassCatcherCapSettings(
            strict=bool(self.strict_pass_catcher_cap),
        )
        optimizer.add_new_rule(PassCatcherTeamRule)

    def _apply_same_team_qb_rb(self, optimizer) -> None:
        """Ban a QB with a same-team RB inside the solve. Projections are not edited."""
        if not self.ban_same_team_qb_rb:
            return
        optimizer._ban_same_team_qb_rb = True
        optimizer.add_new_rule(SameTeamQbRbRule)

    def _pass_catcher_allows_another(
        self,
        players: Sequence[Player],
        frames: Sequence[pd.DataFrame],
    ) -> bool:
        """Whether one more lineup exists once this cap is removed.

        The lineups already built are excluded. Nothing from that check is
        exported, and the cap is put back.
        """
        if not self.pass_catcher_team_cap:
            return False
        saved_flag = self.pass_catcher_team_cap
        saved_notes = list(self._solver_constraint_notes)
        saved_games = self.last_game_count
        saved_overlap = self.last_overlap_cap
        saved_stacks = self.last_stack_exposure
        saved_applied = self._construction_applied
        saved_max = [(player, player.max_exposure) for player in players]
        self.pass_catcher_team_cap = False
        try:
            built = self._build_optimizer(players, record_rules=False)
            exclude = _lineups_for_overlap(frames, built.player_pool.filtered_players) or None
            try:
                next(built.optimize(1, exclude_lineups=exclude))
            except GenerateLineupException:
                return False
            return True
        finally:
            self.pass_catcher_team_cap = saved_flag
            self._solver_constraint_notes = saved_notes
            self.last_game_count = saved_games
            self.last_overlap_cap = saved_overlap
            self.last_stack_exposure = saved_stacks
            self._construction_applied = saved_applied
            for player, rate in saved_max:
                player.max_exposure = rate

    def _remember_rule_shortfall(
        self,
        requested: int,
        built: int,
        cause: str,
        diagnostic: Optional[PortfolioShortfall] = None,
    ) -> str:
        message = shortfall_message(requested, built, cause)
        suffix = _diagnostic_suffix(diagnostic)
        if suffix:
            message = f"{message} {suffix}"
        candidates = () if diagnostic is None else tuple(diagnostic.candidates)
        self.last_shortfall = PortfolioShortfall(
            requested=int(requested),
            built=int(built),
            message=message,
            proven=(cause,),
            candidates=candidates,
        )
        return message

    def _attribute_pass_catcher_shortfall(
        self,
        players: Sequence[Player],
        frames: Sequence[pd.DataFrame],
        requested: int,
    ) -> None:
        """Name this cap when it is what stops the next lineup."""
        if not self.pass_catcher_team_cap or len(frames) >= int(requested):
            return
        if not self._pass_catcher_allows_another(players, frames):
            return
        cause = pass_catcher_cause(self.strict_pass_catcher_cap)
        if self._inside_portfolio:
            causes = getattr(self, "_tier_rule_causes", None)
            if causes is None:
                causes = []
                self._tier_rule_causes = causes
            causes.append(cause)
            return
        self._remember_rule_shortfall(
            requested,
            len(frames),
            cause,
            self.last_shortfall,
        )

    def _same_team_qb_rb_allows_another(
        self,
        players: Sequence[Player],
        frames: Sequence[pd.DataFrame],
    ) -> bool:
        """Whether one more lineup exists once the QB/RB ban is removed.

        The lineups already built are excluded. Nothing from that check is
        exported, and the ban is put back. The pass-catcher cap stays as it was.
        """
        if not self.ban_same_team_qb_rb:
            return False
        saved_flag = self.ban_same_team_qb_rb
        saved_notes = list(self._solver_constraint_notes)
        saved_games = self.last_game_count
        saved_overlap = self.last_overlap_cap
        saved_stacks = self.last_stack_exposure
        saved_applied = self._construction_applied
        saved_max = [(player, player.max_exposure) for player in players]
        self.ban_same_team_qb_rb = False
        try:
            built = self._build_optimizer(players, record_rules=False)
            exclude = _lineups_for_overlap(frames, built.player_pool.filtered_players) or None
            try:
                next(built.optimize(1, exclude_lineups=exclude))
            except GenerateLineupException:
                return False
            return True
        finally:
            self.ban_same_team_qb_rb = saved_flag
            self._solver_constraint_notes = saved_notes
            self.last_game_count = saved_games
            self.last_overlap_cap = saved_overlap
            self.last_stack_exposure = saved_stacks
            self._construction_applied = saved_applied
            for player, rate in saved_max:
                player.max_exposure = rate

    def _attribute_same_team_qb_rb_shortfall(
        self,
        players: Sequence[Player],
        frames: Sequence[pd.DataFrame],
        requested: int,
    ) -> None:
        """Name the QB/RB ban when it is what stops the next lineup.

        A pass-catcher explanation already on the shortfall is left in place.
        """
        if not self.ban_same_team_qb_rb or len(frames) >= int(requested):
            return
        if not self._inside_portfolio:
            existing = ""
            if self.last_shortfall is not None and self.last_shortfall.message:
                existing = self.last_shortfall.message
            if (
                self.pass_catcher_team_cap
                and pass_catcher_cause(self.strict_pass_catcher_cap) in existing
            ):
                return
        if not self._same_team_qb_rb_allows_another(players, frames):
            return
        cause = qb_rb_cause()
        if self._inside_portfolio:
            causes = getattr(self, "_tier_rule_causes", None)
            if causes is None:
                causes = []
                self._tier_rule_causes = causes
            causes.append(cause)
            return
        self._remember_rule_shortfall(
            requested,
            len(frames),
            cause,
            self.last_shortfall,
        )

    def _apply_skill_salary_floor(self, optimizer, players: List[Player]) -> None:
        """Drop WR, RB, and TE priced under the cash floor. Locked players stay."""
        floor = self.min_skill_salary
        if floor is None:
            return
        locked = self.locked_player_ids
        for player in players:
            if str(player.id) in locked:
                continue
            if not (_player_positions(player) & CASH_SKILL_POSITIONS):
                continue
            if float(player.salary) < int(floor):
                optimizer.player_pool.remove_player(player)

    def _apply_flex_positions(self, optimizer) -> None:
        """Limit the FLEX slot so a second tight end cannot fill it."""
        allowed = self.flex_positions
        if not allowed:
            return
        chosen = tuple(dict.fromkeys(str(pos).upper() for pos in allowed))
        if not chosen or not set(chosen) <= FLEX_POSITIONS:
            raise ValueError("flex positions must be RB, WR, or TE")
        if set(chosen) == FLEX_POSITIONS:
            return
        flex = LineupPosition("FLEX", chosen)
        positions = [
            flex if pos.name == "FLEX" else pos
            for pos in list(optimizer.settings.positions)
        ]
        # Instance assignment leaves the shared DraftKings settings list alone.
        optimizer.settings.positions = positions
        optimizer.player_pool._remaining_positions = list(positions)

    def _players_for_optimize(self) -> List[Player]:
        original = self._player_df
        if original is None:
            return super()._players_for_optimize()
        if bool(getattr(self, "drop_backup_players", True)):
            trimmed = drop_backup_players(original)
            if trimmed.empty:
                raise RuntimeError("No starters left after removing backup players.")
        else:
            trimmed = original
        self._player_df = trimmed
        try:
            return super()._players_for_optimize()
        finally:
            self._player_df = original

    def generate_lineups(
        self,
        n: Optional[int] = None,
        *,
        existing_lineups: Optional[Sequence[pd.DataFrame]] = None,
        quarterback_teams: Optional[Tuple[str, str]] = None,
        game_script: Optional[str] = None,
    ) -> List[pd.DataFrame]:
        """Generate lineups and return each as a DataFrame of rostered players.

        ``existing_lineups`` are earlier lineups from this portfolio. Shared
        players with those lineups stay at or under ``max_repeating_players``.
        ``quarterback_teams`` keeps only that game's quarterbacks.
        """
        count = self.lineup_count if n is None else int(n)
        if not 1 <= count <= 150:
            raise ValueError("lineup count must be between 1 and 150")
        if not self._inside_portfolio:
            self.last_shortfall = None
            self.portfolio_size = count
            self._reset_min_tracking()
            self._reset_construction_tracking()
        self.last_lock_exposure_note = _lock_max_exposure_note(self._player_df)
        prior = self._prior_frames(existing_lineups)
        self._active_prior_lineups = prior
        self._active_batch_size = count
        players = self._players_for_optimize()
        if quarterback_teams is not None:
            players = _without_outside_quarterbacks(players, quarterback_teams)
            if not any("QB" in _player_positions(player) for player in players):
                label = game_script or "@".join(quarterback_teams)
                raise RuntimeError(f"No quarterbacks left for {label}.")
        blocked = self._player_group_block_message()
        if blocked:
            if getattr(self, "_capacity_probe", False):
                return []
            raise RuntimeError(blocked)
        optimizer = self._build_optimizer(players)
        try:
            raw_lineups = self._consume_lineups(optimizer, count, players, prior)
        except GenerateLineupException as exc:
            self._solver_constraint_notes = list(getattr(exc, "invalid_constraints", []) or [])
            relaxed = None
            if bool(getattr(self, "relax_construction", True)):
                relaxed = self._relax_construction(players, count, prior)
            if relaxed is not None:
                raw_lineups = relaxed
            elif getattr(self, "_capacity_probe", False):
                return []
            elif self._inside_portfolio:
                raw_lineups = []
            elif self._player_group_infeasible_message():
                raise RuntimeError(self._player_group_infeasible_message()) from exc
            elif not bool(getattr(self, "relax_construction", True)):
                # Strict mode keeps every construction rule. Name the shortfall
                # instead of dropping primary stack or favorite RB+DST.
                self._finalize_min_report([], count)
                self._finalize_construction_report([])
                self.last_shortfall = self.explain_lineup_shortfall([], count)
                self._attribute_pass_catcher_shortfall(players, [], count)
                self._attribute_same_team_qb_rb_shortfall(players, [], count)
                report = getattr(self, "last_construction_report", None)
                parts = []
                if self.last_shortfall is not None and self.last_shortfall.message:
                    parts.append(self.last_shortfall.message)
                if report is not None and report.message:
                    parts.append(report.message)
                raise RuntimeError(
                    " ".join(parts) or "No strictly compliant lineups could be built."
                ) from exc
            elif self._limits_configured():
                self._finalize_min_report([], count)
                self._finalize_construction_report([])
                self.last_shortfall = self.explain_lineup_shortfall([], count)
                self._attribute_pass_catcher_shortfall(players, [], count)
                self._attribute_same_team_qb_rb_shortfall(players, [], count)
                group_message = self._player_group_infeasible_message()
                if group_message:
                    raise RuntimeError(group_message) from exc
                raise RuntimeError(self._limit_failure_message()) from exc
            else:
                self._finalize_construction_report([])
                self._attribute_pass_catcher_shortfall(players, [], count)
                self._attribute_same_team_qb_rb_shortfall(players, [], count)
                group_message = self._player_group_infeasible_message()
                if group_message:
                    raise RuntimeError(group_message) from exc
                message = "" if self.last_shortfall is None else (self.last_shortfall.message or "")
                named = (
                    pass_catcher_cause(self.strict_pass_catcher_cap),
                    qb_rb_cause(),
                )
                if message and any(cause in message for cause in named):
                    raise RuntimeError(message) from exc
                raise
        frames = [self.format_lineup(lineup) for lineup in raw_lineups]
        if game_script:
            for frame in frames:
                frame.attrs["game_script"] = game_script
        # A capacity probe only needs the lineups. Naming the shortfall solves
        # again and does not change the exported roster.
        if getattr(self, "_capacity_probe", False):
            return frames
        self._finish_shortfall(frames, count)
        self._attribute_pass_catcher_shortfall(players, frames, count)
        self._attribute_same_team_qb_rb_shortfall(players, frames, count)
        return frames


class _EitherTeamSplitRule(OptimizerRule):
    """Roster one side of a two-team split, and let the solver pick which side.

    ``_showdown_either_split`` on the pydfs optimizer is
    ``(team, high, low)``. That team ends up with ``high`` or ``low``
    players. With two teams and a six-man roster, the other team gets the rest.
    """

    def apply(self, solver):
        spec = getattr(self.optimizer, "_showdown_either_split", None)
        if not spec:
            return
        team, high, low = spec
        gap = int(high) - int(low)
        if gap <= 0:
            return
        variables = [
            variable
            for player, variable in self.players_dict.items()
            if player.team == team
        ]
        if not variables:
            return
        side = solver.add_variable("showdown_team_split_side")
        solver.add_constraint(
            list(variables) + [side],
            [1.0] * len(variables) + [-float(gap)],
            SolverSign.EQ,
            float(low),
            name="showdown_team_split_either",
        )


def _selected_variables(problem):
    """Variables chosen by a feasible CBC solve. Same rule as PuLPSolver."""
    chosen = []
    for variable in problem.variables():
        value = variable.value()
        if value is not None and round(value) >= 1.0:
            chosen.append(variable)
    return chosen


def _order_constraint_terms(constraint) -> None:
    """Put this constraint's variables in name order.

    Overlap rows are filled by walking a set, so the term order follows
    ``PYTHONHASHSEED``. ``deepcopy`` has already detached this constraint
    from the lineup problem.
    """
    terms = sorted(
        list(constraint.items()),
        key=lambda pair: str(getattr(pair[0], "name", pair[0])),
    )
    constant = constraint.constant
    sense = constraint.sense
    name = constraint.name
    constraint.clear()
    for variable, coefficient in terms:
        constraint[variable] = coefficient
    constraint.constant = constant
    constraint.sense = sense
    constraint.name = name


def _stable_invalid_constraint_names(problem) -> List[str]:
    """Constraint names violated by one hash-stable infeasible solve.

    PuLP writes the CBC matrix in constraint-dict order, and each row in
    the order its terms were inserted. Both follow set iteration. CBC then
    returns a different infeasible point, and a different subset of
    constraints looks violated. This is a deepcopy used only to name them.
    The lineup solve is the earlier one and is not rewritten.
    """
    copied = problem.deepcopy()
    ordered = {}
    for name, constraint in sorted(copied.constraints.items(), key=lambda item: str(item[0])):
        _order_constraint_terms(constraint)
        ordered[name] = constraint
    copied.constraints = ordered
    copied.solve(PuLPSolver.LP_SOLVER)
    names = [
        name or str(constraint)
        for name, constraint in copied.constraints.items()
        if not constraint.valid()
    ]
    return sorted(names)


# A capacity count sets a deadline. Generate leaves it unset, and this solve
# path is then the one the lineup export already uses.
_CAPACITY_DEADLINE: contextvars.ContextVar[Optional[float]] = contextvars.ContextVar(
    "dfs_capacity_deadline",
    default=None,
)
_CAPACITY_TIMED_OUT: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "dfs_capacity_timed_out",
    default=False,
)


def begin_capacity_budget(deadline: Optional[float]) -> None:
    """Limit later solves until ``deadline`` (``time.perf_counter``).

    ``None`` clears the limit. The lineup export never sets it.
    """
    _CAPACITY_DEADLINE.set(deadline)
    _CAPACITY_TIMED_OUT.set(False)


def clear_capacity_timeout() -> None:
    """Forget a timeout flag without moving the deadline."""
    _CAPACITY_TIMED_OUT.set(False)


def capacity_timed_out() -> bool:
    """True once a capacity solve stopped because the deadline was reached."""
    return bool(_CAPACITY_TIMED_OUT.get())


def _capacity_deadline_reached() -> bool:
    """True when a capacity deadline is set and has been reached.

    An unset deadline is never reached, so lineup generation does not stop.
    """
    deadline = _CAPACITY_DEADLINE.get()
    if deadline is None:
        return False
    if time.perf_counter() >= float(deadline):
        _CAPACITY_TIMED_OUT.set(True)
        return True
    return bool(_CAPACITY_TIMED_OUT.get())


class _ReportingPuLPSolver(PuLPSolver):
    """PuLP solver whose infeasible report does not depend on hash order.

    A feasible solve is the stock PuLP path, so the lineup is the one CBC
    returns for the problem pydfs built. Only the failure report is rebuilt.
    A capacity deadline, when one is set, limits that same solver and treats
    a timed-out status as unfinished rather than as a proven infeasible model.
    """

    def solve(self):
        deadline = _CAPACITY_DEADLINE.get()
        solver = self.LP_SOLVER
        saved_limit = None
        if deadline is not None:
            remaining = float(deadline) - time.perf_counter()
            if remaining <= 0.0:
                _CAPACITY_TIMED_OUT.set(True)
                raise SolverInfeasibleSolutionException([])
            saved_limit = solver.timeLimit
            solver.timeLimit = remaining
        try:
            self.prob.solve(solver)
        finally:
            if deadline is not None:
                solver.timeLimit = saved_limit
        if self.prob.status == LpStatusOptimal:
            return _selected_variables(self.prob)
        if deadline is not None:
            # Infeasible is a proof. Any other status under a deadline, including
            # "Not Solved" after CBC stops on time, is not a proof.
            if self.prob.status != LpStatusInfeasible:
                _CAPACITY_TIMED_OUT.set(True)
            raise SolverInfeasibleSolutionException([])
        raise SolverInfeasibleSolutionException(_stable_invalid_constraint_names(self.prob))


# These say no binding constraint was identified. Once a showdown rule is
# named, that claim contradicts the rule sentence. Overlap detail stays.
# Solver-reported names are a fallback for when nothing else is named, so
# they are not repeated beside a rule.
_CONTRADICTING_SOLVER_SENTENCES = (
    "The solver stopped and did not identify which constraint blocked the next lineup.",
    "The solver stopped without naming one binding constraint.",
)
_SOLVER_REPORTED_CLAUSE = re.compile(
    r"Solver-reported constraint names \(evidence only, not a proven cause\):[^.]*\."
)


def _diagnostic_suffix(shortfall: Optional[PortfolioShortfall]) -> str:
    """Overlap and solver detail already written for this short set.

    The rule sentence is added beside this text. Sentences that say the
    solver never named a binding constraint are left off, and so are
    solver-reported names: the rule or the overlap detail is the
    explanation. A shortfall that only says the solver stopped, with no
    limit named, is not repeated.
    """
    if shortfall is None or not shortfall.message:
        return ""
    prefix = (
        f"Requested {int(shortfall.requested)} lineups and built {int(shortfall.built)}."
    )
    text = shortfall.message.strip()
    suffix = text[len(prefix):].strip() if text.startswith(prefix) else text
    for sentence in _CONTRADICTING_SOLVER_SENTENCES:
        suffix = suffix.replace(sentence, " ")
    suffix = _SOLVER_REPORTED_CLAUSE.sub(" ", suffix)
    suffix = " ".join(suffix.split())
    if not suffix:
        return ""
    markers = (
        "Candidate limits",
        "Limits sufficient",
        "Also at capacity",
        "Binding limit:",
        "blocks another lineup",
    )
    if not any(marker in suffix for marker in markers):
        return ""
    return suffix


class NFLShowdownOptimizer(BaseNFLOptimizer):
    """DraftKings NFL Showdown (Captain Mode) lineup generator."""

    contest_format = ContestFormat.SHOWDOWN.value
    roster_slots = SHOWDOWN_ROSTER_SLOTS
    site = Site.DRAFTKINGS_CAPTAIN_MODE
    salary_cap = DK_SALARY_CAP

    def __init__(self) -> None:
        super().__init__()
        self.min_salary_cap: Optional[int] = 48_000
        self.max_salary_cap: Optional[int] = 49_800
        self.min_teams: Optional[int] = 2
        self.game_script_correlation: bool = True
        self.cpt_qb_pass_catchers: int = 2
        self.max_k_dst_combined: Optional[int] = 2
        # CPT + FLEX combined. None leaves the kicker count uncapped.
        self.max_kickers: Optional[int] = 1
        self.allow_kicker_captain: bool = False
        # Fraction of the batch a kicker may occupy. None leaves exposure uncapped.
        self.kicker_max_exposure: Optional[float] = None
        # Showdown cash narrows CPT to QB/RB/WR at a base-salary floor.
        self.captain_positions: Optional[frozenset] = None
        self.captain_min_salary: Optional[int] = None
        # People locked at CPT because Lock is on and Captain % is 100.
        # The lock is the only force. Captain exposure is not applied again.
        self._captain_lock_keys: set = set()
        # FLEX rows under this salary are punts. None leaves them eligible.
        self.flex_min_salary: Optional[int] = None
        # None leaves the defense count uncapped. Cash bans defenses instead.
        self.max_dst: Optional[int] = None
        self.ban_dst: bool = False
        # Cash: at most one player whose base salary is under the threshold.
        self.max_below_salary_players: Optional[int] = None
        self.below_salary_threshold: Optional[int] = None
        # Cash: at most this many running backs from one team. None leaves it uncapped.
        self.max_rbs_per_team: Optional[int] = None
        # Showdown batches share at most 3 players so lineups do not collapse together.
        self.max_repeating_players = 3
        # None keeps every QB who clears the projection floor. A set keeps only those.
        self.confirmed_quarterbacks: Optional[set[Tuple[str, str]]] = None
        # 1 blocks both teams' quarterbacks in one lineup. None leaves the count open.
        self.max_quarterbacks: Optional[int] = None
        # None, one (high, low) pair, or several pairs. One saved pair stays a
        # pair. Several pairs are an OR: each lineup matches any one of them.
        self.team_split: Optional[Tuple] = None
        # Team that receives ``high``. None lets either team take that side.
        self.team_split_team: Optional[str] = None
        # Cash tries to roster both starting QBs and both starting RBs.
        self.require_starting_core: bool = False
        # Showdown lineup rules. Off until a preset or the UI turns them on.
        self.ban_k_dst_captain: bool = False
        self.min_players_per_team_enabled: bool = False
        self.min_players_per_team: int = 2
        self.salary_floor: bool = False
        self.max_unused_salary: int = 1_500

    def configure_showdown_rules(
        self,
        *,
        min_salary_cap: Optional[int] = 48_000,
        max_salary_cap: Optional[int] = 49_800,
        min_teams: Optional[int] = 2,
        game_script_correlation: bool = True,
        cpt_qb_pass_catchers: int = 2,
        max_k_dst_combined: Optional[int] = 2,
        max_kickers: Optional[int] = 1,
        allow_kicker_captain: bool = False,
        captain_positions: Optional[Sequence[str]] = None,
        captain_min_salary: Optional[int] = None,
        flex_min_salary: Optional[int] = None,
        max_dst: Optional[int] = None,
        ban_dst: bool = False,
        max_below_salary_players: Optional[int] = None,
        below_salary_threshold: Optional[int] = None,
        max_rbs_per_team: Optional[int] = None,
        max_quarterbacks: Optional[int] = None,
        team_split: object = None,
        team_split_team: Optional[str] = None,
        require_starting_core: bool = False,
        ban_k_dst_captain: bool = False,
        min_players_per_team_enabled: bool = False,
        min_players_per_team: int = 2,
        salary_floor: bool = False,
        max_unused_salary: int = 1_500,
    ) -> None:
        if cpt_qb_pass_catchers < 1:
            raise ValueError("cpt_qb_pass_catchers must be at least 1")
        if max_kickers is not None and int(max_kickers) < 0:
            raise ValueError("max_kickers must be at least 0")
        if max_dst is not None and int(max_dst) < 0:
            raise ValueError("max_dst must be at least 0")
        if captain_min_salary is not None and int(captain_min_salary) < 0:
            raise ValueError("captain_min_salary must be at least 0")
        if flex_min_salary is not None and int(flex_min_salary) < 0:
            raise ValueError("flex_min_salary must be at least 0")
        if max_below_salary_players is not None and int(max_below_salary_players) < 0:
            raise ValueError("max_below_salary_players must be at least 0")
        if below_salary_threshold is not None and int(below_salary_threshold) < 0:
            raise ValueError("below_salary_threshold must be at least 0")
        if max_rbs_per_team is not None and int(max_rbs_per_team) < 0:
            raise ValueError("max_rbs_per_team must be at least 0")
        if max_quarterbacks is not None and int(max_quarterbacks) < 1:
            raise ValueError("max_quarterbacks must be at least 1")
        # None, one pair, or several pairs. A saved (4, 2) stays (4, 2).
        parsed_split = stored_team_split(team_split)
        if min_players_per_team_enabled and not (
            MIN_PLAYERS_PER_TEAM_MIN <= int(min_players_per_team) <= MIN_PLAYERS_PER_TEAM_MAX
        ):
            raise ValueError(
                "min players per team must be from "
                f"{MIN_PLAYERS_PER_TEAM_MIN} to {MIN_PLAYERS_PER_TEAM_MAX}"
            )
        if int(max_unused_salary) < 0:
            raise ValueError("max unused salary must be at least 0")
        self.min_salary_cap = min_salary_cap
        self.max_salary_cap = max_salary_cap
        self.min_teams = min_teams
        self.game_script_correlation = bool(game_script_correlation)
        self.cpt_qb_pass_catchers = int(cpt_qb_pass_catchers)
        self.max_k_dst_combined = max_k_dst_combined
        self.max_kickers = None if max_kickers is None else int(max_kickers)
        self.allow_kicker_captain = bool(allow_kicker_captain)
        self.captain_positions = (
            None
            if captain_positions is None
            else frozenset(str(pos).upper() for pos in captain_positions)
        )
        self.captain_min_salary = (
            None if captain_min_salary is None else int(captain_min_salary)
        )
        self.flex_min_salary = None if flex_min_salary is None else int(flex_min_salary)
        self.max_dst = None if max_dst is None else int(max_dst)
        self.ban_dst = bool(ban_dst)
        self.max_below_salary_players = (
            None if max_below_salary_players is None else int(max_below_salary_players)
        )
        self.below_salary_threshold = (
            None if below_salary_threshold is None else int(below_salary_threshold)
        )
        self.max_rbs_per_team = None if max_rbs_per_team is None else int(max_rbs_per_team)
        self.max_quarterbacks = None if max_quarterbacks is None else int(max_quarterbacks)
        self.team_split = parsed_split
        self.team_split_team = (
            None if not team_split_team else str(team_split_team).strip().upper()
        )
        self.require_starting_core = bool(require_starting_core)
        self.ban_k_dst_captain = bool(ban_k_dst_captain)
        self.min_players_per_team_enabled = bool(min_players_per_team_enabled)
        self.min_players_per_team = int(min_players_per_team)
        self.salary_floor = bool(salary_floor)
        self.max_unused_salary = int(max_unused_salary)

    def set_confirmed_quarterbacks(
        self,
        players: Optional[Sequence[Tuple[str, str]]],
    ) -> None:
        """Keep only these (name, team) quarterbacks. ``None`` clears the name filter.

        A confirmed quarterback stays in the pool even when the weekly
        projection is under 12.0. The cutoff still removes every other
        quarterback under that line, on both the CPT and FLEX rows.
        """
        if players is None:
            self.confirmed_quarterbacks = None
            return
        self.confirmed_quarterbacks = {
            (str(name).strip(), str(team).strip().upper()) for name, team in players
        }

    def _without_backup_quarterbacks(self, pool: pd.DataFrame) -> pd.DataFrame:
        """Drop Showdown QBs whose weekly projection is under 12.0.

        The check uses Projection, which is the Sleeper number when that player
        matched, before jitter and before the 1.5x captain boost. A quarterback
        the user confirmed as a starter is never removed by this cutoff, on
        either the CPT row or the FLEX row. A starter-fallback average under
        12 is also kept.
        """
        drop = _quarterback_projection_floor_drop_mask(
            pool,
            getattr(self, "confirmed_quarterbacks", None),
        )
        if drop is None:
            return pool
        return pool.loc[~drop].copy()

    def _players_for_optimize(self) -> List[Player]:
        original = self._player_df
        if original is None:
            return super()._players_for_optimize()
        self._player_df = self._without_backup_quarterbacks(original)
        try:
            if self._player_df.empty:
                raise RuntimeError(
                    "No players left after removing quarterbacks under "
                    f"{SHOWDOWN_QB_MIN_PROJECTION:.1f} points."
                )
            return super()._players_for_optimize()
        finally:
            self._player_df = original

    @staticmethod
    def _football_pos(player: Player) -> str:
        """Primary football position, ignoring the CPT/FLEX roster slot."""
        stored = getattr(player, "_original_positions", None)
        raw = str(stored[0]) if stored else ""
        primary = raw.split("/")[0].strip().upper()
        if primary in {"CPT", "FLEX", "UTIL"}:
            return ""
        if primary == "DEF":
            return "DST"
        return primary

    def _counts_as_cpt_qb_pass_catcher(self, player: Player) -> bool:
        """FLEX WR or TE only. Kickers, defenses, and running backs do not count."""
        if "FLEX" not in player.positions:
            return False
        pos = self._football_pos(player)
        if pos in _NOT_CPT_QB_PASS_CATCHERS:
            return False
        return pos in CPT_QB_PASS_CATCHER_POSITIONS

    def _counts_as_qb_bring_back(self, player: Player, captain_team: str) -> bool:
        """Opposing FLEX WR, TE, or RB."""
        if "FLEX" not in player.positions or player.team == captain_team:
            return False
        return self._football_pos(player) in QB_BRING_BACK_POSITIONS

    def _captain_positions_allowed(self) -> frozenset:
        if self.captain_positions is not None:
            allowed = set(self.captain_positions)
        else:
            allowed = set(CAPTAIN_POSITIONS)
            if self.allow_kicker_captain:
                allowed.add("K")
        if self.ban_k_dst_captain:
            allowed -= {"K", "DST", "DEF"}
        return frozenset(allowed)

    @staticmethod
    def _listed_salary(player: Player) -> int:
        """DraftKings base salary. Captain rows are stored at 1.5x."""
        salary = float(player.salary)
        if "CPT" in player.positions:
            salary = salary / 1.5
        return int(round(salary))

    @staticmethod
    def _baseline_projection(player: Player) -> float:
        """Projection before the 1.5x captain boost."""
        points = float(player.fppg)
        if "CPT" in player.positions:
            return points / 1.5
        return points

    def _apply_captain_exposure(self, players: List[Player]) -> None:
        """Set each captain row to the share stored in Captain %.

        A blank cell leaves the global exposure. 0 keeps the player at flex.
        A positive share is both the minimum and the maximum, so that player
        is captain in that fraction of the batch. CPT and FLEX are separate
        player objects, so the flex row keeps the global exposure.

        Lock with Captain % at 100 is not applied here. That lock is the CPT
        row, which already puts the player at captain in every lineup. Setting
        the share again would stack a second 100% minimum on the lock, and
        that pair fights a max-exposure cap and the overlap rule.
        """
        # Captain % is a cross-lineup share. A singles count leaves it off.
        self._captain_lock_keys = set()
        if getattr(self, "_capacity_singles", False):
            return
        frame = self._player_df
        if frame is None or frame.empty or "CaptainExposure" not in frame.columns:
            return
        rates: Dict[Tuple[str, str], float] = {}
        locked: set[Tuple[str, str]] = set()
        names: Dict[Tuple[str, str], str] = {}
        for _, row in frame.iterrows():
            key = person_key(row.get("Name"), row.get("TeamAbbrev"), row.get("Position"))
            names.setdefault(key, str(row.get("Name") or "").strip())
            rate = _ownership_fraction(row.get("CaptainExposure"))
            if rate is not None:
                rates[key] = rate
            if _is_locked(row.get("Lock")):
                locked.add(key)
        present = {
            player_person_key(player)
            for player in players
            if "CPT" in player.positions
        }
        applied = {key: rate for key, rate in rates.items() if key in present}
        if not applied:
            return
        if any(rate > 1 for rate in applied.values()):
            raise RuntimeError("Captain % must be between 0 and 100.")
        total = sum(applied.values())
        if total > 1 + 1e-6:
            raise RuntimeError(
                f"Captain percentages add up to {total * 100:.0f}%. "
                "They need to add up to 100% or less."
            )
        # Exactly 100% plus a locked CPT row is the captain lock. The share is
        # not applied again. A share strictly between 0 and 100 still cannot
        # be combined with Lock, which keeps the flex row.
        cpt_locked = {
            person_key(row.get("Name"), row.get("TeamAbbrev"), row.get("Position"))
            for _, row in frame.iterrows()
            if str(row.get("ID")) in self.locked_player_ids
            and str(row.get("RosterSlot", row.get("Roster Position", ""))).split("/")[0].strip().upper() == "CPT"
        }
        full_locks = {
            key
            for key, rate in applied.items()
            if key in locked and key in cpt_locked and abs(rate - 1.0) <= 1e-9
        }
        conflicts = [
            names.get(key) or key[0]
            for key, rate in applied.items()
            if key in locked and 0 < rate < 1.0 - 1e-9
        ]
        if conflicts:
            label = conflicts[0] if len(conflicts) == 1 else ", ".join(conflicts)
            raise RuntimeError(
                f"{label} is locked and Captain % is between 0 and 100. "
                "Use 100% to lock at captain, or clear Captain % to lock at FLEX."
            )
        for player in players:
            if "CPT" not in player.positions:
                continue
            key = player_person_key(player)
            rate = applied.get(key)
            if rate is None:
                continue
            if key in full_locks:
                # Permit every lineup. Do not also set min_exposure.
                player.max_exposure = 1.0
                self._captain_lock_keys.add(key)
                continue
            if rate <= 0:
                player.max_exposure = 0
                player.min_exposure = None
                continue
            player.min_exposure = rate
            player.max_exposure = rate

    def _apply_kicker_exposure_cap(self, players: List[Player]) -> None:
        # The kicker share is a cross-lineup cap. A singles count leaves it off.
        if getattr(self, "_capacity_singles", False):
            return
        cap = self.kicker_max_exposure
        if cap is None:
            return
        locked_keys = self._exposure_lock_keys(players)
        locked_ids = self.locked_player_ids
        for player in players:
            if self._football_pos(player) != "K":
                continue
            if str(player.id) in locked_ids or player_person_key(player) in locked_keys:
                continue
            if player.max_exposure is None or player.max_exposure > cap:
                player.max_exposure = cap

    def _apply_captain_eligibility(self, optimizer, players: List[Player]) -> None:
        """Keep CPT on the allowed positions. Cash also requires a base-salary floor."""
        allowed = self._captain_positions_allowed()
        minimum = self.captain_min_salary
        for player in players:
            if "CPT" not in player.positions:
                continue
            if self._football_pos(player) not in allowed:
                optimizer.player_pool.remove_player(player)
                continue
            if minimum is not None and self._listed_salary(player) < int(minimum):
                optimizer.player_pool.remove_player(player)

    def _apply_projection_floor(self, optimizer, players: List[Player]) -> None:
        """Drop players whose own projection is 1.0 or less, before the captain boost."""
        for player in players:
            if self._baseline_projection(player) <= SHOWDOWN_MIN_PROJECTION:
                optimizer.player_pool.remove_player(player)

    def _apply_confirmed_quarterbacks(self, optimizer, players: List[Player]) -> None:
        """Drop quarterbacks the user did not confirm as starters."""
        allowed = self.confirmed_quarterbacks
        if allowed is None:
            return
        for player in players:
            if self._football_pos(player) != "QB":
                continue
            key = player_person_key(player)
            if key not in {person_key(name, team, "QB") for name, team in allowed}:
                optimizer.player_pool.remove_player(player)

    def _flex_salary_floor(self) -> int:
        """Showdown FLEX floor. Cash can raise it. A lock is the only way under $1,200."""
        configured = self.flex_min_salary
        floor = SHOWDOWN_FLEX_MIN_SALARY if configured is None else int(configured)
        return max(SHOWDOWN_FLEX_MIN_SALARY, floor)

    def _apply_flex_salary_floor(self, optimizer, players: List[Player]) -> None:
        """Drop punts priced under the floor. A locked row is the explicit exception.

        The check uses base salary, so a $200 player's $300 captain row is the
        same punt and is removed with the FLEX row.
        """
        floor = self._flex_salary_floor()
        locked = self.locked_player_ids
        for player in players:
            if self._listed_salary(player) >= floor:
                continue
            if str(player.id) in locked:
                continue
            optimizer.player_pool.remove_player(player)

    def _apply_dst_ban(self, optimizer, players: List[Player]) -> None:
        """Cash lineups are QB, RB, WR, TE, and K. Defenses are removed."""
        if not self.ban_dst:
            return
        for player in players:
            if self._football_pos(player) == "DST":
                optimizer.player_pool.remove_player(player)

    def _apply_cheap_player_cap(self, optimizer, players: List[Player]) -> None:
        """At most one player priced under the cash threshold on the six-man roster.

        Both the captain and flex rows of a cheap player count, so a $4,000
        player cannot be paired with a second player under the threshold.
        """
        if self.max_below_salary_players is None or self.below_salary_threshold is None:
            return
        threshold = int(self.below_salary_threshold)
        cheap = [
            player
            for player in players
            if self._listed_salary(player) < threshold
        ]
        cap = int(self.max_below_salary_players)
        if len(cheap) <= cap:
            return
        optimizer.add_players_group(PlayersGroup(cheap, max_from_group=cap))

    def _apply_same_team_rb_limit(self, optimizer, players: List[Player]) -> None:
        """At most ``max_rbs_per_team`` running backs from one team.

        Captain and flex rows of the same back are separate players in the
        pool, and a lineup can take only one of those rows. Capping the rows
        from a team at the same number caps the backs.
        """
        if self.max_rbs_per_team is None:
            return
        cap = int(self.max_rbs_per_team)
        by_team: Dict[str, List[Player]] = {}
        for player in players:
            if self._football_pos(player) != "RB":
                continue
            by_team.setdefault(player.team, []).append(player)
        for team_rbs in by_team.values():
            distinct = {player_person_key(player) for player in team_rbs}
            if len(distinct) <= cap:
                continue
            optimizer.add_players_group(PlayersGroup(team_rbs, max_from_group=cap))

    def _apply_game_script(self, optimizer, players: List[Player]) -> None:
        if not self.game_script_correlation:
            return

        cpt_players = [p for p in players if "CPT" in p.positions]
        flex_players = [p for p in players if "FLEX" in p.positions]

        for cpt in cpt_players:
            pos = self._football_pos(cpt)
            if pos == "QB":
                catchers = [
                    p
                    for p in flex_players
                    if p.team == cpt.team and self._counts_as_cpt_qb_pass_catcher(p)
                ]
                needed = int(self.cpt_qb_pass_catchers)
                bring_backs = [
                    p
                    for p in flex_players
                    if self._counts_as_qb_bring_back(p, cpt.team)
                ]
                if len(catchers) < needed or not bring_backs:
                    # K and DST are not catchers, and a QB captain needs an opposing skill player.
                    optimizer.player_pool.remove_player(cpt)
                    continue
                optimizer.add_players_group(
                    PlayersGroup(
                        catchers,
                        min_from_group=needed,
                        max_from_group=len(catchers),
                        depends_on=cpt,
                        strict_depend=False,
                    )
                )
                optimizer.add_players_group(
                    PlayersGroup(
                        bring_backs,
                        min_from_group=1,
                        max_from_group=len(bring_backs),
                        depends_on=cpt,
                        strict_depend=False,
                    )
                )
            elif pos in PASS_CATCHERS:
                qbs = [
                    p
                    for p in flex_players
                    if p.team == cpt.team and self._football_pos(p) == "QB"
                ]
                if qbs:
                    optimizer.add_players_group(
                        PlayersGroup(
                            qbs,
                            min_from_group=1,
                            max_from_group=len(qbs),
                            depends_on=cpt,
                            strict_depend=False,
                        )
                    )

        if self.max_k_dst_combined is not None:
            k_dst = [
                p
                for p in players
                if self._football_pos(p) in {"K", "DST", "DEF"}
            ]
            if k_dst:
                optimizer.add_players_group(
                    PlayersGroup(
                        k_dst,
                        min_from_group=0,
                        max_from_group=self.max_k_dst_combined,
                    )
                )

    def _apply_kicker_limit(self, optimizer, players: List[Player]) -> None:
        """Keep CPT and FLEX to at most ``max_kickers`` kickers combined.

        Captain mode roster slots are CPT and FLEX, so a football-position
        cap is a players group over every kicker row. ``max_from_group``
        with no minimum encodes sum(kickers) <= max.
        """
        if self.max_kickers is None:
            return
        kickers = [p for p in players if self._football_pos(p) == "K"]
        if len(kickers) <= int(self.max_kickers):
            return
        optimizer.add_players_group(
            PlayersGroup(kickers, max_from_group=int(self.max_kickers))
        )

    def _apply_quarterback_limit(self, optimizer, players: List[Player]) -> None:
        """At most ``max_quarterbacks`` quarterbacks, captain included.

        Captain and flex rows of the same quarterback are separate players,
        and a lineup can take only one of those rows. Capping every quarterback
        row at 1 keeps the second team's quarterback out.
        """
        if self.max_quarterbacks is None:
            return
        quarterbacks = [player for player in players if self._football_pos(player) == "QB"]
        cap = int(self.max_quarterbacks)
        distinct = {player_person_key(player) for player in quarterbacks}
        if len(distinct) <= cap:
            return
        optimizer.add_players_group(PlayersGroup(quarterbacks, max_from_group=cap))

    def _showdown_teams(self, players: List[Player]) -> Dict[str, str]:
        """Map an uppercase abbrev to the team label stored on the player pool."""
        labels: Dict[str, str] = {}
        for player in players:
            team = str(player.team or "").strip()
            if team:
                labels.setdefault(team.upper(), team)
        return labels

    def _apply_team_split(self, optimizer, players: List[Player]) -> None:
        """Force a 5-1, 4-2, or 3-3 construction on a two-team slate.

        One split uses the same constraint as before. Several splits are an
        OR: the lineup matches any selected split, and the objective still
        picks the higher projection. Lineups are not spread across the splits.
        """
        splits = canonical_team_splits(self.team_split)
        if not splits:
            return
        labels = self._showdown_teams(players)
        if len(labels) != 2:
            found = ", ".join(sorted(labels)) or "none"
            raise RuntimeError(
                "A team split needs a two-team Showdown slate. "
                f"This pool has: {found}."
            )
        ordered = [labels[key] for key in sorted(labels)]
        uneven = any(high != low for high, low in splits)
        heavy_label = None
        if self.team_split_team and uneven:
            if self.team_split_team not in labels:
                raise RuntimeError(
                    f"{self.team_split_team} is not on this Showdown slate."
                )
            heavy_label = labels[self.team_split_team]
        if len(splits) == 1:
            high, low = splits[0]
            if high == low or heavy_label:
                if heavy_label and high != low:
                    heavy = heavy_label
                    other = next(team for team in ordered if team != heavy)
                else:
                    heavy, other = ordered
                optimizer.set_players_from_one_team({heavy: high, other: low})
                return
            optimizer._showdown_either_split = (ordered[0], high, low)
            optimizer.add_new_rule(_EitherTeamSplitRule)
            return
        optimizer._showdown_allowed_splits = (ordered[0], splits, heavy_label)
        optimizer.add_new_rule(AllowedTeamSplitsRule)

    def _apply_dst_limit(self, optimizer, players: List[Player]) -> None:
        """Keep CPT and FLEX to at most ``max_dst`` defenses combined."""
        if self.max_dst is None:
            return
        defenses = [p for p in players if self._football_pos(p) == "DST"]
        if len(defenses) <= int(self.max_dst):
            return
        optimizer.add_players_group(
            PlayersGroup(defenses, max_from_group=int(self.max_dst))
        )

    def _apply_dst_negative_correlation(self, optimizer, players: List[Player]) -> None:
        """A defense cannot share a lineup with the opposing QB or kicker."""
        by_team_pos: Dict[str, Dict[str, List[Player]]] = {}
        for player in players:
            pos = self._football_pos(player)
            if pos not in {"DST", "K", "QB"}:
                continue
            by_team_pos.setdefault(player.team, {}).setdefault(pos, []).append(player)

        for team, positions in by_team_pos.items():
            defenses = positions.get("DST") or []
            if not defenses:
                continue
            for other_team, other_positions in by_team_pos.items():
                if other_team == team:
                    continue
                for blocked_pos in ("K", "QB"):
                    blocked = other_positions.get(blocked_pos) or []
                    if not blocked:
                        continue
                    # Sum of this defense and the opposing piece is at most 1.
                    optimizer.add_players_group(
                        PlayersGroup(defenses + blocked, max_from_group=1)
                    )

    def _apply_starting_core(self, optimizer, players: List[Player]) -> None:
        """Require the starting quarterback and running back from each team.

        Captain and flex rows both count, and the person-uniqueness rule keeps a
        player from filling two spots. The solve retries without this group
        when the starters cannot fit.
        """
        if not self.require_starting_core or self._player_df is None:
            return
        wanted = {
            person_key(name, team)
            for name, team in starting_showdown_core(
                self._player_df,
                self.confirmed_quarterbacks,
            )
        }
        if not wanted:
            return
        chosen = [
            player
            for player in players
            if player_person_key(player) in wanted
        ]
        distinct = {player_person_key(player) for player in chosen}
        if len(distinct) < 2:
            return
        optimizer.add_players_group(
            PlayersGroup(chosen, min_from_group=len(distinct), max_from_group=len(chosen))
        )

    def _apply_salary_caps(self, pydfs_optimizer) -> None:
        """Window plus the unused-salary floor. A contradiction is refused.

        The stored window is left as the user set it. The solver sees the
        intersection. The floor is not used to lower a tighter window, and
        the window is not used to raise the unused-salary allowance.
        """
        bounds = self.salary_resolution()
        if bounds.conflict:
            raise RuntimeError(shortfall_message(self.lineup_count, 0, bounds.conflict))
        # pydfs captain mode starts at $50,000. The conflict check uses the
        # slate cap, so the solver budget is that same ceiling. Leaving the
        # site default in place lets a higher minimum raise the raw
        # "Min salary greater than max budget" error.
        pydfs_optimizer.settings.budget = int(bounds.maximum)
        if bounds.minimum is not None:
            pydfs_optimizer.set_min_salary_cap(float(bounds.minimum))

    def salary_resolution(self):
        """Spend range for the loaded slate, the window, and the salary floor."""
        return resolve_salary_bounds(
            slate_cap=slate_salary_cap(self._player_df),
            window_min=self.min_salary_cap,
            window_max=self.max_salary_cap,
            salary_floor=bool(self.salary_floor),
            max_unused=int(self.max_unused_salary),
        )

    def _team_split_block_cause(self, players: List[Player]) -> Optional[str]:
        """Name the split when dropping it is what makes a lineup feasible."""
        if not canonical_team_splits(self.team_split):
            return None
        saved_split = self.team_split
        saved_team = self.team_split_team
        try:
            self.team_split = None
            self.team_split_team = None
            opens = self._can_reach(players, 1, [])
        finally:
            self.team_split = saved_split
            self.team_split_team = saved_team
        if not opens:
            return None
        return team_split_block_message(saved_split, saved_team)

    def _showdown_pre_solve_cause(self) -> Optional[str]:
        """A rule that cannot be built, named before the solver runs."""
        if self.ban_k_dst_captain:
            locks = captain_lock_causes(self._player_df, self.locked_player_ids)
            if locks:
                return " ".join(locks)
        if self.captain_positions is not None or self.captain_min_salary is not None:
            # Cash removes an ineligible CPT row after Captain % is applied,
            # which used to drop a 100% request with no message.
            blocked = cash_captain_ineligible_causes(
                self._player_df,
                allowed_positions=self._captain_positions_allowed(),
                min_salary=self.captain_min_salary,
            )
            if blocked:
                return " ".join(blocked)
        if self.min_players_per_team_enabled:
            split = team_split_cause(
                True,
                int(self.min_players_per_team),
                self.team_split,
            )
            if split:
                return split
            # 4 or 5 from each team cannot fit six spots. Say so before CBC runs.
            fit = team_minimum_fit_cause(True, int(self.min_players_per_team))
            if fit:
                return fit
            supply = roster_supply_cause(self._player_df, int(self.min_players_per_team))
            if supply:
                return supply
        split_supply = team_split_supply_cause(
            self._player_df,
            self.team_split,
            self.team_split_team,
        )
        if split_supply:
            return split_supply
        bounds = self.salary_resolution()
        if bounds.conflict:
            return bounds.conflict
        return None

    def _apply_min_players_per_team(self, optimizer, players: List[Player]) -> None:
        """At least N players from each team. CPT and FLEX rows both count.

        DraftKings captain mode caps one team at five in the pydfs site
        settings. That cap does not look at this switch, so a 6-0 lineup
        stays illegal when the switch is off. This rule only raises the floor.
        """
        if not self.min_players_per_team_enabled:
            return
        minimum = int(self.min_players_per_team)
        grouped: Dict[str, List[Player]] = {}
        for player in players:
            team = str(player.team or "").strip()
            if team:
                grouped.setdefault(team.upper(), []).append(player)
        for members in grouped.values():
            distinct = {player_person_key(player) for player in members}
            if len(distinct) < minimum:
                raise RuntimeError(
                    shortfall_message(
                        self.lineup_count,
                        0,
                        (
                            f"{RULE_MIN_PER_TEAM}. {members[0].team} has "
                            f"{len(distinct)} different players and the minimum is "
                            f"{minimum}. The minimum was not lowered."
                        ),
                    )
                )
        optimizer._showdown_min_per_team = minimum
        optimizer.add_new_rule(MinPlayersPerTeamRule)

    def _rule_cause_text(self, flag: str) -> str:
        if flag == "ban_k_dst_captain":
            return (
                f"{RULE_NO_K_DST_CAPTAIN}. K and DST can be FLEX and cannot be CPT."
            )
        if flag == "min_players_per_team_enabled":
            return (
                f"{RULE_MIN_PER_TEAM}. Each team needs at least "
                f"{int(self.min_players_per_team)} players. "
                "CPT and FLEX each count as one."
            )
        cap = slate_salary_cap(self._player_df)
        spend = minimum_spend(cap, int(self.max_unused_salary))
        return (
            f"{RULE_SALARY_FLOOR}. Unused salary can be at most "
            f"${int(self.max_unused_salary):,} "
            f"(spend at least ${spend:,} of the ${cap:,} cap)."
        )

    def _can_reach(
        self,
        players: List[Player],
        count: int,
        prior: Optional[Sequence[pd.DataFrame]] = None,
        **overrides: bool,
    ) -> bool:
        """Whether ``count`` more lineups exist after turning the named rules off.

        ``prior`` is the lineups already exported. The check asks for one new
        lineup against that set instead of rebuilding the whole batch, which
        is what made a short 150-lineup run several times slower than the
        solve. The returned lineups are discarded. Exposure and the rule
        flags are put back, so this does not loosen the lineup that was exported.
        """
        saved_flags = {name: getattr(self, name) for name in overrides}
        saved_core = self.require_starting_core
        saved_exposure = [
            (player, player.min_exposure, player.max_exposure) for player in players
        ]
        saved_notes = list(self._solver_constraint_notes)
        saved_shortfall = self.last_shortfall
        try:
            # Starting core already retries without itself. Keep it off here so
            # the check names a showdown rule instead of that retry.
            self.require_starting_core = False
            for name, value in overrides.items():
                setattr(self, name, value)
            for player, minimum, maximum in saved_exposure:
                player.min_exposure = minimum
                player.max_exposure = maximum
            try:
                optimizer = self._build_optimizer(players)
                raw = self._consume_lineups(
                    optimizer,
                    int(count),
                    players,
                    list(prior or []),
                )
            except (GenerateLineupException, RuntimeError):
                return False
            return len(raw) >= int(count)
        finally:
            self.require_starting_core = saved_core
            for name, value in saved_flags.items():
                setattr(self, name, value)
            for player, minimum, maximum in saved_exposure:
                player.min_exposure = minimum
                player.max_exposure = maximum
            self._solver_constraint_notes = saved_notes
            self.last_shortfall = saved_shortfall

    def _attribute_showdown_shortfall(
        self,
        players: List[Player],
        frames: Sequence[pd.DataFrame],
        requested: int,
    ) -> Optional[str]:
        """Name the showdown rule that stops the next lineup, if one does.

        A rule is named only when turning that rule off allows one more lineup
        on top of the lineups already built, and the others stay on. A
        combination is named when no single rule is enough. Each check is one
        lineup. Other limits keep the existing shortfall text.
        """
        flags = {
            "ban_k_dst_captain": bool(self.ban_k_dst_captain),
            "min_players_per_team_enabled": bool(self.min_players_per_team_enabled),
            "salary_floor": bool(self.salary_floor),
        }
        active = [name for name, enabled in flags.items() if enabled]
        if not active:
            return None
        exported = list(frames)

        def opens(overrides: Dict[str, bool]) -> bool:
            return self._can_reach(players, 1, exported, **overrides)

        single = [name for name in active if opens({name: False})]
        if len(single) == 1:
            return (
                f"{self._rule_cause_text(single[0])} "
                "The rule was not loosened."
            )
        if len(single) > 1:
            detail = " ".join(self._rule_cause_text(name) for name in single)
            return (
                f"{detail} Together they blocked another lineup. "
                "Neither rule was loosened."
            )
        if len(active) > 1 and opens({name: False for name in active}):
            detail = " ".join(self._rule_cause_text(name) for name in active)
            return (
                f"{detail} Together they blocked another lineup. "
                "None of those rules was loosened."
            )
        return None

    def _remember_rule_shortfall(
        self,
        requested: int,
        built: int,
        cause: str,
        diagnostic: Optional[PortfolioShortfall] = None,
    ) -> str:
        message = shortfall_message(requested, built, cause)
        suffix = _diagnostic_suffix(diagnostic)
        if suffix:
            message = f"{message} {suffix}"
        candidates = () if diagnostic is None else tuple(diagnostic.candidates)
        self.last_shortfall = PortfolioShortfall(
            requested=int(requested),
            built=int(built),
            message=message,
            proven=(cause,),
            candidates=candidates,
        )
        return message

    def _note_tier_rule(self, cause: Optional[str]) -> None:
        """Remember a binding rule while a salary tier is being solved.

        ``optimize_tiered_salaries`` replaces ``last_shortfall`` after the
        tiers. The cause has to live somewhere that replacement does not wipe.
        """
        if not cause or not self._inside_portfolio:
            return
        causes = getattr(self, "_tier_rule_causes", None)
        if causes is None:
            causes = []
            self._tier_rule_causes = causes
        causes.append(cause)

    def _build_optimizer(self, players: List[Player]):
        optimizer = get_optimizer(self.site, self.sport, solver=_ReportingPuLPSolver)
        install_person_uniqueness(optimizer)
        # Optional window. Showdown presets leave $200–$2,000 under the DK cap.
        self._apply_salary_caps(optimizer)
        self._apply_injury_filter(optimizer)
        self._apply_kicker_exposure_cap(players)
        self._apply_captain_exposure(players)
        optimizer.player_pool.load_players(players)
        # Both teams. This does not look at min_players_per_team_enabled.
        min_teams = self.min_teams
        if self.team_split is not None and self.team_split[1] == 0:
            min_teams = None
        if min_teams is not None:
            optimizer.set_total_teams(min_teams=int(min_teams))
        if self.max_repeating_players is not None and int(self.max_repeating_players) >= 1:
            optimizer.set_max_repeating_players(self.max_repeating_players)
        self._apply_captain_eligibility(optimizer, players)
        self._apply_dst_ban(optimizer, players)
        self._apply_projection_floor(optimizer, players)
        self._apply_confirmed_quarterbacks(optimizer, players)
        self._apply_flex_salary_floor(optimizer, players)
        self._apply_locked_players(optimizer)
        self._apply_te_limit(optimizer, players)
        self._apply_cheap_player_cap(optimizer, players)
        self._apply_same_team_rb_limit(optimizer, players)
        self._apply_starting_core(optimizer, players)
        self._apply_quarterback_limit(optimizer, players)
        self._apply_team_split(optimizer, players)
        self._apply_min_players_per_team(optimizer, players)
        self._apply_game_script(optimizer, players)
        self._apply_kicker_limit(optimizer, players)
        self._apply_dst_limit(optimizer, players)
        self._apply_dst_negative_correlation(optimizer, players)
        self._apply_ownership_cap(optimizer)
        self._apply_player_groups(optimizer)
        return optimizer

    def generate_lineups(self, n: Optional[int] = None) -> List[pd.DataFrame]:
        count = self.lineup_count if n is None else int(n)
        if not 1 <= count <= 150:
            raise ValueError("lineup count must be between 1 and 150")
        if not self._inside_portfolio:
            self.last_shortfall = None
            self.portfolio_size = count
            self._reset_min_tracking()
            self._ownership_cap_note = None
            self.last_construction_report = None
        self.last_lock_exposure_note = _lock_max_exposure_note(self._player_df)
        cause = self._showdown_pre_solve_cause()
        if cause:
            message = self._remember_rule_shortfall(count, 0, cause)
            if getattr(self, "_capacity_probe", False):
                return []
            raise RuntimeError(message)
        blocked = self._player_group_block_message()
        if blocked:
            if getattr(self, "_capacity_probe", False):
                return []
            raise RuntimeError(blocked)
        players = self._players_for_optimize()
        try:
            if self.require_starting_core:
                try:
                    frames = self._optimize_showdown(players, count)
                except GenerateLineupException:
                    self.require_starting_core = False
                    try:
                        frames = self._optimize_showdown(players, count)
                    finally:
                        self.require_starting_core = True
            else:
                frames = self._optimize_showdown(players, count)
        except GenerateLineupException as exc:
            self._solver_constraint_notes = list(getattr(exc, "invalid_constraints", []) or [])
            if getattr(self, "_capacity_probe", False):
                return []
            diagnostic = self.explain_lineup_shortfall([], count)
            rule_cause = self._attribute_showdown_shortfall(players, [], count)
            if rule_cause:
                self._note_tier_rule(rule_cause)
                raise RuntimeError(
                    self._remember_rule_shortfall(count, 0, rule_cause, diagnostic)
                ) from exc
            split_cause = self._team_split_block_cause(players)
            if split_cause:
                self._note_tier_rule(split_cause)
                raise RuntimeError(
                    self._remember_rule_shortfall(count, 0, split_cause, diagnostic)
                ) from exc
            group_message = self._player_group_infeasible_message()
            if group_message:
                raise RuntimeError(group_message) from exc
            if self._limits_configured():
                self._finalize_min_report([], count)
                self.last_shortfall = self.explain_lineup_shortfall([], count)
                raise RuntimeError(self._limit_failure_message()) from exc
            raise
        if getattr(self, "_capacity_probe", False):
            return frames
        self._finish_shortfall(frames, count)
        self._publish_ownership_note()
        if len(frames) < count:
            diagnostic = self.last_shortfall
            if self._inside_portfolio:
                # The portfolio batch does not write last_shortfall above, so
                # the overlap detail for this tier is computed here. The tier
                # helper still replaces the stored message with the combined one.
                diagnostic = self.explain_lineup_shortfall(frames, count)
            rule_cause = self._attribute_showdown_shortfall(players, frames, count)
            if rule_cause:
                self._note_tier_rule(rule_cause)
                self._remember_rule_shortfall(count, len(frames), rule_cause, diagnostic)
        return frames

    def _optimize_showdown(self, players: List[Player], count: int) -> List[pd.DataFrame]:
        prior = self._prior_frames(None)
        self._active_prior_lineups = prior
        self._active_batch_size = count
        optimizer = self._build_optimizer(players)
        raw_lineups = self._consume_lineups(optimizer, count, players, prior)
        return [self.format_lineup(lineup) for lineup in raw_lineups]


def classic_gpp_rule_check(
    lineups: Sequence[pd.DataFrame],
    *,
    overlap_cap: Optional[int] = None,
    salary_min: Optional[int] = None,
    salary_max: int = DK_SALARY_CAP,
    flex_positions: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Score each Classic lineup against the large-field stack, bring-back, salary, and overlap rules."""
    rows = []
    id_sets = []
    for lineup in lineups:
        ids = set(lineup["ID"].astype(str)) if "ID" in lineup.columns else set(lineup["Name"].astype(str))
        id_sets.append(ids)
    for index, lineup in enumerate(lineups):
        reasons: List[str] = []
        qb_rows = lineup.loc[lineup["Slot"] == "QB"] if "Slot" in lineup.columns else lineup.iloc[0:0]
        if qb_rows.empty:
            stack = "No QB"
            bring_back = ""
            reasons.append("No QB")
        else:
            qb = qb_rows.iloc[0]
            qb_team = str(qb["Team"])
            opponent = str(qb.get("Opponent", "") or "")
            catchers = lineup[
                (lineup["Team"].astype(str) == qb_team)
                & lineup["Position"].map(lambda pos: bool(_position_tokens(pos) & set(PASS_CATCHERS)))
            ]
            wideouts = [
                name
                for name, pos in zip(catchers["Name"], catchers["Position"])
                if "WR" in _position_tokens(pos)
            ]
            catcher_names = [str(name).strip() for name in catchers["Name"]]
            stack = " + ".join([str(qb["Name"]).strip(), *catcher_names]) if catcher_names else str(qb["Name"]).strip()
            if len(catchers) < 2:
                reasons.append("Stack needs 2 pass-catchers")
            if not wideouts:
                reasons.append("Stack needs a WR")
            if opponent:
                bring_rows = lineup[
                    (lineup["Team"].astype(str) == opponent)
                    & lineup["Position"].map(
                        lambda pos: bool(_position_tokens(pos) & set(SKILL_POSITIONS))
                    )
                ]
            else:
                bring_rows = lineup.iloc[0:0]
                reasons.append("No bring-back")
            bring_names = [str(name).strip() for name in bring_rows["Name"]] if len(bring_rows) else []
            bring_back = ", ".join(bring_names)
            if opponent and not bring_names:
                reasons.append("No bring-back")
        spent = int(lineup.attrs.get("salary", int(lineup["Salary"].sum())))
        if salary_min is not None and not salary_min <= spent <= int(salary_max):
            reasons.append(f"Salary outside ${int(salary_min):,}–${int(salary_max):,}")
        shared = 0
        for other_index, other_ids in enumerate(id_sets):
            if other_index == index:
                continue
            shared = max(shared, len(id_sets[index] & other_ids))
        if overlap_cap is not None and shared > int(overlap_cap):
            reasons.append(f"Shares {shared} players")
        flex_label = ""
        if "Slot" in lineup.columns:
            flex_rows = lineup.loc[lineup["Slot"] == "FLEX"]
            if not flex_rows.empty:
                flex_label = str(flex_rows.iloc[0]["Position"])
                allowed_flex = {pos.upper() for pos in flex_positions} if flex_positions else set()
                if allowed_flex and not (_position_tokens(flex_label) & allowed_flex):
                    reasons.append(f"Flex is {flex_label}")
        rows.append(
            {
                "Lineup": index + 1,
                "Stack": stack,
                "Bring-back": bring_back,
                "Flex": flex_label,
                "Salary remaining": int(DK_SALARY_CAP - spent),
                "Max overlap": shared,
                "Result": "Pass" if not reasons else "; ".join(reasons),
            }
        )
    return pd.DataFrame(rows)


def tiered_lineup_counts(total_n: int, leave_money_ratio: float) -> Tuple[int, int]:
    """Split ``total_n`` into ``(full-cap count, leave-money count)``."""
    total_n = int(total_n)
    ratio = float(leave_money_ratio)
    if total_n < 1:
        raise ValueError("total_n must be at least 1")
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("leave_money_ratio must be between 0 and 1")
    standard_n = int(round((1.0 - ratio) * total_n))
    standard_n = max(0, min(total_n, standard_n))
    return standard_n, total_n - standard_n


def optimize_tiered_salaries(
    optimizer: BaseNFLOptimizer,
    total_n: int,
    leave_money_ratio: float = 0.4,
    standard_cap: int = DK_SALARY_CAP,
    discount_cap: int = 49_500,
    discount_floor: int = 48_000,
    standard_floor: int = STANDARD_TIER_FLOOR,
) -> List[pd.DataFrame]:
    """
    Build a portfolio where only ``leave_money_ratio`` of lineups spend under the cap.

    The first batch uses salary bounds of ``standard_floor``–``standard_cap`` and contains
    ``(1 - leave_money_ratio) * total_n`` lineups. The rest are solved after
    ``set_max_salary_cap(discount_cap)`` and ``set_min_salary_cap(discount_floor)``.
    Salary settings on ``optimizer`` are restored when the call finishes.
    """
    standard_n, discount_n = tiered_lineup_counts(total_n, leave_money_ratio)
    standard_cap = int(standard_cap)
    standard_floor, discount_floor, discount_cap = resolve_tiered_salary_windows(
        standard_floor,
        discount_floor,
        discount_cap,
        standard_cap=standard_cap,
    )

    previous_min = optimizer.min_salary_cap
    previous_max = optimizer.max_salary_cap
    previous_size = getattr(optimizer, "portfolio_size", None)
    previous_lineups = getattr(optimizer, "portfolio_lineups", None)
    previous_inside = getattr(optimizer, "_inside_portfolio", False)
    lineups: List[pd.DataFrame] = []
    optimizer._inside_portfolio = True
    optimizer.portfolio_size = int(total_n)
    optimizer.last_shortfall = None
    optimizer._tier_rule_causes = []
    reset_min = getattr(optimizer, "_reset_min_tracking", None)
    if reset_min is not None:
        reset_min()
    reset_rules = getattr(optimizer, "_reset_construction_tracking", None)
    if reset_rules is not None:
        reset_rules()
    try:
        if standard_n:
            optimizer.set_max_salary_cap(standard_cap)
            optimizer.set_min_salary_cap(standard_floor)
            optimizer.portfolio_lineups = []
            lineups.extend(optimizer.generate_lineups(standard_n))
        if discount_n:
            optimizer.set_max_salary_cap(discount_cap)
            optimizer.set_min_salary_cap(discount_floor)
            optimizer.portfolio_lineups = list(lineups)
            lineups.extend(optimizer.generate_lineups(discount_n))
        if len(lineups) < int(total_n):
            diagnostic = optimizer.explain_lineup_shortfall(lineups, total_n)
            causes = list(dict.fromkeys(getattr(optimizer, "_tier_rule_causes", None) or []))
            remember = getattr(optimizer, "_remember_rule_shortfall", None)
            if causes and remember is not None:
                cause = causes[0] if len(causes) == 1 else " ".join(causes)
                remember(int(total_n), len(lineups), cause, diagnostic)
            else:
                optimizer.last_shortfall = diagnostic
        else:
            optimizer.last_shortfall = None
        finalize_min = getattr(optimizer, "_finalize_min_report", None)
        if finalize_min is not None:
            finalize_min(lineups, total_n)
        finalize_rules = getattr(optimizer, "_finalize_construction_report", None)
        if finalize_rules is not None:
            finalize_rules(lineups)
    finally:
        optimizer._inside_portfolio = previous_inside
        optimizer.portfolio_size = previous_size
        optimizer.portfolio_lineups = previous_lineups
        optimizer.set_min_salary_cap(previous_min)
        optimizer.set_max_salary_cap(previous_max)
    return lineups


def _preference_groups(
    total: int,
    own_n: int,
    bring_n: int,
    *,
    tiered: bool,
    leave_money_ratio: float,
) -> List[dict]:
    """Salary tier and preference flag for each lineup, grouped into batches.

    Constrained lineups come first so the share is claimed before exposure
    fills the rest of the portfolio. Salary tiers keep the same counts
    ``tiered_lineup_counts`` would use for the whole set.
    """
    total = int(total)
    if tiered:
        standard_n, discount_n = tiered_lineup_counts(total, leave_money_ratio)
        tiers = ["standard"] * standard_n + ["discount"] * discount_n
    else:
        tiers = ["open"] * total
    own = [False] * total
    bring = [False] * total
    overlap = max(0, int(own_n) + int(bring_n) - total)
    index = 0
    for _ in range(overlap):
        own[index] = True
        bring[index] = True
        index += 1
    for _ in range(int(own_n) - overlap):
        own[index] = True
        index += 1
    for _ in range(int(bring_n) - overlap):
        bring[index] = True
        index += 1
    groups: List[dict] = []
    for tier, want_own, want_bring in zip(tiers, own, bring):
        if (
            groups
            and groups[-1]["tier"] == tier
            and groups[-1]["own"] == want_own
            and groups[-1]["bring"] == want_bring
        ):
            groups[-1]["count"] += 1
        else:
            groups.append(
                {"tier": tier, "own": want_own, "bring": want_bring, "count": 1}
            )
    return groups


def optimize_preference_shares(
    optimizer: "NFLClassicOptimizer",
    total_n: int,
    *,
    own_wr1_share: float = 0.0,
    bring_back_share: float = 0.0,
    tiered: bool = False,
    leave_money_ratio: float = 0.4,
    standard_cap: int = DK_SALARY_CAP,
    discount_cap: int = 49_500,
    discount_floor: int = 48_000,
    standard_floor: int = STANDARD_TIER_FLOOR,
) -> List[pd.DataFrame]:
    """Build lineups in batches, the same way tiered salary does.

    A share of 0 leaves that preference off and, when both shares are 0,
    calls the existing single-solve or tiered path. A positive share solves
    that many lineups with the preference on, then fills the rest without it.
    A batch that comes up short is filled without the preference, and the
    construction report names the gap. Player exposure and team-stack caps
    still use the full portfolio size.
    """
    total_n = int(total_n)
    own_share = max(0.0, float(own_wr1_share))
    bring_share = max(0.0, float(bring_back_share))
    if own_share <= 0.0 and bring_share <= 0.0:
        if tiered:
            return optimize_tiered_salaries(
                optimizer,
                total_n,
                leave_money_ratio=leave_money_ratio,
                standard_cap=standard_cap,
                discount_cap=discount_cap,
                discount_floor=discount_floor,
                standard_floor=standard_floor,
            )
        return list(optimizer.generate_lineups(total_n))

    own_n = appearances_needed(own_share, total_n)
    bring_n = appearances_needed(bring_share, total_n)
    groups = _preference_groups(
        total_n,
        own_n,
        bring_n,
        tiered=bool(tiered),
        leave_money_ratio=float(leave_money_ratio),
    )
    standard_floor, discount_floor, discount_cap = resolve_tiered_salary_windows(
        standard_floor,
        discount_floor,
        discount_cap,
        standard_cap=standard_cap,
    )
    previous_min = optimizer.min_salary_cap
    previous_max = optimizer.max_salary_cap
    previous_size = getattr(optimizer, "portfolio_size", None)
    previous_lineups = getattr(optimizer, "portfolio_lineups", None)
    previous_inside = getattr(optimizer, "_inside_portfolio", False)
    previous_own = bool(getattr(optimizer, "own_wr1", False))
    previous_bring = bool(getattr(optimizer, "bring_back_top", False))
    lineups: List[pd.DataFrame] = []
    backfill: List[tuple] = []
    optimizer._inside_portfolio = True
    optimizer.portfolio_size = int(total_n)
    optimizer.last_shortfall = None
    optimizer._tier_rule_causes = []
    reset_min = getattr(optimizer, "_reset_min_tracking", None)
    if reset_min is not None:
        reset_min()
    reset_rules = getattr(optimizer, "_reset_construction_tracking", None)
    if reset_rules is not None:
        reset_rules()

    def _apply_tier(tier: str) -> None:
        if tier == "standard":
            optimizer.set_max_salary_cap(int(standard_cap))
            optimizer.set_min_salary_cap(int(standard_floor))
        elif tier == "discount":
            optimizer.set_max_salary_cap(int(discount_cap))
            optimizer.set_min_salary_cap(int(discount_floor))
        else:
            optimizer.set_min_salary_cap(previous_min)
            optimizer.set_max_salary_cap(previous_max)

    try:
        for group in groups:
            if int(group["count"]) < 1:
                continue
            optimizer.own_wr1 = bool(group["own"])
            optimizer.bring_back_top = bool(group["bring"])
            _apply_tier(str(group["tier"]))
            optimizer.portfolio_lineups = list(lineups)
            built = list(optimizer.generate_lineups(int(group["count"])))
            lineups.extend(built)
            missed = int(group["count"]) - len(built)
            if missed and (group["own"] or group["bring"]):
                backfill.append((str(group["tier"]), missed))
        for tier, missed in backfill:
            optimizer.own_wr1 = False
            optimizer.bring_back_top = False
            _apply_tier(tier)
            optimizer.portfolio_lineups = list(lineups)
            lineups.extend(optimizer.generate_lineups(int(missed)))
        if len(lineups) < int(total_n):
            diagnostic = optimizer.explain_lineup_shortfall(lineups, total_n)
            causes = list(dict.fromkeys(getattr(optimizer, "_tier_rule_causes", None) or []))
            remember = getattr(optimizer, "_remember_rule_shortfall", None)
            if causes and remember is not None:
                cause = causes[0] if len(causes) == 1 else " ".join(causes)
                remember(int(total_n), len(lineups), cause, diagnostic)
            else:
                optimizer.last_shortfall = diagnostic
        else:
            optimizer.last_shortfall = None
        finalize_min = getattr(optimizer, "_finalize_min_report", None)
        if finalize_min is not None:
            finalize_min(lineups, total_n)
        finalize_rules = getattr(optimizer, "_finalize_construction_report", None)
        if finalize_rules is not None:
            finalize_rules(lineups)
        pool = getattr(optimizer, "last_projected_frame", None)
        if pool is None:
            pool = getattr(optimizer, "_player_df", None)
        extra: List[str] = []
        if own_n:
            got = sum(1 for lineup in lineups if lineup_includes_own_wr1(lineup, pool))
            if got < own_n:
                extra.append(share_shortfall_message(RULE_OWN_WR1, got, own_n, len(lineups)))
        if bring_n:
            got = sum(
                1 for lineup in lineups if lineup_bring_back_is_wr1_or_rb1(lineup, pool)
            )
            if got < bring_n:
                extra.append(
                    share_shortfall_message(RULE_BRING_TOP, got, bring_n, len(lineups))
                )
        if extra:
            report = optimizer.last_construction_report
            prior = list(report.messages) if report is not None else []
            applied = (
                report.applied if report is not None else optimizer._construction_applied
            )
            optimizer.last_construction_report = report_from_messages(
                [*prior, *extra],
                applied,
            )
    finally:
        optimizer.own_wr1 = previous_own
        optimizer.bring_back_top = previous_bring
        optimizer._inside_portfolio = previous_inside
        optimizer.portfolio_size = previous_size
        optimizer.portfolio_lineups = previous_lineups
        optimizer.set_min_salary_cap(previous_min)
        optimizer.set_max_salary_cap(previous_max)
    return lineups


# max_tes is absent on purpose. Game-script batches keep the sidebar cap.
_GAME_SCRIPT_FIELDS = (
    "min_salary_cap",
    "max_salary_cap",
    "enable_qb_stack",
    "stack_pass_catchers",
    "enable_bring_back",
    "bring_back_position",
    "require_wr_in_stack",
    "slate_aware_gpp",
    "short_slate_stack_cap",
    "short_slate_overlap_clamp",
    "flex_positions",
    "exclude_vs_dst",
    "max_repeating_players",
    "primary_stack",
    "mini_stack",
    "rb_dst_favorite",
    "ban_underdog_rbs",
    "primary_bring_back_wr1",
    "ban_qb_favorite_window",
    "max_dst_salary",
    "own_wr1",
    "bring_back_top",
)


def optimize_game_scripts(
    optimizer: "NFLClassicOptimizer",
    buckets: Sequence[GameScriptBucket],
    max_repeating_players: int = GAME_SCRIPT_MAX_REPEATING,
) -> List[pd.DataFrame]:
    """Solve one Classic bucket per game, then cap overlap across the portfolio.

    Each bucket uses that game's quarterback, one same-team pass catcher, an
    opposing skill player, a WR/RB flex, no skill player against the defense,
    and that bucket's salary cap. Salary, stack, flex, and overlap settings
    are restored when the portfolio finishes.
    """
    if not isinstance(optimizer, NFLClassicOptimizer):
        raise TypeError("Game-script allocation is for Classic lineups.")
    repeating = int(max_repeating_players)
    if repeating < 1:
        raise ValueError("max repeating players must be at least 1")
    saved = {name: getattr(optimizer, name) for name in _GAME_SCRIPT_FIELDS}
    previous_size = optimizer.portfolio_size
    previous_lineups = optimizer.portfolio_lineups
    previous_inside = optimizer._inside_portfolio
    prior: List[pd.DataFrame] = []
    requested = sum(max(0, int(bucket.lineups)) for bucket in buckets)
    optimizer._inside_portfolio = True
    optimizer.portfolio_size = requested
    optimizer.last_shortfall = None
    optimizer._tier_rule_causes = []
    reset_min = getattr(optimizer, "_reset_min_tracking", None)
    if reset_min is not None:
        reset_min()
    reset_rules = getattr(optimizer, "_reset_construction_tracking", None)
    if reset_rules is not None:
        reset_rules()
    try:
        optimizer.set_qb_stack(
            True, pass_catchers=1, bring_back=True, bring_back_position="SKILL"
        )
        optimizer.primary_stack = False
        optimizer.mini_stack = False
        optimizer.rb_dst_favorite = False
        optimizer.ban_underdog_rbs = False
        optimizer.primary_bring_back_wr1 = False
        optimizer.ban_qb_favorite_window = False
        optimizer.max_dst_salary = None
        optimizer.own_wr1 = False
        optimizer.bring_back_top = False
        optimizer.require_wr_in_stack = False
        optimizer.slate_aware_gpp = False
        if hasattr(optimizer, "short_slate_stack_cap"):
            optimizer.short_slate_stack_cap = False
        if hasattr(optimizer, "short_slate_overlap_clamp"):
            optimizer.short_slate_overlap_clamp = False
        optimizer.flex_positions = GAME_SCRIPT_FLEX
        optimizer.exclude_vs_dst = True
        optimizer.set_max_repeating_players(repeating)
        optimizer.set_min_salary_cap(None)
        for bucket in buckets:
            count = int(bucket.lineups)
            if count < 0:
                raise ValueError("lineup count must be >= 0")
            if count == 0:
                continue
            away, home = _teams_in_game(bucket.game)
            optimizer.set_max_salary_cap(int(bucket.salary_cap))
            optimizer.portfolio_lineups = list(prior)
            prior.extend(
                optimizer.generate_lineups(
                    count,
                    existing_lineups=prior,
                    quarterback_teams=(away, home),
                    game_script=f"{away}@{home}",
                )
            )
        if len(prior) < requested:
            diagnostic = optimizer.explain_lineup_shortfall(prior, requested)
            causes = list(dict.fromkeys(getattr(optimizer, "_tier_rule_causes", None) or []))
            remember = getattr(optimizer, "_remember_rule_shortfall", None)
            if causes and remember is not None:
                cause = causes[0] if len(causes) == 1 else " ".join(causes)
                remember(requested, len(prior), cause, diagnostic)
            else:
                optimizer.last_shortfall = diagnostic
        else:
            optimizer.last_shortfall = None
        finalize_min = getattr(optimizer, "_finalize_min_report", None)
        if finalize_min is not None:
            finalize_min(prior, requested)
        finalize_rules = getattr(optimizer, "_finalize_construction_report", None)
        if finalize_rules is not None:
            finalize_rules(prior)
        return prior
    finally:
        optimizer._inside_portfolio = previous_inside
        optimizer.portfolio_size = previous_size
        optimizer.portfolio_lineups = previous_lineups
        for name, value in saved.items():
            setattr(optimizer, name, value)


def game_script_summary(lineups: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Lineup counts per game, in the order the games were solved."""
    counts: Dict[str, int] = {}
    order: List[str] = []
    for lineup in lineups:
        game = str(lineup.attrs.get("game_script") or "")
        if game not in counts:
            order.append(game)
            counts[game] = 0
        counts[game] += 1
    if not order:
        return pd.DataFrame(columns=["Game", "Lineups"])
    return pd.DataFrame(
        {"Game": order, "Lineups": [counts[game] for game in order]}
    )


def player_exposure_table(
    lineups: Sequence[pd.DataFrame],
    requested: Optional[int] = None,
    min_players: Optional[Sequence[dict]] = None,
) -> pd.DataFrame:
    """How often each real player appears, highest count first.

    Showdown captain and flex rows of the same name and team are one player.
    ``Exported %`` is the share of the lineups that were built. ``Requested %``
    is the share of ``requested``. ``min_players`` adds each minimum and
    whether the count met it, including a player who was never rostered.
    The DraftKings upload file cannot carry this table; use
    ``exposure_report_csv`` for a separate summary.
    """
    return exposure_report_frame(
        lineups,
        requested=requested,
        min_players=min_players,
    )


def get_nfl_optimizer(contest_format: ContestFormat | str) -> BaseNFLOptimizer:
    """Factory for Classic vs Showdown optimizer instances."""
    fmt = ContestFormat(contest_format)
    if fmt is ContestFormat.SHOWDOWN:
        return NFLShowdownOptimizer()
    return NFLClassicOptimizer()
