"""Classic FLEX slot placement for DraftKings late swap.

The latest-starting player at the FLEX position is placed in FLEX. The other
players at that position keep their relative order in the dedicated slots.
Showdown rosters are left unchanged. Missing or unreadable kickoffs are
unranked: they never invent a time, and a lineup whose FLEX-position players
all lack a parseable kickoff stays in its current order.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import pandas as pd

CLASSIC_FLEX_POSITIONS = frozenset({"RB", "WR", "TE"})
_SLOT_LABELS = frozenset({"FLEX", "CPT", "UTIL"})
_BLANK_GAME = frozenset({"", "nan", "none", "<na>", "nat"})


def football_position(value: object) -> str:
    """Primary football position from ``WR`` or ``RB/FLEX``. Slot labels drop out."""
    for part in str(value or "").split("/"):
        token = part.strip().upper()
        if token and token not in _SLOT_LABELS:
            return token
    return ""


def _blank_game_info(value: object) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower() in _BLANK_GAME


def _kickoff(raw: object) -> Optional[datetime]:
    """Aware kickoff from DraftKings ``Game Info``, or None when it cannot be read."""
    # slate_games imports the optimizer, which formats Classic lineups through
    # this helper. Import at call time so that cycle never starts at import.
    from .slate_games import kickoff_datetime

    try:
        return kickoff_datetime(raw)
    except (TypeError, ValueError, OverflowError):
        return None


def _row_position(row: pd.Series) -> str:
    position = football_position(row["Position"]) if "Position" in row.index else ""
    if position:
        return position
    slot = str(row.get("Slot") or "").strip().upper()
    if slot in CLASSIC_FLEX_POSITIONS or slot in {"QB", "DST", "DEF"}:
        return "DST" if slot == "DEF" else slot
    return ""


def _game_info(row: pd.Series) -> object:
    if "Game Info" not in row.index:
        return None
    return row.get("Game Info")


def order_classic_flex(lineup: pd.DataFrame) -> pd.DataFrame:
    """Put the latest-starting FLEX-position player in the Classic FLEX slot.

    ``P`` is the football position of the player currently in FLEX (RB, WR, or
    TE). Among lineup players at ``P``, a dedicated-slot player moves to FLEX
    only when that player has a parseable kickoff strictly later than the
    current FLEX kickoff. When FLEX itself has no parseable kickoff, the
    latest parseable kickoff among the ``P`` players is used, and the first
    such player in the current order wins a tie. Remaining ``P`` players fill
    the dedicated ``P`` slots in their existing relative order.

    Equal kickoffs, a single-window slate, and a FLEX-position group with no
    parseable ``Game Info`` leave the lineup unchanged. Showdown frames (any
    CPT slot) are returned as given. The input frame is not modified.
    """
    if not isinstance(lineup, pd.DataFrame) or lineup.empty or "Slot" not in lineup.columns:
        return lineup

    slots = lineup["Slot"].astype(str).str.strip().str.upper()
    if bool(slots.eq("CPT").any()):
        return lineup

    flex_positions = [i for i, slot in enumerate(slots) if slot == "FLEX"]
    if len(flex_positions) != 1:
        return lineup
    flex_idx = flex_positions[0]
    flex_pos = _row_position(lineup.iloc[flex_idx])
    if flex_pos not in CLASSIC_FLEX_POSITIONS:
        return lineup

    peer_idx = [i for i in range(len(lineup)) if _row_position(lineup.iloc[i]) == flex_pos]
    if flex_idx not in peer_idx:
        return lineup
    if len(peer_idx) < 2:
        return lineup

    kickoffs = {i: _kickoff(_game_info(lineup.iloc[i])) for i in peer_idx}
    flex_kick = kickoffs[flex_idx]
    chosen = flex_idx

    if flex_kick is None:
        ranked = [
            (kickoffs[i], order, i)
            for order, i in enumerate(peer_idx)
            if kickoffs[i] is not None
        ]
        if not ranked:
            return lineup
        chosen = max(ranked, key=lambda item: (item[0], -item[1]))[2]
    else:
        later = [
            (kickoffs[i], order, i)
            for order, i in enumerate(peer_idx)
            if i != flex_idx and kickoffs[i] is not None and kickoffs[i] > flex_kick
        ]
        if not later:
            return lineup
        chosen = max(later, key=lambda item: (item[0], -item[1]))[2]

    if chosen == flex_idx:
        return lineup

    dedicated = [i for i, slot in enumerate(slots) if slot == flex_pos]
    remaining = [i for i in peer_idx if i != chosen]
    if len(dedicated) != len(remaining):
        return lineup

    player_for_slot = {slot_idx: player_idx for slot_idx, player_idx in zip(dedicated, remaining)}
    player_for_slot[flex_idx] = chosen
    rows = []
    for slot_idx in range(len(lineup)):
        source_idx = player_for_slot.get(slot_idx, slot_idx)
        row = lineup.iloc[source_idx].copy()
        row["Slot"] = lineup.iloc[slot_idx]["Slot"]
        rows.append(row)
    ordered = pd.DataFrame(rows, columns=lineup.columns)
    ordered.index = lineup.index
    ordered.attrs = dict(lineup.attrs)
    return ordered


def with_lineup_game_info(
    lineup: pd.DataFrame,
    pool: pd.DataFrame | None,
) -> pd.DataFrame:
    """Copy ``Game Info`` from the salary pool onto lineup rows that lack it."""
    if not isinstance(lineup, pd.DataFrame) or lineup.empty or "ID" not in lineup.columns:
        return lineup
    if "Game Info" in lineup.columns and not any(_blank_game_info(value) for value in lineup["Game Info"]):
        return lineup
    if (
        not isinstance(pool, pd.DataFrame)
        or pool.empty
        or "Game Info" not in pool.columns
        or "ID" not in pool.columns
    ):
        return lineup
    by_id = (
        pool.assign(_id=pool["ID"].astype(str))
        .drop_duplicates("_id", keep="first")
        .set_index("_id")["Game Info"]
    )
    filled = lineup.copy()
    mapped = filled["ID"].astype(str).map(by_id)
    if "Game Info" not in filled.columns:
        filled["Game Info"] = mapped
    else:
        missing = filled["Game Info"].map(_blank_game_info)
        filled.loc[missing, "Game Info"] = mapped.loc[missing]
    filled.attrs = dict(lineup.attrs)
    return filled
