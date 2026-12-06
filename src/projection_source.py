"""Where a pool row's projection came from.

Matching still requires name, team, and position to agree. This module only
describes the number that was kept. It does not change that number, accept a
team mismatch, or read Streamlit session state.

``projection_sources`` is the pure classification. The player table shows
``ProjectionSource``. The optimizer warning is built from the same records
after the caller checks that the summary belongs to this pool.
"""

from __future__ import annotations

import pandas as pd

from .names import person_key
from .parser import canon_injury_status
from .slate_week import dk_team

_SOURCE_COLUMNS = ("source", "reason", "flagged")
# Players already removed from the optimizer. They are not part of the warning.
EXCLUDED_WARNING_STATUSES = frozenset({"OUT", "IR", "DOUBTFUL"})
# A flagged player is named when any one of these is true. Everyone else
# below the salary and FPPG lines is a count, unless the match itself failed.
RELEVANT_SALARY = 4500
RELEVANT_FPPG = 8.0
RELEVANT_WARNING_STATUSES = frozenset({"QUESTIONABLE", "PROBABLE"})


def _finite_number(value: object) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def _text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if text.casefold() in {"nan", "none", "<na>"}:
        return ""
    return text


def source_marker(source: object) -> str:
    """Table cell. Blank when the weekly Sleeper number was used."""
    if source == "fppg":
        return "FPPG"
    if source == "none":
        return "None"
    return ""


def _source_for_row(row: pd.Series) -> dict:
    status = _text(row.get("MatchStatus"))
    if status == "projection":
        return {"source": "sleeper", "reason": "", "flagged": False}

    has_fppg = _finite_number(row.get("AvgPointsPerGame")) is not None
    dk_abbrev = _text(row.get("TeamAbbrev")).upper()
    sleeper_abbrev = _text(row.get("SleeperTeam")).upper()
    team_differs = bool(sleeper_abbrev) and dk_team(sleeper_abbrev) != dk_team(dk_abbrev)

    if team_differs:
        if has_fppg:
            return {
                "source": "fppg",
                "reason": f"DK {dk_abbrev} vs Sleeper {sleeper_abbrev}, using FPPG",
                "flagged": True,
            }
        return {
            "source": "none",
            "reason": f"DK {dk_abbrev} vs Sleeper {sleeper_abbrev}, no FPPG",
            "flagged": True,
        }

    explain = _text(row.get("MatchExplain"))
    if status == "unmatched" and explain:
        if has_fppg:
            return {"source": "fppg", "reason": f"{explain}, using FPPG", "flagged": True}
        return {"source": "none", "reason": explain, "flagged": True}

    if status == "backup_zero":
        return {
            "source": "none",
            "reason": "no weekly Sleeper projection; salary-file average was not used",
            "flagged": True,
        }

    # A leftover Projection with no salary-file average is still not Sleeper.
    if not has_fppg:
        return {
            "source": "none",
            "reason": "no Sleeper projection and no FPPG",
            "flagged": True,
        }

    if status == "ambiguous":
        reason = "ambiguous Sleeper match, using FPPG"
    elif status == "depth_only":
        reason = "depth chart only, using FPPG"
    elif status == "starter_average":
        reason = "confirmed starter, using FPPG"
    elif status == "no_projection":
        reason = "no weekly Sleeper score, using FPPG"
    else:
        reason = "using FPPG"
    return {"source": "fppg", "reason": reason, "flagged": True}


def projection_sources(pool: object) -> pd.DataFrame:
    """Source and reason for every salary row.

    ``source`` is ``sleeper``, ``fppg``, or ``none``. ``flagged`` is false only
    when the weekly Sleeper number was applied. A team mismatch stays ``fppg``
    or ``none`` and names both teams. The projection column is not read in
    order to change it.
    """
    if not isinstance(pool, pd.DataFrame):
        return pd.DataFrame(columns=list(_SOURCE_COLUMNS))
    records = [_source_for_row(row) for _, row in pool.iterrows()]
    return pd.DataFrame(records, index=pool.index, columns=list(_SOURCE_COLUMNS))


def attach_projection_sources(pool: pd.DataFrame) -> pd.DataFrame:
    """Add the table marker. Projection values are left as they are."""
    if not isinstance(pool, pd.DataFrame) or pool.empty:
        return pool
    sources = projection_sources(pool)
    pool["ProjectionSource"] = [source_marker(source) for source in sources["source"]]
    return pool


def _player_key(name: object, team: object, position: object, fallback: str) -> tuple:
    """One person. Captain and flex share a football position, so they collapse.

    Two skill positions with the same name and team stay separate. A defense
    is the team.
    """
    base = person_key(name, team, position)
    if base[0] == "dst":
        return ("dst", base[1], "DST")
    if not base[0] and not base[1]:
        return ("row", fallback, "")
    token = str(position or "").split("/")[0].strip().upper()
    return (base[0], base[1], token)


def _reason_rank(reason: object) -> int:
    text = str(reason or "")
    if "vs Sleeper" in text:
        return 3
    if text.startswith("ambiguous"):
        return 2
    return 1


def flagged_players(pool: object) -> list[dict]:
    """Flagged people, in pool order. Captain and flex are one person."""
    if not isinstance(pool, pd.DataFrame) or pool.empty:
        return []
    sources = projection_sources(pool)
    chosen: dict[tuple, dict] = {}
    order: list[tuple] = []
    for idx, row in pool.iterrows():
        name = _text(row.get("Name")) or "Unknown player"
        team = _text(row.get("TeamAbbrev")).upper()
        position = row.get("Position")
        key = _player_key(name, team, position, str(idx))
        injury = canon_injury_status(row.get("Injury"))
        item = {
            "name": name,
            "team": team,
            "position": _text(position).upper(),
            "source": sources.at[idx, "source"],
            "reason": sources.at[idx, "reason"],
            "flagged": bool(sources.at[idx, "flagged"]),
            "injury": injury,
            "salary": _finite_number(row.get("Salary")),
            "fppg": _finite_number(row.get("AvgPointsPerGame")),
            "status": _text(row.get("MatchStatus")),
            "excluded": injury in EXCLUDED_WARNING_STATUSES,
        }
        current = chosen.get(key)
        if current is None:
            chosen[key] = item
            order.append(key)
            continue
        replace = item["flagged"] and (
            not current["flagged"]
            or _reason_rank(item["reason"]) > _reason_rank(current["reason"])
        )
        if replace:
            chosen[key] = item
            _keep_warning_fields(item, current)
        else:
            _keep_warning_fields(current, item)
    return [chosen[key] for key in order if chosen[key]["flagged"]]


def _keep_warning_fields(kept: dict, extra: dict) -> None:
    """Keep the higher salary and a True excluded flag when two rows collapse."""
    extra_salary = extra.get("salary")
    kept_salary = kept.get("salary")
    if isinstance(extra_salary, (int, float)) and (
        not isinstance(kept_salary, (int, float)) or extra_salary > kept_salary
    ):
        kept["salary"] = extra_salary
    if kept.get("fppg") is None and extra.get("fppg") is not None:
        kept["fppg"] = extra["fppg"]
    if extra.get("excluded"):
        kept["excluded"] = True


def _warning_name(player: dict) -> str:
    name = _text(player.get("name")) or "Unknown player"
    reason = _text(player.get("reason"))
    return f"{name}: {reason}" if reason else name


def _salary_sort_key(player: dict) -> tuple:
    salary = player.get("salary")
    name = _text(player.get("name"))
    if not isinstance(salary, (int, float)) or isinstance(salary, bool):
        return (1, 0.0, name)
    return (0, -float(salary), name)


def _is_relevant(player: dict) -> bool:
    """Salary, recent scoring, or a tag that the player may still start."""
    salary = player.get("salary")
    if isinstance(salary, (int, float)) and not isinstance(salary, bool) and salary >= RELEVANT_SALARY:
        return True
    fppg = player.get("fppg")
    if isinstance(fppg, (int, float)) and not isinstance(fppg, bool) and fppg >= RELEVANT_FPPG:
        return True
    return player.get("injury") in RELEVANT_WARNING_STATUSES


def format_projection_warning(players: object) -> str:
    """Count and the names worth reading. Empty when nobody is flagged.

    OUT, IR, and Doubtful players are omitted. The named list is players at
    or above ``RELEVANT_SALARY`` or ``RELEVANT_FPPG``, or tagged Questionable
    or Probable, highest salary first. Other flagged players are a count.
    Unmatched players who did not make that list are named in their own sentence.
    """
    if not isinstance(players, list) or not players:
        return ""
    rows = [player for player in players if isinstance(player, dict) and not player.get("excluded")]
    if not rows:
        return ""
    relevant = [player for player in rows if _is_relevant(player)]
    relevant_ids = {id(player) for player in relevant}
    unmatched = [
        player
        for player in rows
        if player.get("status") == "unmatched" and id(player) not in relevant_ids
    ]
    other_count = len(rows) - len(relevant) - len(unmatched)
    relevant.sort(key=_salary_sort_key)
    unmatched.sort(key=_salary_sort_key)

    total = len(rows)
    noun = "player" if total == 1 else "players"
    if relevant:
        named = "; ".join(_warning_name(player) for player in relevant)
        text = f"{total} {noun} not using a Sleeper projection: {named}."
    else:
        text = f"{total} {noun} not using a Sleeper projection."
    if other_count:
        other_noun = "player" if other_count == 1 else "players"
        verb = "is" if other_count == 1 else "are"
        text += f" {other_count} other {other_noun} {verb} not listed."
    if unmatched:
        named = "; ".join(_warning_name(player) for player in unmatched)
        text += f" Unmatched: {named}."
    return text
