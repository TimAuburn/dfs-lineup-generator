"""Collapse a DraftKings pool to one row per player and apply pool-page edits."""

from __future__ import annotations

import pandas as pd

from .data_loader import projection_deltas
from .names import person_key as _person_key
from .showdown_rules import captain_share

CHOICE_COLUMNS = (
    "Include",
    "Captain",
    "Lock",
    "ProjectionOverride",
    "Ownership",
    "CaptainExposure",
    "MaxExposure",
)
# Optional DraftKings scoring columns. Present only after that adapter runs.
# The editor keeps them so a later whitelist cannot drop the pool contract.
OPTIONAL_SCORING_COLUMNS = ("PPR", "Scoring", "ScoringNote")
OPTIONAL_MATCH_COLUMNS = ("PreLock", "InjuryNote", "MatchStatus", "StarterFallback")
OPTIONAL_OWNERSHIP_COLUMNS = ("OwnLow", "OwnHigh", "CptOwn", "ContestType")
_POSITION_ORDER = ("QB", "RB", "WR", "TE", "FLEX", "DST", "K")
_FLEX_POSITIONS = frozenset({"RB", "WR", "TE"})


def person_key(name: object, team: object, position: object = None) -> tuple[str, str]:
    """Normalized name and team. Defenses are keyed by team. See ``names.person_key``."""
    return _person_key(name, team, position)


def collapse_for_editor(pool: pd.DataFrame, *, showdown: bool) -> pd.DataFrame:
    """One row per player. Showdown salary is the flex price."""
    if pool is None or pool.empty:
        return pd.DataFrame()
    rows: list[dict] = []
    for _, group in pool.groupby(_group_key(pool), sort=False):
        row = group.loc[_representative_index(group, showdown)]
        rows.append(_editor_row(row, group, showdown=showdown))
    frame = pd.DataFrame(rows)
    frame.attrs.update(dict(pool.attrs))
    return frame


def stamp_projection_baseline(pool: pd.DataFrame) -> pd.DataFrame:
    """Record the clean projection base without replacing one already stored.

    The base is the Sleeper cell when it is filled: the weekly DraftKings
    component total, or the flagged PPR fallback stored in that same cell.
    Raw ``PPR`` is not the base when a DraftKings total exists. Otherwise the
    base is the salary-file average. A projection that already includes Vegas
    or wind is not a base. An explicit override is stored separately.
    """
    if pool is None:
        return pool
    updated = pool.copy()
    if updated.empty:
        return updated
    if "ProjectionBaseline" in updated.columns:
        existing = pd.to_numeric(updated["ProjectionBaseline"], errors="coerce")
    else:
        existing = pd.Series(pd.NA, index=updated.index, dtype="Float64")
    derived = pd.Series(pd.NA, index=updated.index, dtype="Float64")
    for column in ("Sleeper", "AvgPointsPerGame", "Projection"):
        if column not in updated.columns:
            continue
        derived = derived.fillna(pd.to_numeric(updated[column], errors="coerce"))
    updated["ProjectionBaseline"] = existing.fillna(derived)
    return updated


def projections_for_solve(
    pool: pd.DataFrame,
    lines: dict | None,
    weather_by_home: dict | None = None,
    *,
    apply_vegas: bool = True,
    apply_weather: bool = True,
) -> pd.DataFrame:
    """Projection the optimizer should receive for these odds and this wind.

    Automatic rows are the clean baseline plus the current Vegas and wind
    delta. ``ProjectionOverride`` replaces that number exactly. The baseline
    is never the adjusted result, so a second call does not compound, and a
    removed total or a calmer wind returns the baseline. Turning Vegas or
    weather off skips only that adjustment and still starts from the clean
    baseline, so a later toggle-on recomputes from the same numbers.
    """
    updated = stamp_projection_baseline(pool)
    if updated is None or updated.empty or "Projection" not in updated.columns:
        return updated
    baseline = pd.to_numeric(updated["ProjectionBaseline"], errors="coerce")
    working = updated.copy()
    working["Projection"] = baseline.to_numpy()
    deltas = projection_deltas(
        working,
        lines or {},
        weather_by_home or {},
        apply_vegas=apply_vegas,
        apply_weather=apply_weather,
    )
    delta_values = pd.to_numeric(
        pd.Series(deltas.to_numpy(), index=updated.index),
        errors="coerce",
    ).fillna(0.0)
    automatic = (baseline + delta_values).round(2)
    if "ProjectionOverride" in updated.columns:
        override = pd.to_numeric(updated["ProjectionOverride"], errors="coerce")
    else:
        override = pd.Series(pd.NA, index=updated.index, dtype="Float64")
    updated["Delta"] = delta_values.to_numpy()
    updated["Projection"] = automatic.where(override.isna(), override).to_numpy()
    return updated


def apply_pool_edits(
    pool: pd.DataFrame,
    edited: pd.DataFrame,
    displayed: pd.DataFrame,
    *,
    showdown: bool,
) -> pd.DataFrame:
    """Write include, captain, lock, ownership, max exposure, captain share, and projection onto every salary row.

    ``displayed`` is the table the editor was given. A projection cell that
    comes back unchanged does not touch ``ProjectionOverride``, including when
    a pinned number happens to equal the new automatic projection. A different
    number replaces the pin. Only ``clear_projection_overrides`` removes one.
    The editor column stays ``Ownership %``. The page labels that column
    ``Proj Own %``.
    """
    updated = pool.copy()
    if updated.empty or edited is None or edited.empty:
        return updated
    for column, default in (("Include", True), ("Captain", True), ("Lock", False)):
        if column not in updated.columns:
            updated[column] = default
    if "ProjectionOverride" not in updated.columns:
        updated["ProjectionOverride"] = pd.Series(pd.NA, index=updated.index, dtype="Float64")
    if "Ownership" not in updated.columns:
        updated["Ownership"] = pd.Series(pd.NA, index=updated.index, dtype="Float64")
    if "MaxExposure" not in updated.columns:
        updated["MaxExposure"] = pd.Series(pd.NA, index=updated.index, dtype="Float64")
    if showdown and "CaptainExposure" not in updated.columns:
        updated["CaptainExposure"] = pd.Series(pd.NA, index=updated.index, dtype="Float64")
    if "Projection" not in updated.columns:
        updated["Projection"] = pd.Series(pd.NA, index=updated.index, dtype="Float64")

    displayed_projection = _projection_by_key(displayed)
    for _, edit in edited.iterrows():
        key = person_key(edit.get("Name"), edit.get("TeamAbbrev"), edit.get("Position"))
        mask = pd.Series(
            [item == key for item in _key_list(updated)],
            index=updated.index,
        )
        if not bool(mask.any()):
            continue
        if "Include" in edited.columns:
            updated.loc[mask, "Include"] = _as_bool(edit.get("Include"), default=True)
        if showdown:
            if "Captain" in edited.columns:
                updated.loc[mask, "Captain"] = _as_bool(edit.get("Captain"), default=True)
        else:
            updated.loc[mask, "Captain"] = True
        if "Lock" in edited.columns:
            updated.loc[mask, "Lock"] = _as_bool(edit.get("Lock"), default=False)
        if "Ownership %" in edited.columns:
            ownership = _percent_to_fraction(edit.get("Ownership %"))
            updated.loc[mask, "Ownership"] = pd.NA if pd.isna(ownership) else ownership
        if "Max Exp %" in edited.columns:
            max_exposure = _max_exposure_fraction(edit.get("Max Exp %"))
            updated.loc[mask, "MaxExposure"] = pd.NA if pd.isna(max_exposure) else max_exposure
        if showdown and "Captain %" in edited.columns:
            captain_rate = _percent_to_fraction(edit.get("Captain %"))
            updated.loc[mask, "CaptainExposure"] = (
                pd.NA if pd.isna(captain_rate) else captain_rate
            )
        if "Projection" not in edited.columns:
            continue
        projection = pd.to_numeric(edit.get("Projection"), errors="coerce")
        if pd.isna(projection):
            continue
        updated.loc[mask, "Projection"] = float(projection)
        shown = displayed_projection.get(key)
        if shown is None or abs(float(projection) - float(shown)) >= 0.011:
            updated.loc[mask, "ProjectionOverride"] = float(projection)
    return updated


def clear_max_exposure_overrides(pool: pd.DataFrame, shown: pd.DataFrame) -> pd.DataFrame:
    """Drop per-player Max Exp % for the players in ``shown``.

    Captain and flex rows for the same player are cleared together. A blank
    cell uses the global Max exposure % again.
    """
    updated = pool.copy()
    if (
        updated.empty
        or shown is None
        or shown.empty
        or "Name" not in shown.columns
        or "MaxExposure" not in updated.columns
    ):
        return updated
    positions = shown["Position"] if "Position" in shown.columns else [None] * len(shown)
    keys = {
        person_key(name, team, position)
        for name, team, position in zip(shown["Name"], shown["TeamAbbrev"], positions)
    }
    mask = pd.Series(
        [item in keys for item in _key_list(updated)],
        index=updated.index,
    )
    updated.loc[mask, "MaxExposure"] = pd.NA
    return updated


def player_max_exposure_rates(pool: pd.DataFrame | None) -> dict[tuple[str, str], float]:
    """Person key to an explicit Max Exp % fraction. Blank players are omitted."""
    return _max_exposure_people(pool)


def max_exposure_override_count(pool: pd.DataFrame | None) -> int:
    """How many people have an explicit Max Exp %."""
    return len(_max_exposure_people(pool))


def lock_max_exposure_conflicts(pool: pd.DataFrame | None) -> list[str]:
    """Locked players whose Max Exp % is below 100.

    A lock stays in every lineup. The names are for the warning that says so.
    """
    if pool is None or pool.empty or "Lock" not in pool.columns or "MaxExposure" not in pool.columns:
        return []
    names: list[str] = []
    seen: set[tuple[str, str]] = set()
    positions = pool["Position"] if "Position" in pool.columns else [None] * len(pool)
    teams = pool["TeamAbbrev"] if "TeamAbbrev" in pool.columns else [""] * len(pool)
    for name, team, position, lock, rate in zip(
        pool["Name"], teams, positions, pool["Lock"], pool["MaxExposure"]
    ):
        if not _as_bool(lock, default=False):
            continue
        fraction = _stored_max_exposure(rate)
        if fraction is None or fraction >= 1.0 - 1e-12:
            continue
        key = person_key(name, team, position)
        if not key[0] or key in seen:
            continue
        seen.add(key)
        label = str(name).strip() or key[0]
        names.append(label)
    return names


def lock_max_exposure_note(pool: pd.DataFrame | None) -> str | None:
    """One sentence when a lock and a Max Exp % below 100 are both set."""
    names = lock_max_exposure_conflicts(pool)
    if not names:
        return None
    listed = names[0] if len(names) == 1 else ", ".join(names)
    verb = "is" if len(names) == 1 else "are"
    return (
        f"{listed} {verb} locked, so Max Exp % below 100 does not drop the lock. "
        "Locked players stay in every generated lineup."
    )


def clear_projection_overrides(pool: pd.DataFrame, shown: pd.DataFrame) -> pd.DataFrame:
    """Drop pinned projections for the players in ``shown``.

    Captain and flex rows for the same player are cleared together. The next
    automatic projection is the current baseline plus the current odds and wind.
    """
    updated = pool.copy()
    if (
        updated.empty
        or shown is None
        or shown.empty
        or "Name" not in shown.columns
        or "ProjectionOverride" not in updated.columns
    ):
        return updated
    positions = shown["Position"] if "Position" in shown.columns else [None] * len(shown)
    keys = {
        person_key(name, team, position)
        for name, team, position in zip(shown["Name"], shown["TeamAbbrev"], positions)
    }
    mask = pd.Series(
        [item in keys for item in _key_list(updated)],
        index=updated.index,
    )
    updated.loc[mask, "ProjectionOverride"] = pd.NA
    return updated


def generation_pool(pool: pd.DataFrame, *, showdown: bool) -> pd.DataFrame:
    """Drop players who are not included, and captain rows that are turned off."""
    if pool is None or pool.empty:
        return pool
    frame = pool.copy()
    if "Include" in frame.columns:
        positions = frame["Position"] if "Position" in frame.columns else [None] * len(frame)
        excluded = {
            person_key(name, team, position)
            for name, team, position, include in zip(
                frame["Name"], frame["TeamAbbrev"], positions, frame["Include"]
            )
            if not _as_bool(include, default=True)
        }
        if excluded:
            keep = pd.Series(
                [key not in excluded for key in _key_list(frame)],
                index=frame.index,
            )
            frame = frame.loc[keep].copy()
    if showdown and "Captain" in frame.columns and "RosterSlot" in frame.columns and not frame.empty:
        positions = frame["Position"] if "Position" in frame.columns else [None] * len(frame)
        blocked = {
            person_key(name, team, position)
            for name, team, position, captain in zip(
                frame["Name"], frame["TeamAbbrev"], positions, frame["Captain"]
            )
            if not _as_bool(captain, default=True)
        }
        if blocked:
            slot = frame["RosterSlot"].astype(str).str.strip().str.upper()
            keep = pd.Series(
                [
                    not (person_key(name, team, position) in blocked and roster == "CPT")
                    for name, team, position, roster in zip(
                        frame["Name"], frame["TeamAbbrev"], positions, slot
                    )
                ],
                index=frame.index,
            )
            frame = frame.loc[keep].copy()
    return frame


def locked_player_ids(pool: pd.DataFrame, *, showdown: bool) -> list[str]:
    """Ids to force in.

    Showdown locks the flex row, so the player is not forced to captain.
    Lock with Captain % at 100 locks the CPT row instead. A blank cell, 0,
    or a share strictly between those two still locks the flex row.
    """
    if pool is None or pool.empty or "Lock" not in pool.columns or "ID" not in pool.columns:
        return []
    locked: list[str] = []
    seen: set[tuple[str, str]] = set()
    for _, group in pool.groupby(_group_key(pool), sort=False):
        index = _representative_index(group, showdown)
        if showdown and _lock_at_captain(group):
            captain_index = _captain_slot_index(group)
            if captain_index is not None:
                index = captain_index
        row = group.loc[index]
        if not _as_bool(row.get("Include"), default=True):
            continue
        if not _as_bool(row.get("Lock"), default=False):
            continue
        key = person_key(row.get("Name"), row.get("TeamAbbrev"), row.get("Position"))
        if key in seen:
            continue
        seen.add(key)
        locked.append(str(row["ID"]))
    return locked


def game_label(raw: object) -> str:
    """``AWAY@HOME`` from a DraftKings game info cell."""
    if raw is None:
        return ""
    try:
        if pd.isna(raw):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(raw).strip()
    if not text or text in {"In Progress", "Final", "nan"}:
        return ""
    try:
        teams, *_rest = text.rsplit(" ", 3)
        away, home = teams.split("@")
    except ValueError:
        return ""
    away = away.strip().upper()
    home = home.strip().upper()
    if not away or not home:
        return ""
    return f"{away}@{home}"


def position_choices(frame: pd.DataFrame) -> list[str]:
    """Football positions present on the editor table, in lineup order."""
    if frame is None or frame.empty or "Position" not in frame.columns:
        return []
    found: set[str] = set()
    for value in frame["Position"]:
        found.update(_position_tokens(value))
    if found & _FLEX_POSITIONS:
        found.add("FLEX")
    ordered = [position for position in _POSITION_ORDER if position in found]
    ordered.extend(sorted(found - set(_POSITION_ORDER)))
    return ordered


def game_choices(frame: pd.DataFrame) -> list[str]:
    """Matchups on the editor table, in first-seen order."""
    if frame is None or frame.empty or "Game Info" not in frame.columns:
        return []
    labels: list[str] = []
    seen: set[str] = set()
    for raw in frame["Game Info"]:
        label = game_label(raw)
        if not label or label in seen:
            continue
        seen.add(label)
        labels.append(label)
    return labels


def filter_editor_frame(
    frame: pd.DataFrame,
    *,
    name_query: str = "",
    positions: list[str] | None = None,
    games: list[str] | None = None,
) -> pd.DataFrame:
    """Keep editor rows that match the name, position, and game filters.

    An empty filter shows every row.
    """
    if frame is None or frame.empty:
        return frame
    mask = pd.Series(True, index=frame.index)
    query = str(name_query or "").strip().casefold()
    if query and "Name" in frame.columns:
        mask &= frame["Name"].astype(str).str.casefold().str.contains(query, regex=False)
    chosen_positions = {str(position).strip().upper() for position in (positions or []) if str(position).strip()}
    if "FLEX" in chosen_positions:
        chosen_positions.discard("FLEX")
        chosen_positions.update(_FLEX_POSITIONS)
    if chosen_positions and "Position" in frame.columns:
        mask &= frame["Position"].map(lambda value: bool(_position_tokens(value) & chosen_positions))
    chosen_games = {str(game).strip() for game in (games or []) if str(game).strip()}
    if chosen_games and "Game Info" in frame.columns:
        mask &= frame["Game Info"].map(game_label).isin(chosen_games)
    return frame.loc[mask].copy()


def set_included(pool: pd.DataFrame, shown: pd.DataFrame, included: bool) -> pd.DataFrame:
    """Set Include on every salary row for the players in ``shown``."""
    return _set_player_flag(pool, shown, "Include", included, default=True)


def set_locked(pool: pd.DataFrame, shown: pd.DataFrame, locked: bool) -> pd.DataFrame:
    """Set Lock on every salary row for the players in ``shown``.

    Locking also checks Include. ``generation_pool`` drops an excluded player
    before ``locked_player_ids`` runs, so a lock on an unchecked row never
    reaches the solver. Unlocking leaves Include as it is.
    """
    updated = _set_player_flag(pool, shown, "Lock", locked, default=False)
    if locked:
        updated = set_included(updated, shown, True)
    return updated


def set_captain(pool: pd.DataFrame, shown: pd.DataFrame, captain: bool) -> pd.DataFrame:
    """Set Captain on every salary row for the players in ``shown``."""
    return _set_player_flag(pool, shown, "Captain", captain, default=True)


def _set_player_flag(
    pool: pd.DataFrame,
    shown: pd.DataFrame,
    column: str,
    value: bool,
    *,
    default: bool,
) -> pd.DataFrame:
    updated = pool.copy()
    if updated.empty or shown is None or shown.empty:
        return updated
    if column not in updated.columns:
        updated[column] = default
    positions = shown["Position"] if "Position" in shown.columns else [None] * len(shown)
    keys = {
        person_key(name, team, position)
        for name, team, position in zip(shown["Name"], shown["TeamAbbrev"], positions)
    }
    mask = pd.Series(
        [item in keys for item in _key_list(updated)],
        index=updated.index,
    )
    updated.loc[mask, column] = bool(value)
    return updated


def carry_choices(previous: pd.DataFrame | None, parsed: pd.DataFrame) -> pd.DataFrame:
    """Keep include, captain, lock, ownership, max exposure, captain share, and projection overrides for the same players."""
    if previous is None or previous.empty or parsed is None or parsed.empty:
        return parsed
    lookup: dict[tuple[str, str], pd.Series] = {}
    for _, row in previous.iterrows():
        lookup.setdefault(
            person_key(row.get("Name"), row.get("TeamAbbrev"), row.get("Position")),
            row,
        )
    updated = parsed.copy()
    for column in CHOICE_COLUMNS:
        if column not in previous.columns:
            continue
        if column not in updated.columns:
            updated[column] = pd.NA
        values = []
        for key in _key_list(updated):
            prior = lookup.get(key)
            values.append(pd.NA if prior is None else prior.get(column))
        updated[column] = values
    if "ProjectionOverride" in updated.columns:
        override = pd.to_numeric(updated["ProjectionOverride"], errors="coerce")
        if "Projection" in updated.columns:
            base = pd.to_numeric(updated["Projection"], errors="coerce")
            updated["Projection"] = override.where(override.notna(), base)
    return updated


def _editor_row(row: pd.Series, group: pd.DataFrame, *, showdown: bool) -> dict:
    ownership = _fraction_to_percent(row.get("Ownership"))
    projection = row.get("ProjectionOverride", pd.NA)
    if pd.isna(projection):
        projection = row.get("Projection")
    record = {
        "Include": _as_bool(row.get("Include"), default=True),
        "Lock": _as_bool(row.get("Lock"), default=False),
        "Name": row.get("Name"),
        "Position": row.get("Position"),
        "TeamAbbrev": row.get("TeamAbbrev"),
        "Salary": row.get("Salary"),
        "Ownership %": ownership,
        "Own Low %": _fraction_to_percent(row.get("OwnLow")),
        "Own High %": _fraction_to_percent(row.get("OwnHigh")),
        "Max Exp %": _fraction_to_percent(row.get("MaxExposure")),
        "Projection": projection,
    }
    if showdown:
        record["CPT Own %"] = _fraction_to_percent(row.get("CptOwn"))
    if showdown:
        record = {
            "Include": record["Include"],
            "Captain": _as_bool(row.get("Captain"), default=True),
            "Captain %": _fraction_to_percent(row.get("CaptainExposure")),
            "Lock": record["Lock"],
            **{key: value for key, value in record.items() if key not in {"Include", "Lock"}},
        }
    for column in (
        "ProjectionSource",
        "Sleeper",
        "Delta",
        "AvgPointsPerGame",
        "Injury",
        "DepthOrder",
        "DepthPosition",
        "Game Info",
        *OPTIONAL_SCORING_COLUMNS,
        *OPTIONAL_MATCH_COLUMNS,
    ):
        if column in group.columns:
            record[column] = row.get(column)
    return record


def _representative_index(group: pd.DataFrame, showdown: bool):
    if showdown and "RosterSlot" in group.columns:
        flex = group.index[group["RosterSlot"].astype(str).str.strip().str.upper() != "CPT"]
        if len(flex):
            return flex[0]
    return group.index[0]


def _captain_slot_index(group: pd.DataFrame):
    for column in ("RosterSlot", "Roster Position"):
        if column not in group.columns:
            continue
        slots = group[column].astype(str).str.split("/").str[0].str.strip().str.upper()
        match = group.index[slots.eq("CPT")]
        if len(match):
            return match[0]
    return None


def _lock_at_captain(group: pd.DataFrame) -> bool:
    """Lock plus Captain % of exactly 100. Blank, 0, and a partial share do not."""
    if "Lock" not in group.columns or "CaptainExposure" not in group.columns:
        return False
    if not any(_as_bool(value, default=False) for value in group["Lock"]):
        return False
    for value in group["CaptainExposure"]:
        share = captain_share(value)
        if share is not None and abs(share - 1.0) <= 1e-9:
            return True
    return False


def _group_key(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(
        [f"{name}\0{team}" for name, team in _key_list(frame)],
        index=frame.index,
    )


def _key_list(frame: pd.DataFrame) -> list[tuple[str, str]]:
    names = frame["Name"] if "Name" in frame.columns else [""] * len(frame)
    teams = frame["TeamAbbrev"] if "TeamAbbrev" in frame.columns else [""] * len(frame)
    positions = frame["Position"] if "Position" in frame.columns else [None] * len(frame)
    return [person_key(name, team, position) for name, team, position in zip(names, teams, positions)]


def _projection_by_key(frame: pd.DataFrame) -> dict[tuple[str, str], float]:
    found: dict[tuple[str, str], float] = {}
    if frame is None or frame.empty or "Projection" not in frame.columns:
        return found
    for _, row in frame.iterrows():
        value = pd.to_numeric(row.get("Projection"), errors="coerce")
        if pd.isna(value):
            continue
        found[person_key(row.get("Name"), row.get("TeamAbbrev"), row.get("Position"))] = float(value)
    return found


def _fraction_to_percent(value: object):
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return None
    number = float(number)
    if number > 1:
        return number
    return number * 100.0


def _percent_to_fraction(value: object):
    if value is None or (isinstance(value, str) and not value.strip()):
        return pd.NA
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return pd.NA
    return float(number) / 100.0


def _max_exposure_fraction(value: object):
    """Editor percent to a 0–1 fraction. Blank stays empty. Values clamp to 0–100."""
    fraction = _percent_to_fraction(value)
    if pd.isna(fraction):
        return pd.NA
    return min(1.0, max(0.0, float(fraction)))


def _stored_max_exposure(value: object):
    """Stored fraction, or a percent above 1. Blank and invalid stay empty."""
    if value is None or (isinstance(value, str) and not str(value).strip()):
        return None
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return None
    number = float(number)
    if number > 1.0:
        number = number / 100.0
    if number < 0.0:
        return None
    return min(1.0, number)


def _max_exposure_people(pool: pd.DataFrame | None) -> dict[tuple[str, str], float]:
    found: dict[tuple[str, str], float] = {}
    if pool is None or pool.empty or "MaxExposure" not in pool.columns:
        return found
    positions = pool["Position"] if "Position" in pool.columns else [None] * len(pool)
    teams = pool["TeamAbbrev"] if "TeamAbbrev" in pool.columns else [""] * len(pool)
    for name, team, position, rate in zip(pool["Name"], teams, positions, pool["MaxExposure"]):
        fraction = _stored_max_exposure(rate)
        if fraction is None:
            continue
        key = person_key(name, team, position)
        if key[0]:
            found[key] = fraction
    return found


def _position_tokens(value: object) -> set[str]:
    tokens = set()
    for part in str(value or "").split("/"):
        token = part.strip().upper()
        if token and token not in {"FLEX", "CPT", "UTIL", "NAN"}:
            tokens.add(token)
    return tokens


def _as_bool(value: object, *, default: bool) -> bool:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        return value.strip().casefold() in {"1", "true", "yes", "y"}
    return bool(value)
