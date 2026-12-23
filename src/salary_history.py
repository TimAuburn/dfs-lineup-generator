"""Build salary snapshot rows from DraftKings player pools.

Historical CSV imports store salaries, FPPG, and game info. Live Streamlit
loads also attach pre-lock projections and Vegas lines when those numbers
are available. Persistence lives in ``src.database``.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from . import database as database_mod
from .database import (
    _earliest_game_date,
    redact_secrets,
    save_salary_snapshot,
)
from .parser import detect_contest_format
from .presets import ContestFormat


def slate_type_label(pool: pd.DataFrame, slate_type: str = "") -> str:
    """Return ``Classic`` or ``Showdown`` for a parsed salary pool."""
    text = str(slate_type or "").strip()
    if text:
        return "Showdown" if text.lower() == "showdown" else "Classic"
    detected = detect_contest_format(pool)
    return "Showdown" if detected is ContestFormat.SHOWDOWN else "Classic"


def snapshot_position(player: Mapping[str, Any], slate_type: str) -> str:
    """Exact DK roster slot: CPT/FLEX on Showdown, QB/RB/WR/TE/DST on Classic."""
    if slate_type == "Showdown":
        raw = player.get("RosterSlot")
        if raw is None or (isinstance(raw, float) and pd.isna(raw)) or str(raw).strip() == "":
            raw = player.get("Roster Position")
        slot = str(raw or "").split("/")[0].strip().upper()
        return slot
    raw = player.get("Position")
    if raw is None or (isinstance(raw, float) and pd.isna(raw)) or str(raw).strip() == "":
        raw = player.get("Roster Position")
    position = str(raw or "").split("/")[0].strip().upper()
    return "DST" if position == "DEF" else position


def salary_slate_key(rows: Sequence[Mapping[str, Any]], slate_type: str = "") -> str:
    """Deterministic hash of sorted player, salary, position, and game info."""
    kind = str(slate_type or "").strip()
    parts = []
    for row in rows:
        salary = row.get("salary")
        salary_text = "" if salary is None else str(int(salary))
        parts.append(
            "|".join(
                (
                    str(row.get("player_name") or "").strip(),
                    str(row.get("team") or "").strip().upper(),
                    str(row.get("position") or "").strip().upper(),
                    salary_text,
                    str(row.get("game_info") or "").strip(),
                )
            )
        )
    payload = kind + "\n" + "\n".join(sorted(parts))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def snapshot_rows_from_pool(
    pool: pd.DataFrame,
    *,
    slate_type: str = "",
    source_name: str = "",
    vegas_lines: Optional[Mapping[str, Any]] = None,
    include_features: bool = False,
    imported_at: str = "",
) -> list[dict[str, Any]]:
    """Turn a parsed DK salary pool into ``salary_snapshots`` rows.

    Showdown keeps both CPT and FLEX rows. ``include_features`` copies
    ``Projection`` and team Vegas numbers when they are present; missing
    values stay ``None``.
    """
    if pool is None or pool.empty:
        return []
    kind = slate_type_label(pool, slate_type)
    slate_date = _earliest_game_date(pool) or None
    stamp = str(imported_at or "").strip() or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    source = str(source_name or "").strip() or None
    lines = vegas_lines if isinstance(vegas_lines, Mapping) else {}
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for _, player in pool.iterrows():
        name = str(player.get("Name") or "").strip()
        team = str(player.get("TeamAbbrev") or "").strip().upper()
        position = snapshot_position(player, kind)
        salary = pd.to_numeric(player.get("Salary"), errors="coerce")
        if not name or not team or not position or pd.isna(salary):
            continue
        identity = (name, team, position)
        if identity in seen:
            continue
        seen.add(identity)
        avg_fppg = pd.to_numeric(player.get("AvgPointsPerGame"), errors="coerce")
        game_info = str(player.get("Game Info") or "").strip() or None
        proj_fpts = None
        vegas_game_total = None
        vegas_team_implied = None
        vegas_spread = None
        if include_features:
            projection = pd.to_numeric(player.get("Projection"), errors="coerce")
            proj_fpts = None if pd.isna(projection) else float(projection)
            info = lines.get(team) if isinstance(lines.get(team), Mapping) else None
            if info is None:
                info = lines.get(team.upper()) if isinstance(lines.get(team.upper()), Mapping) else None
            if isinstance(info, Mapping):
                vegas_game_total = _optional_number(info.get("total"))
                vegas_team_implied = _optional_number(info.get("itt"))
                vegas_spread = _optional_number(info.get("spread"))
        rows.append(
            {
                "slate_type": kind,
                "slate_date": slate_date,
                "source_name": source,
                "player_name": name,
                "position": position,
                "team": team,
                "salary": int(round(float(salary))),
                "avg_fppg": None if pd.isna(avg_fppg) else float(avg_fppg),
                "game_info": game_info,
                "proj_fpts": proj_fpts,
                "vegas_game_total": vegas_game_total,
                "vegas_team_implied": vegas_team_implied,
                "vegas_spread": vegas_spread,
                "imported_at": stamp,
            }
        )
    key = salary_slate_key(rows, kind)
    for row in rows:
        row["slate_key"] = key
    return rows


def live_snapshot_fingerprint(rows: Sequence[Mapping[str, Any]]) -> str:
    """Stable fingerprint so Streamlit reruns do not rewrite an unchanged slate."""
    if not rows:
        return ""
    parts = [str(rows[0].get("slate_key") or "")]
    for row in rows:
        parts.append(
            "|".join(
                (
                    str(row.get("player_name") or ""),
                    str(row.get("team") or ""),
                    str(row.get("position") or ""),
                    _fingerprint_number(row.get("proj_fpts")),
                    _fingerprint_number(row.get("vegas_game_total")),
                    _fingerprint_number(row.get("vegas_team_implied")),
                    _fingerprint_number(row.get("vegas_spread")),
                )
            )
        )
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def persist_salary_snapshots_local_first(
    rows: Sequence[Mapping[str, Any]],
    sqlite_path: Optional[str | Path] = None,
) -> tuple[int, Optional[str]]:
    """Write SQLite first, then mirror to Postgres when ``DATABASE_URL`` is set.

    A Postgres failure returns a redacted error and leaves the local save.
    """
    path = Path(sqlite_path) if sqlite_path else database_mod.DEFAULT_DB_PATH
    saved = save_salary_snapshot(rows, path)
    database_url = database_mod.resolve_database_url()
    if not database_url:
        return saved, None
    try:
        save_salary_snapshot(rows)
    except Exception as exc:  # noqa: BLE001 - local SQLite save already succeeded
        return saved, redact_secrets(exc, database_url)
    return saved, None


def _optional_number(value: object) -> Optional[float]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(number):
        return None
    return number


def _fingerprint_number(value: object) -> str:
    number = _optional_number(value)
    return "" if number is None else f"{number:.4f}"
