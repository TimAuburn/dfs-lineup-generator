"""Player-pool editor columns, injury visibility, and non-destructive write-back.

These helpers stay independent of Streamlit so pytest can cover the default
Cash / multi-entry column sets, the model-details toggle, hidden-column
write-back, and OUT/IR/Doubtful filtering without rendering the page.
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from .parser import is_inactive_injury
from .player_pool import person_key

POS_TEAM_COLUMN = "Pos/Team"
DISPLAY_ONLY_COLUMNS = (POS_TEAM_COLUMN,)
EDITABLE_EDITOR_COLUMNS = (
    "Include",
    "Captain",
    "Lock",
    "Projection",
    "Ownership %",
    "Max Exp %",
    "Captain %",
)
MODEL_DETAIL_COLUMNS = (
    "Projection",
    "Own Low %",
    "Own High %",
    "ProjectionSource",
    "Delta",
)
_KEY_COLUMNS = ("Name", "TeamAbbrev", "Position")


def pos_team_label(position: object, team: object) -> str:
    """Compact ``WR · PHI`` label. Missing pieces are omitted."""
    pos = _clean_text(position)
    club = _clean_text(team).upper()
    if pos and club:
        return f"{pos} · {club}"
    return pos or club


def with_pos_team(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy ``frame`` and add the read-only ``Pos/Team`` display column."""
    if frame is None:
        return pd.DataFrame()
    updated = frame.copy()
    if updated.empty:
        updated[POS_TEAM_COLUMN] = pd.Series(dtype="object")
        return updated
    positions = updated["Position"] if "Position" in updated.columns else [""] * len(updated)
    teams = updated["TeamAbbrev"] if "TeamAbbrev" in updated.columns else [""] * len(updated)
    updated[POS_TEAM_COLUMN] = [
        pos_team_label(position, team) for position, team in zip(positions, teams)
    ]
    return updated


def player_pool_editor_columns(
    *,
    showdown: bool,
    num_lineups: int,
    show_model_details: bool = False,
    available: Iterable[str] | None = None,
) -> list[str]:
    """Visible Player Pool editor columns for the current contest and toggle.

    Cash / one lineup uses Sleeper instead of Projection. Multi-entry adds
    Max Exp % (and Captain % on Showdown). Model details appends diagnostic
    columns that exist on the frame.
    """
    columns = ["Name", POS_TEAM_COLUMN, "Salary", "Sleeper", "Ownership %"]
    if showdown:
        columns.append("CPT Own %")
    columns.append("Include")
    if showdown:
        columns.append("Captain")
    columns.append("Lock")
    if int(num_lineups) > 1:
        columns.append("Max Exp %")
        if showdown:
            columns.append("Captain %")
    if show_model_details:
        columns.extend(MODEL_DETAIL_COLUMNS)
    if available is None:
        return columns
    present = {str(column) for column in available}
    present.add(POS_TEAM_COLUMN)
    return [column for column in columns if column in present]


def hide_inactive_editor_rows(
    frame: pd.DataFrame,
    *,
    exclude_inactive: bool,
) -> tuple[pd.DataFrame, int]:
    """Drop OUT/IR/Doubtful editor rows when injuries are excluded.

    Returns the visible frame and how many editor rows were hidden. The
    stored salary pool is not rewritten.
    """
    if frame is None:
        return pd.DataFrame(), 0
    if frame.empty or not exclude_inactive or "Injury" not in frame.columns:
        return frame.copy(), 0
    inactive = frame["Injury"].map(is_inactive_injury)
    hidden = int(inactive.fillna(False).sum())
    if not hidden:
        return frame.copy(), 0
    return frame.loc[~inactive].copy(), hidden


def player_pool_count_caption(
    *,
    visible_count: int,
    pool_count: int,
    hidden_inactive: int = 0,
    exclude_inactive: bool = False,
    filters_active: bool = False,
) -> str:
    """Count line above the Player Pool table."""
    visible = int(visible_count)
    total = int(pool_count)
    hidden = int(hidden_inactive)
    if exclude_inactive:
        noun = "active player" if visible == 1 and not filters_active else "active players"
        if filters_active:
            line = f"Showing {visible} of {total} {noun}"
        else:
            line = f"Showing {visible} {noun}"
        if hidden:
            line += f" ({hidden} OUT/IR/Doubtful hidden)"
        return line
    return f"Showing {visible} of {total} players."


def merge_editor_writeback(
    original: pd.DataFrame,
    edited: pd.DataFrame | None,
) -> pd.DataFrame:
    """Copy visible edits onto the original rows without dropping hidden columns.

    ``Pos/Team`` is display-only and is never copied back. Hidden identity
    columns stay on the original frame so later key-based pool write-back
    still matches. Editable cells are taken from ``edited`` when present.
    """
    if original is None:
        return pd.DataFrame()
    merged = original.copy()
    if POS_TEAM_COLUMN in merged.columns:
        merged = merged.drop(columns=[POS_TEAM_COLUMN])
    if edited is None or edited.empty or merged.empty:
        return merged

    edited_rows = edited.copy()
    if POS_TEAM_COLUMN in edited_rows.columns:
        edited_rows = edited_rows.drop(columns=[POS_TEAM_COLUMN])

    aligned = _align_edited_rows(merged, edited_rows)
    for column in EDITABLE_EDITOR_COLUMNS:
        if column not in edited_rows.columns or column not in merged.columns:
            continue
        for orig_idx, edit_idx in aligned:
            merged.at[orig_idx, column] = edited_rows.at[edit_idx, column]
    return merged


def editor_filters_active(
    *,
    name_query: str = "",
    positions: Iterable[str] | None = None,
    games: Iterable[str] | None = None,
) -> bool:
    """True when the name, position, or game filter is narrowing the table."""
    if str(name_query or "").strip():
        return True
    if any(str(item).strip() for item in (positions or [])):
        return True
    if any(str(item).strip() for item in (games or [])):
        return True
    return False


def _align_edited_rows(
    original: pd.DataFrame,
    edited: pd.DataFrame,
) -> list[tuple[object, object]]:
    """Match edited rows to original rows by person key, then by position."""
    if _has_person_keys(original) and _has_person_keys(edited):
        lookup: dict[tuple[str, str], object] = {}
        for edit_idx, row in edited.iterrows():
            lookup.setdefault(
                person_key(row.get("Name"), row.get("TeamAbbrev"), row.get("Position")),
                edit_idx,
            )
        aligned: list[tuple[object, object]] = []
        for orig_idx, row in original.iterrows():
            key = person_key(row.get("Name"), row.get("TeamAbbrev"), row.get("Position"))
            edit_idx = lookup.get(key)
            if edit_idx is not None:
                aligned.append((orig_idx, edit_idx))
        if aligned:
            return aligned
    if len(original) != len(edited):
        return []
    return list(zip(original.index, edited.index))


def _has_person_keys(frame: pd.DataFrame) -> bool:
    return all(column in frame.columns for column in _KEY_COLUMNS)


def _clean_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none", "<na>"}:
        return ""
    return text
