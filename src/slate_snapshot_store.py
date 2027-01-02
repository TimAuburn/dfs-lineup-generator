"""Persist uploaded DraftKings salary CSVs and generated lineup snapshots.

The Streamlit page captures the raw upload. On Generate this module writes
``streamlit_slate_snapshots`` in Neon Postgres when ``DATABASE_URL`` is set.
A missing URL, a timeout, or a query error never raises to the caller and
never includes the connection string in the returned status.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import pandas as pd

from .database import normalize_database_url, redact_secrets, resolve_database_url
from .env_config import get_env_key
from .presets import ContestFormat, ContestPreset

ROOT = Path(__file__).resolve().parents[1]
SAVED_SALARIES_DIR = ROOT / "data" / "saved_salaries"
TABLE_NAME = "streamlit_slate_snapshots"
CONNECT_TIMEOUT_SECONDS = 5
STATEMENT_TIMEOUT_MS = 5000

RAW_BYTES_KEY = "uploaded_salary_bytes"
RAW_FILENAME_KEY = "uploaded_salary_filename"
RAW_SIGNATURE_KEY = "uploaded_salary_pool_signature"
SNAPSHOT_CAPTION_KEY = "slate_snapshot_caption"

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS streamlit_slate_snapshots (
    id BIGSERIAL PRIMARY KEY,
    slate_hash TEXT UNIQUE NOT NULL,
    source_filename TEXT,
    contest_type TEXT,
    mode TEXT,
    player_count INTEGER,
    raw_csv TEXT NOT NULL,
    generated_lineups_json JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
)
"""

UPSERT_SQL = """
INSERT INTO streamlit_slate_snapshots (
    slate_hash,
    source_filename,
    contest_type,
    mode,
    player_count,
    raw_csv,
    generated_lineups_json
) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
ON CONFLICT (slate_hash) DO UPDATE SET
    source_filename = EXCLUDED.source_filename,
    contest_type = EXCLUDED.contest_type,
    mode = EXCLUDED.mode,
    player_count = EXCLUDED.player_count,
    raw_csv = EXCLUDED.raw_csv,
    generated_lineups_json = EXCLUDED.generated_lineups_json,
    updated_at = NOW()
"""

SET_STATEMENT_TIMEOUT_SQL = "SET LOCAL statement_timeout = '5s'"

_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")
_CASH_PRESETS = {
    ContestPreset.CLASSIC_CASH.value,
    ContestPreset.SHOWDOWN_CASH.value,
    "cash",
}

ConnectFactory = Callable[[str], Any]


@dataclass(frozen=True)
class SnapshotPersistResult:
    """Outcome of one Generate-time snapshot attempt. Captions never include secrets."""

    status: str
    caption: str
    slate_hash: Optional[str] = None
    saved_at: Optional[str] = None
    local_path: Optional[str] = None
    error: Optional[str] = None


def slate_hash_from_bytes(raw_csv_bytes: bytes) -> str:
    """SHA-256 hex digest of the exact uploaded CSV bytes."""
    return hashlib.sha256(bytes(raw_csv_bytes)).hexdigest()


def decode_salary_csv_text(raw_csv_bytes: bytes) -> str:
    """Decode DraftKings salary CSV text. UTF-8-SIG strips a leading BOM."""
    payload = bytes(raw_csv_bytes)
    try:
        return payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        return payload.decode("utf-8", errors="replace")


def normalize_contest_type(contest_type: object) -> str:
    """Return ``classic`` or ``showdown``."""
    text = str(contest_type or "").strip().lower()
    if text in {ContestFormat.SHOWDOWN.value, "showdown"}:
        return ContestFormat.SHOWDOWN.value
    return ContestFormat.CLASSIC.value


def normalize_mode(mode: object) -> str:
    """Return ``cash`` or ``gpp`` from a preset or contest-mode label."""
    text = str(mode or "").strip().lower()
    if isinstance(mode, ContestPreset):
        text = mode.value
    if text in _CASH_PRESETS or text.endswith("_cash") or text == "cash":
        return "cash"
    return "gpp"


def remember_uploaded_salary(
    session: Any,
    *,
    filename: str,
    content: bytes,
    pool_signature: str,
) -> None:
    """Keep the exact upload that produced the current player pool."""
    session[RAW_BYTES_KEY] = bytes(content)
    session[RAW_FILENAME_KEY] = str(filename or "").strip() or "DKSalaries.csv"
    session[RAW_SIGNATURE_KEY] = str(pool_signature or "").strip()


def clear_uploaded_salary(session: Any) -> None:
    """Drop stored raw bytes so a later slate cannot reuse them."""
    session[RAW_BYTES_KEY] = None
    session[RAW_FILENAME_KEY] = None
    session[RAW_SIGNATURE_KEY] = None


def current_uploaded_salary(
    session: Any,
    pool_signature: object,
) -> tuple[Optional[bytes], Optional[str]]:
    """Return raw bytes and filename only when they belong to this pool."""
    current = str(pool_signature or "").strip()
    stored = str(_session_get(session, RAW_SIGNATURE_KEY) or "").strip()
    if not current or stored != current:
        return None, None
    raw = _session_get(session, RAW_BYTES_KEY)
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        return None, None
    filename = str(_session_get(session, RAW_FILENAME_KEY) or "").strip() or None
    return bytes(raw), filename


def resolve_snapshot_database_url(
    database_url: Optional[str] = None,
) -> Optional[str]:
    """``DATABASE_URL`` from an explicit value, Streamlit secrets, or the environment.

    The repo helper already reads Streamlit secrets, the process environment,
    and ``.env``. ``st.secrets`` and ``os.environ`` are checked again so a
    caller that skipped that helper still finds the URL. The value is never
    logged.
    """
    if database_url is not None:
        text = str(database_url).strip()
        return normalize_database_url(text) if text else None
    resolved = resolve_database_url()
    if resolved:
        return resolved
    secret = _streamlit_secret("DATABASE_URL")
    if secret:
        return normalize_database_url(secret)
    env_value = str(os.environ.get("DATABASE_URL") or "").strip()
    if env_value:
        return normalize_database_url(env_value)
    fallback = get_env_key("DATABASE_URL")
    if fallback:
        return normalize_database_url(fallback)
    return None


def serialize_generated_lineups(
    lineups: Sequence[Any],
    *,
    contest_type: object,
    mode: object,
    preset: object = None,
    source_filename: Optional[str] = None,
    player_count: Optional[int] = None,
    generated_at: Optional[str] = None,
) -> dict[str, Any]:
    """JSON-ready snapshot of generated lineups, projections, slots, and salaries."""
    stamp = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    preset_value = _preset_value(preset if preset is not None else mode)
    payload_lineups = [_serialize_one_lineup(index, lineup) for index, lineup in enumerate(lineups, start=1)]
    return {
        "generated_at": stamp,
        "contest_type": normalize_contest_type(contest_type),
        "mode": normalize_mode(mode),
        "preset": preset_value,
        "source_filename": source_filename,
        "player_count": player_count,
        "lineup_count": len(payload_lineups),
        "lineups": payload_lineups,
    }


def sanitized_salary_filename(filename: object, slate_hash: str) -> str:
    """Safe local filename: basename only, plus a short slate hash."""
    raw_name = Path(str(filename or "DKSalaries.csv")).name
    cleaned = _UNSAFE_FILENAME.sub("_", raw_name).strip("._") or "DKSalaries.csv"
    if not cleaned.lower().endswith(".csv"):
        cleaned = f"{cleaned}.csv"
    stem = cleaned[:-4] or "DKSalaries"
    short = str(slate_hash or "")[:12] or "snapshot"
    return f"{stem}_{short}.csv"


def save_salary_csv_locally(
    raw_csv_bytes: bytes,
    *,
    filename: object,
    slate_hash: str,
    directory: Optional[str | Path] = None,
) -> Optional[Path]:
    """Write a local copy when the filesystem is writable. Failures return None."""
    target_dir = Path(directory) if directory is not None else SAVED_SALARIES_DIR
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        path = (target_dir / sanitized_salary_filename(filename, slate_hash)).resolve()
        if path.parent != target_dir.resolve():
            return None
        path.write_bytes(bytes(raw_csv_bytes))
        return path
    except Exception:
        return None


def persist_generated_slate_snapshot(
    *,
    raw_csv_bytes: Optional[bytes],
    source_filename: Optional[str],
    contest_type: object,
    mode: object,
    player_count: Optional[int],
    lineups: Sequence[Any],
    preset: object = None,
    pool_signature: object = None,
    session: Any = None,
    database_url: Optional[str] = None,
    connect: Optional[ConnectFactory] = None,
    local_dir: Optional[str | Path] = None,
    save_local: bool = True,
) -> SnapshotPersistResult:
    """Save the uploaded CSV and generated lineups. Never raises to Generate."""
    try:
        return _persist_generated_slate_snapshot(
            raw_csv_bytes=raw_csv_bytes,
            source_filename=source_filename,
            contest_type=contest_type,
            mode=mode,
            player_count=player_count,
            lineups=lineups,
            preset=preset,
            pool_signature=pool_signature,
            session=session,
            database_url=database_url,
            connect=connect,
            local_dir=local_dir,
            save_local=save_local,
        )
    except Exception as exc:  # noqa: BLE001 - Generate must finish even if persistence fails
        message = _safe_error(exc, database_url)
        return SnapshotPersistResult(
            status="failed",
            caption="Cloud snapshot was not saved. Lineup generation finished normally.",
            error=message,
        )


def _persist_generated_slate_snapshot(
    *,
    raw_csv_bytes: Optional[bytes],
    source_filename: Optional[str],
    contest_type: object,
    mode: object,
    player_count: Optional[int],
    lineups: Sequence[Any],
    preset: object,
    pool_signature: object,
    session: Any,
    database_url: Optional[str],
    connect: Optional[ConnectFactory],
    local_dir: Optional[str | Path],
    save_local: bool,
) -> SnapshotPersistResult:
    raw = raw_csv_bytes
    filename = source_filename
    if (raw is None or not raw) and session is not None:
        raw, remembered_name = current_uploaded_salary(session, pool_signature)
        filename = filename or remembered_name
    if raw is None or not raw:
        return SnapshotPersistResult(
            status="skipped",
            caption="Cloud snapshot skipped: no uploaded salary CSV is available.",
        )

    digest = slate_hash_from_bytes(raw)
    local_path = None
    if save_local:
        saved = save_salary_csv_locally(
            raw,
            filename=filename,
            slate_hash=digest,
            directory=local_dir,
        )
        local_path = None if saved is None else str(saved)

    url = resolve_snapshot_database_url(database_url)
    if not url:
        return SnapshotPersistResult(
            status="skipped",
            caption="Cloud snapshot skipped: DATABASE_URL is not configured.",
            slate_hash=digest,
            local_path=local_path,
        )

    snapshot = serialize_generated_lineups(
        lineups,
        contest_type=contest_type,
        mode=mode,
        preset=preset if preset is not None else mode,
        source_filename=filename,
        player_count=player_count,
    )
    try:
        _write_snapshot(
            url,
            slate_hash=digest,
            source_filename=filename,
            contest_type=normalize_contest_type(contest_type),
            mode=normalize_mode(mode),
            player_count=player_count,
            raw_csv=decode_salary_csv_text(raw),
            generated_lineups=snapshot,
            connect=connect,
        )
    except Exception as exc:  # noqa: BLE001 - cloud save is optional
        return SnapshotPersistResult(
            status="failed",
            caption="Cloud snapshot was not saved. Lineup generation finished normally.",
            slate_hash=digest,
            local_path=local_path,
            error=_safe_error(exc, url),
        )

    saved_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    short = digest[:12]
    return SnapshotPersistResult(
        status="saved",
        caption=f"Cloud snapshot saved at {saved_at} ({short}).",
        slate_hash=digest,
        saved_at=saved_at,
        local_path=local_path,
    )


def _write_snapshot(
    database_url: str,
    *,
    slate_hash: str,
    source_filename: Optional[str],
    contest_type: str,
    mode: str,
    player_count: Optional[int],
    raw_csv: str,
    generated_lineups: Mapping[str, Any],
    connect: Optional[ConnectFactory],
) -> None:
    factory = connect or _connect_postgres
    conn = factory(database_url)
    try:
        _execute(conn, CREATE_TABLE_SQL)
        _execute(conn, SET_STATEMENT_TIMEOUT_SQL)
        _execute(
            conn,
            UPSERT_SQL,
            (
                slate_hash,
                source_filename,
                contest_type,
                mode,
                None if player_count is None else int(player_count),
                raw_csv,
                json.dumps(generated_lineups, default=_json_default),
            ),
        )
        commit = getattr(conn, "commit", None)
        if callable(commit):
            commit()
    except Exception:
        rollback = getattr(conn, "rollback", None)
        if callable(rollback):
            try:
                rollback()
            except Exception:
                pass
        raise
    finally:
        close = getattr(conn, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


def _connect_postgres(database_url: str) -> Any:
    import psycopg

    return psycopg.connect(
        database_url,
        connect_timeout=CONNECT_TIMEOUT_SECONDS,
        options=f"-c statement_timeout={STATEMENT_TIMEOUT_MS}",
    )


def _execute(conn: Any, sql: str, params: Optional[Sequence[Any]] = None) -> Any:
    execute = getattr(conn, "execute", None)
    if callable(execute):
        if params is None:
            return execute(sql)
        return execute(sql, params)
    cursor = conn.cursor()
    if params is None:
        cursor.execute(sql)
    else:
        cursor.execute(sql, params)
    return cursor


def _serialize_one_lineup(index: int, lineup: Any) -> dict[str, Any]:
    frame = lineup if isinstance(lineup, pd.DataFrame) else pd.DataFrame(lineup)
    salary = _optional_number(getattr(frame, "attrs", {}).get("salary"))
    projection = _optional_number(getattr(frame, "attrs", {}).get("projection"))
    if salary is None and "Salary" in frame.columns:
        salary = _optional_number(pd.to_numeric(frame["Salary"], errors="coerce").sum())
    if projection is None and "Projection" in frame.columns:
        projection = _optional_number(pd.to_numeric(frame["Projection"], errors="coerce").sum())
    players = []
    for _, row in frame.iterrows():
        players.append(
            {
                "slot": _cell(row, "Slot"),
                "player": _cell(row, "Name"),
                "id": _cell(row, "ID"),
                "name_id": _cell(row, "Name + ID"),
                "position": _cell(row, "Position"),
                "team": _cell(row, "Team") or _cell(row, "TeamAbbrev"),
                "salary": _optional_int(row.get("Salary") if hasattr(row, "get") else None),
                "projection": _optional_number(row.get("Projection") if hasattr(row, "get") else None),
            }
        )
    return {
        "lineup": index,
        "salary": None if salary is None else int(round(float(salary))),
        "projection": projection,
        "players": players,
    }


def _cell(row: Any, column: str) -> Optional[str]:
    if not hasattr(row, "get"):
        return None
    value = row.get(column)
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text or None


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


def _optional_int(value: object) -> Optional[int]:
    number = _optional_number(value)
    if number is None:
        return None
    return int(round(number))


def _json_default(value: object) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _preset_value(preset: object) -> Optional[str]:
    if preset is None:
        return None
    if isinstance(preset, ContestPreset):
        return preset.value
    text = str(preset).strip()
    return text or None


def _session_get(session: Any, key: str) -> Any:
    if session is None:
        return None
    getter = getattr(session, "get", None)
    if callable(getter):
        return getter(key)
    try:
        return session[key]
    except Exception:
        return None


def _streamlit_secret(name: str) -> Optional[str]:
    try:
        import streamlit as st
    except ImportError:
        return None
    try:
        if name not in st.secrets:
            return None
        value = st.secrets[name]
    except Exception:
        return None
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _safe_error(exc: BaseException, database_url: Optional[str]) -> str:
    return redact_secrets(exc, database_url, resolve_snapshot_database_url())
