"""Contest archive backed by local SQLite, or Neon Postgres when configured."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple, Optional, Sequence, TypeVar
from urllib.parse import parse_qsl, urlsplit, urlunsplit

import pandas as pd

from .env_config import get_env_key
from .names import person_key

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = ROOT / "data" / "dfs_tracker.db"
DATABASE_URL_ENV = "DATABASE_URL"
_GAME_DATE = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})")
_CONN_URL = re.compile(r"postgres(?:ql)?://\S+", re.IGNORECASE)
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

# Columns added after the first archive schema. Existing rows keep NULL here.
_SLATE_ARCHIVE_COLUMNS = ("content_hash", "imported_at", "archive_note")
_SLATE_HASH_INDEX_SQL = """
CREATE UNIQUE INDEX IF NOT EXISTS idx_slates_content_hash
ON slates(content_hash)
WHERE content_hash IS NOT NULL AND content_hash != ''
"""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS slates (
    contest_id TEXT PRIMARY KEY,
    slate_name TEXT,
    sport TEXT,
    slate_type TEXT,
    contest_date TEXT,
    total_entries INTEGER,
    entry_fee REAL,
    cash_cutline REAL,
    first_place_score REAL,
    content_hash TEXT,
    imported_at TEXT,
    archive_note TEXT
);

CREATE TABLE IF NOT EXISTS player_performance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    contest_id TEXT REFERENCES slates(contest_id),
    player_name TEXT,
    position TEXT NOT NULL DEFAULT '',
    team TEXT NOT NULL DEFAULT '',
    salary INTEGER,
    ownership_pct REAL,
    actual_fpts REAL,
    UNIQUE(contest_id, player_name, team, position) ON CONFLICT REPLACE
);

CREATE TABLE IF NOT EXISTS contest_standings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    contest_id TEXT REFERENCES slates(contest_id),
    entry_id TEXT,
    entry_name TEXT,
    rank INTEGER,
    points REAL,
    lineup TEXT,
    UNIQUE(contest_id, entry_id) ON CONFLICT REPLACE
);

CREATE TABLE IF NOT EXISTS monitored_contests (
    contest_id TEXT PRIMARY KEY,
    slate_name TEXT,
    entry_fee REAL,
    prize_pool REAL,
    draft_group_id TEXT
);

CREATE TABLE IF NOT EXISTS salary_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slate_key TEXT NOT NULL,
    slate_type TEXT NOT NULL,
    slate_date TEXT,
    source_name TEXT,
    player_name TEXT NOT NULL,
    position TEXT NOT NULL,
    team TEXT NOT NULL,
    salary INTEGER NOT NULL,
    avg_fppg REAL,
    game_info TEXT,
    proj_fpts REAL,
    vegas_game_total REAL,
    vegas_team_implied REAL,
    vegas_spread REAL,
    imported_at TEXT NOT NULL,
    UNIQUE (slate_key, player_name, team, position)
);

CREATE TABLE IF NOT EXISTS ownership_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slate_key TEXT NOT NULL,
    slate_type TEXT NOT NULL,
    slate_date TEXT,
    contest_type TEXT NOT NULL,
    player_name TEXT NOT NULL,
    position TEXT NOT NULL,
    team TEXT NOT NULL,
    predicted_own_pct REAL,
    own_low_pct REAL,
    own_high_pct REAL,
    model_version TEXT NOT NULL,
    predicted_at TEXT NOT NULL,
    UNIQUE (slate_key, contest_type, player_name, team, position)
);

CREATE TABLE IF NOT EXISTS my_contest_entries (
    entry_key TEXT PRIMARY KEY,
    contest_id TEXT,
    contest_name TEXT,
    sport TEXT,
    slate_type TEXT,
    contest_tier TEXT,
    entry_date TEXT,
    entry_fee REAL,
    winnings REAL,
    winnings_ticket REAL,
    is_ticket INTEGER DEFAULT 0,
    is_refunded INTEGER DEFAULT 0,
    entry_rank INTEGER,
    field_size INTEGER,
    places_paid INTEGER,
    points REAL,
    raw_source TEXT,
    imported_at TEXT
);
"""

_SALARY_SNAPSHOT_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_salary_snapshots_date_type
ON salary_snapshots (slate_date, slate_type)
"""

_OWNERSHIP_PREDICTION_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_ownership_predictions_date_type_contest
ON ownership_predictions (slate_date, slate_type, contest_type)
"""

_PG_SCHEMA = """
CREATE TABLE IF NOT EXISTS slates (
    contest_id TEXT PRIMARY KEY,
    slate_name TEXT,
    sport TEXT,
    slate_type TEXT,
    contest_date TEXT,
    total_entries INTEGER,
    entry_fee DOUBLE PRECISION,
    cash_cutline DOUBLE PRECISION,
    first_place_score DOUBLE PRECISION,
    content_hash TEXT,
    imported_at TEXT,
    archive_note TEXT
);

CREATE TABLE IF NOT EXISTS player_performance (
    id BIGSERIAL PRIMARY KEY,
    contest_id TEXT REFERENCES slates(contest_id),
    player_name TEXT,
    position TEXT NOT NULL DEFAULT '',
    team TEXT NOT NULL DEFAULT '',
    salary INTEGER,
    ownership_pct DOUBLE PRECISION,
    actual_fpts DOUBLE PRECISION,
    UNIQUE (contest_id, player_name, team, position)
);

CREATE TABLE IF NOT EXISTS contest_standings (
    id BIGSERIAL PRIMARY KEY,
    contest_id TEXT REFERENCES slates(contest_id),
    entry_id TEXT,
    entry_name TEXT,
    rank INTEGER,
    points DOUBLE PRECISION,
    lineup TEXT,
    UNIQUE (contest_id, entry_id)
);

CREATE TABLE IF NOT EXISTS monitored_contests (
    contest_id TEXT PRIMARY KEY,
    slate_name TEXT,
    entry_fee DOUBLE PRECISION,
    prize_pool DOUBLE PRECISION,
    draft_group_id TEXT
);

CREATE TABLE IF NOT EXISTS salary_snapshots (
    id BIGSERIAL PRIMARY KEY,
    slate_key TEXT NOT NULL,
    slate_type TEXT NOT NULL,
    slate_date TEXT,
    source_name TEXT,
    player_name TEXT NOT NULL,
    position TEXT NOT NULL,
    team TEXT NOT NULL,
    salary INTEGER NOT NULL,
    avg_fppg DOUBLE PRECISION,
    game_info TEXT,
    proj_fpts DOUBLE PRECISION,
    vegas_game_total DOUBLE PRECISION,
    vegas_team_implied DOUBLE PRECISION,
    vegas_spread DOUBLE PRECISION,
    imported_at TEXT NOT NULL,
    UNIQUE (slate_key, player_name, team, position)
);

CREATE TABLE IF NOT EXISTS ownership_predictions (
    id BIGSERIAL PRIMARY KEY,
    slate_key TEXT NOT NULL,
    slate_type TEXT NOT NULL,
    slate_date TEXT,
    contest_type TEXT NOT NULL,
    player_name TEXT NOT NULL,
    position TEXT NOT NULL,
    team TEXT NOT NULL,
    predicted_own_pct DOUBLE PRECISION,
    own_low_pct DOUBLE PRECISION,
    own_high_pct DOUBLE PRECISION,
    model_version TEXT NOT NULL,
    predicted_at TEXT NOT NULL,
    UNIQUE (slate_key, contest_type, player_name, team, position)
);

CREATE TABLE IF NOT EXISTS my_contest_entries (
    entry_key TEXT PRIMARY KEY,
    contest_id TEXT,
    contest_name TEXT,
    sport TEXT,
    slate_type TEXT,
    contest_tier TEXT,
    entry_date TEXT,
    entry_fee DOUBLE PRECISION,
    winnings DOUBLE PRECISION,
    winnings_ticket DOUBLE PRECISION,
    is_ticket BOOLEAN DEFAULT FALSE,
    is_refunded BOOLEAN DEFAULT FALSE,
    entry_rank INTEGER,
    field_size INTEGER,
    places_paid INTEGER,
    points DOUBLE PRECISION,
    raw_source TEXT,
    imported_at TEXT
);
"""

_PG_HASH_INDEX_SQL = """
CREATE UNIQUE INDEX IF NOT EXISTS idx_slates_content_hash
ON slates(content_hash)
WHERE content_hash IS NOT NULL AND content_hash != ''
"""

T = TypeVar("T")


class DatabaseConnectionError(RuntimeError):
    """Archive connection failed. The message never includes credentials."""


def redact_secrets(text: object, *secrets: Optional[str]) -> str:
    """Strip connection strings and secret values from logs or error text."""
    cleaned = str(text)
    for secret in secrets:
        if not secret:
            continue
        cleaned = cleaned.replace(secret, "[redacted]")
        try:
            password = urlsplit(secret).password
        except ValueError:
            password = None
        if password:
            cleaned = cleaned.replace(password, "[redacted]")
    return _CONN_URL.sub("[redacted DATABASE_URL]", cleaned)


def normalize_database_url(url: str) -> str:
    """Return a psycopg URL. ``postgres://`` becomes ``postgresql://``.

    Remote hosts get ``sslmode=require`` when the query string does not already
    set sslmode. Existing query parameters are kept.
    """
    text = str(url or "").strip()
    if text.startswith("postgres://"):
        text = "postgresql://" + text[len("postgres://") :]
    parsed = urlsplit(text)
    query_keys = {key.lower() for key, _value in parse_qsl(parsed.query, keep_blank_values=True)}
    host = (parsed.hostname or "").lower()
    if "sslmode" not in query_keys and host not in _LOCAL_HOSTS:
        query = f"{parsed.query}&sslmode=require" if parsed.query else "sslmode=require"
        text = urlunsplit((parsed.scheme, parsed.netloc, parsed.path, query, parsed.fragment))
    return text


def resolve_database_url() -> Optional[str]:
    """``DATABASE_URL`` from the environment, ``.env``, or Streamlit secrets."""
    raw = get_env_key(DATABASE_URL_ENV)
    if not raw:
        return None
    return normalize_database_url(raw)


def using_postgres(db_path: Optional[str | Path] = None) -> bool:
    """Postgres is used only when no local path is given and a URL is set."""
    return db_path is None and resolve_database_url() is not None


def resolve_include_standings(
    include_standings: Optional[bool] = None,
    db_path: Optional[str | Path] = None,
) -> bool:
    """SQLite keeps opponent lineups. Postgres skips them unless opted in."""
    if include_standings is not None:
        return bool(include_standings)
    return not using_postgres(db_path)


def _migrate_player_identity(conn: sqlite3.Connection) -> None:
    """Keep two same-name players when they are on different teams.

    Older archives uniquely keyed ``(contest_id, player_name, position)``, so
    the second club replaced the first. The key now includes team. Rows that
    were already collapsed cannot be recovered.
    """
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'player_performance'"
    ).fetchone()
    if row is None or not row[0]:
        return
    sql = " ".join(str(row[0]).lower().split())
    if "unique(contest_id, player_name, team, position)" in sql:
        return
    # foreign_keys cannot change inside a transaction. The rebuild itself is
    # one transaction so a failure restores player_performance.
    conn.execute("PRAGMA foreign_keys = OFF")
    statements = (
        "ALTER TABLE player_performance RENAME TO player_performance_old",
        """
        CREATE TABLE player_performance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            contest_id TEXT REFERENCES slates(contest_id),
            player_name TEXT,
            position TEXT NOT NULL DEFAULT '',
            team TEXT NOT NULL DEFAULT '',
            salary INTEGER,
            ownership_pct REAL,
            actual_fpts REAL,
            UNIQUE(contest_id, player_name, team, position) ON CONFLICT REPLACE
        )
        """,
        """
        INSERT INTO player_performance (
            contest_id, player_name, position, team, salary, ownership_pct, actual_fpts
        )
        SELECT
            contest_id,
            player_name,
            COALESCE(position, ''),
            COALESCE(team, ''),
            salary,
            ownership_pct,
            actual_fpts
        FROM player_performance_old
        """,
        "DROP TABLE player_performance_old",
    )
    try:
        conn.execute("BEGIN")
        for statement in statements:
            conn.execute(statement)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON")


_PLAYER_PERFORMANCE_SQLITE_SQL = """
CREATE TABLE player_performance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    contest_id TEXT REFERENCES slates(contest_id),
    player_name TEXT,
    position TEXT NOT NULL DEFAULT '',
    team TEXT NOT NULL DEFAULT '',
    salary INTEGER,
    ownership_pct REAL,
    actual_fpts REAL,
    UNIQUE(contest_id, player_name, team, position) ON CONFLICT REPLACE
)
"""

_PLAYER_PERFORMANCE_UPSERT_SQL = """
INSERT INTO player_performance (
    contest_id, player_name, position, team, salary,
    ownership_pct, actual_fpts
) VALUES (?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(contest_id, player_name, team, position) DO UPDATE SET
    salary = excluded.salary,
    ownership_pct = excluded.ownership_pct,
    actual_fpts = excluded.actual_fpts
"""


def _sqlite_default_is_empty(value: object) -> bool:
    return str(value or "").strip() in {"''", '""'}


def _sqlite_player_performance_keys_ready(conn: sqlite3.Connection) -> bool:
    """True when team/position are already NOT NULL DEFAULT '' and no NULLs remain."""
    rows = conn.execute("PRAGMA table_info(player_performance)").fetchall()
    if not rows:
        return True
    by_name = {str(row[1]): row for row in rows}
    for column in ("team", "position"):
        info = by_name.get(column)
        if info is None or int(info[3]) != 1 or not _sqlite_default_is_empty(info[4]):
            return False
    leftover = conn.execute(
        """
        SELECT 1 FROM player_performance
        WHERE team IS NULL OR position IS NULL
        LIMIT 1
        """
    ).fetchone()
    return leftover is None


def _migrate_player_performance_keys(conn: sqlite3.Connection) -> None:
    """Store missing team/position as '' so UNIQUE can reject duplicate imports.

    DraftKings standings omit team, and NULL keys do not collide in SQLite or
    Postgres UNIQUE constraints. Rebuild a legacy table in one transaction.
    """
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'player_performance'"
    ).fetchone()
    conn.commit()
    if row is None:
        return
    if _sqlite_player_performance_keys_ready(conn):
        conn.commit()
        return
    conn.execute("PRAGMA foreign_keys = OFF")
    statements = (
        "ALTER TABLE player_performance RENAME TO player_performance_old",
        _PLAYER_PERFORMANCE_SQLITE_SQL,
        """
        INSERT INTO player_performance (
            id, contest_id, player_name, position, team, salary, ownership_pct, actual_fpts
        )
        SELECT
            p.id,
            p.contest_id,
            p.player_name,
            COALESCE(p.position, ''),
            COALESCE(p.team, ''),
            p.salary,
            p.ownership_pct,
            p.actual_fpts
        FROM player_performance_old AS p
        INNER JOIN (
            SELECT MAX(id) AS id
            FROM player_performance_old
            GROUP BY
                contest_id,
                player_name,
                COALESCE(team, ''),
                COALESCE(position, '')
        ) AS keep ON keep.id = p.id
        """,
        "DROP TABLE player_performance_old",
    )
    try:
        conn.execute("BEGIN")
        for statement in statements:
            conn.execute(statement)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON")


def _mapping_or_tuple(row: Any, key: str, index: int) -> Any:
    if isinstance(row, Mapping):
        return row[key]
    return row[index]


def _pg_default_is_empty(value: object) -> bool:
    text = str(value or "").strip().lower().replace(" ", "")
    if text.endswith("::text"):
        text = text[: -len("::text")]
    return text == "''"


def _postgres_player_performance_keys_ready(conn: Any) -> bool:
    """True when Postgres team/position are already NOT NULL with an empty default."""
    rows = conn.execute(
        """
        SELECT column_name, is_nullable, column_default
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'player_performance'
          AND column_name IN ('team', 'position')
        """
    ).fetchall()
    found: dict[str, Any] = {}
    for row in rows:
        found[str(_mapping_or_tuple(row, "column_name", 0))] = row
    if set(found) != {"team", "position"}:
        return False
    for name in ("team", "position"):
        row = found[name]
        nullable = str(_mapping_or_tuple(row, "is_nullable", 1) or "").upper()
        default = _mapping_or_tuple(row, "column_default", 2)
        if nullable != "NO" or not _pg_default_is_empty(default):
            return False
    return True


def _migrate_postgres_player_performance_keys(conn: Any) -> None:
    """Deduplicate NULL team/position keys and enforce NOT NULL DEFAULT ''.

    Production Neon may already be migrated; that path returns immediately.
    """
    table = conn.execute(
        """
        SELECT 1
        FROM information_schema.tables
        WHERE table_schema = 'public' AND table_name = 'player_performance'
        """
    ).fetchone()
    if table is None:
        return
    if _postgres_player_performance_keys_ready(conn):
        return
    conn.execute(
        """
        DELETE FROM player_performance
        WHERE id NOT IN (
            SELECT MAX(id)
            FROM player_performance
            GROUP BY
                contest_id,
                player_name,
                COALESCE(team, ''),
                COALESCE(position, '')
        )
        """
    )
    conn.execute("UPDATE player_performance SET team = '' WHERE team IS NULL")
    conn.execute("UPDATE player_performance SET position = '' WHERE position IS NULL")
    conn.execute(
        """
        ALTER TABLE player_performance
            ALTER COLUMN team SET DEFAULT '',
            ALTER COLUMN team SET NOT NULL,
            ALTER COLUMN position SET DEFAULT '',
            ALTER COLUMN position SET NOT NULL
        """
    )


def _normalize_player_performance_row(
    row: Mapping[str, Any],
    contest_id: Optional[str] = None,
) -> tuple[str, str, str, str, Any, Any, Any]:
    """Return a write tuple with non-null stripped key columns."""
    source_id = contest_id if contest_id is not None else row.get("contest_id")
    return (
        str(source_id or "").strip(),
        str(row.get("player_name") or "").strip(),
        (row.get("position") or "").strip(),
        (row.get("team") or "").strip(),
        row.get("salary"),
        row.get("ownership_pct"),
        row.get("actual_fpts"),
    )


def _slate_column_names(conn: sqlite3.Connection) -> list[str]:
    return [str(row[1]) for row in conn.execute("PRAGMA table_info(slates)")]


def _slate_hash_index_exists(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        """
        SELECT 1 FROM sqlite_master
        WHERE type = 'index' AND name = 'idx_slates_content_hash'
        """
    ).fetchone()
    return row is not None


def _migrate_slate_archive(conn: sqlite3.Connection) -> None:
    """Add file hash, import time, and note columns without rewriting contests.

    Older archives stored one row per contest id. A standings file with no id
    in the name was saved under ``{date}-{slate_type}-{name}``, so two such
    files shared a key and the later import replaced the earlier one. New
    columns record the file hash used to tell those imports apart. Rows that
    are already stored keep their contest ids and every existing value.

    Columns are added in place. Renaming ``slates`` would rewrite child
    foreign keys to the temporary name, including when foreign keys are off,
    and dropping that temporary table would leave those references dangling.
    """
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'slates'"
    ).fetchone()
    conn.commit()
    if row is None:
        return
    present = set(_slate_column_names(conn))
    has_index = _slate_hash_index_exists(conn)
    # The reads above open a transaction. Close it so BEGIN below is the
    # whole migration, matching _migrate_player_identity.
    conn.commit()
    missing = [name for name in _SLATE_ARCHIVE_COLUMNS if name not in present]
    if not missing and has_index:
        return
    statements = [f"ALTER TABLE slates ADD COLUMN {name} TEXT" for name in missing]
    if not has_index:
        statements.append(_SLATE_HASH_INDEX_SQL)
    try:
        conn.execute("BEGIN")
        for statement in statements:
            conn.execute(statement)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def _connect_sqlite(path: Optional[str | Path] = None) -> sqlite3.Connection:
    db_path = Path(path) if path else DEFAULT_DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(_SCHEMA)
    conn.execute(_SALARY_SNAPSHOT_INDEX_SQL)
    conn.execute(_OWNERSHIP_PREDICTION_INDEX_SQL)
    _migrate_player_identity(conn)
    _migrate_player_performance_keys(conn)
    _migrate_slate_archive(conn)
    return conn


class _PostgresArchive:
    """psycopg connection that accepts SQLite-style ``?`` placeholders."""

    def __init__(self, conn: Any):
        self._conn = conn

    def execute(self, sql: str, params: Optional[Sequence[Any]] = None) -> Any:
        adapted = sql.replace("%", "%%").replace("?", "%s")
        if params is None:
            return self._conn.execute(adapted)
        return self._conn.execute(adapted, tuple(params))

    def executemany(self, sql: str, seq_of_params: Sequence[Sequence[Any]]) -> Any:
        adapted = sql.replace("%", "%%").replace("?", "%s")
        cursor = self._conn.cursor()
        cursor.executemany(adapted, list(seq_of_params))
        return cursor

    def __enter__(self) -> "_PostgresArchive":
        self._conn.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> Optional[bool]:
        return self._conn.__exit__(exc_type, exc, tb)

    def close(self) -> None:
        self._conn.close()

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()


def _ensure_postgres_schema(conn: Any) -> None:
    for statement in _PG_SCHEMA.split(";"):
        sql = statement.strip()
        if sql:
            conn.execute(sql)
    conn.execute(_PG_HASH_INDEX_SQL)
    conn.execute(_SALARY_SNAPSHOT_INDEX_SQL)
    conn.execute(_OWNERSHIP_PREDICTION_INDEX_SQL)
    _migrate_postgres_player_performance_keys(conn)
    conn.commit()


def _connect_postgres(url: Optional[str] = None) -> _PostgresArchive:
    database_url = url or resolve_database_url()
    if not database_url:
        raise DatabaseConnectionError("DATABASE_URL is not set.")
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:
        raise DatabaseConnectionError("psycopg is required to use DATABASE_URL.") from exc
    try:
        raw = psycopg.connect(database_url, row_factory=dict_row)
    except Exception as exc:
        raise DatabaseConnectionError(
            "Could not connect to Postgres: " + redact_secrets(exc, database_url)
        ) from None
    wrapped = _PostgresArchive(raw)
    try:
        _ensure_postgres_schema(wrapped)
    except Exception as exc:
        wrapped.close()
        raise DatabaseConnectionError(
            "Could not prepare the Postgres archive: " + redact_secrets(exc, database_url)
        ) from None
    return wrapped


def connect(path: Optional[str | Path] = None) -> Any:
    """Open the archive database, creating the file and schema when needed.

    An explicit ``path`` always opens SQLite. With no path, Postgres is used
    when ``DATABASE_URL`` is set; otherwise the default SQLite file is opened.
    """
    if path is not None or not using_postgres(None):
        return _connect_sqlite(path)
    return _connect_postgres()


def _is_disconnect(exc: BaseException) -> bool:
    try:
        import psycopg
    except ImportError:
        psycopg = None  # type: ignore[assignment]
    if psycopg is not None and isinstance(exc, (psycopg.OperationalError, psycopg.InterfaceError)):
        return True
    text = str(exc).lower()
    return "connection" in text and any(
        token in text for token in ("closed", "broken", "terminat", "not open")
    )


def _with_connection(db_path: Optional[str | Path], fn: Callable[[Any], T]) -> T:
    """Run ``fn`` on a fresh connection. Retry once after a Postgres disconnect."""
    attempts = 2 if using_postgres(db_path) else 1
    last_error: Optional[BaseException] = None
    for attempt in range(attempts):
        conn = connect(db_path)
        try:
            return fn(conn)
        except Exception as exc:
            last_error = exc
            if using_postgres(db_path) and attempt == 0 and _is_disconnect(exc):
                continue
            if isinstance(exc, DatabaseConnectionError):
                raise
            if using_postgres(db_path) and _is_disconnect(exc):
                raise DatabaseConnectionError(
                    redact_secrets(exc, resolve_database_url())
                ) from None
            raise
        finally:
            try:
                conn.close()
            except Exception:
                pass
    raise DatabaseConnectionError(redact_secrets(last_error, resolve_database_url()))


DUPLICATE_ARCHIVE_MESSAGE = (
    "This file was already imported. The duplicate was skipped, "
    "and the existing archive entry was left unchanged."
)


class ImportResult(NamedTuple):
    """Outcome of one standings import. ``status`` is imported, duplicate, or kept_both."""

    status: str
    message: str
    contest_id: str
    note: str


def file_content_hash(payload: bytes) -> str:
    """SHA-256 hex digest of an uploaded contest or results file."""
    return hashlib.sha256(payload).hexdigest()


def _import_timestamp(imported_at: str) -> str:
    text = str(imported_at or "").strip()
    if text:
        return text
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _blank_to_none(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _kept_both_note(source_contest_id: str) -> str:
    return (
        f"Kept alongside contest {source_contest_id} because this file's content differs."
    )


def _kept_both_message(source_contest_id: str, archive_key: str) -> str:
    return (
        f"Contest {source_contest_id} is already in the archive with different content. "
        f"The existing entry was kept, and this file was stored separately as {archive_key}."
    )


def salary_contest_id(file_signature: str) -> str:
    """Stable id for one uploaded DKSalaries file."""
    return f"salary-{str(file_signature).strip()}"


def slate_exists(contest_id: str, db_path: Optional[str | Path] = None) -> bool:
    """True when this contest id is already in the archive."""

    def _check(conn: Any) -> bool:
        row = conn.execute(
            "SELECT 1 FROM slates WHERE contest_id = ?",
            (str(contest_id).strip(),),
        ).fetchone()
        return row is not None

    return _with_connection(db_path, _check)


def save_salary_pool_if_new(
    pool: pd.DataFrame,
    slate_type: str,
    file_signature: str,
    slate_name: str = "",
    db_path: Optional[str | Path] = None,
) -> bool:
    """Store salaries and contest type once per salary file.

    Returns False when this file signature is already archived.
    Showdown captain rows are skipped so the stored salary is the flex price.
    """
    signature = str(file_signature or "").strip()
    if not signature:
        raise ValueError("file_signature is required")
    contest_id = salary_contest_id(signature)
    if slate_exists(contest_id, db_path):
        return False

    contest_type = "Showdown" if str(slate_type).strip().lower() == "showdown" else "Classic"
    players = _salary_players(pool, contest_type)
    save_contest(
        {
            "contest_id": contest_id,
            "slate_name": slate_name.strip() or "DK salaries",
            "sport": "NFL",
            "slate_type": contest_type,
            "contest_date": _earliest_game_date(pool),
            "total_entries": None,
            "entry_fee": None,
            "cash_cutline": None,
            "first_place_score": None,
        },
        players,
        [],
        db_path,
    )
    return True


def _salary_players(pool: pd.DataFrame, slate_type: str) -> list[dict[str, Any]]:
    frame = pool.copy()
    if frame.empty:
        return []
    if slate_type == "Showdown":
        if "RosterSlot" in frame.columns:
            slot = frame["RosterSlot"]
        elif "Roster Position" in frame.columns:
            slot = frame["Roster Position"].astype(str).str.split("/").str[0]
        else:
            slot = frame.get("Position")
        if slot is not None:
            frame = frame.loc[slot.astype(str).str.strip().str.upper() != "CPT"]
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for _, player in frame.iterrows():
        name = str(player.get("Name") or "").strip()
        position = str(player.get("Position") or "").split("/")[0].strip().upper()
        if position == "DEF":
            position = "DST"
        team = str(player.get("TeamAbbrev") or "").strip().upper() or None
        identity = person_key(name, team, position)
        if not name or not position or identity in seen:
            continue
        salary = pd.to_numeric(player.get("Salary"), errors="coerce")
        seen.add(identity)
        rows.append(
            {
                "player_name": name,
                "position": position,
                "team": team,
                "salary": None if pd.isna(salary) else int(round(float(salary))),
                "ownership_pct": None,
                "actual_fpts": None,
            }
        )
    return rows


_SALARY_SNAPSHOT_UPSERT_SQL = """
INSERT INTO salary_snapshots (
    slate_key, slate_type, slate_date, source_name, player_name, position,
    team, salary, avg_fppg, game_info, proj_fpts, vegas_game_total,
    vegas_team_implied, vegas_spread, imported_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (slate_key, player_name, team, position) DO UPDATE SET
    slate_type = excluded.slate_type,
    slate_date = excluded.slate_date,
    source_name = excluded.source_name,
    salary = excluded.salary,
    avg_fppg = excluded.avg_fppg,
    game_info = excluded.game_info,
    proj_fpts = COALESCE(excluded.proj_fpts, salary_snapshots.proj_fpts),
    vegas_game_total = COALESCE(excluded.vegas_game_total, salary_snapshots.vegas_game_total),
    vegas_team_implied = COALESCE(excluded.vegas_team_implied, salary_snapshots.vegas_team_implied),
    vegas_spread = COALESCE(excluded.vegas_spread, salary_snapshots.vegas_spread),
    imported_at = excluded.imported_at
"""


def salary_snapshot_exists(
    slate_key: str,
    db_path: Optional[str | Path] = None,
) -> bool:
    """True when this slate key already has salary snapshot rows."""
    key = str(slate_key or "").strip()
    if not key:
        return False

    def _check(conn: Any) -> bool:
        row = conn.execute(
            "SELECT 1 FROM salary_snapshots WHERE slate_key = ? LIMIT 1",
            (key,),
        ).fetchone()
        return row is not None

    return _with_connection(db_path, _check)


def save_salary_snapshot(
    rows: Sequence[Mapping[str, Any]],
    db_path: Optional[str | Path] = None,
) -> int:
    """Upsert salary snapshot rows for one or more slates.

    A later raw CSV import of the same ``slate_key`` keeps existing non-null
    ``proj_fpts`` and Vegas values through ``COALESCE``.
    """
    payload = [_salary_snapshot_tuple(row) for row in rows]
    if not payload:
        return 0

    def _save(conn: Any) -> int:
        with conn:
            conn.executemany(_SALARY_SNAPSHOT_UPSERT_SQL, payload)
        return len(payload)

    return _with_connection(db_path, _save)


def get_salary_snapshots(
    slate_key: Optional[str] = None,
    slate_date: Optional[str] = None,
    slate_type: Optional[str] = None,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Salary snapshot rows, optionally filtered by slate key, date, or type."""
    key = str(slate_key or "").strip()
    date = str(slate_date or "").strip()
    kind = str(slate_type or "").strip()
    query = """
        SELECT
            slate_key, slate_type, slate_date, source_name, player_name,
            position, team, salary, avg_fppg, game_info, proj_fpts,
            vegas_game_total, vegas_team_implied, vegas_spread, imported_at
        FROM salary_snapshots
        WHERE (? = '' OR slate_key = ?)
          AND (? = '' OR slate_date = ?)
          AND (? = '' OR slate_type = ?)
        ORDER BY slate_date, slate_type, player_name, team, position
    """
    return _read_frame(query, (key, key, date, date, kind, kind), db_path)


def _salary_snapshot_tuple(row: Mapping[str, Any]) -> tuple[Any, ...]:
    slate_key = str(row.get("slate_key") or "").strip()
    player_name = str(row.get("player_name") or "").strip()
    position = str(row.get("position") or "").strip()
    team = str(row.get("team") or "").strip().upper()
    if not slate_key or not player_name or not position or not team:
        raise ValueError("salary snapshot rows need slate_key, player_name, team, and position")
    salary = row.get("salary")
    if salary is None or (isinstance(salary, float) and pd.isna(salary)):
        raise ValueError("salary snapshot rows need a salary")
    imported_at = _import_timestamp(str(row.get("imported_at") or ""))
    return (
        slate_key,
        str(row.get("slate_type") or "").strip() or "Classic",
        _blank_to_none(row.get("slate_date")),
        _blank_to_none(row.get("source_name")),
        player_name,
        position,
        team,
        int(salary),
        _optional_float(row.get("avg_fppg")),
        _blank_to_none(row.get("game_info")),
        _optional_float(row.get("proj_fpts")),
        _optional_float(row.get("vegas_game_total")),
        _optional_float(row.get("vegas_team_implied")),
        _optional_float(row.get("vegas_spread")),
        imported_at,
    )


_OWNERSHIP_PREDICTION_UPSERT_SQL = """
INSERT INTO ownership_predictions (
    slate_key, slate_type, slate_date, contest_type, player_name, position,
    team, predicted_own_pct, own_low_pct, own_high_pct, model_version, predicted_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (slate_key, contest_type, player_name, team, position) DO UPDATE SET
    slate_type = excluded.slate_type,
    slate_date = excluded.slate_date,
    predicted_own_pct = excluded.predicted_own_pct,
    own_low_pct = excluded.own_low_pct,
    own_high_pct = excluded.own_high_pct,
    model_version = excluded.model_version,
    predicted_at = excluded.predicted_at
"""


def save_ownership_predictions(
    rows: Sequence[Mapping[str, Any]],
    db_path: Optional[str | Path] = None,
) -> int:
    """Upsert pre-lock ownership predictions for one or more slates."""
    payload = [_ownership_prediction_tuple(row) for row in rows]
    if not payload:
        return 0

    def _save(conn: Any) -> int:
        with conn:
            conn.executemany(_OWNERSHIP_PREDICTION_UPSERT_SQL, payload)
        return len(payload)

    return _with_connection(db_path, _save)


def get_ownership_predictions(
    slate_key: Optional[str] = None,
    slate_date: Optional[str] = None,
    slate_type: Optional[str] = None,
    contest_type: Optional[str] = None,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Ownership prediction rows, optionally filtered."""
    key = str(slate_key or "").strip()
    date = str(slate_date or "").strip()
    kind = str(slate_type or "").strip()
    contest = str(contest_type or "").strip()
    query = """
        SELECT
            slate_key, slate_type, slate_date, contest_type, player_name,
            position, team, predicted_own_pct, own_low_pct, own_high_pct,
            model_version, predicted_at
        FROM ownership_predictions
        WHERE (? = '' OR slate_key = ?)
          AND (? = '' OR slate_date = ?)
          AND (? = '' OR slate_type = ?)
          AND (? = '' OR contest_type = ?)
        ORDER BY slate_date, slate_type, contest_type, player_name, team, position
    """
    return _read_frame(query, (key, key, date, date, kind, kind, contest, contest), db_path)


def get_ownership_accuracy_summary(
    db_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Held-out MAE and Spearman of saved predictions versus post-slate ownership.

    Predictions match a contest when at least 60% of that contest's rostered
    names appear in the prediction pool and the contest date is within six days
    of the prediction slate date. Standings rows with an empty team still join
    on the normalized player name.
    """
    predictions = get_ownership_predictions(db_path=db_path)
    empty = {
        "matched_slates": 0,
        "matched_players": 0,
        "mae": None,
        "spearman": None,
        "by_contest_type": {},
        "empty": True,
        "note": "No predicted slates have post-slate results yet.",
    }
    if predictions.empty:
        return empty

    def _load(conn: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
        slates = _read_sql(conn, "SELECT contest_id, slate_name, slate_type, contest_date FROM slates")
        players = _read_sql(
            conn,
            "SELECT contest_id, player_name, position, team, ownership_pct FROM player_performance",
        )
        return slates, players

    slates, performances = _with_connection(db_path, _load)
    matched = _match_predictions_to_actuals(predictions, slates, performances)
    if matched.empty:
        return empty
    mae = _mae_values(matched["predicted_own_pct"], matched["actual_own_pct"])
    spearman = _spearman_values(matched["predicted_own_pct"], matched["actual_own_pct"])
    by_contest: dict[str, Any] = {}
    for contest, group in matched.groupby("contest_type"):
        by_contest[str(contest)] = {
            "matched_players": int(len(group)),
            "matched_slates": int(group["slate_key"].nunique()),
            "mae": _mae_values(group["predicted_own_pct"], group["actual_own_pct"]),
            "spearman": _spearman_values(group["predicted_own_pct"], group["actual_own_pct"]),
        }
    return {
        "matched_slates": int(matched["slate_key"].nunique()),
        "matched_players": int(len(matched)),
        "mae": mae,
        "spearman": spearman,
        "by_contest_type": by_contest,
        "empty": False,
        "note": "",
    }


def persist_ownership_predictions_local_first(
    rows: Sequence[Mapping[str, Any]],
    sqlite_path: Optional[str | Path] = None,
) -> tuple[int, Optional[str]]:
    """Write SQLite first, then mirror to Postgres when ``DATABASE_URL`` is set."""
    path = Path(sqlite_path) if sqlite_path else DEFAULT_DB_PATH
    saved = save_ownership_predictions(rows, path)
    database_url = resolve_database_url()
    if not database_url:
        return saved, None
    try:
        save_ownership_predictions(rows)
    except Exception as exc:  # noqa: BLE001 - local SQLite save already succeeded
        return saved, redact_secrets(exc, database_url)
    return saved, None


def _ownership_prediction_tuple(row: Mapping[str, Any]) -> tuple[Any, ...]:
    slate_key = str(row.get("slate_key") or "").strip()
    player_name = str(row.get("player_name") or "").strip()
    position = str(row.get("position") or "").strip()
    team = str(row.get("team") or "").strip().upper()
    contest_type = str(row.get("contest_type") or "").strip()
    model_version = str(row.get("model_version") or "").strip()
    if not slate_key or not player_name or not position or not team or not contest_type or not model_version:
        raise ValueError(
            "ownership prediction rows need slate_key, contest_type, player_name, "
            "team, position, and model_version"
        )
    return (
        slate_key,
        str(row.get("slate_type") or "").strip() or "Classic",
        _blank_to_none(row.get("slate_date")),
        contest_type,
        player_name,
        position,
        team,
        _optional_float(row.get("predicted_own_pct")),
        _optional_float(row.get("own_low_pct")),
        _optional_float(row.get("own_high_pct")),
        model_version,
        _import_timestamp(str(row.get("predicted_at") or "")),
    )


def _read_sql(conn: Any, sql: str) -> pd.DataFrame:
    if isinstance(conn, sqlite3.Connection):
        return pd.read_sql_query(sql, conn)
    cursor = conn.execute(sql)
    return _rows_to_frame(cursor)


def _match_predictions_to_actuals(
    predictions: pd.DataFrame,
    slates: pd.DataFrame,
    performances: pd.DataFrame,
) -> pd.DataFrame:
    from .ownership_model import (
        DATE_WINDOW_DAYS,
        MIN_PLAYER_OVERLAP,
        _actual_ownership_lookup,
        _match_actual,
        _overlap_ratio,
        _owned_performance_rows,
        _parse_date,
        _player_identities,
        _slate_type_label,
    )

    if slates is None or slates.empty or performances is None or performances.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    grouped = predictions.groupby(["slate_key", "contest_type"], sort=False)
    for (slate_key, contest_type), pred_rows in grouped:
        snap_type = _slate_type_label(pred_rows["slate_type"].iloc[0])
        snap_date = _parse_date(pred_rows["slate_date"].iloc[0] if "slate_date" in pred_rows.columns else "")
        snap_ids = _player_identities(pred_rows, snap_type, salary=True)
        best = None
        best_overlap = 0.0
        for _, slate in slates.iterrows():
            if _slate_type_label(slate.get("slate_type")) != snap_type:
                continue
            contest_date = _parse_date(slate.get("contest_date"))
            if snap_date and contest_date and abs((contest_date - snap_date).days) > DATE_WINDOW_DAYS:
                continue
            contest_players = _owned_performance_rows(
                performances.loc[performances["contest_id"] == slate.get("contest_id")]
            )
            if contest_players.empty:
                continue
            contest_ids = _player_identities(contest_players, snap_type, salary=False)
            overlap = _overlap_ratio(snap_ids, contest_ids)
            if overlap > best_overlap:
                best_overlap = overlap
                best = contest_players
        if best is None or best_overlap < MIN_PLAYER_OVERLAP:
            continue
        actual = _actual_ownership_lookup(best, snap_type)
        for _, player in pred_rows.iterrows():
            actual_pct = _match_actual(actual, player, snap_type)
            predicted = _optional_float(player.get("predicted_own_pct"))
            if predicted is None:
                continue
            rows.append(
                {
                    "slate_key": slate_key,
                    "contest_type": contest_type,
                    "player_name": player.get("player_name"),
                    "predicted_own_pct": predicted,
                    "actual_own_pct": 0.0 if actual_pct is None else actual_pct,
                }
            )
    return pd.DataFrame(rows)


def _mae_values(predicted: Sequence[Any], actual: Sequence[Any]) -> Optional[float]:
    pred = pd.to_numeric(pd.Series(list(predicted)), errors="coerce")
    truth = pd.to_numeric(pd.Series(list(actual)), errors="coerce")
    mask = pred.notna() & truth.notna()
    if not bool(mask.any()):
        return None
    diff = (pred[mask] - truth[mask]).abs()
    return float(diff.mean())


def _spearman_values(predicted: Sequence[Any], actual: Sequence[Any]) -> Optional[float]:
    pred = pd.to_numeric(pd.Series(list(predicted)), errors="coerce")
    truth = pd.to_numeric(pd.Series(list(actual)), errors="coerce")
    mask = pred.notna() & truth.notna()
    if int(mask.sum()) < 2:
        return None
    corr = pred[mask].rank().corr(truth[mask].rank())
    if corr is None or pd.isna(corr):
        return None
    return float(corr)


def _optional_float(value: object) -> Optional[float]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(number):
        return None
    return number


def _earliest_game_date(pool: pd.DataFrame) -> str:
    if "Game Info" not in pool.columns:
        return ""
    found: list[str] = []
    for raw in pool["Game Info"].astype(str):
        match = _GAME_DATE.search(raw)
        if not match:
            continue
        month, day, year = (int(part) for part in match.groups())
        found.append(f"{year:04d}-{month:02d}-{day:02d}")
    return min(found) if found else ""


def save_contest(
    slate_meta: Mapping[str, Any],
    players: Sequence[Mapping[str, Any]],
    standings: Sequence[Mapping[str, Any]],
    db_path: Optional[str | Path] = None,
    include_standings: Optional[bool] = None,
) -> None:
    """Replace one contest's slate, players, and standings in a single transaction.

    ``include_standings`` defaults to True on SQLite and False on Postgres so
    Neon stays small. Pass True to store opponent lineups on Postgres.
    """
    write_standings = resolve_include_standings(include_standings, db_path)

    def _save(conn: Any) -> None:
        with conn:
            _write_contest(
                conn,
                slate_meta,
                players,
                standings,
                replace=True,
                include_standings=write_standings,
            )

    _with_connection(db_path, _save)


def save_monitored_contests(
    rows: Sequence[Mapping[str, Any]],
    db_path: Optional[str | Path] = None,
) -> int:
    """Insert or replace monitored lobby contests. Closed contests stay in place."""

    def _save(conn: Any) -> int:
        with conn:
            conn.executemany(
                """
                INSERT INTO monitored_contests (
                    contest_id, slate_name, entry_fee, prize_pool, draft_group_id
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(contest_id) DO UPDATE SET
                    slate_name = excluded.slate_name,
                    entry_fee = excluded.entry_fee,
                    prize_pool = excluded.prize_pool,
                    draft_group_id = excluded.draft_group_id
                """,
                [
                    (
                        row["contest_id"],
                        row.get("slate_name"),
                        row.get("entry_fee"),
                        row.get("prize_pool"),
                        row.get("draft_group_id"),
                    )
                    for row in rows
                ],
            )
        return len(rows)

    return _with_connection(db_path, _save)


_MY_CONTEST_ENTRY_UPSERT_SQL = """
INSERT INTO my_contest_entries (
    entry_key, contest_id, contest_name, sport, slate_type, contest_tier,
    entry_date, entry_fee, winnings, winnings_ticket, is_ticket, is_refunded,
    entry_rank, field_size, places_paid, points, raw_source, imported_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT (entry_key) DO UPDATE SET
    contest_id = excluded.contest_id,
    contest_name = excluded.contest_name,
    sport = excluded.sport,
    slate_type = excluded.slate_type,
    contest_tier = excluded.contest_tier,
    entry_date = excluded.entry_date,
    entry_fee = excluded.entry_fee,
    winnings = excluded.winnings,
    winnings_ticket = excluded.winnings_ticket,
    is_ticket = excluded.is_ticket,
    is_refunded = excluded.is_refunded,
    entry_rank = excluded.entry_rank,
    field_size = excluded.field_size,
    places_paid = excluded.places_paid,
    points = excluded.points,
    raw_source = excluded.raw_source,
    imported_at = excluded.imported_at
"""


def _flag_value(value: object, postgres: bool) -> Any:
    if isinstance(value, str):
        flag = value.strip().lower() in {"1", "true", "yes", "t"}
    else:
        flag = bool(value)
    if postgres:
        return flag
    return 1 if flag else 0


def _optional_int(value: object) -> Optional[int]:
    number = _optional_float(value)
    if number is None:
        return None
    return int(round(number))


def _my_contest_entry_tuple(row: Mapping[str, Any], postgres: bool) -> tuple[Any, ...]:
    entry_key = str(row.get("entry_key") or "").strip()
    if not entry_key:
        raise ValueError("my contest entry rows need entry_key")
    return (
        entry_key,
        _blank_to_none(row.get("contest_id")),
        _blank_to_none(row.get("contest_name")),
        _blank_to_none(row.get("sport")),
        _blank_to_none(row.get("slate_type")),
        _blank_to_none(row.get("contest_tier")),
        _blank_to_none(row.get("entry_date")),
        _optional_float(row.get("entry_fee")),
        _optional_float(row.get("winnings")),
        _optional_float(row.get("winnings_ticket")),
        _flag_value(row.get("is_ticket"), postgres),
        _flag_value(row.get("is_refunded"), postgres),
        _optional_int(row.get("entry_rank")),
        _optional_int(row.get("field_size")),
        _optional_int(row.get("places_paid")),
        _optional_float(row.get("points")),
        _blank_to_none(row.get("raw_source")),
        _import_timestamp(str(row.get("imported_at") or "")),
    )


def save_my_contest_entries(
    rows: Sequence[Mapping[str, Any]],
    db_path: Optional[str | Path] = None,
) -> dict[str, int]:
    """Upsert personal DraftKings contest entries keyed by ``entry_key``.

    Overlapping imports update the existing row in place, so the same entry
    is never counted twice. Returns processed/upserted counts.
    """
    unique: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        key = str(row.get("entry_key") or "").strip()
        if not key:
            raise ValueError("my contest entry rows need entry_key")
        unique[key] = row
    payload_rows = list(unique.values())
    if not payload_rows:
        return {"processed": 0, "upserted": 0, "inserted": 0, "updated": 0}

    def _save(conn: Any) -> dict[str, int]:
        postgres = isinstance(conn, _PostgresArchive)
        payload = [_my_contest_entry_tuple(row, postgres) for row in payload_rows]
        keys = [item[0] for item in payload]
        placeholders = ", ".join("?" for _ in keys)
        with conn:
            existing = {
                str(found["entry_key"] if isinstance(found, Mapping) else found[0])
                for found in conn.execute(
                    f"SELECT entry_key FROM my_contest_entries WHERE entry_key IN ({placeholders})",
                    keys,
                ).fetchall()
            }
            conn.executemany(_MY_CONTEST_ENTRY_UPSERT_SQL, payload)
        updated = sum(1 for key in keys if key in existing)
        inserted = len(keys) - updated
        return {
            "processed": len(rows),
            "upserted": len(payload),
            "inserted": inserted,
            "updated": updated,
        }

    return _with_connection(db_path, _save)


def persist_my_contest_entries_local_first(
    rows: Sequence[Mapping[str, Any]],
    sqlite_path: Optional[str | Path] = None,
    *,
    include_postgres: bool = True,
) -> tuple[dict[str, int], Optional[str]]:
    """Write SQLite first, then mirror to Postgres when ``DATABASE_URL`` is set."""
    path = Path(sqlite_path) if sqlite_path else DEFAULT_DB_PATH
    saved = save_my_contest_entries(rows, path)
    if not include_postgres:
        return saved, None
    database_url = resolve_database_url()
    if not database_url:
        return saved, None
    try:
        save_my_contest_entries(rows)
    except Exception as exc:  # noqa: BLE001 - local SQLite save already succeeded
        return saved, redact_secrets(exc, database_url)
    return saved, None


def import_standings(
    slate_meta: Mapping[str, Any],
    players: Sequence[Mapping[str, Any]],
    standings: Sequence[Mapping[str, Any]],
    content_hash: str,
    source_contest_id: str = "",
    imported_at: str = "",
    db_path: Optional[str | Path] = None,
    include_standings: Optional[bool] = None,
) -> ImportResult:
    """Store one contest or results file without replacing a different file.

    ``source_contest_id`` is the id from the file name. A blank id is stored
    under ``{content_hash}-{imported_at}`` so it does not share the parsed
    fallback key. The same content hash is skipped. A known contest id whose
    stored file differs is kept beside the original under a distinct key.

    ``standings`` is still used by the caller to compute slate cutlines and
    scores. Raw opponent rows are written when ``include_standings`` is True.
    The default is True on SQLite and False on Postgres.
    """
    digest = str(content_hash or "").strip().lower()
    if not digest:
        raise ValueError("content_hash is required")
    source_id = str(source_contest_id or "").strip()
    stamp = _import_timestamp(imported_at)
    write_standings = resolve_include_standings(include_standings, db_path)

    def _import(conn: Any) -> ImportResult:
        with conn:
            return _import_standings_in_transaction(
                conn,
                slate_meta,
                players,
                standings,
                digest,
                source_id,
                stamp,
                include_standings=write_standings,
            )

    return _with_connection(db_path, _import)


def _import_standings_in_transaction(
    conn: Any,
    slate_meta: Mapping[str, Any],
    players: Sequence[Mapping[str, Any]],
    standings: Sequence[Mapping[str, Any]],
    digest: str,
    source_id: str,
    stamp: str,
    include_standings: bool = True,
) -> ImportResult:
    existing_hash = conn.execute(
        "SELECT contest_id FROM slates WHERE content_hash = ?",
        (digest,),
    ).fetchone()
    if existing_hash is not None:
        return ImportResult(
            "duplicate",
            DUPLICATE_ARCHIVE_MESSAGE,
            str(existing_hash["contest_id"]),
            "",
        )

    occupant = None
    if source_id:
        occupant = conn.execute(
            "SELECT contest_id, content_hash FROM slates WHERE contest_id = ?",
            (source_id,),
        ).fetchone()

    note = ""
    status = "imported"
    if source_id and occupant is None:
        key = source_id
    elif source_id:
        key = f"{source_id}~{digest}"
        note = _kept_both_note(source_id)
        status = "kept_both"
    else:
        key = f"{digest}-{stamp}"

    if _contest_row(conn, key) is not None:
        key = f"{key}~{stamp}"
        if source_id:
            note = _kept_both_note(source_id)
            status = "kept_both"
    message = _kept_both_message(source_id, key) if status == "kept_both" else ""
    slate = dict(slate_meta)
    slate["contest_id"] = key
    slate["content_hash"] = digest
    slate["imported_at"] = stamp
    slate["archive_note"] = note or None
    _write_contest(
        conn,
        slate,
        players,
        standings,
        replace=False,
        include_standings=include_standings,
    )
    return ImportResult(status, message, key, note)


def _contest_row(conn: Any, contest_id: str) -> Optional[Any]:
    return conn.execute(
        "SELECT contest_id, content_hash FROM slates WHERE contest_id = ?",
        (contest_id,),
    ).fetchone()


def _write_contest(
    conn: Any,
    slate_meta: Mapping[str, Any],
    players: Sequence[Mapping[str, Any]],
    standings: Sequence[Mapping[str, Any]],
    replace: bool,
    include_standings: bool = True,
) -> None:
    """Insert one contest. ``replace`` updates an existing contest id in place."""
    contest_id = str(slate_meta.get("contest_id") or "").strip()
    if not contest_id:
        raise ValueError("contest_id is required")
    conflict = ""
    if replace:
        conflict = """
            ON CONFLICT(contest_id) DO UPDATE SET
                slate_name = excluded.slate_name,
                sport = excluded.sport,
                slate_type = excluded.slate_type,
                contest_date = excluded.contest_date,
                total_entries = excluded.total_entries,
                entry_fee = excluded.entry_fee,
                cash_cutline = excluded.cash_cutline,
                first_place_score = excluded.first_place_score,
                content_hash = COALESCE(excluded.content_hash, slates.content_hash),
                imported_at = COALESCE(excluded.imported_at, slates.imported_at),
                archive_note = COALESCE(excluded.archive_note, slates.archive_note)
        """
    conn.execute(
        f"""
        INSERT INTO slates (
            contest_id, slate_name, sport, slate_type, contest_date,
            total_entries, entry_fee, cash_cutline, first_place_score,
            content_hash, imported_at, archive_note
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        {conflict}
        """,
        (
            contest_id,
            slate_meta.get("slate_name"),
            slate_meta.get("sport") or "NFL",
            slate_meta.get("slate_type"),
            slate_meta.get("contest_date"),
            slate_meta.get("total_entries"),
            slate_meta.get("entry_fee"),
            slate_meta.get("cash_cutline"),
            slate_meta.get("first_place_score"),
            _blank_to_none(slate_meta.get("content_hash")),
            _blank_to_none(slate_meta.get("imported_at")),
            _blank_to_none(slate_meta.get("archive_note")),
        ),
    )
    if replace:
        conn.execute(
            "DELETE FROM player_performance WHERE contest_id = ?",
            (contest_id,),
        )
        if include_standings:
            conn.execute(
                "DELETE FROM contest_standings WHERE contest_id = ?",
                (contest_id,),
            )
    player_sql = _PLAYER_PERFORMANCE_UPSERT_SQL
    standing_sql = """
        INSERT INTO contest_standings (
            contest_id, entry_id, entry_name, rank, points, lineup
        ) VALUES (?, ?, ?, ?, ?, ?)
    """
    if isinstance(conn, _PostgresArchive):
        standing_sql += """
            ON CONFLICT (contest_id, entry_id) DO UPDATE SET
                entry_name = excluded.entry_name,
                rank = excluded.rank,
                points = excluded.points,
                lineup = excluded.lineup
        """
    conn.executemany(
        player_sql,
        [_normalize_player_performance_row(player, contest_id) for player in players],
    )
    if include_standings:
        conn.executemany(
            standing_sql,
            [
                (
                    contest_id,
                    str(row.get("entry_id") or ""),
                    row.get("entry_name"),
                    row.get("rank"),
                    row.get("points"),
                    row.get("lineup"),
                )
                for row in standings
            ],
        )


def get_recent_slates(
    limit: int = 25,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Recent contests, newest date first."""
    query = """
        SELECT
            contest_date AS "Date",
            slate_name AS "Slate Name",
            COALESCE(archive_note, '') AS "Note",
            contest_id AS "Contest ID",
            slate_type AS "Slate Type",
            total_entries AS "Total Entries",
            cash_cutline AS "Cash Cutline",
            first_place_score AS "Top Score"
        FROM slates
        ORDER BY contest_date DESC, contest_id
        LIMIT ?
    """
    return _read_frame(query, (int(limit),), db_path)


def search_player_performance(
    player_name: Optional[str] = None,
    contest_id: Optional[str] = None,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Player results for one slate, one name, or the whole archive.

    Ownership % is the stored fraction multiplied by 100.
    """
    name = (player_name or "").strip()
    contest = (contest_id or "").strip()
    postgres = using_postgres(db_path)
    name_match = (
        "strpos(lower(p.player_name), lower(?)) > 0"
        if postgres
        else "instr(lower(p.player_name), lower(?)) > 0"
    )
    ownership = (
        'ROUND((p.ownership_pct * 100.0)::numeric, 2) AS "Ownership %"'
        if postgres
        else 'ROUND(p.ownership_pct * 100.0, 2) AS "Ownership %"'
    )
    query = f"""
        SELECT
            s.contest_date AS "Slate Date",
            s.slate_name AS "Slate Name",
            p.player_name AS "Player",
            p.position AS "Pos",
            p.team AS "Team",
            p.salary AS "Salary",
            {ownership},
            p.actual_fpts AS "Actual FPTS"
        FROM player_performance AS p
        JOIN slates AS s ON s.contest_id = p.contest_id
        WHERE (? = '' OR {name_match})
          AND (? = '' OR p.contest_id = ?)
        ORDER BY s.contest_date DESC, p.ownership_pct DESC, p.player_name
    """
    return _read_frame(query, (name, name, contest, contest), db_path)


def get_chalk_and_cutline_summary(
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Cash cutline, top score, and average points of players owned at 15% or more."""
    query = """
        SELECT
            s.contest_date AS "Date",
            s.contest_id AS "Contest ID",
            s.slate_name AS "Slate Name",
            s.slate_type AS "Game Style",
            s.cash_cutline AS "Cash Cutline",
            s.first_place_score AS "Top Score",
            chalk.avg_fpts AS "Chalk Avg FPTS"
        FROM slates AS s
        LEFT JOIN (
            SELECT contest_id, AVG(actual_fpts) AS avg_fpts
            FROM player_performance
            WHERE ownership_pct >= 0.15
            GROUP BY contest_id
        ) AS chalk ON chalk.contest_id = s.contest_id
        ORDER BY s.contest_date DESC, s.contest_id
    """
    return _read_frame(query, (), db_path)


def _rows_to_frame(cursor: Any) -> pd.DataFrame:
    columns = [str(item[0]) for item in (cursor.description or ())]
    rows = cursor.fetchall()
    if not rows:
        return pd.DataFrame(columns=columns)
    if isinstance(rows[0], Mapping):
        return pd.DataFrame(list(rows), columns=columns)
    return pd.DataFrame([tuple(row) for row in rows], columns=columns)


def _read_frame(
    query: str,
    params: Sequence[Any],
    db_path: Optional[str | Path],
) -> pd.DataFrame:
    def _read(conn: Any) -> pd.DataFrame:
        if isinstance(conn, sqlite3.Connection):
            return pd.read_sql_query(query, conn, params=list(params))
        cursor = conn.execute(query, params)
        return _rows_to_frame(cursor)

    return _with_connection(db_path, _read)


ARCHIVE_TABLES = (
    "slates",
    "monitored_contests",
    "player_performance",
    "contest_standings",
    "salary_snapshots",
    "ownership_predictions",
)


def read_sqlite_table(db_path: str | Path, table: str) -> list[dict[str, Any]]:
    """Return every row of one archive table from a SQLite file."""
    if table not in ARCHIVE_TABLES:
        raise ValueError(f"unknown archive table: {table}")
    conn = connect(db_path)
    try:
        rows = conn.execute(f"SELECT * FROM {table}").fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def upsert_archive_rows(
    table: str,
    rows: Sequence[Mapping[str, Any]],
    db_path: Optional[str | Path] = None,
) -> int:
    """Upsert raw archive rows. Used by the SQLite-to-Postgres migration."""
    if table not in ARCHIVE_TABLES:
        raise ValueError(f"unknown archive table: {table}")
    if not rows:
        return 0

    def _upsert(conn: Any) -> int:
        with conn:
            if table == "slates":
                conn.executemany(
                    """
                    INSERT INTO slates (
                        contest_id, slate_name, sport, slate_type, contest_date,
                        total_entries, entry_fee, cash_cutline, first_place_score,
                        content_hash, imported_at, archive_note
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(contest_id) DO UPDATE SET
                        slate_name = excluded.slate_name,
                        sport = excluded.sport,
                        slate_type = excluded.slate_type,
                        contest_date = excluded.contest_date,
                        total_entries = excluded.total_entries,
                        entry_fee = excluded.entry_fee,
                        cash_cutline = excluded.cash_cutline,
                        first_place_score = excluded.first_place_score,
                        content_hash = excluded.content_hash,
                        imported_at = excluded.imported_at,
                        archive_note = excluded.archive_note
                    """,
                    [
                        (
                            row.get("contest_id"),
                            row.get("slate_name"),
                            row.get("sport"),
                            row.get("slate_type"),
                            row.get("contest_date"),
                            row.get("total_entries"),
                            row.get("entry_fee"),
                            row.get("cash_cutline"),
                            row.get("first_place_score"),
                            row.get("content_hash"),
                            row.get("imported_at"),
                            row.get("archive_note"),
                        )
                        for row in rows
                    ],
                )
            elif table == "monitored_contests":
                conn.executemany(
                    """
                    INSERT INTO monitored_contests (
                        contest_id, slate_name, entry_fee, prize_pool, draft_group_id
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(contest_id) DO UPDATE SET
                        slate_name = excluded.slate_name,
                        entry_fee = excluded.entry_fee,
                        prize_pool = excluded.prize_pool,
                        draft_group_id = excluded.draft_group_id
                    """,
                    [
                        (
                            row.get("contest_id"),
                            row.get("slate_name"),
                            row.get("entry_fee"),
                            row.get("prize_pool"),
                            row.get("draft_group_id"),
                        )
                        for row in rows
                    ],
                )
            elif table == "player_performance":
                conn.executemany(
                    _PLAYER_PERFORMANCE_UPSERT_SQL,
                    [_normalize_player_performance_row(row) for row in rows],
                )
            elif table == "salary_snapshots":
                conn.executemany(
                    _SALARY_SNAPSHOT_UPSERT_SQL,
                    [_salary_snapshot_tuple(row) for row in rows],
                )
            elif table == "ownership_predictions":
                conn.executemany(
                    _OWNERSHIP_PREDICTION_UPSERT_SQL,
                    [_ownership_prediction_tuple(row) for row in rows],
                )
            else:
                conn.executemany(
                    """
                    INSERT INTO contest_standings (
                        contest_id, entry_id, entry_name, rank, points, lineup
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(contest_id, entry_id) DO UPDATE SET
                        entry_name = excluded.entry_name,
                        rank = excluded.rank,
                        points = excluded.points,
                        lineup = excluded.lineup
                    """,
                    [
                        (
                            row.get("contest_id"),
                            row.get("entry_id"),
                            row.get("entry_name"),
                            row.get("rank"),
                            row.get("points"),
                            row.get("lineup"),
                        )
                        for row in rows
                    ],
                )
        return len(rows)

    return _with_connection(db_path, _upsert)
