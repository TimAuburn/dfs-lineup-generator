"""Copy the local SQLite contest archive into DATABASE_URL.

Safe to run more than once. Existing Postgres rows are updated in place.

    python scripts/migrate_sqlite_to_postgres.py
    python scripts/migrate_sqlite_to_postgres.py --sqlite-path data/dfs_tracker.db
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.database import (  # noqa: E402
    DEFAULT_DB_PATH,
    read_sqlite_table,
    redact_secrets,
    resolve_database_url,
    upsert_archive_rows,
)

# Parents before children so foreign keys can be inserted.
_TABLE_ORDER = (
    "slates",
    "monitored_contests",
    "player_performance",
    "contest_standings",
    "salary_snapshots",
)


def migrate(sqlite_path: Path) -> int:
    """Upsert every archive table. Returns 0 on success, 1 on a clean failure."""
    if not resolve_database_url():
        print(
            "DATABASE_URL is not set. Add it to the environment, .env, "
            "or Streamlit secrets before migrating.",
            file=sys.stderr,
        )
        return 1
    if not sqlite_path.is_file():
        print(f"SQLite archive not found: {sqlite_path}", file=sys.stderr)
        return 1

    try:
        for table in _TABLE_ORDER:
            rows = read_sqlite_table(sqlite_path, table)
            upserted = upsert_archive_rows(table, rows)
            print(f"{table}: read {len(rows)}, upserted {upserted}")
    except Exception as exc:  # noqa: BLE001 - CLI should not dump a connection string
        print("Migration failed: " + redact_secrets(exc), file=sys.stderr)
        return 1
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sqlite-path",
        "--db-path",
        dest="sqlite_path",
        default=str(DEFAULT_DB_PATH),
        help="Local SQLite archive (default: data/dfs_tracker.db)",
    )
    args = parser.parse_args(argv)
    return migrate(Path(args.sqlite_path))


if __name__ == "__main__":
    raise SystemExit(main())
