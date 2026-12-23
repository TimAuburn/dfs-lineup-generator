"""Copy the local SQLite contest archive into DATABASE_URL.

Safe to run more than once. Existing Postgres rows are updated in place.
By default this copies slates, monitored_contests, player_performance,
salary_snapshots, and ownership_predictions.
Opponent lineups in contest_standings stay on local SQLite unless
--include-standings is passed.

    python scripts/migrate_sqlite_to_postgres.py
    python scripts/migrate_sqlite_to_postgres.py --sqlite-path data/dfs_tracker.db
    python scripts/migrate_sqlite_to_postgres.py --include-standings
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
_DEFAULT_TABLES = (
    "slates",
    "monitored_contests",
    "player_performance",
    "salary_snapshots",
    "ownership_predictions",
)
_STANDINGS_TABLE = "contest_standings"


def migrate(sqlite_path: Path, include_standings: bool = False) -> int:
    """Upsert archive tables. Returns 0 on success, 1 on a clean failure.

    ``contest_standings`` is skipped unless ``include_standings`` is True.
    """
    if not resolve_database_url():
        print(
            "DATABASE_URL is not set. Add it to the environment, .env, "
            "or Streamlit secrets before migrating.",
            file=sys.stderr,
            flush=True,
        )
        return 1
    if not sqlite_path.is_file():
        print(f"SQLite archive not found: {sqlite_path}", file=sys.stderr, flush=True)
        return 1

    tables = list(_DEFAULT_TABLES)
    if include_standings:
        tables.append(_STANDINGS_TABLE)

    try:
        print(f"Migrating {len(tables)} archive tables...", flush=True)
        for index, table in enumerate(tables, start=1):
            print(f"Migrating table {index}/{len(tables)}: {table}...", flush=True)
            rows = read_sqlite_table(sqlite_path, table)
            upserted = upsert_archive_rows(table, rows)
            print(f"{table}: read {len(rows)}, upserted {upserted}", flush=True)
        if not include_standings:
            skipped = read_sqlite_table(sqlite_path, _STANDINGS_TABLE)
            print(
                f"{_STANDINGS_TABLE}: skipped by default, read {len(skipped)}, "
                "upserted 0. Pass --include-standings to migrate opponent lineups.",
                flush=True,
            )
        print("Migration complete.", flush=True)
    except Exception as exc:  # noqa: BLE001 - CLI should not dump a connection string
        print("Migration failed: " + redact_secrets(exc), file=sys.stderr, flush=True)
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
    parser.add_argument(
        "--include-standings",
        action="store_true",
        help=(
            "Also migrate contest_standings opponent lineups. "
            "Off by default so Neon Free Tier stays well under 512 MB."
        ),
    )
    args = parser.parse_args(argv)
    return migrate(Path(args.sqlite_path), include_standings=args.include_standings)


if __name__ == "__main__":
    raise SystemExit(main())
