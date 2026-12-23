"""Import historical DraftKings DKSalaries CSV files into salary_snapshots.

Local SQLite is written first. When DATABASE_URL is set, the same rows are
upserted to Postgres. A Postgres failure is logged with credentials redacted
and does not undo the local save.

    python scripts/import_salary_history.py
    python scripts/import_salary_history.py --folder ~/Downloads --pattern '*DKSalaries*.csv'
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
    salary_snapshot_exists,
)
from src.parser import DKCSVValidationError, parse_dk_csv  # noqa: E402
from src.salary_history import (  # noqa: E402
    persist_salary_snapshots_local_first,
    snapshot_rows_from_pool,
)

DEFAULT_FOLDER = Path.home() / "Downloads"
DEFAULT_PATTERN = "*DKSalaries*.csv"


def import_salary_history(
    folder: Path,
    pattern: str = DEFAULT_PATTERN,
    sqlite_path: Optional[Path] = None,
) -> dict[str, object]:
    """Scan ``folder`` and upsert matching DK salary files. Returns a summary."""
    db_path = Path(sqlite_path) if sqlite_path else DEFAULT_DB_PATH
    files = sorted(path for path in folder.glob(pattern) if path.is_file())
    scanned = 0
    imported = 0
    duplicates = 0
    invalid = 0
    rows_upserted = 0
    dates: list[str] = []
    seen_keys: set[str] = set()
    print(f"Scanning {len(files)} salary files...", flush=True)

    for path in files:
        scanned += 1
        if scanned == 1 or scanned == len(files) or scanned % 10 == 0:
            print(f"Importing salary file {scanned}/{len(files)}: {path.name}", flush=True)
        try:
            pool = parse_dk_csv(path)
            rows = snapshot_rows_from_pool(
                pool,
                source_name=path.name,
                include_features=False,
            )
        except (
            DKCSVValidationError,
            OSError,
            UnicodeError,
            ValueError,
            TypeError,
            KeyError,
        ) as exc:
            invalid += 1
            print(f"Skipping invalid salary file {path.name}: {exc}", file=sys.stderr, flush=True)
            continue
        except Exception as exc:  # noqa: BLE001 - one bad CSV must not stop the batch
            invalid += 1
            print(f"Skipping invalid salary file {path.name}: {exc}", file=sys.stderr, flush=True)
            continue
        if not rows:
            invalid += 1
            print(
                f"Skipping invalid salary file {path.name}: player pool is empty.",
                file=sys.stderr,
                flush=True,
            )
            continue
        slate_key = str(rows[0]["slate_key"])
        if slate_key in seen_keys or salary_snapshot_exists(slate_key, db_path):
            duplicates += 1
            seen_keys.add(slate_key)
            continue
        saved, postgres_error = persist_salary_snapshots_local_first(rows, db_path)
        if postgres_error:
            print(
                "Postgres write failed; local SQLite copy was kept. " + postgres_error,
                file=sys.stderr,
                flush=True,
            )
        seen_keys.add(slate_key)
        imported += 1
        rows_upserted += saved
        slate_date = rows[0].get("slate_date")
        if slate_date:
            dates.append(str(slate_date))

    date_range = "n/a"
    if dates:
        date_range = f"{min(dates)} .. {max(dates)}"
    summary = {
        "files_scanned": scanned,
        "files_imported": imported,
        "duplicates_skipped": duplicates,
        "invalid_skipped": invalid,
        "rows_upserted": rows_upserted,
        "date_range": date_range,
    }
    _print_summary(summary)
    return summary


def _print_summary(summary: dict[str, object]) -> None:
    print(f"Files scanned: {summary['files_scanned']}", flush=True)
    print(f"Files imported: {summary['files_imported']}", flush=True)
    print(f"Duplicates skipped: {summary['duplicates_skipped']}", flush=True)
    if int(summary["invalid_skipped"] or 0):
        print(f"Invalid files skipped: {summary['invalid_skipped']}", flush=True)
    print(f"Player-salary rows upserted: {summary['rows_upserted']}", flush=True)
    print(f"Date range covered: {summary['date_range']}", flush=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folder",
        default=str(DEFAULT_FOLDER),
        help="Folder of DKSalaries CSV files (default: ~/Downloads)",
    )
    parser.add_argument(
        "--pattern",
        default=DEFAULT_PATTERN,
        help="Glob for salary files (default: *DKSalaries*.csv)",
    )
    parser.add_argument(
        "--sqlite-path",
        default=str(DEFAULT_DB_PATH),
        help="Local SQLite archive (default: data/dfs_tracker.db)",
    )
    args = parser.parse_args(argv)
    folder = Path(args.folder).expanduser()
    if not folder.is_dir():
        print(f"Salary folder not found: {folder}", file=sys.stderr, flush=True)
        return 1
    import_salary_history(folder, args.pattern, Path(args.sqlite_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
