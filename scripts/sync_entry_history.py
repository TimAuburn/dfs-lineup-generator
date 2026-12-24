"""Import DraftKings personal entry history into SQLite and optional Postgres.

Local CSV import makes no network calls:

    python scripts/sync_entry_history.py --csv path/to/draftkings-contest-entry-history.csv

With no ``--csv``, the script downloads the logged-in entry history export.
Requires DK_COOKIE in .env. Paths are resolved from this file so Task
Scheduler does not depend on the working directory.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Callable, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.database import (  # noqa: E402
    DEFAULT_DB_PATH,
    persist_my_contest_entries_local_first,
    redact_secrets,
    resolve_database_url,
)
from src.entry_history import (  # noqa: E402
    EntryHistoryError,
    looks_like_entry_history_csv,
    looks_like_html,
    parse_entry_history,
    reconcile_entry_history,
)
from src.env_config import get_env_key, load_env  # noqa: E402

_HARVEST_SPEC = importlib.util.spec_from_file_location(
    "harvest_contests",
    ROOT / "scripts" / "harvest_contests.py",
)
harvest = importlib.util.module_from_spec(_HARVEST_SPEC)
assert _HARVEST_SPEC.loader is not None
_HARVEST_SPEC.loader.exec_module(harvest)

ENTRY_HISTORY_URL = "https://www.draftkings.com/entry/history/download"
USER_AGENT = harvest.USER_AGENT
DB_PATH = DEFAULT_DB_PATH

Downloader = Callable[[str], bytes]


def download_entry_history(cookie: str) -> bytes:
    """Download the personal entry history CSV. The cookie is sent and never logged."""
    request = Request(
        ENTRY_HISTORY_URL,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/csv,application/csv,*/*",
            "Cookie": harvest._cookie_value(cookie),
        },
    )
    opener = build_opener(harvest._DraftKingsRedirectHandler)
    with opener.open(request, timeout=60) as response:
        return response.read()


def load_entry_history_payload(
    *,
    csv_path: Optional[Path] = None,
    cookie: str = "",
    downloader: Optional[Downloader] = None,
) -> bytes:
    """Return CSV bytes from a local file or a DraftKings download."""
    if csv_path is not None:
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"Entry history CSV not found: {path}")
        return path.read_bytes()
    if not str(cookie or "").strip():
        raise EntryHistoryError("DK_COOKIE is missing.")
    fetch = downloader or download_entry_history
    payload = fetch(cookie)
    if harvest._is_login_page(payload) or looks_like_html(payload):
        raise EntryHistoryError("DraftKings login expired.")
    if not looks_like_entry_history_csv(payload):
        raise EntryHistoryError(
            "DraftKings returned an unexpected non-CSV entry history response."
        )
    return payload


def sync_entry_history(
    *,
    csv_path: Optional[Path] = None,
    cookie: str = "",
    db_path: Optional[Path] = None,
    include_postgres: bool = True,
    downloader: Optional[Downloader] = None,
) -> int:
    """Parse, reconcile, and upsert entry history. Returns 0 on success."""
    sqlite_path = Path(db_path) if db_path else DB_PATH
    try:
        payload = load_entry_history_payload(
            csv_path=csv_path,
            cookie=cookie,
            downloader=downloader,
        )
        rows = parse_entry_history(payload)
        check = reconcile_entry_history(rows, payload)
        if not check.ok:
            print(
                "Reconciliation failed: "
                f"entry_fee diff ${check.entry_fee_diff:.2f}, "
                f"winnings diff ${check.winnings_diff:.2f}, "
                f"winnings_ticket diff ${check.winnings_ticket_diff:.2f}.",
                file=sys.stderr,
            )
            return 1
        saved, postgres_error = persist_my_contest_entries_local_first(
            rows,
            sqlite_path,
            include_postgres=include_postgres,
        )
    except (
        EntryHistoryError,
        FileNotFoundError,
        HTTPError,
        URLError,
        TimeoutError,
        OSError,
        ValueError,
    ) as exc:
        print(redact_secrets(exc, cookie, resolve_database_url()), file=sys.stderr)
        return 1

    print(
        f"Parsed {len(rows)} rows. Upserted {saved['upserted']}. "
        f"Reconciliation $0.00 {'ok' if check.ok else 'failed'}."
    )
    if postgres_error:
        print(
            "Postgres write failed; local SQLite copy was kept. " + postgres_error,
            file=sys.stderr,
        )
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        dest="csv_path",
        help="Local DraftKings entry history CSV. Skips the network download.",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download entry history from DraftKings. Default when --csv is omitted.",
    )
    parser.add_argument(
        "--db-path",
        dest="db_path",
        default=str(DB_PATH),
        help="Local SQLite archive (default: data/dfs_tracker.db)",
    )
    parser.add_argument(
        "--no-postgres",
        action="store_true",
        help="Write SQLite only, even when DATABASE_URL is set.",
    )
    args = parser.parse_args(argv)
    load_env(ROOT / ".env")
    csv_path = Path(args.csv_path) if args.csv_path else None
    cookie = "" if csv_path is not None else (get_env_key("DK_COOKIE") or "")
    return sync_entry_history(
        csv_path=csv_path,
        cookie=cookie,
        db_path=Path(args.db_path),
        include_postgres=not args.no_postgres,
    )


if __name__ == "__main__":
    raise SystemExit(main())
