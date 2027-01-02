"""Import DraftKings personal entry history into SQLite and optional Postgres.

Local CSV import makes no network calls:

    python scripts/sync_entry_history.py --csv path/to/draftkings-contest-entry-history.csv

The reliable Windows flow after a browser download is:

    python scripts/sync_entry_history.py --latest-download

With no ``--csv`` or ``--latest-download``, the script downloads the logged-in
entry history export. Requires DK_COOKIE in .env. Paths are resolved from this
file so Task Scheduler does not depend on the working directory.

``--fetch`` uses ``--url``, then ``DK_ENTRY_HISTORY_URL``, then the default
DraftKings path. The previous default
``https://www.draftkings.com/entry/history/download`` returns HTTP 404.
``https://www.draftkings.com/mycontests/historycsv`` currently login-gates
unauthenticated requests with an HTML signup page. Cookie-authenticated CSV
download from that path was not verified here. If ``--fetch`` fails, download
the CSV in a browser and use ``--latest-download``.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path
from typing import Callable, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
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

# Confirmed HTTP 404 as of 2027-01-02. Kept so error text can name the old path.
LEGACY_ENTRY_HISTORY_URL = "https://www.draftkings.com/entry/history/download"
# Path exists and login-gates without a session. CSV download with DK_COOKIE
# was not verified from this environment.
DEFAULT_ENTRY_HISTORY_URL = "https://www.draftkings.com/mycontests/historycsv"
ENTRY_HISTORY_URL = DEFAULT_ENTRY_HISTORY_URL
ENTRY_HISTORY_URL_ENV = "DK_ENTRY_HISTORY_URL"
DOWNLOAD_GLOB = "draftkings-contest-entry-history*.csv"
USER_AGENT = harvest.USER_AGENT
DB_PATH = DEFAULT_DB_PATH
LATEST_DOWNLOAD_HINT = (
    "download the file from DraftKings My Contests → History → "
    "Download Entry History, then run "
    "python scripts/sync_entry_history.py --latest-download"
)

Downloader = Callable[..., bytes]

_SECRET_QUERY_MARKERS = (
    "token",
    "cookie",
    "auth",
    "session",
    "password",
    "secret",
    "key",
    "sig",
    "signature",
    "credential",
)


def default_downloads_dir() -> Path:
    """Browser download folder: Windows USERPROFILE\\Downloads, else ~/Downloads."""
    if os.name == "nt":
        profile = str(os.environ.get("USERPROFILE") or "").strip()
        if profile:
            return Path(profile) / "Downloads"
    return Path.home() / "Downloads"


def resolve_entry_history_url(cli_url: Optional[str] = None) -> str:
    """``--url``, then ``DK_ENTRY_HISTORY_URL``, then the default DraftKings path."""
    for candidate in (cli_url, get_env_key(ENTRY_HISTORY_URL_ENV), DEFAULT_ENTRY_HISTORY_URL):
        text = str(candidate or "").strip()
        if text:
            return text
    return DEFAULT_ENTRY_HISTORY_URL


def redact_url(url: object) -> str:
    """Return a URL safe to print. Query tokens, userinfo, and fragments are stripped."""
    text = str(url or "").strip()
    if not text:
        return ""
    try:
        parsed = urlsplit(text)
    except ValueError:
        return "[redacted URL]"
    host = parsed.hostname or ""
    if parsed.port:
        host = f"{host}:{parsed.port}"
    query_pairs = []
    for key, value in parse_qsl(parsed.query, keep_blank_values=True):
        lowered = key.casefold()
        if any(marker in lowered for marker in _SECRET_QUERY_MARKERS):
            query_pairs.append((key, "[redacted]"))
        else:
            query_pairs.append((key, value))
    return urlunsplit((parsed.scheme, host, parsed.path, urlencode(query_pairs), ""))


def format_fetch_error(
    *,
    url: str,
    status: Optional[int] = None,
    content_type: str = "",
    reason: str = "",
    cookie: str = "",
    requested_url: str = "",
) -> str:
    """Plain-English --fetch failure. Never includes cookies or raw secrets."""
    safe_url = redact_url(url) or "[unknown URL]"
    lines = ["DraftKings entry history download failed.", f"URL: {safe_url}"]
    requested = redact_url(requested_url)
    if requested and requested != safe_url:
        lines.append(f"Requested URL: {requested}")
    if status is not None:
        lines.append(f"HTTP status: {status}")
    if content_type:
        lines.append(f"Content type: {content_type.split(';', 1)[0].strip()}")
    if reason:
        lines.append(reason)
    if status == 404:
        lines.append(
            "The entry history CSV endpoint was not found or has moved. "
            f"Set {ENTRY_HISTORY_URL_ENV} or pass --url if you have a current "
            f"CSV link. Otherwise, {LATEST_DOWNLOAD_HINT}."
        )
    elif status in {401, 403}:
        lines.append(
            "DraftKings rejected the logged-in download. Refresh DK_COOKIE "
            f"from a current browser session, or {LATEST_DOWNLOAD_HINT}."
        )
    elif "html" in content_type.casefold() or "login" in reason.casefold() or "html" in reason.casefold():
        lines.append(
            "DraftKings returned an HTML login or block page instead of a CSV. "
            f"Refresh DK_COOKIE, or {LATEST_DOWNLOAD_HINT}."
        )
    else:
        lines.append(
            f"Set {ENTRY_HISTORY_URL_ENV} if the CSV endpoint changed, or "
            f"{LATEST_DOWNLOAD_HINT}."
        )
    message = "\n".join(lines)
    return redact_secrets(message, cookie, resolve_database_url())


def download_entry_history(cookie: str, url: Optional[str] = None) -> bytes:
    """Download the personal entry history CSV. The cookie is sent and never logged."""
    target = resolve_entry_history_url(url)
    request = Request(
        target,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/csv,application/csv,*/*",
            "Cookie": harvest._cookie_value(cookie),
        },
    )
    opener = build_opener(harvest._DraftKingsRedirectHandler)
    try:
        with opener.open(request, timeout=60) as response:
            payload = response.read()
            status = int(getattr(response, "status", 200) or 200)
            content_type = str(response.headers.get("Content-Type") or "")
            final_url = str(getattr(response, "geturl", lambda: target)() or target)
    except HTTPError as exc:
        body = b""
        try:
            body = exc.read() or b""
        except Exception:  # noqa: BLE001 - error reporting must not hide the status
            body = b""
        content_type = ""
        if exc.headers is not None:
            content_type = str(exc.headers.get("Content-Type") or "")
        reason = "DraftKings returned an HTML error page." if looks_like_html(body) else str(exc.reason or "")
        raise EntryHistoryError(
            format_fetch_error(
                url=str(exc.geturl() or target),
                status=int(exc.code),
                content_type=content_type,
                reason=reason,
                cookie=cookie,
                requested_url=target,
            )
        ) from None
    except URLError as exc:
        raise EntryHistoryError(
            format_fetch_error(
                url=target,
                reason=f"Network error: {exc.reason}",
                cookie=cookie,
            )
        ) from None

    if status >= 400:
        raise EntryHistoryError(
            format_fetch_error(
                url=final_url,
                status=status,
                content_type=content_type,
                cookie=cookie,
                requested_url=target,
            )
        )
    if harvest._is_login_page(payload) or looks_like_html(payload) or "html" in content_type.casefold():
        login = harvest._is_login_page(payload) or looks_like_html(payload)
        reason = (
            "DraftKings login expired."
            if login
            else "DraftKings returned an unexpected HTML response instead of a CSV."
        )
        raise EntryHistoryError(
            format_fetch_error(
                url=final_url,
                status=status,
                content_type=content_type or "text/html",
                reason=reason,
                cookie=cookie,
                requested_url=target,
            )
        )
    if not looks_like_entry_history_csv(payload):
        raise EntryHistoryError(
            format_fetch_error(
                url=final_url,
                status=status,
                content_type=content_type or "unknown",
                reason="DraftKings returned an unexpected non-CSV entry history response.",
                cookie=cookie,
                requested_url=target,
            )
        )
    return payload


def find_latest_entry_history_download(downloads_dir: Optional[Path] = None) -> Path:
    """Newest ``draftkings-contest-entry-history*.csv`` in the downloads folder."""
    directory = Path(downloads_dir) if downloads_dir is not None else default_downloads_dir()
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Downloads folder not found: {directory}. "
            f"Please {LATEST_DOWNLOAD_HINT}."
        )
    matches = [path for path in directory.glob(DOWNLOAD_GLOB) if path.is_file()]
    if not matches:
        raise FileNotFoundError(
            f"No DraftKings entry history CSV matching {DOWNLOAD_GLOB} in {directory}. "
            f"Please {LATEST_DOWNLOAD_HINT}."
        )
    latest = max(matches, key=lambda path: (path.stat().st_mtime, path.name))
    payload = latest.read_bytes()
    if looks_like_html(payload) or not looks_like_entry_history_csv(payload):
        raise EntryHistoryError(
            f"{latest.name} is not a DraftKings entry history CSV. "
            "Download Entry History again from My Contests → History, then rerun --latest-download."
        )
    return latest


def load_entry_history_payload(
    *,
    csv_path: Optional[Path] = None,
    cookie: str = "",
    downloader: Optional[Downloader] = None,
    url: Optional[str] = None,
) -> bytes:
    """Return CSV bytes from a local file or a DraftKings download."""
    target = resolve_entry_history_url(url)
    if csv_path is not None:
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"Entry history CSV not found: {path}")
        payload = path.read_bytes()
        if looks_like_html(payload) or not looks_like_entry_history_csv(payload):
            raise EntryHistoryError(
                f"{path.name} is not a DraftKings entry history CSV."
            )
        return payload
    if not str(cookie or "").strip():
        raise EntryHistoryError("DK_COOKIE is missing.")
    fetch = downloader or download_entry_history
    try:
        payload = fetch(cookie, target)
    except TypeError:
        payload = fetch(cookie)
    except HTTPError as exc:
        raise EntryHistoryError(
            format_fetch_error(
                url=str(getattr(exc, "filename", None) or target),
                status=int(exc.code),
                reason=str(exc.reason or ""),
                cookie=cookie,
            )
        ) from None
    if harvest._is_login_page(payload) or looks_like_html(payload):
        raise EntryHistoryError(
            format_fetch_error(
                url=target,
                status=200,
                content_type="text/html",
                reason="DraftKings login expired.",
                cookie=cookie,
            )
        )
    if not looks_like_entry_history_csv(payload):
        raise EntryHistoryError(
            format_fetch_error(
                url=target,
                content_type="unknown",
                reason="DraftKings returned an unexpected non-CSV entry history response.",
                cookie=cookie,
            )
        )
    return payload


def sync_entry_history(
    *,
    csv_path: Optional[Path] = None,
    cookie: str = "",
    db_path: Optional[Path] = None,
    include_postgres: bool = True,
    downloader: Optional[Downloader] = None,
    url: Optional[str] = None,
) -> int:
    """Parse, reconcile, and upsert entry history. Returns 0 on success."""
    sqlite_path = Path(db_path) if db_path else DB_PATH
    cookie_text = str(cookie or "")
    try:
        payload = load_entry_history_payload(
            csv_path=csv_path,
            cookie=cookie_text,
            downloader=downloader,
            url=url,
        )
        rows = parse_entry_history(payload)
        check = reconcile_entry_history(rows, payload)
        if not check.ok:
            print(
                "Reconciliation failed: "
                f"entry_fee diff ${check.entry_fee_diff:.2f}, "
                f"winnings diff ${check.winnings_diff:.2f}, "
                f"winnings_ticket diff ${check.winnings_ticket_diff:.2f}, "
                f"net_profit diff ${check.net_profit_diff:.2f}.",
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
        print(
            redact_secrets(exc, cookie_text, resolve_database_url(), harvest._cookie_value(cookie_text)),
            file=sys.stderr,
        )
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
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--csv",
        dest="csv_path",
        help="Local DraftKings entry history CSV. Skips the network download.",
    )
    source.add_argument(
        "--fetch",
        action="store_true",
        help="Download entry history from DraftKings. Default when --csv and --latest-download are omitted.",
    )
    source.add_argument(
        "--latest-download",
        action="store_true",
        help=(
            "Import the newest draftkings-contest-entry-history*.csv from "
            "the downloads folder. Skips the network download."
        ),
    )
    parser.add_argument(
        "--downloads-dir",
        dest="downloads_dir",
        help="Folder scanned by --latest-download (default: ~/Downloads or Windows USERPROFILE\\Downloads).",
    )
    parser.add_argument(
        "--url",
        dest="url",
        help=f"Override the DraftKings CSV URL. Also reads {ENTRY_HISTORY_URL_ENV}.",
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
    if args.latest_download:
        try:
            csv_path = find_latest_entry_history_download(
                Path(args.downloads_dir) if args.downloads_dir else None
            )
        except (EntryHistoryError, FileNotFoundError, OSError) as exc:
            print(redact_secrets(exc, resolve_database_url()), file=sys.stderr)
            return 1
        print(f"Using latest download: {csv_path}")
    cookie = "" if csv_path is not None else (get_env_key("DK_COOKIE") or "")
    url = None if csv_path is not None else resolve_entry_history_url(args.url)
    return sync_entry_history(
        csv_path=csv_path,
        cookie=cookie,
        db_path=Path(args.db_path),
        include_postgres=not args.no_postgres,
        url=url,
    )


if __name__ == "__main__":
    raise SystemExit(main())
