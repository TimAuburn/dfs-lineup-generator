"""DraftKings entry history parsing, classification, upsert, and sync."""

from __future__ import annotations

import importlib.util
import io
import os
import sqlite3
from email.message import Message
from pathlib import Path
from urllib.error import HTTPError

from src.database import (
    _MY_CONTEST_ENTRY_UPSERT_SQL,
    connect,
    persist_my_contest_entries_local_first,
    save_my_contest_entries,
)
from src.entry_history import (
    classify_contest_tier,
    classify_slate_type,
    parse_entry_history,
    reconcile_entry_history,
    summarize_entry_history,
)

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "sync_entry_history",
    ROOT / "scripts" / "sync_entry_history.py",
)
sync = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(sync)

STANDARD_CSV = """\
Entry_Key,Sport,Game_Type,Entry,Contest_Key,Contest_Date_EST,Place,Points,Winnings_Non_Ticket,Winnings_Ticket,Contest_Entries,Entry_Fee,Prize_Pool,Places_Paid
1001,NFL,Classic,NFL $15K mini-MAX,2001,2026-10-18 13:00:00,12,145.2,$25.00,$0.00,1189,$3.00,$15000,250
1002,NFL,Showdown Captain Mode,NFL Showdown $5 Double Up,2002,10/18/2026 04:25:00 PM,1,98.4,"$1,000.50",$0.00,80,$5.00,$400,35
1003,NFL,Classic,NFL $1M Millionaire Maker,2003,2026-10-19,1500,120.0,$0.00,$0.00,150000,$20.00,"$1,000,000",30000
1004,NFL,Classic,NFL $3 Ticket Winner,2004,2026-10-19,40,110.0,$0.00,$10.00,500,Ticket,$5000,100
1005,NFL,Classic,NFL $2 50/50,2005,2026-10-20,8,130.1,$4.00,$0.00,20,$2.00,$36,10
1006,NFL,Tiers,NFL Cancelled Contest,2006,2026-10-20,Refunded,0,$0.00,$0.00,10,$1.00,$0,0
"""

VARIANT_CSV = """\
entry key,Sport,Game Type,Contest Name,Contest Key,Contest Date EST,Finish,Points,Winnings Non Ticket,Winnings Ticket,Contest Entries,Entry Fee,Prize Pool,Places Paid
3001,NFL,Classic,NFL Head-to-Head,4001,2026-11-01,2,88.0,$0.00,,2,$1.00,$1.80,1
"""

BOM_CSV = "\ufeff" + STANDARD_CSV

REAL_EXPORT_CSV = """\
"Sport","Game_Type","Entry_Key","Entry","Contest_Key","Contest_Date_EST","Place","Points","Winnings_Non_Ticket","Winnings_Ticket","Contest_Entries","Entry_Fee","Prize_Pool","Places_Paid"
"NFL","Classic","1001","NFL $15K mini-MAX","2001","2026-12-31 20:15:00","12","153.4","$25.00","$0.00","1189","$10.00","$15,000.00","250"
"NFL","Showdown Captain Mode","1002","NFL Showdown $5 Double Up","2002","2026-12-31 20:15:00","1","146.95","$1,200,000.00","$0.00","80","$5.00","$400.00","35"
"NFL","In-Game Showdown (H2)","1003","NFL In-Game Showdown","2003","2026-12-31 20:15:00","8","72.08","$0.00","$0.00","50","$3.00","$100.00","10"
"NFL","Classic","1004","NFL $1M Millionaire Maker","2004","2026-12-31 20:15:00","1500","65","$0.00","$0.00","150000","$20.00","$1,000,000.00","30000"
"NFL","Classic","1005","NFL Zero Points","2005","2026-12-31 20:15:00","99","0","$0.00","$9.65","500","$1.00","$500.00","100"
"""


def _write_csv(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _sqlite_rows(db_path: Path) -> list[sqlite3.Row]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return list(conn.execute("SELECT * FROM my_contest_entries ORDER BY entry_key"))
    finally:
        conn.close()


def test_parse_standard_csv_strips_money_and_classifies_rows():
    rows = parse_entry_history(STANDARD_CSV)
    assert [row["entry_key"] for row in rows] == [
        "1001",
        "1002",
        "1003",
        "1004",
        "1005",
        "1006",
    ]
    mini = rows[0]
    assert mini["contest_id"] == "2001"
    assert mini["contest_name"] == "NFL $15K mini-MAX"
    assert mini["sport"] == "NFL"
    assert mini["slate_type"] == "Classic"
    assert mini["contest_tier"] == "Small/Mid GPP"
    assert mini["entry_date"] == "2026-10-18T13:00:00"
    assert mini["entry_fee"] == 3.0
    assert mini["winnings"] == 25.0
    assert mini["winnings_ticket"] == 0.0
    assert mini["entry_rank"] == 12
    assert mini["field_size"] == 1189
    assert mini["places_paid"] == 250
    assert mini["points"] == 145.2
    assert mini["is_ticket"] is False
    assert mini["is_refunded"] is False

    double_up = rows[1]
    assert double_up["slate_type"] == "Showdown"
    assert double_up["contest_tier"] == "Cash"
    assert double_up["entry_date"] == "2026-10-18T16:25:00"
    assert double_up["winnings"] == 1000.50
    assert double_up["entry_fee"] == 5.0

    millionaire = rows[2]
    assert millionaire["contest_tier"] == "Large GPP"
    assert millionaire["entry_fee"] == 20.0
    assert millionaire["field_size"] == 150000

    ticket = rows[3]
    assert ticket["is_ticket"] is True
    assert ticket["entry_fee"] == 0.0
    assert ticket["winnings_ticket"] == 10.0
    assert ticket["winnings"] == 0.0

    fifty = rows[4]
    assert fifty["contest_tier"] == "Cash"

    refunded = rows[5]
    assert refunded["is_refunded"] is True
    assert refunded["slate_type"] == "Other"
    assert refunded["contest_tier"] == "Small/Mid GPP"


def test_header_variants_bom_and_missing_optional_fields():
    variant = parse_entry_history(VARIANT_CSV)
    assert len(variant) == 1
    row = variant[0]
    assert row["entry_key"] == "3001"
    assert row["contest_name"] == "NFL Head-to-Head"
    assert row["contest_tier"] == "Cash"
    assert row["winnings_ticket"] == 0.0
    assert row["entry_date"] == "2026-11-01"

    bom_rows = parse_entry_history(BOM_CSV)
    assert bom_rows[0]["entry_key"] == "1001"

    sparse = """\
Entry_Key,Contest_Key,Entry_Fee,Winnings_Non_Ticket
9001,8001,$1.50,$0.00
"""
    sparse_rows = parse_entry_history(sparse)
    assert sparse_rows[0]["entry_key"] == "9001"
    assert sparse_rows[0]["contest_id"] == "8001"
    assert sparse_rows[0]["entry_fee"] == 1.5
    assert sparse_rows[0]["winnings"] == 0.0
    assert sparse_rows[0]["field_size"] is None
    assert sparse_rows[0]["contest_tier"] == "Other"
    assert sparse_rows[0]["points"] is None


def test_cash_entry_that_won_a_ticket_is_not_flagged_as_ticket_entry():
    csv_text = """\
Entry_Key,Sport,Game_Type,Entry,Contest_Key,Contest_Date_EST,Place,Points,Winnings_Non_Ticket,Winnings_Ticket,Contest_Entries,Entry_Fee,Prize_Pool,Places_Paid
5001,NFL,Classic,NFL Satellite Qualifier,6001,2026-10-21,3,160.0,$0.00,$25.00,100,$5.00,$0,10
"""
    row = parse_entry_history(csv_text)[0]
    assert row["is_ticket"] is False
    assert row["entry_fee"] == 5.0
    assert row["winnings"] == 0.0
    assert row["winnings_ticket"] == 25.0
    assert row["contest_tier"] == "Other"


def test_slate_type_and_contest_tier_classification():
    assert classify_slate_type("Classic") == "Classic"
    assert classify_slate_type("Showdown Captain Mode") == "Showdown"
    assert classify_slate_type("Showdown") == "Showdown"
    assert classify_slate_type("In-Game Showdown (H2)") == "Showdown"
    assert classify_slate_type("In-Game Showdown") == "Showdown"
    assert classify_slate_type("Tiers") == "Other"
    assert classify_slate_type("", "NFL Classic Main") == "Classic"

    assert classify_contest_tier("NFL H2H $10") == "Cash"
    assert classify_contest_tier("NFL Head-to-Head") == "Cash"
    assert classify_contest_tier("NFL 50-50 $2") == "Cash"
    assert classify_contest_tier("NFL 50/50") == "Cash"
    assert classify_contest_tier("NFL Double Up") == "Cash"
    assert classify_contest_tier("NFL 3x Multiplier") == "Cash"
    assert classify_contest_tier("NFL $15K mini-MAX", field_size=1189) == "Small/Mid GPP"
    assert classify_contest_tier("NFL $1M Millionaire", field_size=5000) == "Large GPP"
    assert classify_contest_tier("NFL Mystery", field_size=0) == "Other"
    assert classify_contest_tier("NFL Mystery") == "Other"
    assert classify_contest_tier("NFL $5 Satellite", field_size=200) == "Other"
    assert classify_contest_tier("NFL Field", field_size=2, places_paid=1) == "Cash"
    assert (
        classify_contest_tier("NFL Even Split", field_size=100, places_paid=50) == "Cash"
    )


def test_reconciliation_matches_raw_csv_to_the_cent_and_detects_mismatch():
    rows = parse_entry_history(STANDARD_CSV)
    matched = reconcile_entry_history(rows, STANDARD_CSV)
    assert matched.ok is True
    assert matched.entry_fee_diff == 0.0
    assert matched.winnings_diff == 0.0
    assert matched.winnings_ticket_diff == 0.0
    assert matched.parsed_entry_fee == 31.0
    assert matched.parsed_winnings == 1029.50
    assert matched.parsed_winnings_ticket == 10.0
    assert matched.net_profit_diff == 0.0
    assert matched.roi_diff == 0.0
    assert matched.parsed_net_profit == 1008.50
    totals = summarize_entry_history(rows)
    assert totals.net_profit == 1008.50
    assert totals.roi == 1008.50 / 31.0

    broken = [dict(row) for row in rows]
    broken[0]["winnings"] = 26.0
    mismatch = reconcile_entry_history(broken, STANDARD_CSV)
    assert mismatch.ok is False
    assert mismatch.winnings_diff == 1.0


def test_overlapping_imports_upsert_without_double_counting(tmp_path):
    db_path = tmp_path / "dfs.db"
    first = parse_entry_history(STANDARD_CSV, imported_at="2026-10-21T00:00:00Z")
    summary = save_my_contest_entries(first, db_path)
    assert summary["processed"] == 6
    assert summary["upserted"] == 6
    assert summary["inserted"] == 6
    assert summary["updated"] == 0
    assert len(_sqlite_rows(db_path)) == 6

    updated_csv = STANDARD_CSV.replace("$25.00,$0.00,1189,$3.00", "$40.00,$0.00,1189,$3.00")
    second = parse_entry_history(updated_csv, imported_at="2026-10-22T00:00:00Z")
    again = save_my_contest_entries(second, db_path)
    assert again["upserted"] == 6
    assert again["inserted"] == 0
    assert again["updated"] == 6
    stored = _sqlite_rows(db_path)
    assert len(stored) == 6
    mini = next(row for row in stored if row["entry_key"] == "1001")
    assert float(mini["winnings"]) == 40.0
    assert mini["imported_at"] == "2026-10-22T00:00:00Z"
    ticket = next(row for row in stored if row["entry_key"] == "1004")
    assert int(ticket["is_ticket"]) == 1
    refunded = next(row for row in stored if row["entry_key"] == "1006")
    assert int(refunded["is_refunded"]) == 1


def test_postgres_upsert_sql_updates_on_entry_key_conflict():
    sql = " ".join(_MY_CONTEST_ENTRY_UPSERT_SQL.split())
    assert "INSERT INTO my_contest_entries" in sql
    assert "ON CONFLICT (entry_key) DO UPDATE SET" in sql
    assert "winnings = excluded.winnings" in sql
    assert "is_ticket = excluded.is_ticket" in sql
    assert "is_refunded = excluded.is_refunded" in sql


def test_mock_postgres_schema_and_upsert_use_boolean_and_conflict(monkeypatch):
    from tests.test_postgres_archive import _FakeConnection, _joined_sql

    fake = _FakeConnection()

    def fake_connect(url, row_factory=None):
        fake.seen_url = url
        fake.row_factory = row_factory
        return fake

    monkeypatch.setenv(
        "DATABASE_URL",
        "postgres://mock_user:mock-pass@ep-demo.neon.tech/dfs",
    )
    monkeypatch.setattr(
        "src.database.resolve_database_url",
        lambda: "postgresql://mock_user:mock-pass@ep-demo.neon.tech/dfs?sslmode=require",
    )
    monkeypatch.setattr("psycopg.connect", fake_connect)

    conn = connect()
    try:
        sql = _joined_sql(fake).lower()
        assert "create table if not exists my_contest_entries" in sql
        assert "is_ticket boolean default false" in sql
        assert "is_refunded boolean default false" in sql
        assert "entry_fee double precision" in sql
    finally:
        conn.close()

    rows = parse_entry_history(STANDARD_CSV, imported_at="2026-10-21T00:00:00Z")
    save_my_contest_entries(rows)
    executed = "\n".join(sql for sql, _params in fake.statements).lower()
    assert "insert into my_contest_entries" in executed
    assert "on conflict (entry_key) do update set" in executed
    insert_params = [
        params
        for sql, params in fake.statements
        if "insert into my_contest_entries" in " ".join(sql.lower().split())
    ]
    assert insert_params
    first_batch = insert_params[0]
    ticket_row = next(item for item in first_batch if item[0] == "1004")
    assert ticket_row[10] is True
    cash_row = next(item for item in first_batch if item[0] == "1001")
    assert cash_row[10] is False
    assert "mock-pass" not in executed


def test_sqlite_schema_creates_my_contest_entries(tmp_path):
    db_path = tmp_path / "dfs.db"
    conn = connect(db_path)
    try:
        columns = [
            str(row[1]) for row in conn.execute("PRAGMA table_info(my_contest_entries)")
        ]
    finally:
        conn.close()
    assert columns == [
        "entry_key",
        "contest_id",
        "contest_name",
        "sport",
        "slate_type",
        "contest_tier",
        "entry_date",
        "entry_fee",
        "winnings",
        "winnings_ticket",
        "is_ticket",
        "is_refunded",
        "entry_rank",
        "field_size",
        "places_paid",
        "points",
        "raw_source",
        "imported_at",
    ]


def test_csv_cli_import_writes_sqlite_without_network(tmp_path, capsys, monkeypatch):
    csv_path = _write_csv(tmp_path / "history.csv", STANDARD_CSV)
    db_path = tmp_path / "dfs.db"

    def boom(*_args, **_kwargs):
        raise AssertionError("CSV import must not download from DraftKings")

    monkeypatch.setattr(sync, "download_entry_history", boom)
    code = sync.main(
        ["--csv", str(csv_path), "--db-path", str(db_path), "--no-postgres"]
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "Parsed 6 rows. Upserted 6. Reconciliation $0.00 ok." in captured.out
    assert "DK_COOKIE" not in captured.out
    assert "DK_COOKIE" not in captured.err
    assert len(_sqlite_rows(db_path)) == 6


def test_login_page_and_html_fetch_fail_cleanly(tmp_path, capsys):
    db_path = tmp_path / "dfs.db"
    login = b"<!doctype html><html><title>Sign Up</title>"
    code = sync.sync_entry_history(
        cookie="session=abc",
        db_path=db_path,
        include_postgres=False,
        downloader=lambda _cookie: login,
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "DraftKings login expired." in captured.err
    assert "session=abc" not in captured.err
    assert "session=abc" not in captured.out

    html = b"<html><body>unexpected</body></html>"
    code = sync.sync_entry_history(
        cookie="session=abc",
        db_path=db_path,
        include_postgres=False,
        downloader=lambda _cookie: html,
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "DraftKings login expired." in captured.err or "non-CSV" in captured.err


def test_missing_cookie_exits_without_printing_secrets(tmp_path, capsys):
    code = sync.sync_entry_history(
        cookie="",
        db_path=tmp_path / "dfs.db",
        include_postgres=False,
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "DK_COOKIE is missing." in captured.err


def test_non_csv_payload_is_rejected(tmp_path, capsys):
    code = sync.sync_entry_history(
        cookie="session=abc",
        db_path=tmp_path / "dfs.db",
        include_postgres=False,
        downloader=lambda _cookie: b'{"error":"nope"}',
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "unexpected non-CSV" in captured.err


def test_dual_write_keeps_sqlite_when_postgres_fails(tmp_path, monkeypatch):
    secret = "postgresql://dual_user:dual-secret@ep-demo.neon.tech/dfs?sslmode=require"
    monkeypatch.setattr("src.database.resolve_database_url", lambda: secret)

    def fail(_rows, db_path=None):
        if db_path is None:
            raise RuntimeError(f"could not connect to {secret}")
        return save_my_contest_entries(_rows, db_path)

    monkeypatch.setattr("src.database.save_my_contest_entries", fail)
    rows = parse_entry_history(STANDARD_CSV)
    db_path = tmp_path / "dfs.db"
    saved, error = persist_my_contest_entries_local_first(rows, db_path)
    assert saved["upserted"] == 6
    assert error is not None
    assert "dual-secret" not in error
    assert secret not in error
    assert len(_sqlite_rows(db_path)) == 6


def test_real_export_shape_quoted_headers_showdown_variants_and_money():
    payload = "\ufeff" + REAL_EXPORT_CSV
    rows = parse_entry_history(payload)
    assert [row["entry_key"] for row in rows] == ["1001", "1002", "1003", "1004", "1005"]
    classic = rows[0]
    assert classic["slate_type"] == "Classic"
    assert classic["entry_fee"] == 10.0
    assert classic["winnings"] == 25.0
    assert classic["winnings_ticket"] == 0.0
    assert classic["points"] == 153.4
    assert classic["entry_date"] == "2026-12-31T20:15:00"

    showdown = rows[1]
    assert showdown["slate_type"] == "Showdown"
    assert showdown["contest_tier"] == "Cash"
    assert showdown["winnings"] == 1200000.0
    assert showdown["points"] == 146.95

    ingame = rows[2]
    assert ingame["game_type"] == "In-Game Showdown (H2)"
    assert ingame["slate_type"] == "Showdown"
    assert ingame["contest_tier"] == "Small/Mid GPP"
    assert ingame["winnings"] == 0.0
    assert ingame["winnings_ticket"] == 0.0
    assert ingame["points"] == 72.08

    millionaire = rows[3]
    assert millionaire["points"] == 65.0
    assert millionaire["contest_tier"] == "Large GPP"
    zero = rows[4]
    assert zero["points"] == 0.0
    assert zero["winnings_ticket"] == 9.65

    check = reconcile_entry_history(rows, payload)
    assert check.ok is True
    assert check.entry_fee_diff == 0.0
    assert check.winnings_diff == 0.0
    assert check.winnings_ticket_diff == 0.0
    assert check.net_profit_diff == 0.0
    assert check.parsed_entry_fee == 39.0
    assert check.parsed_winnings == 1200025.0
    assert check.parsed_winnings_ticket == 9.65
    assert check.parsed_net_profit == 1199995.65


def test_redact_url_strips_userinfo_and_query_tokens():
    redacted = sync.redact_url(
        "https://user:secret@www.draftkings.com/mycontests/historycsv"
        "?token=super-secret-token&contest=1&session=abc"
    )
    assert redacted == (
        "https://www.draftkings.com/mycontests/historycsv"
        "?token=%5Bredacted%5D&contest=1&session=%5Bredacted%5D"
    )
    assert "super-secret-token" not in redacted
    assert "user:secret" not in redacted
    assert "abc" not in redacted


def test_entry_history_url_cli_overrides_env(monkeypatch, tmp_path):
    seen: dict[str, str] = {}

    def fake_download(cookie, url=None):
        seen["cookie"] = cookie
        seen["url"] = url or ""
        return REAL_EXPORT_CSV.encode("utf-8")

    monkeypatch.setenv("DK_COOKIE", "session=secret-cookie")
    monkeypatch.setenv(
        "DK_ENTRY_HISTORY_URL",
        "https://example.test/from-env.csv?token=env-token",
    )
    monkeypatch.setattr(sync, "download_entry_history", fake_download)
    code = sync.main(
        [
            "--fetch",
            "--url",
            "https://example.test/from-cli.csv?token=cli-token",
            "--db-path",
            str(tmp_path / "dfs.db"),
            "--no-postgres",
        ]
    )
    assert code == 0
    assert seen["url"] == "https://example.test/from-cli.csv?token=cli-token"
    assert seen["cookie"] == "session=secret-cookie"


def test_entry_history_url_env_override(monkeypatch, tmp_path):
    seen: dict[str, str] = {}

    def fake_download(cookie, url=None):
        seen["url"] = url or ""
        return STANDARD_CSV.encode("utf-8")

    monkeypatch.setenv("DK_COOKIE", "session=secret-cookie")
    monkeypatch.setenv(
        "DK_ENTRY_HISTORY_URL",
        "https://example.test/from-env.csv?token=env-token",
    )
    monkeypatch.setattr(sync, "download_entry_history", fake_download)
    code = sync.main(
        ["--fetch", "--db-path", str(tmp_path / "dfs.db"), "--no-postgres"]
    )
    assert code == 0
    assert seen["url"] == "https://example.test/from-env.csv?token=env-token"


class _FakeResponse:
    def __init__(self, payload: bytes, *, status: int = 200, content_type: str = "text/csv", url: str = ""):
        self._payload = payload
        self.status = status
        self.headers = {"Content-Type": content_type}
        self._url = url

    def read(self):
        return self._payload

    def geturl(self):
        return self._url

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class _FakeOpener:
    def __init__(self, result):
        self.result = result
        self.request = None

    def open(self, request, timeout=60):
        self.request = request
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _http_error(url: str, status: int, body: bytes = b"<!DOCTYPE html>") -> HTTPError:
    headers = Message()
    headers["Content-Type"] = "text/html; charset=utf-8"
    return HTTPError(url, status, "error", headers, io.BytesIO(body))


def test_fetch_http_errors_are_actionable_and_redact_secrets(monkeypatch, tmp_path, capsys):
    cookie = "session=super-secret-cookie"
    url = "https://www.draftkings.com/mycontests/historycsv?token=query-secret-token"
    db_path = tmp_path / "dfs.db"

    for status in (404, 401, 403):
        opener = _FakeOpener(_http_error(url, status))
        monkeypatch.setattr(sync, "build_opener", lambda *_args, **_kwargs: opener)
        code = sync.sync_entry_history(
            cookie=cookie,
            db_path=db_path,
            include_postgres=False,
            url=url,
        )
        assert code == 1
        captured = capsys.readouterr()
        err = captured.err
        assert f"HTTP status: {status}" in err
        assert "https://www.draftkings.com/mycontests/historycsv" in err
        assert "query-secret-token" not in err
        assert "super-secret-cookie" not in err
        assert "DK_COOKIE" not in err or "Refresh DK_COOKIE" in err
        assert cookie not in err
        assert cookie not in captured.out
        if status == 404:
            assert "DK_ENTRY_HISTORY_URL" in err
            assert "--latest-download" in err
        else:
            assert "Refresh DK_COOKIE" in err
            assert "--latest-download" in err


def test_fetch_html_login_page_is_not_parsed_as_csv(monkeypatch, tmp_path, capsys):
    cookie = "session=super-secret-cookie"
    url = "https://www.draftkings.com/mycontests/historycsv?token=query-secret-token"
    html = b"<!doctype html><html><title>Sign Up | DraftKings</title></html>"
    opener = _FakeOpener(
        _FakeResponse(html, status=200, content_type="text/html; charset=utf-8", url=url)
    )
    monkeypatch.setattr(sync, "build_opener", lambda *_args, **_kwargs: opener)
    code = sync.sync_entry_history(
        cookie=cookie,
        db_path=tmp_path / "dfs.db",
        include_postgres=False,
        url=url,
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "HTML" in captured.err
    assert "DraftKings login expired." in captured.err
    assert "--latest-download" in captured.err
    assert "query-secret-token" not in captured.err
    assert cookie not in captured.err
    assert not (tmp_path / "dfs.db").exists() or len(_sqlite_rows(tmp_path / "dfs.db")) == 0


def test_latest_download_picks_newest_matching_csv(tmp_path, capsys):
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    older = downloads / "draftkings-contest-entry-history.csv"
    newer = downloads / "draftkings-contest-entry-history (1).csv"
    newest = downloads / "draftkings-contest-entry-history (2).csv"
    unrelated = downloads / "DKSalaries.csv"
    older.write_text(STANDARD_CSV, encoding="utf-8")
    newer.write_text(STANDARD_CSV.replace("1001", "1001"), encoding="utf-8")
    newest.write_text(REAL_EXPORT_CSV, encoding="utf-8")
    unrelated.write_text("not,entry,history\n", encoding="utf-8")
    os.utime(older, (1_700_000_000, 1_700_000_000))
    os.utime(newer, (1_700_000_100, 1_700_000_100))
    os.utime(newest, (1_700_000_200, 1_700_000_200))
    os.utime(unrelated, (1_800_000_000, 1_800_000_000))

    chosen = sync.find_latest_entry_history_download(downloads)
    assert chosen == newest

    db_path = tmp_path / "dfs.db"
    code = sync.main(
        [
            "--latest-download",
            "--downloads-dir",
            str(downloads),
            "--db-path",
            str(db_path),
            "--no-postgres",
        ]
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "Using latest download:" in captured.out
    assert "draftkings-contest-entry-history (2).csv" in captured.out
    assert "Parsed 5 rows. Upserted 5. Reconciliation $0.00 ok." in captured.out
    stored = _sqlite_rows(db_path)
    assert [row["entry_key"] for row in stored] == ["1001", "1002", "1003", "1004", "1005"]
    assert stored[2]["slate_type"] == "Showdown"


def test_latest_download_errors_when_no_matching_file(tmp_path, capsys):
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    (downloads / "notes.csv").write_text("a,b\n", encoding="utf-8")
    code = sync.main(
        [
            "--latest-download",
            "--downloads-dir",
            str(downloads),
            "--db-path",
            str(tmp_path / "dfs.db"),
            "--no-postgres",
        ]
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "draftkings-contest-entry-history*.csv" in captured.err
    assert "--latest-download" in captured.err
    assert "DK_COOKIE" not in captured.err
