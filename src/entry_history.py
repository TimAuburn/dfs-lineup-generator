"""Parse DraftKings contest entry history CSVs into classified archive rows."""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, NamedTuple, Optional, Sequence, Union

_IO = Union[str, bytes, Path, io.IOBase]

_HEADER_ALIASES = {
    "entry_key": ("entry_key", "entrykey", "entry_id", "entryid"),
    "sport": ("sport",),
    "game_type": ("game_type", "gametype", "contest_type", "contesttype"),
    "contest_name": ("entry", "contest_name", "contestname", "contest", "name"),
    "contest_id": ("contest_key", "contestkey", "contest_id", "contestid"),
    "entry_date": (
        "contest_date_est",
        "contestdateest",
        "contest_date",
        "contestdate",
        "date",
        "entry_date",
    ),
    "place": ("place", "finish", "rank", "entry_rank"),
    "points": ("points", "fpts", "fantasy_points"),
    "winnings": (
        "winnings_non_ticket",
        "winningsnonticket",
        "winnings",
        "cash_winnings",
        "prize",
    ),
    "winnings_ticket": (
        "winnings_ticket",
        "winningsticket",
        "ticket_winnings",
        "ticket_value",
    ),
    "field_size": (
        "contest_entries",
        "contestentries",
        "entries",
        "field_size",
        "fieldsize",
    ),
    "entry_fee": ("entry_fee", "entryfee", "fee", "entry_cost", "entrycost"),
    "prize_pool": ("prize_pool", "prizepool", "prizes"),
    "places_paid": ("places_paid", "placespaid", "paid_positions", "paidpositions"),
    "ticket": ("ticket", "ticket_entry", "used_ticket"),
}

_REQUIRED_FIELDS = ("entry_key", "contest_id", "entry_fee")

_CASH_NAME = re.compile(
    r"head[\s-]*to[\s-]*head|\bh2h\b|50\s*[/\-]\s*50|double[\s-]*up|\bmultiplier\b",
    re.IGNORECASE,
)
_SHOWDOWN = re.compile(r"showdown|captain\s*mode", re.IGNORECASE)
_CLASSIC = re.compile(r"\bclassic\b", re.IGNORECASE)
_SATELLITE = re.compile(r"satellite|qualifier|supersat|\bstep\b", re.IGNORECASE)
_TICKET_TEXT = re.compile(r"\bticket\b", re.IGNORECASE)
_REFUND_TEXT = re.compile(
    r"refund(?:ed)?|cancel+ed|cancelled|canceled",
    re.IGNORECASE,
)
_MONEY_CLEAN = re.compile(r"[^0-9.\-]")
_DATE_FORMATS = (
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
    "%m/%d/%Y %I:%M:%S %p",
    "%m/%d/%Y %I:%M %p",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%m/%d/%Y",
    "%m/%d/%y %I:%M:%S %p",
    "%m/%d/%y",
)

CENT_TOLERANCE = 0.005


class EntryHistoryError(ValueError):
    """The entry history file could not be parsed."""


class EntryHistoryTotals(NamedTuple):
    """Fee, cash winnings, ticket winnings, net profit, and ROI."""

    entry_fee: float
    winnings: float
    winnings_ticket: float
    net_profit: float
    roi: Optional[float]


class ReconciliationResult(NamedTuple):
    """Parsed money totals compared with the raw CSV sums."""

    ok: bool
    entry_fee_diff: float
    winnings_diff: float
    winnings_ticket_diff: float
    parsed_entry_fee: float
    parsed_winnings: float
    parsed_winnings_ticket: float
    raw_entry_fee: float
    raw_winnings: float
    raw_winnings_ticket: float
    net_profit_diff: float = 0.0
    roi_diff: Optional[float] = 0.0
    parsed_net_profit: float = 0.0
    parsed_roi: Optional[float] = None
    raw_net_profit: float = 0.0
    raw_roi: Optional[float] = None


def parse_entry_history(
    source: _IO,
    *,
    imported_at: str = "",
) -> list[dict[str, Any]]:
    """Parse a DraftKings entry history CSV into classified contest rows."""
    text = _read_text(source)
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise EntryHistoryError("Entry history CSV is missing a header row.")
    mapping = _header_map(reader.fieldnames)
    missing = [name for name in _REQUIRED_FIELDS if name not in mapping]
    if missing:
        raise EntryHistoryError(
            "Entry history CSV is missing required columns: " + ", ".join(missing)
        )
    stamp = imported_at.strip() if imported_at else ""
    rows: list[dict[str, Any]] = []
    for raw in reader:
        if _row_is_empty(raw):
            continue
        rows.append(_parse_row(raw, mapping, stamp))
    return rows


def reconcile_entry_history(
    rows: Sequence[Mapping[str, Any]],
    source: _IO,
) -> ReconciliationResult:
    """Compare parsed fee and winnings totals with the raw CSV sums.

    Differences are reported in dollars. ``ok`` is True when every total
    matches within half a cent.
    """
    raw_fee, raw_winnings, raw_ticket = _raw_money_totals(source)
    parsed = summarize_entry_history(rows)
    raw = _totals_from_money(raw_fee, raw_winnings, raw_ticket)
    fee_diff = round(parsed.entry_fee - raw.entry_fee, 10)
    winnings_diff = round(parsed.winnings - raw.winnings, 10)
    ticket_diff = round(parsed.winnings_ticket - raw.winnings_ticket, 10)
    net_diff = round(parsed.net_profit - raw.net_profit, 10)
    roi_diff = _optional_diff(parsed.roi, raw.roi)
    roi_ok = (
        parsed.roi is None and raw.roi is None
    ) or (
        parsed.roi is not None
        and raw.roi is not None
        and abs(parsed.roi - raw.roi) <= CENT_TOLERANCE
    )
    ok = (
        abs(fee_diff) <= CENT_TOLERANCE
        and abs(winnings_diff) <= CENT_TOLERANCE
        and abs(ticket_diff) <= CENT_TOLERANCE
        and abs(net_diff) <= CENT_TOLERANCE
        and roi_ok
    )
    return ReconciliationResult(
        ok=ok,
        entry_fee_diff=fee_diff,
        winnings_diff=winnings_diff,
        winnings_ticket_diff=ticket_diff,
        parsed_entry_fee=parsed.entry_fee,
        parsed_winnings=parsed.winnings,
        parsed_winnings_ticket=parsed.winnings_ticket,
        raw_entry_fee=raw.entry_fee,
        raw_winnings=raw.winnings,
        raw_winnings_ticket=raw.winnings_ticket,
        net_profit_diff=net_diff,
        roi_diff=roi_diff,
        parsed_net_profit=parsed.net_profit,
        parsed_roi=parsed.roi,
        raw_net_profit=raw.net_profit,
        raw_roi=raw.roi,
    )


def summarize_entry_history(rows: Sequence[Mapping[str, Any]]) -> EntryHistoryTotals:
    """Sum fees and winnings, then compute net profit and ROI.

    Ticket winnings count toward profit. ROI is ``None`` when cash fees are
    zero, including a history made up entirely of ticket entries.
    """
    fee = _sum_money(row.get("entry_fee") for row in rows)
    winnings = _sum_money(row.get("winnings") for row in rows)
    ticket = _sum_money(row.get("winnings_ticket") for row in rows)
    return _totals_from_money(fee, winnings, ticket)


def classify_slate_type(game_type: object, contest_name: object = "") -> str:
    """Classic, Showdown, or Other from the DraftKings game type and name."""
    text = f"{game_type or ''} {contest_name or ''}"
    if _SHOWDOWN.search(text):
        return "Showdown"
    game = str(game_type or "").strip()
    if _CLASSIC.search(game) or game.casefold() == "classic":
        return "Classic"
    if not game and _CLASSIC.search(str(contest_name or "")):
        return "Classic"
    return "Other"


def classify_contest_tier(
    contest_name: object,
    game_type: object = "",
    field_size: Optional[int] = None,
    places_paid: Optional[int] = None,
) -> str:
    """Cash, Small/Mid GPP, Large GPP, or Other."""
    name = str(contest_name or "")
    game = str(game_type or "")
    combined = f"{name} {game}"
    if _CASH_NAME.search(combined):
        return "Cash"
    if _SATELLITE.search(combined):
        return "Other"
    size = field_size if field_size and field_size > 0 else None
    paid = places_paid if places_paid and places_paid > 0 else None
    if size == 2:
        return "Cash"
    if size and paid and 0.40 <= (paid / size) <= 0.60:
        return "Cash"
    if size is None:
        return "Other"
    if size < 5000:
        return "Small/Mid GPP"
    return "Large GPP"


def looks_like_html(payload: bytes | str) -> bool:
    """True when the payload is an HTML document rather than a CSV."""
    raw = payload.encode("utf-8", errors="ignore") if isinstance(payload, str) else payload
    head = raw[:800].lstrip().lower()
    return head.startswith((b"<!doctype", b"<html")) or b"<html" in head[:300]


def looks_like_entry_history_csv(payload: bytes | str) -> bool:
    """True when the first CSV header row looks like a DraftKings entry history."""
    text = payload.decode("utf-8-sig", errors="replace") if isinstance(payload, bytes) else str(payload)
    first = next((line for line in text.splitlines() if line.strip()), "")
    if not first or looks_like_html(first):
        return False
    headers = [_normalize_header(part) for part in next(csv.reader([first]), [])]
    mapped = set()
    for field, aliases in _HEADER_ALIASES.items():
        if any(alias in headers for alias in aliases):
            mapped.add(field)
    return all(name in mapped for name in _REQUIRED_FIELDS)


def _parse_row(
    raw: Mapping[str, Any],
    mapping: Mapping[str, str],
    imported_at: str,
) -> dict[str, Any]:
    entry_key = _cell(raw, mapping, "entry_key")
    if not entry_key:
        raise EntryHistoryError("Entry history row is missing Entry_Key.")
    contest_name = _cell(raw, mapping, "contest_name")
    game_type = _cell(raw, mapping, "game_type")
    fee_text = _cell(raw, mapping, "entry_fee")
    ticket_text = _cell(raw, mapping, "ticket")
    place_text = _cell(raw, mapping, "place")
    winnings_ticket = _parse_money(_cell(raw, mapping, "winnings_ticket"))
    field_size = _parse_int(_cell(raw, mapping, "field_size"))
    places_paid = _parse_int(_cell(raw, mapping, "places_paid"))
    is_ticket = _is_ticket_entry(fee_text, contest_name, ticket_text)
    is_refunded = _is_refunded_entry(fee_text, contest_name, place_text)
    entry_fee = 0.0 if is_ticket else _parse_money(fee_text)
    if entry_fee is None:
        entry_fee = 0.0
    winnings = _parse_money(_cell(raw, mapping, "winnings"))
    if winnings is None:
        winnings = 0.0
    if winnings_ticket is None:
        winnings_ticket = 0.0
    original = {str(key): raw.get(key) for key in raw.keys()}
    return {
        "entry_key": entry_key,
        "contest_id": _cell(raw, mapping, "contest_id") or None,
        "contest_name": contest_name or None,
        "sport": _cell(raw, mapping, "sport") or None,
        "slate_type": classify_slate_type(game_type, contest_name),
        "contest_tier": classify_contest_tier(
            contest_name, game_type, field_size, places_paid
        ),
        "entry_date": _normalize_date(_cell(raw, mapping, "entry_date")),
        "entry_fee": entry_fee,
        "winnings": winnings,
        "winnings_ticket": winnings_ticket,
        "is_ticket": is_ticket,
        "is_refunded": is_refunded,
        "entry_rank": _parse_int(place_text),
        "field_size": field_size,
        "places_paid": places_paid,
        "points": _parse_float(_cell(raw, mapping, "points")),
        "raw_source": json.dumps(original, ensure_ascii=True, sort_keys=True),
        "imported_at": imported_at,
        "game_type": game_type or None,
        "place_text": place_text or None,
        "entry_fee_text": fee_text or None,
    }


def _is_ticket_entry(fee_text: str, contest_name: str, ticket_text: str) -> bool:
    """True when this entry itself was paid with a ticket.

    Cash entries that later won a ticket keep ``is_ticket`` false. Ticket
    winnings stay in ``winnings_ticket``.
    """
    if _TICKET_TEXT.search(fee_text or ""):
        return True
    if ticket_text and ticket_text.strip().lower() not in {"", "0", "false", "no", "$0", "$0.00"}:
        return True
    fee = _parse_money(fee_text)
    zero_fee = fee is None or abs(fee) <= CENT_TOLERANCE
    if zero_fee and _TICKET_TEXT.search(f"{fee_text} {contest_name} {ticket_text}"):
        return True
    return False


def _is_refunded_entry(
    fee_text: str,
    contest_name: str,
    place_text: str,
) -> bool:
    blob = f"{fee_text} {contest_name} {place_text}"
    if _REFUND_TEXT.search(blob):
        return True
    return False


def _raw_money_totals(source: _IO) -> tuple[float, float, float]:
    text = _read_text(source)
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return 0.0, 0.0, 0.0
    mapping = _header_map(reader.fieldnames)
    fee = winnings = ticket = 0.0
    for raw in reader:
        if _row_is_empty(raw):
            continue
        fee_text = _cell(raw, mapping, "entry_fee")
        contest_name = _cell(raw, mapping, "contest_name")
        ticket_text = _cell(raw, mapping, "ticket")
        if _is_ticket_entry(fee_text, contest_name, ticket_text):
            parsed_fee = 0.0
        else:
            parsed_fee = _parse_money(fee_text) or 0.0
        fee += parsed_fee
        winnings += _parse_money(_cell(raw, mapping, "winnings")) or 0.0
        ticket += _parse_money(_cell(raw, mapping, "winnings_ticket")) or 0.0
    return fee, winnings, ticket


def _header_map(fieldnames: Sequence[Optional[str]]) -> dict[str, str]:
    normalized = {_normalize_header(name): name for name in fieldnames if name}
    mapping: dict[str, str] = {}
    for field, aliases in _HEADER_ALIASES.items():
        for alias in aliases:
            if alias in normalized:
                mapping[field] = normalized[alias]
                break
    return mapping


def _normalize_header(name: object) -> str:
    text = str(name or "").replace("\ufeff", "").strip().lower()
    text = text.replace("%", "")
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def _cell(raw: Mapping[str, Any], mapping: Mapping[str, str], field: str) -> str:
    header = mapping.get(field)
    if not header:
        return ""
    value = raw.get(header)
    if value is None:
        return ""
    return str(value).strip()


def _row_is_empty(raw: Mapping[str, Any]) -> bool:
    return not any(str(value or "").strip() for value in raw.values())


def _read_text(source: _IO) -> str:
    if isinstance(source, bytes):
        return source.decode("utf-8-sig")
    if isinstance(source, Path):
        return source.read_text(encoding="utf-8-sig")
    if isinstance(source, io.IOBase):
        raw = source.read()
        if isinstance(raw, bytes):
            return raw.decode("utf-8-sig")
        return str(raw).lstrip("\ufeff")
    text = str(source)
    path = Path(text)
    if "\n" not in text and path.is_file():
        return path.read_text(encoding="utf-8-sig")
    return text.lstrip("\ufeff")


def _parse_money(value: object) -> Optional[float]:
    text = str(value or "").strip()
    if not text:
        return None
    if _TICKET_TEXT.search(text) and not re.search(r"\d", text):
        return 0.0
    negative = text.startswith("(") and text.endswith(")")
    cleaned = _MONEY_CLEAN.sub("", text.replace(",", ""))
    if cleaned in {"", "-", ".", "-."}:
        return None
    try:
        number = float(cleaned)
    except ValueError:
        return None
    return -number if negative else number


def _parse_float(value: object) -> Optional[float]:
    text = str(value or "").strip().replace(",", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _parse_int(value: object) -> Optional[int]:
    text = str(value or "").strip()
    if not text:
        return None
    match = re.search(r"-?\d[\d,]*", text)
    if not match:
        return None
    try:
        return int(match.group(0).replace(",", ""))
    except ValueError:
        return None


def _normalize_date(value: object) -> Optional[str]:
    text = str(value or "").strip()
    if not text:
        return None
    iso = text.replace("Z", "")
    for fmt in _DATE_FORMATS:
        try:
            parsed = datetime.strptime(iso, fmt)
        except ValueError:
            continue
        if fmt in {"%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y"}:
            return parsed.strftime("%Y-%m-%d")
        return parsed.strftime("%Y-%m-%dT%H:%M:%S")
    try:
        parsed = datetime.fromisoformat(iso)
    except ValueError:
        return text
    if parsed.hour or parsed.minute or parsed.second:
        return parsed.strftime("%Y-%m-%dT%H:%M:%S")
    return parsed.strftime("%Y-%m-%d")


def _sum_money(values: Iterable[object]) -> float:
    total = 0.0
    for value in values:
        if value is None:
            continue
        try:
            total += float(value)
        except (TypeError, ValueError):
            continue
    return total


def _totals_from_money(fee: float, winnings: float, ticket: float) -> EntryHistoryTotals:
    net = winnings + ticket - fee
    roi = None if abs(fee) <= CENT_TOLERANCE else (net / fee)
    return EntryHistoryTotals(
        entry_fee=fee,
        winnings=winnings,
        winnings_ticket=ticket,
        net_profit=net,
        roi=roi,
    )


def _optional_diff(parsed: Optional[float], raw: Optional[float]) -> Optional[float]:
    if parsed is None and raw is None:
        return 0.0
    if parsed is None or raw is None:
        return None
    return round(parsed - raw, 10)
