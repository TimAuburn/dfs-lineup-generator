"""Persist uploaded salary CSVs and generated lineup snapshots."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import pandas as pd
import pytest

from src.optimizer import NFLClassicOptimizer, NFLShowdownOptimizer
from src.parser import parse_dk_csv
from src.presets import ContestFormat, ContestPreset, apply_preset
from src.slate_snapshot_store import (
    CREATE_TABLE_SQL,
    SNAPSHOT_CAPTION_KEY,
    UPSERT_SQL,
    current_uploaded_salary,
    decode_salary_csv_text,
    persist_generated_slate_snapshot,
    remember_uploaded_salary,
    sanitized_salary_filename,
    save_salary_csv_locally,
    serialize_generated_lineups,
    slate_hash_from_bytes,
)

CLASSIC = Path(__file__).parent / "mock_dk_salaries.csv"
SHOWDOWN = Path(__file__).parent / "mock_dk_showdown.csv"
APP = Path(__file__).resolve().parents[1] / "app.py"
SECRET_URL = "postgresql://snap_user:snap-secret@ep-demo.neon.tech/dfs?sslmode=require"


class _FakeSnapshotConnection:
    """In-memory stand-in for Neon. Records SQL and applies the slate_hash upsert."""

    def __init__(self, *, fail_on: Optional[str] = None, fail_message: str = "query failed"):
        self.statements: list[tuple[str, Optional[tuple[Any, ...]]]] = []
        self.rows: dict[str, dict[str, Any]] = {}
        self.fail_on = fail_on
        self.fail_message = fail_message
        self.closed = False
        self.committed = False

    def execute(self, sql: str, params: Optional[tuple[Any, ...]] = None) -> "_FakeSnapshotConnection":
        text = " ".join(sql.split())
        self.statements.append((text, params))
        if self.fail_on and self.fail_on.lower() in text.lower():
            raise RuntimeError(self.fail_message)
        if text.upper().startswith("INSERT INTO STREAMLIT_SLATE_SNAPSHOTS"):
            assert params is not None
            digest = str(params[0])
            now = datetime.now(timezone.utc)
            payload = {
                "slate_hash": digest,
                "source_filename": params[1],
                "contest_type": params[2],
                "mode": params[3],
                "player_count": params[4],
                "raw_csv": params[5],
                "generated_lineups_json": json.loads(params[6]),
                "updated_at": now,
            }
            existing = self.rows.get(digest)
            if existing is None:
                payload["created_at"] = now
                self.rows[digest] = payload
            else:
                existing.update(payload)
        return self

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


def _connect_factory(conn: _FakeSnapshotConnection):
    def _connect(_url: str) -> _FakeSnapshotConnection:
        return conn

    return _connect


def _classic_lineups():
    pool = parse_dk_csv(CLASSIC)
    optimizer = NFLClassicOptimizer()
    optimizer.load_from_dataframe(pool)
    apply_preset(optimizer, ContestPreset.CLASSIC_CASH, jitter_seed=42)
    return pool, optimizer.generate_lineups()


def _showdown_lineups():
    pool = parse_dk_csv(SHOWDOWN, contest_format=ContestFormat.SHOWDOWN)
    optimizer = NFLShowdownOptimizer()
    optimizer.load_from_dataframe(pool)
    apply_preset(optimizer, ContestPreset.SHOWDOWN_CASH, jitter_seed=42)
    return pool, optimizer.generate_lineups()


def test_classic_csv_and_lineup_snapshot_are_persisted(tmp_path):
    raw = CLASSIC.read_bytes()
    pool, lineups = _classic_lineups()
    conn = _FakeSnapshotConnection()
    result = persist_generated_slate_snapshot(
        raw_csv_bytes=raw,
        source_filename="DKSalaries.csv",
        contest_type="classic",
        mode="classic_cash",
        player_count=len(pool),
        lineups=lineups,
        preset="classic_cash",
        database_url=SECRET_URL,
        connect=_connect_factory(conn),
        local_dir=tmp_path / "saved_salaries",
    )
    digest = hashlib.sha256(raw).hexdigest()
    assert result.status == "saved"
    assert result.slate_hash == digest
    assert digest[:12] in result.caption
    assert SECRET_URL not in result.caption
    assert "snap-secret" not in result.caption
    stored = conn.rows[digest]
    assert stored["raw_csv"] == raw.decode("utf-8")
    assert stored["contest_type"] == "classic"
    assert stored["mode"] == "cash"
    assert stored["player_count"] == len(pool)
    assert stored["source_filename"] == "DKSalaries.csv"
    snapshot = stored["generated_lineups_json"]
    assert snapshot["preset"] == "classic_cash"
    assert snapshot["lineup_count"] == len(lineups)
    first = snapshot["lineups"][0]
    assert first["salary"] == int(lineups[0].attrs["salary"])
    assert first["projection"] == pytest.approx(float(lineups[0].attrs["projection"]))
    slots = [player["slot"] for player in first["players"]]
    assert slots[0] == "QB"
    assert "FLEX" in slots
    mahomes = next(
        (player for player in first["players"] if player["player"] == "Patrick Mahomes"),
        None,
    )
    if mahomes is not None:
        assert mahomes["salary"] == 7200
        assert mahomes["projection"] is not None
    assert any(player["salary"] for player in first["players"])
    create_sql = " ".join(CREATE_TABLE_SQL.split()).lower()
    assert "create table if not exists streamlit_slate_snapshots" in create_sql
    assert "drop " not in create_sql
    assert "truncate " not in create_sql
    assert "alter " not in create_sql
    executed = " ".join(sql for sql, _params in conn.statements).lower()
    assert "create table if not exists streamlit_slate_snapshots" in executed
    assert "on conflict (slate_hash) do update set" in executed
    assert conn.committed is True
    assert conn.closed is True


def test_showdown_csv_and_lineup_snapshot_are_persisted(tmp_path):
    raw = SHOWDOWN.read_bytes()
    pool, lineups = _showdown_lineups()
    conn = _FakeSnapshotConnection()
    result = persist_generated_slate_snapshot(
        raw_csv_bytes=raw,
        source_filename="DKShowdown.csv",
        contest_type="showdown",
        mode="showdown_gpp",
        player_count=len(pool),
        lineups=lineups,
        preset=ContestPreset.SHOWDOWN_GPP,
        database_url=SECRET_URL,
        connect=_connect_factory(conn),
        local_dir=tmp_path / "saved_salaries",
    )
    digest = slate_hash_from_bytes(raw)
    stored = conn.rows[digest]
    assert result.status == "saved"
    assert stored["raw_csv"] == SHOWDOWN.read_text(encoding="utf-8")
    assert stored["contest_type"] == "showdown"
    assert stored["mode"] == "gpp"
    snapshot = stored["generated_lineups_json"]
    first = snapshot["lineups"][0]
    slots = [player["slot"] for player in first["players"]]
    assert slots.count("CPT") == 1
    assert slots.count("FLEX") == 5
    assert first["salary"] == int(lineups[0].attrs["salary"])
    assert all(player["projection"] is not None for player in first["players"])
    assert all(player["salary"] is not None for player in first["players"])


def test_utf8_sig_hash_uses_exact_bytes_and_stores_clean_text(tmp_path):
    body = CLASSIC.read_bytes()
    raw = b"\xef\xbb\xbf" + body
    pool, lineups = _classic_lineups()
    conn = _FakeSnapshotConnection()
    persist_generated_slate_snapshot(
        raw_csv_bytes=raw,
        source_filename="DKSalaries.csv",
        contest_type="classic",
        mode="cash",
        player_count=len(pool),
        lineups=lineups,
        database_url=SECRET_URL,
        connect=_connect_factory(conn),
        local_dir=tmp_path / "saved_salaries",
    )
    digest = hashlib.sha256(raw).hexdigest()
    assert digest != hashlib.sha256(body).hexdigest()
    stored = conn.rows[digest]
    assert stored["raw_csv"] == decode_salary_csv_text(raw)
    assert not stored["raw_csv"].startswith("\ufeff")
    assert stored["raw_csv"] == body.decode("utf-8")


def test_repeated_generate_upserts_the_same_slate_hash(tmp_path):
    raw = CLASSIC.read_bytes()
    pool, lineups = _classic_lineups()
    conn = _FakeSnapshotConnection()
    first = persist_generated_slate_snapshot(
        raw_csv_bytes=raw,
        source_filename="first.csv",
        contest_type="classic",
        mode="classic_cash",
        player_count=len(pool),
        lineups=lineups[:1],
        preset="classic_cash",
        database_url=SECRET_URL,
        connect=_connect_factory(conn),
        local_dir=tmp_path / "saved_salaries",
    )
    digest = first.slate_hash
    created = conn.rows[digest]["created_at"]
    first_updated = conn.rows[digest]["updated_at"]
    later_lineups = lineups[:1]
    second = persist_generated_slate_snapshot(
        raw_csv_bytes=raw,
        source_filename="second.csv",
        contest_type="showdown",
        mode="classic_small_gpp",
        player_count=len(pool) + 1,
        lineups=later_lineups,
        preset="classic_small_gpp",
        database_url=SECRET_URL,
        connect=_connect_factory(conn),
        local_dir=tmp_path / "saved_salaries",
    )
    assert second.status == "saved"
    assert len(conn.rows) == 1
    stored = conn.rows[digest]
    assert stored["source_filename"] == "second.csv"
    assert stored["contest_type"] == "showdown"
    assert stored["mode"] == "gpp"
    assert stored["player_count"] == len(pool) + 1
    assert stored["generated_lineups_json"]["preset"] == "classic_small_gpp"
    assert stored["created_at"] == created
    assert stored["updated_at"] >= first_updated
    upserts = [
        sql for sql, _params in conn.statements if sql.upper().startswith("INSERT INTO STREAMLIT_SLATE_SNAPSHOTS")
    ]
    assert len(upserts) == 2
    assert "ON CONFLICT (slate_hash) DO UPDATE SET" in UPSERT_SQL


def test_missing_database_url_is_a_non_blocking_noop(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr("src.slate_snapshot_store.resolve_database_url", lambda: None)
    monkeypatch.setattr("src.slate_snapshot_store.get_env_key", lambda name, **_kwargs: None)
    monkeypatch.setattr("src.slate_snapshot_store._streamlit_secret", lambda name: None)
    raw = CLASSIC.read_bytes()
    pool, lineups = _classic_lineups()
    called = {"connect": False}

    def _connect(_url: str):
        called["connect"] = True
        raise AssertionError("connect should not run when DATABASE_URL is missing")

    result = persist_generated_slate_snapshot(
        raw_csv_bytes=raw,
        source_filename="DKSalaries.csv",
        contest_type="classic",
        mode="cash",
        player_count=len(pool),
        lineups=lineups,
        database_url="",
        connect=_connect,
        local_dir=tmp_path / "saved_salaries",
    )
    assert called["connect"] is False
    assert result.status == "skipped"
    assert "DATABASE_URL is not configured" in result.caption
    assert SECRET_URL not in result.caption
    assert result.error is None


def test_connection_error_does_not_leak_database_url(tmp_path):
    raw = CLASSIC.read_bytes()
    pool, lineups = _classic_lineups()

    def _connect(url: str):
        raise RuntimeError(f"could not connect to {url} password snap-secret")

    result = persist_generated_slate_snapshot(
        raw_csv_bytes=raw,
        source_filename="DKSalaries.csv",
        contest_type="classic",
        mode="cash",
        player_count=len(pool),
        lineups=lineups,
        database_url=SECRET_URL,
        connect=_connect,
        local_dir=tmp_path / "saved_salaries",
    )
    blob = " ".join(
        str(part)
        for part in (result.caption, result.error, result.status, result.local_path)
        if part
    )
    assert result.status == "failed"
    assert "Lineup generation finished normally" in result.caption
    assert SECRET_URL not in blob
    assert "snap-secret" not in blob
    assert "postgresql://" not in blob
    assert "snap_user" not in blob


def test_query_error_does_not_leak_database_url(tmp_path):
    raw = CLASSIC.read_bytes()
    pool, lineups = _classic_lineups()
    conn = _FakeSnapshotConnection(
        fail_on="INSERT INTO streamlit_slate_snapshots",
        fail_message=f"statement failed for {SECRET_URL}",
    )
    result = persist_generated_slate_snapshot(
        raw_csv_bytes=raw,
        source_filename="DKSalaries.csv",
        contest_type="classic",
        mode="cash",
        player_count=len(pool),
        lineups=lineups,
        database_url=SECRET_URL,
        connect=_connect_factory(conn),
        local_dir=tmp_path / "saved_salaries",
    )
    blob = f"{result.caption} {result.error}"
    assert result.status == "failed"
    assert SECRET_URL not in blob
    assert "snap-secret" not in blob
    assert "postgresql://" not in blob


def test_missing_raw_bytes_skips_without_touching_the_database(tmp_path):
    called = {"connect": False}

    def _connect(_url: str):
        called["connect"] = True
        raise AssertionError("missing raw bytes should skip persistence")

    result = persist_generated_slate_snapshot(
        raw_csv_bytes=None,
        source_filename=None,
        contest_type="classic",
        mode="cash",
        player_count=0,
        lineups=[],
        database_url=SECRET_URL,
        connect=_connect,
        local_dir=tmp_path / "saved_salaries",
    )
    assert called["connect"] is False
    assert result.status == "skipped"
    assert "no uploaded salary CSV" in result.caption


def test_session_bytes_are_scoped_to_the_current_pool_signature():
    session: dict[str, Any] = {}
    classic = CLASSIC.read_bytes()
    showdown = SHOWDOWN.read_bytes()
    remember_uploaded_salary(
        session,
        filename="classic.csv",
        content=classic,
        pool_signature="classic-sig",
    )
    raw, name = current_uploaded_salary(session, "classic-sig")
    assert raw == classic
    assert name == "classic.csv"
    remember_uploaded_salary(
        session,
        filename="showdown.csv",
        content=showdown,
        pool_signature="showdown-sig",
    )
    stale, _stale_name = current_uploaded_salary(session, "classic-sig")
    current, current_name = current_uploaded_salary(session, "showdown-sig")
    assert stale is None
    assert current == showdown
    assert current_name == "showdown.csv"


def test_local_copy_sanitizes_filename_and_ignores_write_failures(tmp_path):
    raw = CLASSIC.read_bytes()
    digest = slate_hash_from_bytes(raw)
    saved = save_salary_csv_locally(
        raw,
        filename="../../etc/passwd",
        slate_hash=digest,
        directory=tmp_path / "saved_salaries",
    )
    assert saved is not None
    assert saved.parent == (tmp_path / "saved_salaries").resolve()
    assert saved.name == sanitized_salary_filename("../../etc/passwd", digest)
    assert ".." not in saved.name
    assert saved.read_bytes() == raw
    assert sanitized_salary_filename("DK Salaries (1).csv", digest).startswith("DK_Salaries_1")

    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory", encoding="utf-8")
    failed = save_salary_csv_locally(
        raw,
        filename="DKSalaries.csv",
        slate_hash=digest,
        directory=blocked,
    )
    assert failed is None

    pool, lineups = _classic_lineups()
    conn = _FakeSnapshotConnection()
    result = persist_generated_slate_snapshot(
        raw_csv_bytes=raw,
        source_filename="DKSalaries.csv",
        contest_type="classic",
        mode="cash",
        player_count=len(pool),
        lineups=lineups,
        database_url=SECRET_URL,
        connect=_connect_factory(conn),
        local_dir=blocked,
    )
    assert result.status == "saved"
    assert result.local_path is None


def test_serialize_generated_lineups_includes_projection_slot_salary_and_preset():
    _pool, lineups = _classic_lineups()
    payload = serialize_generated_lineups(
        lineups,
        contest_type="Classic",
        mode="classic_cash",
        preset="classic_cash",
        source_filename="DKSalaries.csv",
        player_count=12,
        generated_at="2026-12-27T16:00:00Z",
    )
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["preset"] == "classic_cash"
    assert decoded["mode"] == "cash"
    player = decoded["lineups"][0]["players"][0]
    assert {"slot", "player", "salary", "projection"} <= set(player)


def _stamp_generate_contract(app) -> None:
    """Keep the uploaded mock slate solvable when live Sleeper dates do not match."""
    from src.dk_scoring import SCORING_VERSION
    from src.slate_week import slate_games_from_pool, slate_key
    from src.sleeper import MATCH_CACHE_VERSION

    pool = app.session_state["player_pool"].copy()
    if "Projection" not in pool.columns:
        pool["Projection"] = pool["AvgPointsPerGame"]
    pool["PPR"] = pd.Series(pd.NA, index=pool.index, dtype="Float64")
    pool["Scoring"] = ""
    pool["ScoringNote"] = ""
    key = slate_key(slate_games_from_pool(pool))
    pool.attrs["scoring_version"] = SCORING_VERSION
    pool.attrs["match_schema"] = MATCH_CACHE_VERSION
    pool.attrs["slate_key"] = key
    pool.attrs["fingerprint"] = f"snapshot|{key}"
    app.session_state["player_pool"] = pool
    app.session_state["sleeper_summary"] = {
        "ok": True,
        "applied": True,
        "scoring": SCORING_VERSION,
        "match_schema": MATCH_CACHE_VERSION,
        "season": "2025",
        "week": 1,
        "season_type": "regular",
        "fingerprint": pool.attrs["fingerprint"],
        "slate_key": key,
        "matched": 0,
        "rows": int(len(pool)),
        "inactive_rows": 0,
        "ppr_fallback_rows": 0,
    }


def test_generate_without_database_url_shows_snapshot_caption(monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr("src.database.resolve_database_url", lambda: None)
    monkeypatch.setattr("src.slate_snapshot_store.resolve_database_url", lambda: None)
    monkeypatch.setattr("src.slate_snapshot_store.get_env_key", lambda name, **_kwargs: None)
    monkeypatch.setattr("src.slate_snapshot_store._streamlit_secret", lambda name: None)

    app = app_test.AppTest.from_file(str(APP), default_timeout=180)
    app.session_state["app_view"] = "Player pool"
    with patch("src.weather.fetch_slate_weather", return_value={}):
        app.run(timeout=180)
        assert not app.exception, app.exception
        uploader = next(
            item for item in app.file_uploader if item.label == "DraftKings player pool CSV"
        )
        uploader.set_value(("mock_dk_salaries.csv", CLASSIC.read_bytes(), "text/csv"))
        app.run(timeout=180)
        assert not app.exception, app.exception
        assert app.session_state["player_pool"] is not None
        assert app.session_state["uploaded_salary_bytes"] == CLASSIC.read_bytes()
        _stamp_generate_contract(app)
        app.session_state["app_view"] = "Optimizer"
        app.session_state["contest_preset"] = ContestPreset.CLASSIC_CASH.value
        app.run(timeout=180)
        assert not app.exception, app.exception
        next(item for item in app.button if item.label == "Generate Lineups").click()
        app.run(timeout=180)
    assert not app.exception, app.exception
    assert app.session_state["lineups"], "Generate should still finish without DATABASE_URL"
    captions = " ".join(str(item.value) for item in app.caption)
    errors = " ".join(str(item.value) for item in app.error)
    warnings = " ".join(str(item.value) for item in app.warning)
    visible = f"{captions} {errors} {warnings}"
    assert "Cloud snapshot skipped: DATABASE_URL is not configured." in captions
    assert app.session_state[SNAPSHOT_CAPTION_KEY] == (
        "Cloud snapshot skipped: DATABASE_URL is not configured."
    )
    assert SECRET_URL not in visible
    assert "postgresql://" not in visible
    assert "snap-secret" not in visible
