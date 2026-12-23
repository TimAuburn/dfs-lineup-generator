"""Bulk import of historical DKSalaries CSV files."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pandas as pd

from src.database import get_salary_snapshots
from src.parser import parse_dk_csv
from src.salary_history import snapshot_rows_from_pool

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "import_salary_history",
    ROOT / "scripts" / "import_salary_history.py",
)
importer = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(importer)

CLASSIC = ROOT / "tests" / "mock_dk_salaries.csv"
SHOWDOWN = ROOT / "tests" / "mock_dk_showdown.csv"
_SECRET_URL = "postgresql://dual_user:dual-secret@ep-demo.neon.tech/dfs?sslmode=require"


def _folder_with(tmp_path: Path, *sources: Path) -> Path:
    folder = tmp_path / "salaries"
    folder.mkdir()
    for index, source in enumerate(sources, start=1):
        shutil.copy(source, folder / f"DKSalaries-{index}.csv")
    return folder


def test_classic_and_showdown_csvs_keep_roster_position_fppg_and_game_info(tmp_path):
    folder = _folder_with(tmp_path, CLASSIC, SHOWDOWN)
    db_path = tmp_path / "dfs.db"
    summary = importer.import_salary_history(folder, "*DKSalaries*.csv", db_path)
    assert summary["files_scanned"] == 2
    assert summary["files_imported"] == 2
    assert summary["duplicates_skipped"] == 0
    assert summary["invalid_skipped"] == 0
    assert summary["date_range"] == "2025-09-10 .. 2025-09-10"

    classic_pool = parse_dk_csv(CLASSIC)
    classic_rows = snapshot_rows_from_pool(classic_pool, source_name=CLASSIC.name)
    classic = get_salary_snapshots(slate_key=classic_rows[0]["slate_key"], db_path=db_path)
    mahomes = classic.loc[classic["player_name"] == "Patrick Mahomes"].iloc[0]
    assert mahomes["position"] == "QB"
    assert int(mahomes["salary"]) == 7200
    assert float(mahomes["avg_fppg"]) == 22.5
    assert mahomes["game_info"] == "KC@BUF 09/10/2025 08:20PM ET"
    assert mahomes["slate_date"] == "2025-09-10"
    assert mahomes["slate_type"] == "Classic"
    assert pd.isna(mahomes["proj_fpts"])

    showdown_pool = parse_dk_csv(SHOWDOWN)
    showdown_rows = snapshot_rows_from_pool(showdown_pool, source_name=SHOWDOWN.name)
    showdown = get_salary_snapshots(slate_key=showdown_rows[0]["slate_key"], db_path=db_path)
    mahomes_sd = showdown.loc[showdown["player_name"] == "Patrick Mahomes"]
    assert set(mahomes_sd["position"]) == {"CPT", "FLEX"}
    cpt = mahomes_sd.loc[mahomes_sd["position"] == "CPT"].iloc[0]
    flex = mahomes_sd.loc[mahomes_sd["position"] == "FLEX"].iloc[0]
    assert int(cpt["salary"]) == 16800
    assert int(flex["salary"]) == 11200
    assert float(cpt["avg_fppg"]) == 22.5
    assert cpt["game_info"] == "KC@BUF 09/10/2025 08:20PM ET"
    assert cpt["slate_type"] == "Showdown"
    assert int(summary["rows_upserted"]) == len(classic) + len(showdown)


def test_duplicate_csv_files_are_skipped_by_slate_key(tmp_path, capsys):
    folder = tmp_path / "salaries"
    folder.mkdir()
    shutil.copy(CLASSIC, folder / "DKSalaries (31).csv")
    shutil.copy(CLASSIC, folder / "DKSalaries (32).csv")
    db_path = tmp_path / "dfs.db"
    first = importer.import_salary_history(folder, "*DKSalaries*.csv", db_path)
    assert first["files_imported"] == 1
    assert first["duplicates_skipped"] == 1
    second = importer.import_salary_history(folder, "*DKSalaries*.csv", db_path)
    assert second["files_imported"] == 0
    assert second["duplicates_skipped"] == 2
    stored = get_salary_snapshots(db_path=db_path)
    classic_rows = snapshot_rows_from_pool(parse_dk_csv(CLASSIC))
    assert len(stored) == len(classic_rows)
    out = capsys.readouterr().out
    assert "Duplicates skipped:" in out
    assert "Scanning " in out
    assert "Importing salary file" in out


def test_invalid_csv_is_skipped_with_a_warning(tmp_path, capsys):
    folder = _folder_with(tmp_path, CLASSIC)
    (folder / "DKSalaries-bad.csv").write_text("not,a,dk,file\n1,2,3,4\n", encoding="utf-8")
    db_path = tmp_path / "dfs.db"
    summary = importer.import_salary_history(folder, "*DKSalaries*.csv", db_path)
    assert summary["files_scanned"] == 2
    assert summary["files_imported"] == 1
    assert summary["invalid_skipped"] == 1
    err = capsys.readouterr().err
    assert "Skipping invalid salary file DKSalaries-bad.csv" in err
    stored = get_salary_snapshots(db_path=db_path)
    assert not stored.empty


def test_local_first_dual_write_mirrors_to_postgres(tmp_path, monkeypatch):
    folder = _folder_with(tmp_path, CLASSIC)
    db_path = tmp_path / "dfs.db"
    destinations = []
    monkeypatch.setattr(
        "src.salary_history.database_mod.resolve_database_url",
        lambda: _SECRET_URL,
    )

    def wrapped(rows, db_path=None):
        destinations.append("postgres" if db_path is None else "sqlite")
        return len(rows)

    monkeypatch.setattr("src.salary_history.save_salary_snapshot", wrapped)
    summary = importer.import_salary_history(folder, "*DKSalaries*.csv", db_path)
    assert summary["files_imported"] == 1
    assert destinations[0] == "sqlite"
    assert "postgres" in destinations


def test_postgres_failure_keeps_sqlite_and_redacts_credentials(tmp_path, monkeypatch, capsys):
    folder = _folder_with(tmp_path, CLASSIC)
    db_path = tmp_path / "dfs.db"
    monkeypatch.setattr(
        "src.salary_history.database_mod.resolve_database_url",
        lambda: _SECRET_URL,
    )
    original = __import__("src.database", fromlist=["save_salary_snapshot"]).save_salary_snapshot

    def wrapped(rows, db_path=None):
        if db_path is None:
            raise RuntimeError(f"could not connect to {_SECRET_URL}")
        return original(rows, db_path)

    monkeypatch.setattr("src.salary_history.save_salary_snapshot", wrapped)
    summary = importer.import_salary_history(folder, "*DKSalaries*.csv", db_path)
    assert summary["files_imported"] == 1
    stored = get_salary_snapshots(db_path=db_path)
    assert not stored.empty
    captured = capsys.readouterr()
    assert "Postgres write failed" in captured.err
    assert "local SQLite copy was kept" in captured.err
    assert "dual-secret" not in captured.err
    assert "dual-secret" not in captured.out
    assert _SECRET_URL not in captured.err
    assert "postgresql://" not in captured.err
