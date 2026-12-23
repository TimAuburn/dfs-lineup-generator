"""Fit the DraftKings ownership projection model and write data/ownership_model.json.

Runs against local SQLite (default data/dfs_tracker.db) or DATABASE_URL.
Credentials are redacted from error output.

    python scripts/train_ownership_model.py
    python scripts/train_ownership_model.py --sqlite-path data/dfs_tracker.db
    python scripts/train_ownership_model.py --use-database-url
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.database import DEFAULT_DB_PATH, redact_secrets, resolve_database_url  # noqa: E402
from src.ownership_model import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    default_model,
    save_model,
    train_from_database,
)


def _progress(message: str) -> None:
    print(message, flush=True)


def _print_metrics(fitted: dict) -> None:
    metrics = fitted.get("cv_metrics") or {}
    print(f"model_version: {fitted.get('model_version')}", flush=True)
    print(f"trained_at: {fitted.get('trained_at')}", flush=True)
    print(f"source: {fitted.get('source')}", flush=True)
    print(f"training_rows: {fitted.get('_dataset_rows', metrics.get('n_rows'))}", flush=True)
    sizes = fitted.get("sample_sizes") or {}
    for slate_type in ("classic", "showdown"):
        block = sizes.get(slate_type) or {}
        print(
            f"{slate_type} samples: slates={block.get('slates', 0)} "
            f"players={block.get('players', 0)} cash={block.get('cash', 0)} "
            f"mid_gpp={block.get('mid_gpp', 0)} large_gpp={block.get('large_gpp', 0)}",
            flush=True,
        )
    print(f"LOSO-CV folds: {metrics.get('folds')}", flush=True)
    print(f"held-out MAE: {metrics.get('held_out_mae')}", flush=True)
    print(f"held-out Spearman: {metrics.get('held_out_spearman')}", flush=True)
    print(f"value-rank baseline MAE: {metrics.get('baseline_mae')}", flush=True)
    print(f"value-rank baseline Spearman: {metrics.get('baseline_spearman')}", flush=True)
    tiers = metrics.get("by_price_tier") or {}
    if tiers:
        print("calibration by price tier:", flush=True)
        for name, row in tiers.items():
            print(
                f"  {name}: n={row.get('n')} mean_pred={row.get('mean_predicted')} "
                f"mean_actual={row.get('mean_actual')} mae={row.get('mae')} "
                f"baseline_mae={row.get('baseline_mae')}",
                flush=True,
            )


def train(
    sqlite_path: Optional[Path],
    *,
    use_database_url: bool = False,
    model_path: Optional[Path] = None,
) -> int:
    artifact_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    try:
        if use_database_url:
            if not resolve_database_url():
                print(
                    "DATABASE_URL is not set. Add it to the environment, .env, "
                    "or Streamlit secrets before training against Postgres.",
                    file=sys.stderr,
                    flush=True,
                )
                return 1
            db_path = None
        else:
            db_path = Path(sqlite_path) if sqlite_path else DEFAULT_DB_PATH
            if not db_path.is_file():
                print(
                    f"SQLite archive not found: {db_path}. "
                    "Writing the default ownership model artifact.",
                    file=sys.stderr,
                    flush=True,
                )
                save_model(default_model(), artifact_path)
                print(f"wrote {artifact_path}", flush=True)
                return 0
        fitted = train_from_database(db_path, model_path=artifact_path, progress_cb=_progress)
        _print_metrics(fitted)
        print(f"wrote {artifact_path}", flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI should not dump a connection string
        print(
            "Training failed: " + redact_secrets(exc, resolve_database_url()),
            file=sys.stderr,
            flush=True,
        )
        return 1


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
        "--use-database-url",
        action="store_true",
        help="Train from DATABASE_URL instead of the local SQLite file.",
    )
    parser.add_argument(
        "--model-path",
        default=str(DEFAULT_MODEL_PATH),
        help="Where to write the JSON artifact (default: data/ownership_model.json)",
    )
    args = parser.parse_args(argv)
    return train(
        Path(args.sqlite_path),
        use_database_url=bool(args.use_database_url),
        model_path=Path(args.model_path),
    )


if __name__ == "__main__":
    raise SystemExit(main())
