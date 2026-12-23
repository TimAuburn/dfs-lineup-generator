"""Log-odds ownership fitting, price-tier calibration, and training progress."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ownership_model import (
    allocate_classic_ownership,
    concentration_stats,
    default_model,
    leave_one_slate_date_out_cv,
    predict_ownership,
    prepare_feature_frame,
    train_from_database,
    train_model,
    _score_players,
)
from src.database import save_contest, save_salary_snapshot

ROOT = Path(__file__).resolve().parents[1]
_TRAIN_SPEC = importlib.util.spec_from_file_location(
    "train_ownership_model",
    ROOT / "scripts" / "train_ownership_model.py",
)
train_cli = importlib.util.module_from_spec(_TRAIN_SPEC)
assert _TRAIN_SPEC.loader is not None
_TRAIN_SPEC.loader.exec_module(train_cli)

_TEAMS = ("KC", "BUF", "PHI", "DAL", "DET", "GB", "SF", "SEA", "BAL", "CIN", "MIA", "NYJ")
_POS_COUNTS = {"QB": 24, "RB": 90, "WR": 140, "TE": 54, "DST": 20}


def _classic_pool(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    teams = list(_TEAMS)
    for position, count in _POS_COUNTS.items():
        for i in range(count):
            team = teams[i % len(teams)]
            draw = float(rng.random())
            if position == "DST":
                salary = int(rng.choice([2400, 2700, 3000, 3300, 3600, 4000, 4500]))
            elif position == "QB":
                salary = int(
                    rng.integers(4800, 5400)
                    if draw < 0.45
                    else rng.integers(5400, 6600)
                    if draw < 0.80
                    else rng.integers(6600, 8200)
                )
            elif position == "RB":
                salary = int(
                    rng.integers(4000, 5000)
                    if draw < 0.58
                    else rng.integers(5000, 6800)
                    if draw < 0.86
                    else rng.integers(6800, 9400)
                )
            elif position == "WR":
                salary = int(
                    rng.integers(3000, 4500)
                    if draw < 0.64
                    else rng.integers(4500, 6500)
                    if draw < 0.88
                    else rng.integers(6500, 9100)
                )
            else:
                salary = int(
                    rng.integers(2500, 3800)
                    if draw < 0.60
                    else rng.integers(3800, 5200)
                    if draw < 0.86
                    else rng.integers(5200, 7600)
                )
            if salary <= 4500 and rng.random() < 0.92:
                fppg = 0.0
            elif salary <= 5200 and rng.random() < 0.45:
                fppg = float(rng.uniform(0.0, 2.5))
            else:
                fppg = float(max(0.0, (salary / 1000.0) * rng.uniform(1.7, 3.0)))
            name = f"{team} DST {i:02d}" if position == "DST" else f"{position} {team} {i:02d}"
            opp = teams[(teams.index(team) + 1) % len(teams)]
            rows.append(
                {
                    "Name": name,
                    "TeamAbbrev": team,
                    "Position": position,
                    "Salary": salary,
                    "AvgPointsPerGame": round(fppg, 2),
                    "Game Info": f"{team}@{opp} 09/10/2026 01:00PM ET",
                }
            )
    return pd.DataFrame(rows)


def _true_scores(features: pd.DataFrame, contest_type: str) -> np.ndarray:
    salary = features["salary"].to_numpy(dtype=float)
    fppg = features["avg_fppg"].to_numpy(dtype=float)
    value = features["value"].to_numpy(dtype=float)
    pct = features["salary_pctile"].to_numpy(dtype=float)
    scores = 1.35 * pct + 0.55 * (fppg / 10.0) + 0.40 * (value / 10.0) + 0.12 * (salary / 1000.0)
    scores = np.where(fppg <= 0.05, scores - 2.4, scores)
    if contest_type == "cash":
        return scores * 1.35
    if contest_type == "large_gpp":
        return scores * 0.78
    return scores


def _actual_ownership(features: pd.DataFrame, contest_type: str) -> np.ndarray:
    owned = allocate_classic_ownership(features, _true_scores(features, contest_type))
    salary = features["salary"].to_numpy(dtype=float)
    fppg = features["avg_fppg"].to_numpy(dtype=float)
    zero = ((salary <= 4500) & (fppg <= 2.5)) | (fppg <= 0.05)
    live = owned.copy()
    live[zero] = 0.0
    rebuilt = allocate_classic_ownership(features, np.where(live > 0.0, np.log(live + 0.3), -6.0))
    rebuilt[zero] = 0.0
    rebuilt = allocate_classic_ownership(features, np.where(rebuilt > 0.0, np.log(rebuilt + 0.3), -6.0))
    rebuilt[zero] = 0.0
    return np.clip(rebuilt, 0.0, 100.0)


def _training_dataset(n_slates: int = 4, seed: int = 11) -> pd.DataFrame:
    rows = []
    for slate_idx in range(n_slates):
        pool = _classic_pool(seed + 13 * slate_idx)
        date = f"2026-09-{10 + 7 * slate_idx:02d}"
        features = prepare_feature_frame(pool, slate_type="Classic")
        for contest_type in ("cash", "mid_gpp", "large_gpp"):
            actual = _actual_ownership(features, contest_type)
            for idx, (_, player) in enumerate(features.iterrows()):
                record = player.to_dict()
                record.update(
                    {
                        "slate_key": f"classic-{date}",
                        "slate_date": date,
                        "contest_id": f"{contest_type}-{date}",
                        "contest_type": contest_type,
                        "actual_own_pct": float(actual[idx]),
                    }
                )
                rows.append(record)
    return pd.DataFrame(rows)


def _tier_means(frame: pd.DataFrame, column: str) -> dict[str, float]:
    pctile = pd.to_numeric(frame["salary_pctile"], errors="coerce").fillna(0.5)
    means = {}
    for name, low, high in (("low", 0.0, 0.33), ("mid", 0.33, 0.67), ("high", 0.67, 1.01)):
        subset = frame.loc[(pctile >= low) & (pctile < high), column]
        means[name] = float(pd.to_numeric(subset, errors="coerce").mean())
    return means


def test_prepare_feature_frame_is_idempotent_for_value_and_projection_flags():
    pool = _classic_pool(3)
    first = prepare_feature_frame(pool, slate_type="Classic")
    second = prepare_feature_frame(first, slate_type="Classic")
    assert float(first["value"].mean()) == pytest.approx(float(second["value"].mean()))
    assert float(first["has_proj"].sum()) == pytest.approx(float(second["has_proj"].sum()))
    raw = predict_ownership(pool, slate_type="Classic", contest_type="mid_gpp")
    again = predict_ownership(first, slate_type="Classic", contest_type="mid_gpp")
    assert float((raw["predicted_own_pct"] - again["predicted_own_pct"]).abs().max()) == pytest.approx(
        0.0, abs=1e-9
    )


def test_fitted_scores_stay_on_log_odds_scale_and_calibrate_price_tiers():
    dataset = _training_dataset()
    zero_share = float((dataset["actual_own_pct"] <= 1e-9).mean())
    assert zero_share >= 0.40
    cheap_backups = dataset.loc[(dataset["salary"] <= 4200) & (dataset["avg_fppg"] <= 0.05)]
    assert not cheap_backups.empty
    assert float((cheap_backups["actual_own_pct"] <= 1e-9).mean()) >= 0.90

    cv = leave_one_slate_date_out_cv(dataset)
    fitted = train_model(dataset)
    weights = fitted["models"]["classic"]["weights"]
    assert max(abs(float(value)) for value in weights.values()) < 3.0
    scores = []
    for _, group in dataset.groupby(["slate_key", "contest_type"], sort=False):
        scores.append(
            _score_players(
                group,
                fitted["models"]["classic"],
                str(group["contest_type"].iloc[0]),
                fitted,
                slate_type="Classic",
            )
        )
    score_arr = np.concatenate(scores)
    assert float(np.max(score_arr) - np.min(score_arr)) < 20.0
    assert float(np.std(score_arr)) < 6.0

    held = cv["predictions"]
    pred_means = _tier_means(held, "predicted_own_pct")
    actual_means = _tier_means(held, "actual_own_pct")
    for tier in ("low", "mid", "high"):
        assert pred_means[tier] == pytest.approx(actual_means[tier], rel=0.55, abs=0.45)
    assert pred_means["high"] > pred_means["mid"] > pred_means["low"]
    assert cv["held_out_mae"] <= cv["baseline_mae"] + 1e-9
    assert cv["held_out_spearman"] + 1e-9 >= cv["baseline_spearman"]
    high = (cv["by_price_tier"] or {})["high"]
    assert high["mae"] <= high["baseline_mae"] + 1e-9

    classic_temps = fitted["contest_types"]["classic"]
    assert (
        classic_temps["cash"]["temperature"]
        < classic_temps["mid_gpp"]["temperature"]
        < classic_temps["large_gpp"]["temperature"]
    )
    pool = _classic_pool(99)
    cash = predict_ownership(pool, slate_type="Classic", contest_type="cash", model=fitted)
    large = predict_ownership(pool, slate_type="Classic", contest_type="large_gpp", model=fitted)
    cash_stats = concentration_stats(cash["predicted_own_pct"])
    large_stats = concentration_stats(large["predicted_own_pct"])
    assert cash_stats["top_share"] > large_stats["top_share"]
    assert float(cash["predicted_own_pct"].sum()) == pytest.approx(900.0, abs=1e-6)
    assert (cash["own_low_pct"] <= cash["predicted_own_pct"] + 1e-9).all()
    assert (cash["predicted_own_pct"] <= cash["own_high_pct"] + 1e-9).all()
    assert (cash["own_low_pct"] >= -1e-9).all()
    assert (cash["own_high_pct"] <= 100.0 + 1e-9).all()


def test_progress_cb_emits_training_milestones(tmp_path):
    db_path = tmp_path / "dfs.db"
    model_path = tmp_path / "ownership_model.json"
    dataset = _training_dataset(n_slates=3, seed=5)
    for slate_key, rows in dataset.groupby("slate_key", sort=False):
        snap_rows = []
        for _, player in rows.drop_duplicates(["player_name", "team", "position"]).iterrows():
            snap_rows.append(
                {
                    "slate_key": str(slate_key),
                    "slate_type": "Classic",
                    "slate_date": str(player["slate_date"]),
                    "source_name": "DKSalaries.csv",
                    "player_name": player["player_name"],
                    "position": player["position"],
                    "team": player["team"],
                    "salary": player["salary"],
                    "avg_fppg": player["avg_fppg"],
                    "game_info": player.get("game_info"),
                    "proj_fpts": None,
                    "vegas_game_total": None,
                    "vegas_team_implied": None,
                    "vegas_spread": None,
                    "imported_at": f"{player['slate_date']}T12:00:00Z",
                }
            )
        save_salary_snapshot(snap_rows, db_path)
        for contest_type, contest_rows in rows.groupby("contest_type", sort=False):
            players = []
            for _, player in contest_rows.iterrows():
                players.append(
                    {
                        "player_name": player["player_name"],
                        "position": player["position"],
                        "team": player["team"],
                        "salary": player["salary"],
                        "ownership_pct": float(player["actual_own_pct"]) / 100.0,
                        "actual_fpts": 10.0,
                    }
                )
            entries = {"cash": 400, "mid_gpp": 1800, "large_gpp": 120000}[str(contest_type)]
            name = {
                "cash": "NFL Double Up",
                "mid_gpp": "NFL $12K mini-MAX",
                "large_gpp": "NFL Milly Maker",
            }[str(contest_type)]
            save_contest(
                {
                    "contest_id": f"{contest_type}-{player['slate_date']}",
                    "slate_name": name,
                    "sport": "NFL",
                    "slate_type": "Classic",
                    "contest_date": str(player["slate_date"]),
                    "total_entries": entries,
                    "entry_fee": 5,
                    "cash_cutline": 100,
                    "first_place_score": 140,
                },
                players,
                [],
                db_path,
            )

    messages: list[str] = []
    fitted = train_from_database(db_path, model_path=model_path, progress_cb=messages.append)
    joined = "\n".join(messages)
    assert "Loading archive..." in joined
    assert "Built " in joined and "Classic" in joined and "Showdown slates" in joined
    assert "LOSO-CV fold 1/" in joined
    assert "Fitting final model..." in joined
    assert f"Saved model to {model_path}" in joined
    assert fitted["cv_metrics"]["folds"] >= 2


def test_cli_progress_prints_flush_training_milestones(tmp_path, capsys, monkeypatch):
    db_path = tmp_path / "dfs.db"
    model_path = tmp_path / "ownership_model.json"
    dataset = _training_dataset(n_slates=3, seed=8)
    # Reuse the archive builder from the progress callback test via a tiny SQLite seed.
    from src.ownership_model import load_training_frames, build_training_dataset

    for slate_key, rows in dataset.groupby("slate_key", sort=False):
        snap_rows = []
        for _, player in rows.drop_duplicates(["player_name", "team", "position"]).iterrows():
            snap_rows.append(
                {
                    "slate_key": str(slate_key),
                    "slate_type": "Classic",
                    "slate_date": str(player["slate_date"]),
                    "source_name": "DKSalaries.csv",
                    "player_name": player["player_name"],
                    "position": player["position"],
                    "team": player["team"],
                    "salary": player["salary"],
                    "avg_fppg": player["avg_fppg"],
                    "game_info": player.get("game_info"),
                    "proj_fpts": None,
                    "vegas_game_total": None,
                    "vegas_team_implied": None,
                    "vegas_spread": None,
                    "imported_at": f"{player['slate_date']}T12:00:00Z",
                }
            )
        save_salary_snapshot(snap_rows, db_path)
        for contest_type, contest_rows in rows.groupby("contest_type", sort=False):
            players = [
                {
                    "player_name": player["player_name"],
                    "position": player["position"],
                    "team": player["team"],
                    "salary": player["salary"],
                    "ownership_pct": float(player["actual_own_pct"]) / 100.0,
                    "actual_fpts": 10.0,
                }
                for _, player in contest_rows.iterrows()
            ]
            date = str(contest_rows["slate_date"].iloc[0])
            save_contest(
                {
                    "contest_id": f"{contest_type}-{date}",
                    "slate_name": {
                        "cash": "NFL Double Up",
                        "mid_gpp": "NFL $12K mini-MAX",
                        "large_gpp": "NFL Milly Maker",
                    }[str(contest_type)],
                    "sport": "NFL",
                    "slate_type": "Classic",
                    "contest_date": date,
                    "total_entries": {"cash": 400, "mid_gpp": 1800, "large_gpp": 120000}[str(contest_type)],
                    "entry_fee": 5,
                    "cash_cutline": 100,
                    "first_place_score": 140,
                },
                players,
                [],
                db_path,
            )

    flushed = []
    original_print = print

    def _tracking_print(*args, **kwargs):
        flushed.append(bool(kwargs.get("flush")))
        return original_print(*args, **kwargs)

    monkeypatch.setattr("builtins.print", _tracking_print)
    assert train_cli.main(["--sqlite-path", str(db_path), "--model-path", str(model_path)]) == 0
    out = capsys.readouterr().out
    assert "Loading archive..." in out
    assert "Built " in out
    assert "LOSO-CV fold" in out
    assert "Fitting final model..." in out
    assert "Saved model to" in out
    source = (ROOT / "scripts" / "train_ownership_model.py").read_text(encoding="utf-8")
    assert "flush=True" in source
    assert flushed and all(flushed)
    snapshots, slates, players = load_training_frames(db_path)
    assert not build_training_dataset(snapshots, slates, players).empty


def test_default_model_keeps_cash_sharper_than_large_gpp():
    model = default_model()
    assert (
        model["contest_types"]["cash"]["temperature"]
        < model["contest_types"]["mid_gpp"]["temperature"]
        < model["contest_types"]["large_gpp"]["temperature"]
    )
    assert model["score_fit"]["space"] == "log_odds"
