"""Supervised DraftKings ownership projections.

Training uses only pre-lock salary, FPPG, and optional live projection / Vegas
features. Inference loads ``data/ownership_model.json`` and returns slot-legal
ownership with calibrated low/high bands. Streamlit is not required.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .database import (
    DEFAULT_DB_PATH,
    connect,
    get_salary_snapshots,
    redact_secrets,
    resolve_database_url,
)
from .names import normalize_player_name, person_key
from .presets import ContestPreset
from .slate_week import dk_team

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "data" / "ownership_model.json"
MODEL_VERSION = "1.1.0"
SCHEMA_VERSION = 1
SCORE_FIT_METHOD = "softmax_kl_ridge"
SCORE_FIT_RIDGE = 1.0
SCORE_FIT_STEPS = 360
SCORE_FIT_LR = 0.18
ProgressCb = Optional[Callable[[str], None]]

CONTEST_TYPES = ("cash", "mid_gpp", "large_gpp")
CLASSIC_POSITIONS = ("QB", "RB", "WR", "TE", "DST")
SHOWDOWN_POSITIONS = ("CPT", "FLEX")
FEATURE_NAMES = (
    "salary",
    "salary_pctile",
    "salary_z",
    "pos_salary_rank",
    "pos_salary_z",
    "avg_fppg",
    "value",
    "pos_value_rank",
    "pos_value_z",
    "n_games",
    "n_players",
    "is_qb",
    "is_rb",
    "is_wr",
    "is_te",
    "is_dst",
    "is_cpt",
    "proj_fpts",
    "has_proj",
    "vegas_team_implied",
    "vegas_game_total",
    "has_vegas",
)
OWN_BUCKETS = (
    (0.0, 5.0),
    (5.0, 10.0),
    (10.0, 20.0),
    (20.0, 35.0),
    (35.0, 100.01),
)
PRICE_TIERS = (
    ("low", 0.0, 0.33),
    ("mid", 0.33, 0.67),
    ("high", 0.67, 1.01),
)
CASH_NAME_TOKENS = (
    "double up",
    "double-up",
    "doubleup",
    "50/50",
    "50-50",
    "5050",
    "cash",
)
MIN_PLAYER_OVERLAP = 0.60
DATE_WINDOW_DAYS = 6
CLASSIC_SLOT_TOTAL = 900.0
SHOWDOWN_CPT_TOTAL = 100.0
SHOWDOWN_FLEX_TOTAL = 500.0
PLAYER_CAP = 100.0


def contest_type_from_preset(preset: ContestPreset | str) -> str:
    """Map the active Streamlit preset onto a model contest type."""
    value = preset.value if isinstance(preset, ContestPreset) else str(preset or "")
    key = value.strip().lower()
    if key in {ContestPreset.CLASSIC_CASH.value, ContestPreset.SHOWDOWN_CASH.value, "cash"}:
        return "cash"
    if key in {ContestPreset.CLASSIC_LARGE_GPP.value, ContestPreset.SHOWDOWN_GPP.value, "large_gpp"}:
        return "large_gpp"
    if key in {ContestPreset.CLASSIC_SMALL_GPP.value, "mid_gpp"}:
        return "mid_gpp"
    if "cash" in key:
        return "cash"
    if "large" in key:
        return "large_gpp"
    return "mid_gpp"


def classify_contest_type(slate_name: object = "", total_entries: object = None) -> str:
    """Cash from the contest name; otherwise mid-field vs large-field GPP."""
    name = str(slate_name or "").casefold()
    if any(token in name for token in CASH_NAME_TOKENS):
        return "cash"
    entries = _optional_float(total_entries)
    if entries is not None and entries >= 5000:
        return "large_gpp"
    if entries is not None and entries >= 500:
        return "mid_gpp"
    if entries is not None and entries > 0:
        return "mid_gpp"
    return "mid_gpp"


def model_position(slate_type: object, position: object) -> str:
    """Classic keeps QB/RB/WR/TE/DST. Showdown maps CPT to CPT and everything else to FLEX."""
    kind = _slate_type_label(slate_type)
    raw = str(position or "").split("/")[0].strip().upper()
    if raw == "DEF":
        raw = "DST"
    if kind == "Showdown":
        return "CPT" if raw == "CPT" else "FLEX"
    return raw if raw in CLASSIC_POSITIONS else raw


def default_model() -> dict[str, Any]:
    """Sensible calibrated weights used when the archive has not been refit yet."""
    classic_weights = {
        "salary": 0.18,
        "salary_pctile": 0.55,
        "salary_z": 0.22,
        "pos_salary_rank": -0.35,
        "pos_salary_z": 0.28,
        "avg_fppg": 0.42,
        "value": 0.70,
        "pos_value_rank": -0.40,
        "pos_value_z": 0.30,
        "n_games": -0.04,
        "n_players": -0.01,
        "is_qb": 0.0,
        "is_rb": 0.05,
        "is_wr": 0.08,
        "is_te": -0.04,
        "is_dst": 0.0,
        "is_cpt": 0.0,
        "proj_fpts": 0.38,
        "has_proj": 0.0,
        "vegas_team_implied": 0.12,
        "vegas_game_total": 0.04,
        "has_vegas": 0.0,
    }
    cpt_weights = dict(classic_weights)
    cpt_weights.update({"value": 0.85, "avg_fppg": 0.50, "salary": 0.10, "is_cpt": 0.0})
    flex_weights = dict(classic_weights)
    flex_weights.update({"value": 0.62, "salary": 0.14, "pos_salary_rank": -0.28})
    contest = {
        "cash": {
            "temperature": 0.62,
            "value_sensitivity": 1.35,
            "salary_sensitivity": 1.15,
            "upside_lift": 0.0,
        },
        "mid_gpp": {
            "temperature": 1.00,
            "value_sensitivity": 1.00,
            "salary_sensitivity": 1.00,
            "upside_lift": 0.12,
        },
        "large_gpp": {
            "temperature": 1.48,
            "value_sensitivity": 0.82,
            "salary_sensitivity": 0.70,
            "upside_lift": 0.38,
        },
    }
    uncertainty = {
        "Classic": _default_uncertainty_table(width=7.5),
        "Showdown": _default_uncertainty_table(width=8.5),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "model_version": MODEL_VERSION,
        "trained_at": "2026-12-23T00:00:00Z",
        "source": "default",
        "feature_names": list(FEATURE_NAMES),
        "sample_sizes": {
            "classic": {"cash": 0, "mid_gpp": 0, "large_gpp": 0, "slates": 0, "players": 0},
            "showdown": {"cash": 0, "mid_gpp": 0, "large_gpp": 0, "slates": 0, "players": 0},
        },
        "regularization": {
            "classic_cash": {
                "method": "blend_showdown_cash_shift_and_classic_cash",
                "classic_cash_samples": 0,
                "showdown_cash_samples": 0,
                "showdown_gpp_samples": 0,
                "note": "Default artifact; refit on the local archive to replace these counts.",
            }
        },
        "models": {
            "classic": {"weights": classic_weights, "bias": 0.0},
            "showdown_cpt": {"weights": cpt_weights, "bias": 0.0},
            "showdown_flex": {"weights": flex_weights, "bias": 0.0},
        },
        "contest_types": contest,
        "score_fit": {
            "method": SCORE_FIT_METHOD,
            "space": "log_odds",
            "ridge": SCORE_FIT_RIDGE,
            "note": (
                "Score weights are fit by within-slot softmax cross-entropy "
                "with L2 shrinkage toward the default log-odds prior."
            ),
        },
        "uncertainty": uncertainty,
        "cv_metrics": {
            "held_out_mae": None,
            "held_out_spearman": None,
            "baseline_mae": None,
            "baseline_spearman": None,
            "folds": 0,
        },
    }


def load_model(path: Optional[str | Path] = None) -> dict[str, Any]:
    """Load a JSON artifact, falling back to the committed default weights."""
    model_path = Path(path) if path else DEFAULT_MODEL_PATH
    if not model_path.is_file():
        return default_model()
    with model_path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or "models" not in payload:
        return default_model()
    merged = default_model()
    merged.update(payload)
    return merged


def save_model(model: Mapping[str, Any], path: Optional[str | Path] = None) -> Path:
    """Write a versioned JSON artifact."""
    model_path = Path(path) if path else DEFAULT_MODEL_PATH
    model_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(model)
    payload.setdefault("schema_version", SCHEMA_VERSION)
    payload.setdefault("model_version", MODEL_VERSION)
    with model_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return model_path


def capped_allocate(
    scores: Sequence[float],
    total: float,
    cap: float = PLAYER_CAP,
) -> np.ndarray:
    """Project scores onto a capped simplex: each value in [0, cap], sum = total.

    When ``n * cap < total`` the cap binds and the sum is ``n * cap``. Empty
    input returns an empty array. Non-finite scores are treated as zero.
    """
    values = np.asarray(list(scores), dtype=float)
    n = int(values.size)
    if n == 0:
        return values
    target = float(total)
    ceiling = float(cap)
    if not math.isfinite(target) or target <= 0 or ceiling <= 0:
        return np.zeros(n, dtype=float)
    target = min(target, n * ceiling)
    clean = np.where(np.isfinite(values), values, 0.0)
    shifted = clean - np.max(clean)
    weights = np.exp(np.clip(shifted, -60.0, 60.0))
    if float(weights.sum()) <= 0:
        weights = np.ones(n, dtype=float)
    alloc = np.zeros(n, dtype=float)
    free = np.ones(n, dtype=bool)
    remaining = target
    for _ in range(n + 2):
        if remaining <= 1e-12 or not bool(free.any()):
            break
        active = weights[free]
        mass = float(active.sum())
        if mass <= 0:
            share = np.full(int(free.sum()), remaining / float(free.sum()))
        else:
            share = remaining * (active / mass)
        overflow = share > ceiling + 1e-12
        free_idx = np.flatnonzero(free)
        if not bool(overflow.any()):
            alloc[free_idx] = share
            remaining = 0.0
            break
        capped_idx = free_idx[overflow]
        alloc[capped_idx] = ceiling
        free[capped_idx] = False
        remaining = target - float(alloc.sum())
    alloc = np.clip(alloc, 0.0, ceiling)
    shortfall = target - float(alloc.sum())
    if shortfall > 1e-8:
        room = np.maximum(ceiling - alloc, 0.0)
        room_total = float(room.sum())
        if room_total > 0:
            alloc = alloc + shortfall * (room / room_total)
    return np.clip(alloc, 0.0, ceiling)


def allocate_classic_ownership(frame: pd.DataFrame, scores: Sequence[float]) -> np.ndarray:
    """Classic slot allocation summing to 900% when the slate is large enough.

    QB 100%, DST 100%, then 200% RB / 300% WR / 100% TE with a 100% player cap,
    then the remaining 100% FLEX across RB/WR/TE under the residual cap.
    Tiny slates allocate as much as the player caps allow and do not crash.
    """
    n = len(frame)
    owned = np.zeros(n, dtype=float)
    if n == 0:
        return owned
    positions = [_classic_position(value) for value in frame["position"].tolist()]
    score_arr = np.asarray(list(scores), dtype=float)
    if score_arr.size != n:
        score_arr = np.zeros(n, dtype=float)

    def _fill(mask: np.ndarray, total: float) -> None:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return
        owned[idx] = capped_allocate(score_arr[idx], total, PLAYER_CAP)

    pos_arr = np.asarray(positions)
    _fill(pos_arr == "QB", 100.0)
    _fill(pos_arr == "DST", 100.0)
    skill_targets = {"RB": 200.0, "WR": 300.0, "TE": 100.0}
    for position, total in skill_targets.items():
        _fill(pos_arr == position, total)

    flex_mask = np.isin(pos_arr, ["RB", "WR", "TE"])
    flex_idx = np.flatnonzero(flex_mask)
    if flex_idx.size:
        residual_cap = np.maximum(PLAYER_CAP - owned[flex_idx], 0.0)
        flex_total = min(100.0, float(residual_cap.sum()))
        if flex_total > 0:
            extra = _capped_allocate_variable(score_arr[flex_idx], flex_total, residual_cap)
            owned[flex_idx] = owned[flex_idx] + extra
    return np.clip(owned, 0.0, PLAYER_CAP)


def predict_ownership(
    players: pd.DataFrame,
    *,
    slate_type: str = "Classic",
    contest_type: str = "mid_gpp",
    model: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    """Return one row per player with predicted ownership and uncertainty bands."""
    artifact = dict(model) if model is not None else load_model()
    kind = _slate_type_label(slate_type)
    contest = contest_type if contest_type in CONTEST_TYPES else "mid_gpp"
    prepared = prepare_feature_frame(players, slate_type=kind)
    if prepared.empty:
        return prepared
    if kind == "Showdown":
        predicted = _predict_showdown(prepared, contest, artifact)
    else:
        predicted = _predict_classic(prepared, contest, artifact)
    bands = _uncertainty_bands(predicted, kind, artifact)
    predicted["own_low_pct"] = bands[0]
    predicted["own_high_pct"] = bands[1]
    predicted["contest_type"] = contest
    predicted["slate_type"] = kind
    predicted["model_version"] = str(artifact.get("model_version") or MODEL_VERSION)
    return predicted


def prepare_feature_frame(players: pd.DataFrame, *, slate_type: str = "Classic") -> pd.DataFrame:
    """Build strictly pre-lock model features from a salary pool or snapshot rows."""
    if players is None or players.empty:
        return pd.DataFrame()
    kind = _slate_type_label(slate_type)
    frame = players.copy()
    frame["player_name"] = _column(frame, ("player_name", "Name")).astype(str).str.strip()
    frame["team"] = _column(frame, ("team", "TeamAbbrev")).astype(str).str.strip().str.upper()
    raw_position = _column(frame, ("position", "RosterSlot", "Roster Position", "Position"))
    frame["position"] = [model_position(kind, value) for value in raw_position]
    frame["salary"] = pd.to_numeric(_column(frame, ("salary", "Salary")), errors="coerce")
    frame["avg_fppg"] = pd.to_numeric(
        _column(frame, ("avg_fppg", "AvgPointsPerGame")), errors="coerce"
    )
    frame["proj_fpts"] = pd.to_numeric(
        _column(frame, ("proj_fpts", "Projection")), errors="coerce"
    )
    frame["vegas_team_implied"] = pd.to_numeric(
        _column(frame, ("vegas_team_implied",)), errors="coerce"
    )
    frame["vegas_game_total"] = pd.to_numeric(
        _column(frame, ("vegas_game_total",)), errors="coerce"
    )
    frame = frame.loc[
        frame["player_name"].ne("")
        & frame["team"].ne("")
        & frame["position"].ne("")
        & frame["salary"].notna()
    ].copy()
    if frame.empty:
        return frame
    frame = frame.drop_duplicates(["player_name", "team", "position"], keep="first")
    n_players = int(len(frame))
    n_games = _n_games(frame)
    salary = frame["salary"].astype(float)
    fppg = frame["avg_fppg"].fillna(0.0).astype(float)
    proj, has_proj = _projection_presence(frame, players)
    blended_points = proj.where(has_proj, fppg).astype(float)
    value = blended_points / (salary / 1000.0).replace(0.0, np.nan)
    value = value.fillna(0.0)
    frame["salary_pctile"] = salary.rank(method="average", pct=True).fillna(0.5)
    frame["salary_z"] = _zscore(salary)
    frame["avg_fppg"] = fppg
    frame["value"] = value
    frame["n_games"] = float(n_games)
    frame["n_players"] = float(n_players)
    frame["pos_salary_rank"] = frame.groupby("position")["salary"].rank(
        method="average", ascending=False
    )
    frame["pos_salary_z"] = frame.groupby("position")["salary"].transform(_zscore)
    frame["pos_value_rank"] = frame.groupby("position")["value"].rank(
        method="average", ascending=False
    )
    frame["pos_value_z"] = frame.groupby("position")["value"].transform(_zscore)
    frame["is_qb"] = (frame["position"] == "QB").astype(float)
    frame["is_rb"] = (frame["position"] == "RB").astype(float)
    frame["is_wr"] = (frame["position"] == "WR").astype(float)
    frame["is_te"] = (frame["position"] == "TE").astype(float)
    frame["is_dst"] = (frame["position"] == "DST").astype(float)
    frame["is_cpt"] = (frame["position"] == "CPT").astype(float)
    frame["has_proj"] = has_proj.astype(float)
    frame["proj_fpts"] = proj.where(has_proj, 0.0).fillna(0.0)
    vegas_team, vegas_total, has_vegas = _vegas_presence(frame, players)
    frame["has_vegas"] = has_vegas.astype(float)
    frame["vegas_team_implied"] = vegas_team.where(has_vegas, 0.0).fillna(0.0)
    frame["vegas_game_total"] = vegas_total.where(has_vegas, 0.0).fillna(0.0)
    frame["slate_type"] = kind
    return frame.reset_index(drop=True)


def apply_predictions_to_pool(
    pool: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    showdown: bool,
    override_keys: Optional[Iterable[tuple[str, str]]] = None,
) -> pd.DataFrame:
    """Write model ownership onto salary rows the user has not overridden."""
    if pool is None or pool.empty:
        return pool
    updated = pool.copy()
    if "Ownership" not in updated.columns:
        updated["Ownership"] = pd.Series(pd.NA, index=updated.index, dtype="Float64")
    for column in ("OwnLow", "OwnHigh", "CptOwn", "ContestType"):
        if column not in updated.columns:
            updated[column] = pd.Series(pd.NA, index=updated.index, dtype="Float64") if column != "ContestType" else ""
    if predictions is None or predictions.empty:
        return updated
    overrides = set(override_keys or ())
    lookup = _prediction_lookup(predictions, showdown=showdown)
    contest = ""
    if "contest_type" in predictions.columns and len(predictions):
        contest = str(predictions["contest_type"].iloc[0] or "")
    for idx, row in updated.iterrows():
        key = person_key(row.get("Name"), row.get("TeamAbbrev"), row.get("Position"))
        slot = _pool_slot(row, showdown=showdown)
        payload = lookup.get((key, slot)) or lookup.get((key, "FLEX" if showdown else slot))
        if payload is None:
            continue
        displayed = payload["predicted_own_pct"]
        if key in overrides:
            current = pd.to_numeric(row.get("Ownership"), errors="coerce")
            if pd.notna(current):
                displayed = float(current) * 100.0 if float(current) <= 1.0 else float(current)
        low = min(payload["own_low_pct"], displayed)
        high = max(payload["own_high_pct"], displayed)
        updated.at[idx, "OwnLow"] = max(0.0, low) / 100.0
        updated.at[idx, "OwnHigh"] = min(100.0, high) / 100.0
        updated.at[idx, "ContestType"] = contest
        if showdown:
            cpt_payload = lookup.get((key, "CPT"))
            if cpt_payload is not None:
                updated.at[idx, "CptOwn"] = cpt_payload["predicted_own_pct"] / 100.0
        if key in overrides:
            continue
        updated.at[idx, "Ownership"] = payload["predicted_own_pct"] / 100.0
    return updated


def prediction_rows_from_predictions(
    predictions: pd.DataFrame,
    *,
    slate_key: str,
    slate_date: str = "",
    predicted_at: str = "",
) -> list[dict[str, Any]]:
    """Turn a prediction frame into ``ownership_predictions`` rows."""
    if predictions is None or predictions.empty or not str(slate_key or "").strip():
        return []
    stamp = str(predicted_at or "").strip() or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    rows: list[dict[str, Any]] = []
    for _, row in predictions.iterrows():
        rows.append(
            {
                "slate_key": str(slate_key).strip(),
                "slate_type": str(row.get("slate_type") or "Classic"),
                "slate_date": str(slate_date or row.get("slate_date") or "") or None,
                "contest_type": str(row.get("contest_type") or "mid_gpp"),
                "player_name": str(row.get("player_name") or "").strip(),
                "position": str(row.get("position") or "").strip(),
                "team": str(row.get("team") or "").strip().upper(),
                "predicted_own_pct": _optional_float(row.get("predicted_own_pct")),
                "own_low_pct": _optional_float(row.get("own_low_pct")),
                "own_high_pct": _optional_float(row.get("own_high_pct")),
                "model_version": str(row.get("model_version") or MODEL_VERSION),
                "predicted_at": stamp,
            }
        )
    return [row for row in rows if row["player_name"] and row["position"] and row["team"]]


def ownership_prediction_fingerprint(rows: Sequence[Mapping[str, Any]]) -> str:
    """Stable fingerprint so Streamlit reruns do not rewrite unchanged predictions."""
    if not rows:
        return ""
    parts = [
        str(rows[0].get("slate_key") or ""),
        str(rows[0].get("contest_type") or ""),
        str(rows[0].get("model_version") or ""),
    ]
    for row in rows:
        parts.append(
            "|".join(
                (
                    str(row.get("player_name") or ""),
                    str(row.get("team") or ""),
                    str(row.get("position") or ""),
                    _fmt_num(row.get("predicted_own_pct")),
                    _fmt_num(row.get("own_low_pct")),
                    _fmt_num(row.get("own_high_pct")),
                )
            )
        )
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def player_pool_export_frame(editor_frame: pd.DataFrame, *, contest_type: str) -> pd.DataFrame:
    """Player-pool CSV for Portfolio Studio, including ownership bands."""
    if editor_frame is None or editor_frame.empty:
        return pd.DataFrame(
            columns=[
                "Name",
                "Position",
                "TeamAbbrev",
                "Salary",
                "Proj Own %",
                "Own Low %",
                "Own High %",
                "Contest Type",
            ]
        )
    frame = editor_frame.copy()
    export = pd.DataFrame(
        {
            "Name": frame.get("Name"),
            "Position": frame.get("Position"),
            "TeamAbbrev": frame.get("TeamAbbrev"),
            "Salary": frame.get("Salary"),
            "Projection": frame.get("Projection") if "Projection" in frame.columns else pd.NA,
            "Proj Own %": frame.get("Ownership %") if "Ownership %" in frame.columns else pd.NA,
            "Own Low %": frame.get("Own Low %") if "Own Low %" in frame.columns else pd.NA,
            "Own High %": frame.get("Own High %") if "Own High %" in frame.columns else pd.NA,
            "Contest Type": contest_type,
        }
    )
    if "CPT Own %" in frame.columns:
        export["CPT Own %"] = frame["CPT Own %"]
    return export


def load_training_frames(
    db_path: Optional[str | Path] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read salary snapshots, slates, and player results from SQLite or Postgres."""
    snapshots = get_salary_snapshots(db_path=db_path)
    conn = connect(db_path)
    try:
        slates = pd.read_sql_query("SELECT * FROM slates", conn) if _is_sqlite(conn) else _query_frame(conn, "SELECT * FROM slates")
        players = (
            pd.read_sql_query("SELECT * FROM player_performance", conn)
            if _is_sqlite(conn)
            else _query_frame(conn, "SELECT * FROM player_performance")
        )
    finally:
        conn.close()
    return snapshots, slates, players


def build_training_dataset(
    snapshots: pd.DataFrame,
    slates: pd.DataFrame,
    performances: pd.DataFrame,
) -> pd.DataFrame:
    """Join snapshots to contest ownership without leaking post-lock features.

    Each contest with observed ownership matches the salary snapshot whose
    players cover at least 60% of that contest's rostered names, the slate
    type agrees, and the contest date is within six days. Cash, mid-field
    GPP, and large-field GPP contests on the same slate all contribute rows.
    """
    if snapshots is None or snapshots.empty or slates is None or slates.empty:
        return pd.DataFrame()
    if performances is None or performances.empty:
        return pd.DataFrame()
    snap = snapshots.copy()
    contest = slates.copy()
    results = performances.copy()
    snap["slate_type"] = snap["slate_type"].map(_slate_type_label)
    contest["slate_type"] = contest["slate_type"].map(_slate_type_label)
    snap_index: list[dict[str, Any]] = []
    for slate_key, snap_rows in snap.groupby("slate_key", sort=False):
        snap_type = _slate_type_label(snap_rows["slate_type"].iloc[0])
        snap_date = _parse_date(snap_rows["slate_date"].iloc[0] if "slate_date" in snap_rows.columns else "")
        snap_ids = _player_identities(snap_rows, snap_type, salary=True)
        if not snap_ids:
            continue
        snap_index.append(
            {
                "slate_key": slate_key,
                "rows": snap_rows,
                "slate_type": snap_type,
                "slate_date": snap_date,
                "ids": snap_ids,
                "pool_size": int(len(snap_ids)),
            }
        )
    matched: list[dict[str, Any]] = []
    for _, slate in contest.iterrows():
        contest_type_label = _slate_type_label(slate.get("slate_type"))
        contest_date = _parse_date(slate.get("contest_date"))
        contest_players = results.loc[results["contest_id"] == slate.get("contest_id")]
        contest_players = _owned_performance_rows(contest_players)
        if contest_players.empty:
            continue
        contest_ids = _player_identities(contest_players, contest_type_label, salary=False)
        if not contest_ids:
            continue
        candidates: list[tuple[float, int, int, str, dict[str, Any]]] = []
        for snap_info in snap_index:
            if snap_info["slate_type"] != contest_type_label:
                continue
            date_distance = 0
            snap_date = snap_info["slate_date"]
            if snap_date and contest_date:
                date_distance = abs((contest_date - snap_date).days)
                if date_distance > DATE_WINDOW_DAYS:
                    continue
            overlap = _overlap_ratio(snap_info["ids"], contest_ids)
            if overlap < MIN_PLAYER_OVERLAP:
                continue
            candidates.append(
                (
                    overlap,
                    date_distance,
                    int(snap_info["pool_size"]),
                    str(snap_info["slate_key"]),
                    snap_info,
                )
            )
        if not candidates:
            continue
        candidates.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
        overlap, _distance, _pool, slate_key, snap_info = candidates[0]
        matched.append(
            {
                "slate_key": slate_key,
                "snap": snap_info,
                "slate": slate,
                "players": contest_players,
                "overlap": overlap,
                "contest_type": classify_contest_type(slate.get("slate_name"), slate.get("total_entries")),
            }
        )
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in matched:
        grouped.setdefault((str(item["slate_key"]), str(item["contest_type"])), []).append(item)
    rows: list[dict[str, Any]] = []
    for (slate_key, contest_type), group in grouped.items():
        snap_info = group[0]["snap"]
        snap_rows = snap_info["rows"]
        snap_type = snap_info["slate_type"]
        features = prepare_feature_frame(snap_rows, slate_type=snap_type)
        if features.empty:
            continue
        per_contest: list[list[float]] = []
        weights: list[Optional[float]] = []
        for item in group:
            actual = _actual_ownership_lookup(item["players"], snap_type)
            values = []
            for _, player in features.iterrows():
                actual_pct = _match_actual(actual, player, snap_type)
                values.append(0.0 if actual_pct is None else float(actual_pct))
            per_contest.append(values)
            weights.append(_contest_entry_weight(item["slate"]))
        aggregated = _aggregate_actual_ownership(per_contest, weights)
        representative = group[0]["slate"]
        overlap = max(float(item["overlap"]) for item in group)
        total_entries = _sum_entries(item["slate"] for item in group)
        slate_date = str(snap_rows["slate_date"].iloc[0] or representative.get("contest_date") or "")
        contest_ids = ",".join(str(item["slate"].get("contest_id") or "") for item in group)
        for idx, (_, player) in enumerate(features.iterrows()):
            record = player.to_dict()
            record.update(
                {
                    "slate_key": slate_key,
                    "slate_date": slate_date,
                    "contest_id": contest_ids,
                    "contest_type": contest_type,
                    "actual_own_pct": aggregated[idx],
                    "overlap": overlap,
                    "slate_name": representative.get("slate_name"),
                    "total_entries": total_entries,
                }
            )
            rows.append(record)
    return pd.DataFrame(rows)


def train_model(
    dataset: pd.DataFrame,
    *,
    base_model: Optional[Mapping[str, Any]] = None,
    progress_cb: ProgressCb = None,
) -> dict[str, Any]:
    """Fit contest-type scales and log-odds score weights on a training dataset."""
    artifact = dict(base_model) if base_model is not None else default_model()
    artifact["trained_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    artifact["source"] = "archive"
    sample_sizes = _sample_sizes(dataset)
    artifact["sample_sizes"] = sample_sizes
    artifact["score_fit"] = {
        "method": SCORE_FIT_METHOD,
        "space": "log_odds",
        "ridge": SCORE_FIT_RIDGE,
        "note": (
            "Score weights are fit by within-slot softmax cross-entropy "
            "with L2 shrinkage toward the default log-odds prior."
        ),
    }
    if dataset is None or dataset.empty:
        artifact["source"] = "default"
        return artifact
    _emit(progress_cb, "Fitting Classic score weights...")
    artifact["models"]["classic"] = _fit_score_model(
        dataset.loc[dataset["slate_type"] == "Classic"],
        artifact["models"]["classic"],
    )
    showdown = dataset.loc[dataset["slate_type"] == "Showdown"]
    _emit(progress_cb, "Fitting Showdown CPT/FLEX score weights...")
    artifact["models"]["showdown_cpt"] = _fit_score_model(
        showdown.loc[showdown["position"] == "CPT"],
        artifact["models"]["showdown_cpt"],
    )
    artifact["models"]["showdown_flex"] = _fit_score_model(
        showdown.loc[showdown["position"] == "FLEX"],
        artifact["models"]["showdown_flex"],
    )
    _emit(progress_cb, "Calibrating contest-type temperatures...")
    artifact["contest_types"] = _fit_contest_scales(dataset, artifact)
    artifact["regularization"] = _classic_cash_regularization(sample_sizes, artifact)
    artifact["contest_types"] = _enforce_temperature_order(artifact["contest_types"])
    return artifact


def fit_ownership_model(
    dataset: pd.DataFrame,
    *,
    base_model: Optional[Mapping[str, Any]] = None,
    progress_cb: ProgressCb = None,
) -> dict[str, Any]:
    """Alias for ``train_model`` used by training scripts and tests."""
    return train_model(dataset, base_model=base_model, progress_cb=progress_cb)


def leave_one_slate_date_out_cv(
    dataset: pd.DataFrame,
    *,
    base_model: Optional[Mapping[str, Any]] = None,
    progress_cb: ProgressCb = None,
) -> dict[str, Any]:
    """Leave-one-slate-date-out CV with MAE, Spearman, and a value-rank baseline."""
    empty = {
        "held_out_mae": None,
        "held_out_spearman": None,
        "baseline_mae": None,
        "baseline_spearman": None,
        "folds": 0,
        "by_price_tier": {},
        "residuals": pd.DataFrame(),
        "predictions": pd.DataFrame(),
    }
    if dataset is None or dataset.empty or "slate_date" not in dataset.columns:
        return empty
    dates = [value for value in sorted({str(v) for v in dataset["slate_date"].fillna("")}) if value]
    if len(dates) < 2:
        return empty
    held_rows: list[pd.DataFrame] = []
    fold_total = len(dates)
    for fold_idx, holdout in enumerate(dates, start=1):
        train = dataset.loc[dataset["slate_date"].astype(str) != holdout]
        test = dataset.loc[dataset["slate_date"].astype(str) == holdout]
        if train.empty or test.empty:
            continue
        _emit(progress_cb, f"LOSO-CV fold {fold_idx}/{fold_total} ({holdout})...")
        fitted = train_model(train, base_model=base_model)
        fold = _predict_dataset(test, fitted)
        fold["baseline_own_pct"] = _value_rank_baseline(test)
        held_rows.append(fold)
    if not held_rows:
        return empty
    held = pd.concat(held_rows, ignore_index=True)
    metrics = {
        "held_out_mae": _mae(held["predicted_own_pct"], held["actual_own_pct"]),
        "held_out_spearman": _spearman(held["predicted_own_pct"], held["actual_own_pct"]),
        "baseline_mae": _mae(held["baseline_own_pct"], held["actual_own_pct"]),
        "baseline_spearman": _spearman(held["baseline_own_pct"], held["actual_own_pct"]),
        "folds": len(held_rows),
        "by_price_tier": _calibration_by_price_tier(held),
        "residuals": held,
        "predictions": held,
    }
    return metrics


def run_loso_cv(
    dataset: pd.DataFrame,
    *,
    base_model: Optional[Mapping[str, Any]] = None,
    progress_cb: ProgressCb = None,
) -> dict[str, Any]:
    """Alias for ``leave_one_slate_date_out_cv``."""
    return leave_one_slate_date_out_cv(
        dataset, base_model=base_model, progress_cb=progress_cb
    )


def fit_uncertainty(residuals: pd.DataFrame) -> dict[str, Any]:
    """Empirical 15th/85th residual quantiles by slate type and ownership bucket."""
    tables = {
        "Classic": _default_uncertainty_table(width=7.5),
        "Showdown": _default_uncertainty_table(width=8.5),
    }
    if residuals is None or residuals.empty:
        return tables
    frame = residuals.copy()
    frame["residual"] = pd.to_numeric(frame["actual_own_pct"], errors="coerce") - pd.to_numeric(
        frame["predicted_own_pct"], errors="coerce"
    )
    for slate_type in ("Classic", "Showdown"):
        subset = frame.loc[frame["slate_type"] == slate_type]
        buckets = []
        for low, high in OWN_BUCKETS:
            bucket = subset.loc[
                (subset["predicted_own_pct"] >= low) & (subset["predicted_own_pct"] < high)
            ]
            values = pd.to_numeric(bucket["residual"], errors="coerce").dropna()
            if len(values) >= 4:
                q_low = float(np.quantile(values.to_numpy(), 0.15))
                q_high = float(np.quantile(values.to_numpy(), 0.85))
            else:
                q_low, q_high = -tables[slate_type][0]["half_width"], tables[slate_type][0]["half_width"]
            buckets.append(
                {
                    "pred_low": low,
                    "pred_high": high,
                    "residual_q15": q_low,
                    "residual_q85": q_high,
                    "half_width": max(abs(q_low), abs(q_high), 1.0),
                    "n": int(len(values)),
                }
            )
        tables[slate_type] = buckets
    return tables


def train_from_database(
    db_path: Optional[str | Path] = None,
    *,
    model_path: Optional[str | Path] = None,
    progress_cb: ProgressCb = None,
) -> dict[str, Any]:
    """Load the archive, run LOSO-CV, fit the final model, and write the artifact."""
    _emit(progress_cb, "Loading archive...")
    snapshots, slates, players = load_training_frames(db_path)
    dataset = build_training_dataset(snapshots, slates, players)
    n_rows = 0 if dataset is None else int(len(dataset))
    classic_slates = 0
    showdown_slates = 0
    if dataset is not None and not dataset.empty:
        classic_slates = int(dataset.loc[dataset["slate_type"] == "Classic", "slate_key"].nunique())
        showdown_slates = int(dataset.loc[dataset["slate_type"] == "Showdown", "slate_key"].nunique())
    _emit(
        progress_cb,
        f"Built {n_rows} rows ({classic_slates} Classic, {showdown_slates} Showdown slates)...",
    )
    cv = leave_one_slate_date_out_cv(dataset, progress_cb=progress_cb)
    _emit(progress_cb, "Fitting final model...")
    fitted = train_model(dataset, progress_cb=progress_cb)
    residuals = cv.get("residuals")
    if isinstance(residuals, pd.DataFrame) and not residuals.empty:
        fitted["uncertainty"] = fit_uncertainty(residuals)
        final_pred = _predict_dataset(dataset, fitted)
        fitted["uncertainty"] = fit_uncertainty(
            final_pred.assign(
                residual=final_pred["actual_own_pct"] - final_pred["predicted_own_pct"]
            )
            if residuals.empty
            else residuals
        )
    fitted["cv_metrics"] = {
        "held_out_mae": cv.get("held_out_mae"),
        "held_out_spearman": held_or_none(cv.get("held_out_spearman")),
        "baseline_mae": cv.get("baseline_mae"),
        "baseline_spearman": held_or_none(cv.get("baseline_spearman")),
        "folds": cv.get("folds") or 0,
        "by_price_tier": cv.get("by_price_tier") or {},
        "n_rows": 0 if dataset is None else int(len(dataset)),
        "n_dates": 0
        if dataset is None or dataset.empty
        else int(dataset["slate_date"].nunique()),
    }
    save_model(fitted, model_path)
    saved_to = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    _emit(progress_cb, f"Saved model to {saved_to}...")
    fitted["_cv"] = cv
    fitted["_dataset_rows"] = 0 if dataset is None else int(len(dataset))
    return fitted


def resolve_training_db_path(
    sqlite_path: Optional[str | Path] = None,
    *,
    use_database_url: bool = False,
) -> Optional[Path]:
    """Prefer an explicit SQLite path. ``None`` means use DATABASE_URL helpers."""
    if use_database_url:
        if not resolve_database_url():
            raise RuntimeError("DATABASE_URL is not set.")
        return None
    path = Path(sqlite_path) if sqlite_path else DEFAULT_DB_PATH
    return path


def concentration_stats(values: Sequence[float]) -> dict[str, float]:
    """Top-player share and entropy of a non-negative ownership vector."""
    arr = np.asarray(list(values), dtype=float)
    arr = np.clip(arr, 0.0, None)
    total = float(arr.sum())
    if total <= 0 or arr.size == 0:
        return {"top_share": 0.0, "entropy": 0.0, "hhi": 0.0}
    probs = arr / total
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    return {
        "top_share": float(np.max(probs)),
        "entropy": entropy,
        "hhi": float(np.sum(probs * probs)),
    }


def held_or_none(value: object) -> Optional[float]:
    number = _optional_float(value)
    return number


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _predict_classic(frame: pd.DataFrame, contest: str, artifact: Mapping[str, Any]) -> pd.DataFrame:
    scores = _score_players(
        frame, artifact["models"]["classic"], contest, artifact, slate_type="Classic"
    )
    owned = allocate_classic_ownership(frame, scores)
    out = frame.copy()
    out["predicted_own_pct"] = owned
    return out


def _predict_showdown(frame: pd.DataFrame, contest: str, artifact: Mapping[str, Any]) -> pd.DataFrame:
    out = frame.copy()
    owned = np.zeros(len(out), dtype=float)
    cpt_mask = out["position"].eq("CPT").to_numpy()
    flex_mask = out["position"].eq("FLEX").to_numpy()
    if bool(cpt_mask.any()):
        scores = _score_players(
            out.loc[cpt_mask],
            artifact["models"]["showdown_cpt"],
            contest,
            artifact,
            slate_type="Showdown",
        )
        owned[cpt_mask] = capped_allocate(scores, SHOWDOWN_CPT_TOTAL, PLAYER_CAP)
    if bool(flex_mask.any()):
        scores = _score_players(
            out.loc[flex_mask],
            artifact["models"]["showdown_flex"],
            contest,
            artifact,
            slate_type="Showdown",
        )
        owned[flex_mask] = capped_allocate(scores, SHOWDOWN_FLEX_TOTAL, PLAYER_CAP)
    out["predicted_own_pct"] = owned
    return out


def _scaled_feature_matrix(frame: pd.DataFrame) -> np.ndarray:
    """Scale raw pre-lock features onto a comparable range before scoring."""
    columns = []
    for name in FEATURE_NAMES:
        column = pd.to_numeric(frame[name], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if name == "salary":
            column = column / 1000.0
        elif name in {"avg_fppg", "proj_fpts", "vegas_team_implied", "vegas_game_total"}:
            column = column / 10.0
        elif name == "n_games":
            column = column / 10.0
        elif name == "n_players":
            column = column / 50.0
        elif name in {"pos_salary_rank", "pos_value_rank"}:
            column = column / 10.0
        columns.append(column)
    return np.column_stack(columns) if columns else np.zeros((len(frame), 0))


def _score_players(
    frame: pd.DataFrame,
    spec: Mapping[str, Any],
    contest: str,
    artifact: Mapping[str, Any],
    slate_type: Optional[str] = None,
) -> np.ndarray:
    weights = spec.get("weights") or {}
    bias = float(spec.get("bias") or 0.0)
    scales = _contest_scales(artifact, contest, slate_type)
    temperature = max(float(scales.get("temperature") or 1.0), 0.15)
    value_sensitivity = float(scales.get("value_sensitivity") or 1.0)
    salary_sensitivity = float(scales.get("salary_sensitivity") or 1.0)
    upside_lift = float(scales.get("upside_lift") or 0.0)
    matrix = _scaled_feature_matrix(frame)
    weight_vec = []
    for name in FEATURE_NAMES:
        weight = float(weights.get(name) or 0.0)
        if name in {"value", "pos_value_z", "avg_fppg", "proj_fpts"}:
            weight *= value_sensitivity
        if name in {"salary", "salary_pctile", "salary_z", "pos_salary_z", "pos_salary_rank"}:
            weight *= salary_sensitivity
        weight_vec.append(weight)
    scores = bias + matrix @ np.asarray(weight_vec, dtype=float)
    if upside_lift:
        value = pd.to_numeric(frame["value"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        salary_pctile = pd.to_numeric(frame["salary_pctile"], errors="coerce").fillna(0.5).to_numpy(dtype=float)
        scores = scores + upside_lift * value * (1.0 - salary_pctile)
    return scores / temperature


def _uncertainty_bands(
    predicted: pd.DataFrame,
    slate_type: str,
    artifact: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    tables = (artifact.get("uncertainty") or {}).get(slate_type) or _default_uncertainty_table()
    lows = []
    highs = []
    for value in predicted["predicted_own_pct"].tolist():
        pred = float(value)
        q15, q85 = _bucket_quantiles(tables, pred)
        low = min(pred, max(0.0, pred + q15))
        high = max(pred, min(100.0, pred + q85))
        low = min(low, pred)
        high = max(high, pred)
        lows.append(low)
        highs.append(high)
    return np.asarray(lows, dtype=float), np.asarray(highs, dtype=float)


def _bucket_quantiles(tables: Sequence[Mapping[str, Any]], predicted: float) -> tuple[float, float]:
    for bucket in tables:
        if float(bucket.get("pred_low", 0.0)) <= predicted < float(bucket.get("pred_high", 100.01)):
            q15 = float(bucket.get("residual_q15", -float(bucket.get("half_width") or 8.0)))
            q85 = float(bucket.get("residual_q85", float(bucket.get("half_width") or 8.0)))
            if q15 > 0:
                q15 = -abs(q15)
            if q85 < 0:
                q85 = abs(q85)
            return q15, q85
    return -8.0, 8.0


def _capped_allocate_variable(
    scores: Sequence[float],
    total: float,
    caps: Sequence[float],
) -> np.ndarray:
    values = np.asarray(list(scores), dtype=float)
    ceilings = np.clip(np.asarray(list(caps), dtype=float), 0.0, PLAYER_CAP)
    n = int(values.size)
    if n == 0:
        return values
    target = min(float(total), float(ceilings.sum()))
    if target <= 0:
        return np.zeros(n, dtype=float)
    clean = np.where(np.isfinite(values), values, 0.0)
    shifted = clean - np.max(clean)
    weights = np.exp(np.clip(shifted, -60.0, 60.0))
    alloc = np.zeros(n, dtype=float)
    free = ceilings > 1e-12
    remaining = target
    for _ in range(n + 2):
        if remaining <= 1e-12 or not bool(free.any()):
            break
        active = weights[free]
        mass = float(active.sum())
        share = (
            np.full(int(free.sum()), remaining / float(free.sum()))
            if mass <= 0
            else remaining * (active / mass)
        )
        free_idx = np.flatnonzero(free)
        overflow = share > ceilings[free_idx] + 1e-12
        if not bool(overflow.any()):
            alloc[free_idx] = share
            remaining = 0.0
            break
        capped_idx = free_idx[overflow]
        alloc[capped_idx] = ceilings[capped_idx]
        free[capped_idx] = False
        remaining = target - float(alloc.sum())
    alloc = np.minimum(np.clip(alloc, 0.0, None), ceilings)
    shortfall = target - float(alloc.sum())
    if shortfall > 1e-8:
        room = np.maximum(ceilings - alloc, 0.0)
        room_total = float(room.sum())
        if room_total > 0:
            alloc = alloc + shortfall * (room / room_total)
    return np.minimum(np.clip(alloc, 0.0, None), ceilings)


def _fit_score_model(dataset: pd.DataFrame, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Fit log-odds score weights with within-slot softmax cross-entropy.

    Inference allocates ownership with a softmax over these scores, so the
    training target has to live on the same log-odds scale. Fitting ridge
    regression to raw 0..100 ownership made scores O(5..40); softmax then
    turned small linear gaps into huge concentration ratios.
    """
    weights = dict(spec.get("weights") or {})
    bias = float(spec.get("bias") or 0.0)
    prior = np.array([float(weights.get(name) or 0.0) for name in FEATURE_NAMES], dtype=float)
    if dataset is None or dataset.empty or "actual_own_pct" not in dataset.columns:
        return {"weights": weights, "bias": bias}
    frame = dataset.dropna(subset=["actual_own_pct"]).copy().reset_index(drop=True)
    if len(frame) < 8:
        return {"weights": weights, "bias": bias}
    groups = _ownership_slot_groups(frame)
    if not groups:
        return {"weights": weights, "bias": bias}
    x = _scaled_feature_matrix(frame)
    fitted = _fit_softmax_kl_weights(x, groups, prior)
    new_weights = {name: float(fitted[i]) for i, name in enumerate(FEATURE_NAMES)}
    return {"weights": new_weights, "bias": bias}


def _ownership_slot_groups(frame: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Actual ownership shares inside each slate / contest / slot group."""
    actual = pd.to_numeric(frame["actual_own_pct"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    contest_col = "contest_id" if "contest_id" in frame.columns else "contest_type"
    keys = [name for name in ("slate_key", contest_col, "position") if name in frame.columns]
    groups: list[tuple[np.ndarray, np.ndarray]] = []
    if not keys:
        mass = actual
        total = float(mass.sum())
        if len(frame) >= 2 and total > 1e-9:
            groups.append((np.arange(len(frame)), mass / total))
        return groups
    for _, group in frame.groupby(keys, sort=False):
        idx = group.index.to_numpy()
        mass = np.clip(actual[idx], 0.0, None)
        total = float(mass.sum())
        if idx.size < 2 or total <= 1e-9:
            continue
        groups.append((idx, mass / total))
    return groups


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = np.asarray(scores, dtype=float) - float(np.max(scores))
    weights = np.exp(np.clip(shifted, -60.0, 60.0))
    mass = float(weights.sum())
    if mass <= 0:
        return np.full(weights.shape, 1.0 / max(int(weights.size), 1))
    return weights / mass


def _fit_softmax_kl_weights(
    features: np.ndarray,
    groups: Sequence[tuple[np.ndarray, np.ndarray]],
    prior: np.ndarray,
) -> np.ndarray:
    """Minimize mean within-slot cross-entropy plus L2 shrinkage to the prior."""
    weights = np.asarray(prior, dtype=float).copy()
    moment = np.zeros_like(weights)
    velocity = np.zeros_like(weights)
    n_groups = max(len(groups), 1)
    beta1 = 0.9
    beta2 = 0.999
    for step in range(1, SCORE_FIT_STEPS + 1):
        grad = SCORE_FIT_RIDGE * (weights - prior)
        for idx, target in groups:
            predicted = _softmax(features[idx] @ weights)
            grad = grad + (features[idx].T @ (predicted - target)) / n_groups
        moment = beta1 * moment + (1.0 - beta1) * grad
        velocity = beta2 * velocity + (1.0 - beta2) * (grad * grad)
        moment_hat = moment / (1.0 - beta1 ** step)
        velocity_hat = velocity / (1.0 - beta2 ** step)
        weights = weights - SCORE_FIT_LR * moment_hat / (np.sqrt(velocity_hat) + 1e-8)
    return weights


def _contest_scales(
    artifact: Mapping[str, Any],
    contest: str,
    slate_type: Optional[str] = None,
) -> dict[str, Any]:
    defaults = default_model()["contest_types"]
    scales = dict(defaults.get(contest) or defaults["mid_gpp"])
    stored = artifact.get("contest_types") or {}
    top = stored.get(contest)
    if isinstance(top, Mapping) and "temperature" in top:
        scales.update(dict(top))
    if slate_type:
        nested_key = "showdown" if _slate_type_label(slate_type) == "Showdown" else "classic"
        nested = stored.get(nested_key)
        if isinstance(nested, Mapping) and isinstance(nested.get(contest), Mapping):
            scales.update(dict(nested[contest]))
    return scales


def _temperature_grid(contest: str) -> tuple[float, ...]:
    if contest == "cash":
        return (0.42, 0.50, 0.58, 0.62, 0.70, 0.78, 0.86)
    if contest == "large_gpp":
        return (1.20, 1.32, 1.42, 1.48, 1.60, 1.72, 1.85)
    return (0.80, 0.90, 1.00, 1.10, 1.20, 1.30)


def _ordered_temperatures(cash: float, mid: float, large: float) -> tuple[float, float, float]:
    cash_t = float(np.clip(cash, 0.40, 0.90))
    large_t = float(np.clip(large, 1.20, 1.95))
    mid_t = float(np.clip(mid, 0.70, 1.40))
    if mid_t <= cash_t:
        mid_t = min(1.40, cash_t + 0.08)
    if large_t <= mid_t:
        large_t = min(1.95, mid_t + 0.08)
    if mid_t <= cash_t:
        cash_t = max(0.40, mid_t - 0.08)
    return cash_t, mid_t, large_t


def _enforce_temperature_order(scales: Mapping[str, Any]) -> dict[str, Any]:
    updated = {key: (dict(value) if isinstance(value, Mapping) else value) for key, value in scales.items()}
    blocks = [updated]
    for nested_key in ("classic", "showdown"):
        nested = updated.get(nested_key)
        if isinstance(nested, dict):
            blocks.append(nested)
    for block in blocks:
        if not all(contest in block and isinstance(block[contest], Mapping) for contest in CONTEST_TYPES):
            continue
        cash_t, mid_t, large_t = _ordered_temperatures(
            float(block["cash"].get("temperature") or 0.62),
            float(block["mid_gpp"].get("temperature") or 1.0),
            float(block["large_gpp"].get("temperature") or 1.48),
        )
        block["cash"] = dict(block["cash"])
        block["mid_gpp"] = dict(block["mid_gpp"])
        block["large_gpp"] = dict(block["large_gpp"])
        block["cash"]["temperature"] = cash_t
        block["mid_gpp"]["temperature"] = mid_t
        block["large_gpp"]["temperature"] = large_t
    return updated


def _slate_contest_mae(
    dataset: pd.DataFrame,
    artifact: Mapping[str, Any],
) -> Optional[float]:
    if dataset is None or dataset.empty:
        return None
    held = _predict_dataset(dataset, artifact)
    return _mae(held["predicted_own_pct"], held["actual_own_pct"])


def _fit_contest_scales(dataset: pd.DataFrame, artifact: Mapping[str, Any]) -> dict[str, Any]:
    defaults = default_model()["contest_types"]
    scales = {key: dict(value) for key, value in defaults.items()}
    stored = artifact.get("contest_types") or {}
    for contest in CONTEST_TYPES:
        if isinstance(stored.get(contest), Mapping):
            scales[contest].update(dict(stored[contest]))
    if dataset is None or dataset.empty:
        return _enforce_temperature_order(scales)

    nested: dict[str, dict[str, dict[str, Any]]] = {"classic": {}, "showdown": {}}
    for slate_type, nested_key in (("Classic", "classic"), ("Showdown", "showdown")):
        slate_rows = dataset.loc[dataset["slate_type"] == slate_type]
        chosen = {
            contest: float(scales[contest]["temperature"])
            for contest in CONTEST_TYPES
        }
        if not slate_rows.empty:
            for contest in CONTEST_TYPES:
                subset = slate_rows.loc[slate_rows["contest_type"] == contest]
                if subset.empty:
                    continue
                best_temp = chosen[contest]
                best_mae = None
                for temp in _temperature_grid(contest):
                    trial = dict(artifact)
                    trial_scales = {key: dict(value) for key, value in scales.items()}
                    trial_scales[contest] = dict(trial_scales[contest])
                    trial_scales[contest]["temperature"] = float(temp)
                    trial_nested = {
                        key: {name: dict(params) for name, params in block.items()}
                        for key, block in nested.items()
                    }
                    trial_nested[nested_key] = {
                        name: dict(scales[name]) for name in CONTEST_TYPES
                    }
                    trial_nested[nested_key][contest]["temperature"] = float(temp)
                    trial_scales[nested_key] = trial_nested[nested_key]
                    trial_scales["classic"] = trial_nested.get("classic") or nested["classic"]
                    trial_scales["showdown"] = trial_nested.get("showdown") or nested["showdown"]
                    trial["contest_types"] = trial_scales
                    mae = _slate_contest_mae(subset, trial)
                    if mae is None:
                        continue
                    if best_mae is None or mae < best_mae - 1e-12:
                        best_mae = mae
                        best_temp = float(temp)
                chosen[contest] = best_temp
        cash_t, mid_t, large_t = _ordered_temperatures(
            chosen["cash"], chosen["mid_gpp"], chosen["large_gpp"]
        )
        nested[nested_key] = {
            contest: dict(scales[contest]) for contest in CONTEST_TYPES
        }
        nested[nested_key]["cash"]["temperature"] = cash_t
        nested[nested_key]["mid_gpp"]["temperature"] = mid_t
        nested[nested_key]["large_gpp"]["temperature"] = large_t

    # Keep the historical top-level contest_types map for older artifacts.
    source = nested["classic"] if nested["classic"] else nested["showdown"]
    if source:
        for contest in CONTEST_TYPES:
            scales[contest]["temperature"] = float(source[contest]["temperature"])
    scales["classic"] = nested["classic"]
    scales["showdown"] = nested["showdown"]
    return _enforce_temperature_order(scales)


def _classic_cash_regularization(
    sample_sizes: Mapping[str, Any],
    artifact: Mapping[str, Any],
) -> dict[str, Any]:
    classic = sample_sizes.get("classic") or {}
    showdown = sample_sizes.get("showdown") or {}
    classic_cash = int(classic.get("cash") or 0)
    showdown_cash = int(showdown.get("cash") or 0)
    showdown_gpp = int(showdown.get("mid_gpp") or 0) + int(showdown.get("large_gpp") or 0)
    scales = artifact.get("contest_types") or default_model()["contest_types"]
    if classic_cash < 3 and showdown_cash and showdown_gpp:
        cash_block = scales.get("classic", scales).get("cash", scales["cash"])
        gpp_block = scales.get("showdown", scales).get("large_gpp", scales["large_gpp"])
        mid_block = scales.get("classic", scales).get("mid_gpp", scales["mid_gpp"])
        cash_temp = float(cash_block["temperature"])
        gpp_temp = float(gpp_block["temperature"])
        shift = cash_temp / max(gpp_temp, 1e-6)
        classic_gpp = float(mid_block["temperature"])
        blended = 0.35 * cash_temp + 0.65 * (classic_gpp * shift)
        blended = float(np.clip(blended, 0.45, 0.90))
        scales["cash"]["temperature"] = blended
        if isinstance(scales.get("classic"), dict) and isinstance(scales["classic"].get("cash"), dict):
            scales["classic"]["cash"]["temperature"] = blended
    return {
        "classic_cash": {
            "method": "blend_showdown_cash_shift_and_classic_cash",
            "classic_cash_samples": classic_cash,
            "showdown_cash_samples": showdown_cash,
            "showdown_gpp_samples": showdown_gpp,
            "note": (
                "Classic Cash is regularized toward the Showdown Cash-to-GPP "
                "temperature shift when Classic Cash contests are scarce."
            ),
        }
    }


def _sample_sizes(dataset: pd.DataFrame) -> dict[str, Any]:
    sizes = {
        "classic": {"cash": 0, "mid_gpp": 0, "large_gpp": 0, "slates": 0, "players": 0},
        "showdown": {"cash": 0, "mid_gpp": 0, "large_gpp": 0, "slates": 0, "players": 0},
    }
    if dataset is None or dataset.empty:
        return sizes
    for slate_type, key in (("Classic", "classic"), ("Showdown", "showdown")):
        subset = dataset.loc[dataset["slate_type"] == slate_type]
        sizes[key]["players"] = int(len(subset))
        sizes[key]["slates"] = int(subset["slate_key"].nunique()) if not subset.empty else 0
        for contest in CONTEST_TYPES:
            sizes[key][contest] = int((subset["contest_type"] == contest).sum())
    return sizes


def _predict_dataset(dataset: pd.DataFrame, model: Mapping[str, Any]) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    group_cols = ["slate_key", "contest_type", "slate_type"]
    if "contest_id" in dataset.columns:
        group_cols.append("contest_id")
    for _, group in dataset.groupby(group_cols, sort=False):
        predicted = predict_ownership(
            group,
            slate_type=str(group["slate_type"].iloc[0]),
            contest_type=str(group["contest_type"].iloc[0]),
            model=model,
        )
        merged = group.reset_index(drop=True).copy()
        lookup = {
            (str(row.player_name), str(row.team), str(row.position)): row
            for row in predicted.itertuples(index=False)
        }
        preds = []
        lows = []
        highs = []
        for _, player in merged.iterrows():
            hit = lookup.get((str(player["player_name"]), str(player["team"]), str(player["position"])))
            preds.append(None if hit is None else float(hit.predicted_own_pct))
            lows.append(None if hit is None else float(hit.own_low_pct))
            highs.append(None if hit is None else float(hit.own_high_pct))
        merged["predicted_own_pct"] = preds
        merged["own_low_pct"] = lows
        merged["own_high_pct"] = highs
        rows.append(merged)
    if not rows:
        return dataset.copy()
    return pd.concat(rows, ignore_index=True)


def _value_rank_baseline(dataset: pd.DataFrame) -> list[float]:
    values: list[float] = []
    group_cols = ["slate_key", "contest_type", "slate_type"]
    assigned = pd.Series(np.nan, index=dataset.index, dtype=float)
    for _, group in dataset.groupby(group_cols, sort=False):
        kind = str(group["slate_type"].iloc[0])
        scores = pd.to_numeric(group["value"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if kind == "Showdown":
            owned = np.zeros(len(group), dtype=float)
            positions = group["position"].tolist()
            cpt_idx = [i for i, pos in enumerate(positions) if pos == "CPT"]
            flex_idx = [i for i, pos in enumerate(positions) if pos == "FLEX"]
            if cpt_idx:
                owned[cpt_idx] = capped_allocate(scores[cpt_idx], SHOWDOWN_CPT_TOTAL)
            if flex_idx:
                owned[flex_idx] = capped_allocate(scores[flex_idx], SHOWDOWN_FLEX_TOTAL)
        else:
            owned = allocate_classic_ownership(group, scores)
        assigned.loc[group.index] = owned
    return [float(assigned.loc[idx]) if pd.notna(assigned.loc[idx]) else 0.0 for idx in dataset.index]


def _calibration_by_price_tier(held: pd.DataFrame) -> dict[str, Any]:
    report: dict[str, Any] = {}
    if held is None or held.empty:
        return report
    pctile = pd.to_numeric(held.get("salary_pctile"), errors="coerce").fillna(0.5)
    for name, low, high in PRICE_TIERS:
        mask = (pctile >= low) & (pctile < high)
        subset = held.loc[mask]
        if subset.empty:
            continue
        report[name] = {
            "n": int(len(subset)),
            "mean_predicted": float(pd.to_numeric(subset["predicted_own_pct"], errors="coerce").mean()),
            "mean_actual": float(pd.to_numeric(subset["actual_own_pct"], errors="coerce").mean()),
            "mae": _mae(subset["predicted_own_pct"], subset["actual_own_pct"]),
            "baseline_mae": _mae(subset["baseline_own_pct"], subset["actual_own_pct"]),
        }
    return report


def _prediction_lookup(
    predictions: pd.DataFrame,
    *,
    showdown: bool,
) -> dict[tuple[tuple[str, str], str], dict[str, float]]:
    lookup: dict[tuple[tuple[str, str], str], dict[str, float]] = {}
    for _, row in predictions.iterrows():
        key = person_key(row.get("player_name"), row.get("team"), row.get("position"))
        slot = str(row.get("position") or "")
        payload = {
            "predicted_own_pct": float(row.get("predicted_own_pct") or 0.0),
            "own_low_pct": float(row.get("own_low_pct") or 0.0),
            "own_high_pct": float(row.get("own_high_pct") or 0.0),
        }
        lookup[(key, slot)] = payload
        if showdown and slot == "FLEX":
            lookup[(key, "")] = payload
    return lookup


def _pool_slot(row: Mapping[str, Any], *, showdown: bool) -> str:
    if not showdown:
        return model_position("Classic", row.get("Position") or row.get("Roster Position"))
    raw = row.get("RosterSlot")
    if raw is None or (isinstance(raw, float) and pd.isna(raw)) or str(raw).strip() == "":
        raw = row.get("Roster Position")
    slot = str(raw or "").split("/")[0].strip().upper()
    return "CPT" if slot == "CPT" else "FLEX"


def _owned_performance_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep contest player rows that actually recorded ownership."""
    if frame is None or frame.empty:
        return pd.DataFrame() if frame is None else frame.iloc[0:0]
    if "ownership_pct" not in frame.columns:
        return frame.iloc[0:0]
    owned = pd.to_numeric(frame["ownership_pct"], errors="coerce")
    return frame.loc[owned.notna()].copy()


def _team_token(value: object) -> str:
    return dk_team(value)


def _is_dst_position(position: object) -> bool:
    token = str(position or "").split("/")[0].strip().upper()
    return token in {"DST", "DEF"}


def _overlap_name(name: object, position: object) -> str:
    """Name identity for slate overlap. Standings rows often have no team."""
    if _is_dst_position(position) or person_key(name, None, position)[0] == "dst":
        return normalize_player_name(name)
    return person_key(name, None, position)[0]


def _join_name(name: object, team: object, position: object) -> str:
    """Join key name: team-qualified DST when team is known, else the nickname."""
    club = _team_token(team)
    if _is_dst_position(position) or person_key(name, club or None, position)[0] == "dst":
        if club:
            return f"dst:{club}"
        return normalize_player_name(name) or "dst"
    return person_key(name, None, position)[0]


def _player_identities(frame: pd.DataFrame, slate_type: str, *, salary: bool) -> set[str]:
    identities: set[str] = set()
    name_col = "player_name" if "player_name" in frame.columns else "Name"
    pos_col = "position" if "position" in frame.columns else "Position"
    for _, row in frame.iterrows():
        position = model_position(slate_type, row.get(pos_col))
        if slate_type == "Showdown" and salary and position == "CPT":
            continue
        key = _overlap_name(row.get(name_col), row.get(pos_col))
        if key:
            identities.add(key)
    return identities


def _overlap_ratio(left: set[str], right: set[str]) -> float:
    """Share of contest rostered names that appear in the salary or prediction pool."""
    if not left or not right:
        return 0.0
    return len(left & right) / float(len(right))


def _actual_ownership_lookup(players: pd.DataFrame, slate_type: str) -> dict[tuple[str, str, str], float]:
    lookup: dict[tuple[str, str, str], float] = {}
    owned = _owned_performance_rows(players) if players is not None and "ownership_pct" in getattr(players, "columns", []) else players
    if owned is None or owned.empty:
        return lookup
    for _, row in owned.iterrows():
        own = _ownership_to_pct(row.get("ownership_pct"))
        if own is None:
            continue
        team = _team_token(row.get("team"))
        position = model_position(slate_type, row.get("position"))
        if team:
            key_name = _join_name(row.get("player_name"), team, row.get("position"))
            lookup[(key_name, team, position)] = own
        else:
            key_name = _overlap_name(row.get("player_name"), row.get("position"))
            lookup[(key_name, "", position)] = own
    return lookup


def _match_actual(
    lookup: Mapping[tuple[str, str, str], float],
    player: Mapping[str, Any],
    slate_type: str,
) -> Optional[float]:
    team = _team_token(player.get("team"))
    position = model_position(slate_type, player.get("position"))
    team_name = _join_name(player.get("player_name"), team, player.get("position"))
    fallback_name = _overlap_name(player.get("player_name"), player.get("position"))
    for candidate in (
        (team_name, team, position),
        (fallback_name, "", position),
    ):
        if candidate in lookup:
            return float(lookup[candidate])
    if slate_type == "Showdown":
        football = str(player.get("position") or "")
        for candidate in ((team_name, team, football), (fallback_name, "", football)):
            if candidate in lookup:
                return float(lookup[candidate])
    return None


def _contest_entry_weight(slate: Mapping[str, Any]) -> Optional[float]:
    for key in ("entry_count", "total_entries"):
        entries = _optional_float(slate.get(key) if hasattr(slate, "get") else None)
        if entries is not None and entries > 0:
            return float(entries)
    return None


def _aggregate_actual_ownership(
    per_contest: Sequence[Sequence[float]],
    weights: Sequence[Optional[float]],
) -> list[float]:
    if not per_contest:
        return []
    width = len(per_contest[0])
    use_weights = all(weight is not None and weight > 0 for weight in weights) and len(weights) == len(per_contest)
    totals = [0.0] * width
    weight_sum = 0.0
    for values, weight in zip(per_contest, weights):
        scale = float(weight) if use_weights else 1.0
        weight_sum += scale
        for idx, value in enumerate(values):
            totals[idx] += float(value) * scale
    if weight_sum <= 0:
        return [0.0] * width
    return [total / weight_sum for total in totals]


def _sum_entries(slates: Iterable[Mapping[str, Any]]) -> Optional[float]:
    total = 0.0
    seen = False
    for slate in slates:
        weight = _contest_entry_weight(slate)
        if weight is None:
            continue
        total += weight
        seen = True
    return total if seen else None


def _ownership_to_pct(value: object) -> Optional[float]:
    number = _optional_float(value)
    if number is None:
        return None
    if number <= 1.0:
        return number * 100.0
    return number


def _n_games(frame: pd.DataFrame) -> int:
    if "game_info" in frame.columns:
        games = {str(value).split()[0] for value in frame["game_info"].fillna("") if str(value).strip()}
        if games:
            return len(games)
    if "Game Info" in frame.columns:
        games = {str(value).split()[0] for value in frame["Game Info"].fillna("") if str(value).strip()}
        if games:
            return len(games)
    teams = {str(value).strip().upper() for value in frame.get("team", []) if str(value).strip()}
    return max(1, len(teams) // 2) if teams else 1


def _classic_position(value: object) -> str:
    raw = str(value or "").split("/")[0].strip().upper()
    return "DST" if raw == "DEF" else raw


def _slate_type_label(value: object) -> str:
    return "Showdown" if str(value or "").strip().lower() == "showdown" else "Classic"


def _emit(progress_cb: ProgressCb, message: str) -> None:
    if progress_cb is not None:
        progress_cb(str(message))


def _projection_presence(
    frame: pd.DataFrame,
    original: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Honor live Projection columns, and keep prepared has_proj flags idempotent."""
    live = None
    if "Projection" in original.columns or "Projection" in frame.columns:
        live = pd.to_numeric(_column(frame, ("Projection",)), errors="coerce")
        if bool(live.notna().any()):
            return live, live.notna()
    if "has_proj" in frame.columns:
        has_proj = pd.to_numeric(frame["has_proj"], errors="coerce").fillna(0.0) > 0.5
        proj = pd.to_numeric(_column(frame, ("proj_fpts", "Projection")), errors="coerce")
        return proj, has_proj
    proj = pd.to_numeric(_column(frame, ("proj_fpts", "Projection")), errors="coerce")
    return proj, proj.notna()


def _vegas_presence(
    frame: pd.DataFrame,
    original: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Honor live Vegas columns, and keep prepared has_vegas flags idempotent."""
    team = pd.to_numeric(_column(frame, ("vegas_team_implied",)), errors="coerce")
    total = pd.to_numeric(_column(frame, ("vegas_game_total",)), errors="coerce")
    live_present = (
        ("vegas_team_implied" in original.columns or "vegas_game_total" in original.columns)
        and bool(team.notna().any() or total.notna().any())
        and "has_vegas" not in original.columns
    )
    if live_present:
        return team, total, team.notna() | total.notna()
    if "has_vegas" in frame.columns:
        has_vegas = pd.to_numeric(frame["has_vegas"], errors="coerce").fillna(0.0) > 0.5
        return team, total, has_vegas
    return team, total, team.notna() | total.notna()


def _column(frame: pd.DataFrame, names: Sequence[str]) -> pd.Series:
    for name in names:
        if name in frame.columns:
            return frame[name]
    return pd.Series([None] * len(frame), index=frame.index)


def _zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    std = float(values.std(ddof=0) or 0.0)
    if std <= 1e-12:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - float(values.mean())) / std


def _parse_date(value: object) -> Optional[datetime]:
    text = str(value or "").strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return datetime.strptime(text[:19] if "T" in fmt else text[:10], fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def _optional_float(value: object) -> Optional[float]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(number):
        return None
    return number


def _fmt_num(value: object) -> str:
    number = _optional_float(value)
    return "" if number is None else f"{number:.4f}"


def _mae(predicted: Sequence[Any], actual: Sequence[Any]) -> Optional[float]:
    pred = pd.to_numeric(pd.Series(list(predicted)), errors="coerce")
    truth = pd.to_numeric(pd.Series(list(actual)), errors="coerce")
    mask = pred.notna() & truth.notna()
    if not bool(mask.any()):
        return None
    return float(np.mean(np.abs(pred[mask].to_numpy() - truth[mask].to_numpy())))


def _spearman(predicted: Sequence[Any], actual: Sequence[Any]) -> Optional[float]:
    pred = pd.to_numeric(pd.Series(list(predicted)), errors="coerce")
    truth = pd.to_numeric(pd.Series(list(actual)), errors="coerce")
    mask = pred.notna() & truth.notna()
    if int(mask.sum()) < 2:
        return None
    corr = pred[mask].rank().corr(truth[mask].rank())
    if corr is None or (isinstance(corr, float) and pd.isna(corr)):
        return None
    return float(corr)


def _default_uncertainty_table(width: float = 8.0) -> list[dict[str, Any]]:
    rows = []
    for low, high in OWN_BUCKETS:
        half = width if high <= 20 else width + 2.0
        rows.append(
            {
                "pred_low": low,
                "pred_high": high,
                "residual_q15": -half,
                "residual_q85": half,
                "half_width": half,
                "n": 0,
            }
        )
    return rows


def _is_sqlite(conn: Any) -> bool:
    return conn.__class__.__name__ == "Connection" or hasattr(conn, "row_factory") and not hasattr(conn, "_conn")


def _query_frame(conn: Any, sql: str) -> pd.DataFrame:
    cursor = conn.execute(sql)
    columns = [str(item[0]) for item in (cursor.description or ())]
    rows = cursor.fetchall()
    if not rows:
        return pd.DataFrame(columns=columns)
    if isinstance(rows[0], Mapping):
        return pd.DataFrame(list(rows), columns=columns)
    return pd.DataFrame([tuple(row) for row in rows], columns=columns)


def safe_training_error(exc: BaseException) -> str:
    """Redact credentials from a training or database error."""
    return redact_secrets(exc, resolve_database_url())
