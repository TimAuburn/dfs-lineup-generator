"""Slot-sum invariants, contest-type shift, live features, and LOSO-CV."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from src.database import save_contest, save_salary_snapshot
from src.ownership_model import (
    allocate_classic_ownership,
    build_training_dataset,
    capped_allocate,
    classify_contest_type,
    concentration_stats,
    contest_type_from_preset,
    leave_one_slate_date_out_cv,
    load_model,
    predict_ownership,
    prepare_feature_frame,
    train_from_database,
    train_model,
)
from src.parser import parse_dk_csv
from src.presets import ContestPreset
from src.salary_history import snapshot_rows_from_pool

CLASSIC = Path(__file__).parent / "mock_dk_salaries.csv"
SHOWDOWN = Path(__file__).parent / "mock_dk_showdown.csv"
ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "train_ownership_model",
    ROOT / "scripts" / "train_ownership_model.py",
)
train_cli = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(train_cli)


def _classic_pred(contest_type: str = "mid_gpp", **kwargs) -> pd.DataFrame:
    pool = parse_dk_csv(CLASSIC)
    return predict_ownership(pool, slate_type="Classic", contest_type=contest_type, **kwargs)


def _showdown_pred(contest_type: str = "mid_gpp", **kwargs) -> pd.DataFrame:
    pool = parse_dk_csv(SHOWDOWN)
    return predict_ownership(pool, slate_type="Showdown", contest_type=contest_type, **kwargs)


def _assert_bands(frame: pd.DataFrame) -> None:
    assert (frame["predicted_own_pct"] >= -1e-9).all()
    assert (frame["predicted_own_pct"] <= 100 + 1e-9).all()
    assert (frame["own_low_pct"] >= -1e-9).all()
    assert (frame["own_high_pct"] <= 100 + 1e-9).all()
    assert (frame["own_low_pct"] <= frame["predicted_own_pct"] + 1e-9).all()
    assert (frame["predicted_own_pct"] <= frame["own_high_pct"] + 1e-9).all()


def test_preset_and_contest_name_map_to_model_contest_types():
    assert contest_type_from_preset(ContestPreset.CLASSIC_CASH) == "cash"
    assert contest_type_from_preset(ContestPreset.SHOWDOWN_CASH) == "cash"
    assert contest_type_from_preset(ContestPreset.CLASSIC_SMALL_GPP) == "mid_gpp"
    assert contest_type_from_preset(ContestPreset.CLASSIC_LARGE_GPP) == "large_gpp"
    assert contest_type_from_preset(ContestPreset.SHOWDOWN_GPP) == "large_gpp"
    assert classify_contest_type("NFL Double Up", 800) == "cash"
    assert classify_contest_type("NFL 50/50", 200) == "cash"
    assert classify_contest_type("NFL $15K mini-MAX", 1200) == "mid_gpp"
    assert classify_contest_type("NFL Milly Maker", 150000) == "large_gpp"


def test_classic_slot_sums_and_player_caps():
    pred = _classic_pred("cash")
    by_pos = pred.groupby("position")["predicted_own_pct"].sum()
    assert by_pos["QB"] == pytest.approx(100.0, abs=1e-6)
    assert by_pos["DST"] == pytest.approx(100.0, abs=1e-6)
    assert by_pos["RB"] >= 200.0 - 1e-6
    assert by_pos["WR"] >= 300.0 - 1e-6
    assert by_pos["TE"] >= 100.0 - 1e-6
    assert by_pos["RB"] + by_pos["WR"] + by_pos["TE"] == pytest.approx(700.0, abs=1e-6)
    assert float(pred["predicted_own_pct"].sum()) == pytest.approx(900.0, abs=1e-6)
    _assert_bands(pred)


def test_showdown_cpt_and_flex_slot_sums():
    pred = _showdown_pred("large_gpp")
    cpt = pred.loc[pred["position"].eq("CPT"), "predicted_own_pct"]
    flex = pred.loc[pred["position"].eq("FLEX"), "predicted_own_pct"]
    assert float(cpt.sum()) == pytest.approx(100.0, abs=1e-6)
    assert float(flex.sum()) == pytest.approx(500.0, abs=1e-6)
    _assert_bands(pred)


def test_tiny_classic_slate_does_not_crash():
    tiny = pd.DataFrame(
        [
            {"Name": "A", "TeamAbbrev": "KC", "Position": "QB", "Salary": 7000, "AvgPointsPerGame": 20},
            {"Name": "B", "TeamAbbrev": "KC", "Position": "RB", "Salary": 6000, "AvgPointsPerGame": 15},
            {"Name": "C", "TeamAbbrev": "BUF", "Position": "WR", "Salary": 5500, "AvgPointsPerGame": 14},
            {"Name": "D", "TeamAbbrev": "BUF", "Position": "TE", "Salary": 4000, "AvgPointsPerGame": 10},
            {"Name": "E", "TeamAbbrev": "KC", "Position": "DST", "Salary": 3000, "AvgPointsPerGame": 8},
        ]
    )
    pred = predict_ownership(tiny, slate_type="Classic", contest_type="cash")
    assert len(pred) == 5
    _assert_bands(pred)
    empty = allocate_classic_ownership(pd.DataFrame(columns=["position"]), [])
    assert len(empty) == 0
    assert list(capped_allocate([], 100.0)) == []


def test_cash_is_more_concentrated_than_large_field_gpp():
    cash = _classic_pred("cash")
    gpp = _classic_pred("large_gpp")
    cash_stats = concentration_stats(cash["predicted_own_pct"])
    gpp_stats = concentration_stats(gpp["predicted_own_pct"])
    assert cash_stats["entropy"] < gpp_stats["entropy"]
    assert cash_stats["top_share"] > gpp_stats["top_share"]
    cash_cpt = _showdown_pred("cash")
    gpp_cpt = _showdown_pred("large_gpp")
    cash_show = concentration_stats(cash_cpt.loc[cash_cpt["position"].eq("CPT"), "predicted_own_pct"])
    gpp_show = concentration_stats(gpp_cpt.loc[gpp_cpt["position"].eq("CPT"), "predicted_own_pct"])
    assert cash_show["entropy"] < gpp_show["entropy"]
    assert cash_show["top_share"] > gpp_show["top_share"]


def test_manual_override_keeps_bands_around_the_edited_ownership():
    from src.ownership_model import apply_predictions_to_pool
    from src.player_pool import person_key

    pool = parse_dk_csv(CLASSIC)
    pred = predict_ownership(pool, slate_type="Classic", contest_type="cash")
    filled = apply_predictions_to_pool(pool, pred, showdown=False)
    allen_key = person_key("Josh Allen", "BUF", "QB")
    filled.loc[filled["Name"].eq("Josh Allen"), "Ownership"] = 0.125
    updated = apply_predictions_to_pool(
        filled,
        pred,
        showdown=False,
        override_keys={allen_key},
    )
    allen = updated.loc[updated["Name"].eq("Josh Allen")].iloc[0]
    assert float(allen["Ownership"]) == pytest.approx(0.125)
    assert float(allen["OwnLow"]) <= 0.125 + 1e-9
    assert float(allen["OwnHigh"]) >= 0.125 - 1e-9


def test_optional_live_projection_and_vegas_features_blend_or_stay_null():
    pool = parse_dk_csv(CLASSIC)
    bare = predict_ownership(pool, slate_type="Classic", contest_type="mid_gpp")
    live = pool.copy()
    live["Projection"] = live["AvgPointsPerGame"] + 3.0
    live["vegas_team_implied"] = 24.0
    live["vegas_game_total"] = 47.5
    featured = predict_ownership(live, slate_type="Classic", contest_type="mid_gpp")
    missing = pool.copy()
    missing["Projection"] = pd.NA
    missing["vegas_team_implied"] = pd.NA
    missing["vegas_game_total"] = pd.NA
    nulls = predict_ownership(missing, slate_type="Classic", contest_type="mid_gpp")
    assert float(bare["predicted_own_pct"].sum()) == pytest.approx(900.0, abs=1e-6)
    assert float(featured["predicted_own_pct"].sum()) == pytest.approx(900.0, abs=1e-6)
    assert float(nulls["predicted_own_pct"].sum()) == pytest.approx(900.0, abs=1e-6)
    _assert_bands(featured)
    _assert_bands(nulls)
    features = prepare_feature_frame(missing, slate_type="Classic")
    assert float(features["has_proj"].sum()) == 0.0
    assert float(features["has_vegas"].sum()) == 0.0


def _snapshot_row(player, *, slate_key, slate_date, slate_type, position=None):
    return {
        "slate_key": slate_key,
        "slate_type": slate_type,
        "slate_date": slate_date,
        "source_name": "DKSalaries.csv",
        "player_name": player["player_name"],
        "position": position or player["position"],
        "team": player["team"],
        "salary": player["salary"],
        "avg_fppg": player["avg_fppg"],
        "game_info": player.get("game_info"),
        "proj_fpts": None,
        "vegas_game_total": None,
        "vegas_team_implied": None,
        "vegas_spread": None,
        "imported_at": f"{slate_date}T12:00:00Z",
    }


def _seed_training_archive(db_path: Path) -> None:
    classic = parse_dk_csv(CLASSIC)
    rows = snapshot_rows_from_pool(classic, slate_type="Classic", source_name="DKSalaries.csv")
    dates = ("2026-09-10", "2026-09-17", "2026-09-24")
    contests = (
        ("c-cash", "NFL Double Up", 400, "cash"),
        ("c-mid", "NFL $12K mini-MAX", 1800, "mid_gpp"),
        ("c-large", "NFL Milly Maker", 120000, "large_gpp"),
    )
    for date, (contest_id, name, entries, contest_type) in zip(dates, contests):
        keyed = []
        for row in rows:
            item = dict(row)
            item["slate_key"] = f"{row['slate_key']}-{date}"
            item["slate_date"] = date
            keyed.append(item)
        save_salary_snapshot(keyed, db_path)
        players = []
        pred = predict_ownership(classic, slate_type="Classic", contest_type=contest_type)
        lookup = {
            (r.player_name, r.team, r.position): float(r.predicted_own_pct) / 100.0
            for r in pred.itertuples(index=False)
        }
        for row in rows:
            position = row["position"]
            players.append(
                {
                    "player_name": row["player_name"],
                    "position": position,
                    "team": row["team"],
                    "salary": row["salary"],
                    "ownership_pct": lookup.get((row["player_name"], row["team"], position), 0.05),
                    "actual_fpts": 10.0,
                }
            )
        save_contest(
            {
                "contest_id": f"{contest_id}-{date}",
                "slate_name": name,
                "sport": "NFL",
                "slate_type": "Classic",
                "contest_date": date,
                "total_entries": entries,
                "entry_fee": 5,
                "cash_cutline": 100,
                "first_place_score": 140,
            },
            players,
            [],
            db_path,
        )


def test_training_join_requires_overlap_and_maps_positions(tmp_path):
    db_path = tmp_path / "dfs.db"
    _seed_training_archive(db_path)
    from src.ownership_model import load_training_frames

    snapshots, slates, players = load_training_frames(db_path)
    dataset = build_training_dataset(snapshots, slates, players)
    assert not dataset.empty
    assert set(dataset["contest_type"]) <= {"cash", "mid_gpp", "large_gpp"}
    assert set(dataset["position"]) <= {"QB", "RB", "WR", "TE", "DST"}
    assert dataset["actual_own_pct"].between(0, 100).all()


def test_loso_cv_and_cli_round_trip(tmp_path):
    db_path = tmp_path / "dfs.db"
    model_path = tmp_path / "ownership_model.json"
    _seed_training_archive(db_path)
    from src.ownership_model import load_training_frames

    snapshots, slates, players = load_training_frames(db_path)
    dataset = build_training_dataset(snapshots, slates, players)
    cv = leave_one_slate_date_out_cv(dataset)
    assert cv["folds"] == 3
    assert cv["held_out_mae"] is not None
    assert cv["held_out_spearman"] is not None
    fitted = train_model(dataset)
    assert fitted["sample_sizes"]["classic"]["cash"] > 0
    assert "classic_cash" in fitted["regularization"]
    code = train_cli.main(
        ["--sqlite-path", str(db_path), "--model-path", str(model_path)]
    )
    assert code == 0
    payload = json.loads(model_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["model_version"]
    reloaded = load_model(model_path)
    pred = predict_ownership(
        parse_dk_csv(CLASSIC),
        slate_type="Classic",
        contest_type="cash",
        model=reloaded,
    )
    assert float(pred["predicted_own_pct"].sum()) == pytest.approx(900.0, abs=1e-4)
    trained = train_from_database(db_path, model_path=model_path)
    assert trained["cv_metrics"]["folds"] == 3


def test_cli_writes_default_artifact_when_sqlite_is_missing(tmp_path, capsys):
    model_path = tmp_path / "model.json"
    missing = tmp_path / "missing.db"
    assert train_cli.main(["--sqlite-path", str(missing), "--model-path", str(model_path)]) == 0
    assert model_path.is_file()
    err = capsys.readouterr().err
    assert "SQLite archive not found" in err
    assert "postgresql://" not in err


def test_cli_redacts_database_url_when_postgres_is_requested(monkeypatch, capsys):
    secret = "postgresql://trainer:secret-pass@localhost/dfs"
    monkeypatch.setattr(train_cli, "resolve_database_url", lambda: None)
    assert train_cli.main(["--use-database-url"]) == 1
    err = capsys.readouterr().err
    assert "DATABASE_URL is not set" in err
    assert secret not in err
    assert "secret-pass" not in err


_CLASSIC_TEAMS = ("KC", "BUF", "PHI", "DAL", "DET", "GB", "SF", "SEA", "BAL", "CIN")
_CLASSIC_POSITIONS = ("QB", "RB", "WR", "TE", "DST")


def _classic_snapshot_pool(n: int = 60) -> list[dict]:
    rows = []
    for i in range(n):
        position = _CLASSIC_POSITIONS[i % len(_CLASSIC_POSITIONS)]
        team = _CLASSIC_TEAMS[i % len(_CLASSIC_TEAMS)]
        name = f"{team} DST {i:02d}" if position == "DST" else f"Classic Player {i:02d}"
        rows.append(
            {
                "player_name": name,
                "position": position,
                "team": team,
                "salary": 3500 + (i * 50),
                "avg_fppg": 8.0 + (i % 12),
                "game_info": f"{team}@BUF 09/10/2026 01:00PM ET",
            }
        )
    return rows


def _snapshot_frame(players: list[dict], *, slate_key: str, slate_date: str, slate_type: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            _snapshot_row(player, slate_key=slate_key, slate_date=slate_date, slate_type=slate_type)
            for player in players
        ]
    )


def _standings_performance(
    players: list[dict],
    *,
    contest_id: str,
    ownership: dict[tuple[str, str], float],
    team: str = "",
) -> pd.DataFrame:
    rows = []
    for player in players:
        key = (player["player_name"], player["position"])
        if key not in ownership:
            continue
        rows.append(
            {
                "contest_id": contest_id,
                "player_name": player["player_name"],
                "position": player["position"],
                "team": team,
                "salary": player.get("salary"),
                "ownership_pct": ownership[key],
                "actual_fpts": 10.0,
            }
        )
    return pd.DataFrame(rows)


def _slate_row(contest_id: str, name: str, entries: int, *, slate_type: str = "Classic", date: str = "2026-09-10"):
    return {
        "contest_id": contest_id,
        "slate_name": name,
        "slate_type": slate_type,
        "contest_date": date,
        "total_entries": entries,
    }


def test_training_join_matches_empty_standings_team_and_smaller_contest_pool():
    """DK standings omit Team, and a contest lists far fewer players than DKSalaries."""
    pool = _classic_snapshot_pool(60)
    snapshots = _snapshot_frame(pool, slate_key="classic-main", slate_date="2026-09-10", slate_type="Classic")
    rostered = pool[:20]
    ownership = {(row["player_name"], row["position"]): 0.08 + (i * 0.01) for i, row in enumerate(rostered)}
    slates = pd.DataFrame([_slate_row("c-cash", "NFL Double Up", 800)])
    performances = _standings_performance(rostered, contest_id="c-cash", ownership=ownership, team="")
    # Unowned salary-import rows must not enter the contest identity set.
    performances = pd.concat(
        [
            performances,
            pd.DataFrame(
                [
                    {
                        "contest_id": "c-cash",
                        "player_name": "Ghost Bench Player",
                        "position": "WR",
                        "team": "",
                        "salary": 3000,
                        "ownership_pct": None,
                        "actual_fpts": None,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    dataset = build_training_dataset(snapshots, slates, performances)
    assert not dataset.empty
    assert set(dataset["contest_type"]) == {"cash"}
    assert len(dataset) == 60
    mahomes_like = dataset.loc[dataset["player_name"].eq(rostered[0]["player_name"])].iloc[0]
    assert float(mahomes_like["actual_own_pct"]) == pytest.approx(8.0)
    unrostered = dataset.loc[~dataset["player_name"].isin({row["player_name"] for row in rostered})]
    assert not unrostered.empty
    assert (unrostered["actual_own_pct"] == 0.0).all()
    dst = dataset.loc[dataset["position"].eq("DST")]
    rostered_dst = {row["player_name"] for row in rostered if row["position"] == "DST"}
    assert set(dst.loc[dst["player_name"].isin(rostered_dst), "actual_own_pct"]) <= set(
        float(ownership[(name, "DST")]) * 100.0 for name in rostered_dst
    )


def test_training_keeps_cash_mid_and_large_gpp_on_the_same_slate():
    pool = _classic_snapshot_pool(60)
    snapshots = _snapshot_frame(pool, slate_key="classic-main", slate_date="2026-09-10", slate_type="Classic")
    rostered = pool[:20]
    contests = (
        ("c-cash", "NFL Double Up", 400, "cash", 0.22),
        ("c-mid", "NFL $12K mini-MAX", 1800, "mid_gpp", 0.14),
        ("c-large", "NFL Milly Maker", 120000, "large_gpp", 0.09),
    )
    slates = pd.DataFrame([_slate_row(cid, name, entries) for cid, name, entries, _kind, _own in contests])
    frames = []
    for cid, _name, _entries, _kind, own in contests:
        ownership = {(row["player_name"], row["position"]): own for row in rostered}
        frames.append(_standings_performance(rostered, contest_id=cid, ownership=ownership, team=""))
    dataset = build_training_dataset(snapshots, slates, pd.concat(frames, ignore_index=True))
    assert set(dataset["contest_type"]) == {"cash", "mid_gpp", "large_gpp"}
    assert dataset.groupby("contest_type").size().to_dict() == {"cash": 60, "mid_gpp": 60, "large_gpp": 60}
    target = rostered[1]["player_name"]
    by_type = dataset.loc[dataset["player_name"].eq(target)].set_index("contest_type")["actual_own_pct"]
    assert float(by_type["cash"]) == pytest.approx(22.0)
    assert float(by_type["mid_gpp"]) == pytest.approx(14.0)
    assert float(by_type["large_gpp"]) == pytest.approx(9.0)


def test_training_aggregates_same_contest_type_with_entry_weights():
    pool = _classic_snapshot_pool(60)
    snapshots = _snapshot_frame(pool, slate_key="classic-main", slate_date="2026-09-10", slate_type="Classic")
    rostered = pool[:20]
    slates = pd.DataFrame(
        [
            _slate_row("c-cash-a", "NFL Double Up", 100),
            _slate_row("c-cash-b", "NFL 50/50", 300),
        ]
    )
    first = {(row["player_name"], row["position"]): 0.10 for row in rostered}
    second = {(row["player_name"], row["position"]): 0.30 for row in rostered}
    performances = pd.concat(
        [
            _standings_performance(rostered, contest_id="c-cash-a", ownership=first, team=""),
            _standings_performance(rostered, contest_id="c-cash-b", ownership=second, team=""),
        ],
        ignore_index=True,
    )
    dataset = build_training_dataset(snapshots, slates, performances)
    assert set(dataset["contest_type"]) == {"cash"}
    assert len(dataset) == 60
    target = rostered[2]["player_name"]
    actual = float(dataset.loc[dataset["player_name"].eq(target), "actual_own_pct"].iloc[0])
    # 100-entry contest at 10% and 300-entry contest at 30% -> 25%.
    assert actual == pytest.approx(25.0)


def test_showdown_training_matches_cpt_and_flex_with_empty_standings_team():
    showdown_players = []
    names = [
        ("Patrick Mahomes", "KC", "QB"),
        ("Josh Allen", "BUF", "QB"),
        ("Isiah Pacheco", "KC", "RB"),
        ("James Cook", "BUF", "RB"),
        ("Travis Kelce", "KC", "TE"),
        ("Dalton Kincaid", "BUF", "TE"),
        ("Xavier Worthy", "KC", "WR"),
        ("Khalil Shakir", "BUF", "WR"),
        ("Chiefs", "KC", "DST"),
        ("Bills", "BUF", "DST"),
    ]
    for name, team, _pos in names:
        for slot, salary in (("CPT", 12000), ("FLEX", 8000)):
            showdown_players.append(
                {
                    "player_name": name,
                    "position": slot,
                    "team": team,
                    "salary": salary,
                    "avg_fppg": 12.0,
                    "game_info": "KC@BUF 09/10/2026 08:20PM ET",
                }
            )
    snapshots = _snapshot_frame(
        showdown_players, slate_key="showdown-kc-buf", slate_date="2026-09-10", slate_type="Showdown"
    )
    rostered = [
        ("Patrick Mahomes", "CPT", 0.18),
        ("Patrick Mahomes", "FLEX", 0.31),
        ("Josh Allen", "CPT", 0.22),
        ("Josh Allen", "FLEX", 0.28),
        ("Travis Kelce", "FLEX", 0.19),
        ("Chiefs", "CPT", 0.07),
        ("Bills", "FLEX", 0.11),
    ]
    performances = pd.DataFrame(
        [
            {
                "contest_id": "sd-gpp",
                "player_name": name,
                "position": slot,
                "team": "",
                "salary": None,
                "ownership_pct": own,
                "actual_fpts": 11.0,
            }
            for name, slot, own in rostered
        ]
    )
    slates = pd.DataFrame(
        [_slate_row("sd-gpp", "NFL Showdown $15K", 2400, slate_type="Showdown")]
    )
    dataset = build_training_dataset(snapshots, slates, performances)
    assert not dataset.empty
    assert set(dataset["position"]) <= {"CPT", "FLEX"}
    mahomes_cpt = dataset.loc[
        dataset["player_name"].eq("Patrick Mahomes") & dataset["position"].eq("CPT")
    ].iloc[0]
    mahomes_flex = dataset.loc[
        dataset["player_name"].eq("Patrick Mahomes") & dataset["position"].eq("FLEX")
    ].iloc[0]
    chiefs_cpt = dataset.loc[dataset["player_name"].eq("Chiefs") & dataset["position"].eq("CPT")].iloc[0]
    bills_flex = dataset.loc[dataset["player_name"].eq("Bills") & dataset["position"].eq("FLEX")].iloc[0]
    kelce_cpt = dataset.loc[dataset["player_name"].eq("Travis Kelce") & dataset["position"].eq("CPT")].iloc[0]
    assert float(mahomes_cpt["actual_own_pct"]) == pytest.approx(18.0)
    assert float(mahomes_flex["actual_own_pct"]) == pytest.approx(31.0)
    assert float(chiefs_cpt["actual_own_pct"]) == pytest.approx(7.0)
    assert float(bills_flex["actual_own_pct"]) == pytest.approx(11.0)
    assert float(kelce_cpt["actual_own_pct"]) == pytest.approx(0.0)


def test_training_picks_best_slate_key_by_overlap_then_date():
    main_pool = _classic_snapshot_pool(60)
    other_pool = [
        {
            "player_name": f"Other Player {i:02d}" if _CLASSIC_POSITIONS[i % 5] != "DST" else f"Other DST {i:02d}",
            "position": _CLASSIC_POSITIONS[i % 5],
            "team": _CLASSIC_TEAMS[i % 6],
            "salary": 4000,
            "avg_fppg": 9.0,
            "game_info": "KC@BUF 09/11/2026 01:00PM ET",
        }
        for i in range(60)
    ]
    snapshots = pd.concat(
        [
            _snapshot_frame(main_pool, slate_key="classic-main", slate_date="2026-09-10", slate_type="Classic"),
            _snapshot_frame(other_pool, slate_key="classic-other", slate_date="2026-09-11", slate_type="Classic"),
        ],
        ignore_index=True,
    )
    rostered = main_pool[:20]
    ownership = {(row["player_name"], row["position"]): 0.12 for row in rostered}
    slates = pd.DataFrame([_slate_row("c-mid", "NFL $12K mini-MAX", 1500)])
    performances = _standings_performance(rostered, contest_id="c-mid", ownership=ownership, team="")
    dataset = build_training_dataset(snapshots, slates, performances)
    assert set(dataset["slate_key"]) == {"classic-main"}
    assert (dataset["contest_type"] == "mid_gpp").all()
