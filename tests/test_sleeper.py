"""Sleeper projection overlay and injury removal."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from urllib.error import URLError

import pandas as pd

from src.parser import drop_inactive_players, is_inactive_injury
from src.sleeper import (
    MIN_SKILL_PROJECTION_COVERAGE,
    apply_sleeper_index,
    index_projections,
    load_sleeper_index,
    normalize_player_name,
    overlay_sleeper_projections,
    non_sleeper_projection_warning,
    skill_projection_coverage,
    sleeper_status_caption,
)


def _record(first, last, team, position, points, injury=None):
    return {
        "team": team,
        "player": {
            "first_name": first,
            "last_name": last,
            "position": position,
            "team": team,
            "injury_status": injury,
        },
        "stats": {"pts_ppr": points, "pts_std": points - 1},
    }


def test_normalize_player_name_drops_punctuation_and_suffixes():
    assert normalize_player_name("D.J. Moore") == "dj moore"
    assert normalize_player_name("Amon-Ra St. Brown") == "amon ra st brown"
    assert normalize_player_name("Kenneth Walker III") == "kenneth walker"


def test_apply_sleeper_replaces_projections_and_drops_inactive():
    records = [
        _record("Josh", "Allen", "BUF", "QB", 24.5),
        _record("Cooper", "Rush", "BUF", "QB", 2.0, "Out"),
        _record("James", "Cook", "BUF", "RB", 14.2, "Questionable"),
        _record("Buffalo", "Bills", "BUF", "DEF", 8.4),
        _record("D.J.", "Moore", "CHI", "WR", 16.0, "Doubtful"),
    ]
    index = index_projections(records)
    pool = pd.DataFrame(
        [
            {
                "ID": "1",
                "Name": "Josh Allen",
                "Position": "QB",
                "TeamAbbrev": "BUF",
                "AvgPointsPerGame": 9.0,
                "Projection": 9.0,
                "Injury": "",
            },
            {
                "ID": "2",
                "Name": "Cooper Rush",
                "Position": "QB",
                "TeamAbbrev": "BUF",
                "AvgPointsPerGame": 6.0,
                "Projection": 6.0,
                "Injury": "",
            },
            {
                "ID": "3",
                "Name": "James Cook",
                "Position": "RB",
                "TeamAbbrev": "BUF",
                "AvgPointsPerGame": 4.0,
                "Projection": 4.0,
                "Injury": "OUT",
            },
            {
                "ID": "4",
                "Name": "Bills",
                "Position": "DST",
                "TeamAbbrev": "BUF",
                "AvgPointsPerGame": 3.0,
                "Projection": 3.0,
                "Injury": "",
            },
            {
                "ID": "5",
                "Name": "DJ Moore",
                "Position": "WR",
                "TeamAbbrev": "CHI",
                "AvgPointsPerGame": 11.0,
                "Projection": 11.0,
                "Injury": "",
            },
            {
                "ID": "6",
                "Name": "Unlisted Rookie",
                "Position": "WR",
                "TeamAbbrev": "BUF",
                "AvgPointsPerGame": 1.5,
                "Projection": 1.5,
                "Injury": "",
            },
            {
                "ID": "10",
                "Name": "Josh Allen",
                "Position": "QB",
                "TeamAbbrev": "BUF",
                "Roster Position": "CPT",
                "AvgPointsPerGame": 9.0,
                "Projection": 9.0,
                "Injury": "",
            },
        ]
    )
    updated, matched = apply_sleeper_index(pool, index)
    by_id = updated.set_index("ID")
    assert matched == 6
    assert by_id.loc["1", "Projection"] == 24.5
    assert by_id.loc["1", "Sleeper"] == 24.5
    assert by_id.loc["1", "AvgPointsPerGame"] == 9.0
    assert by_id.loc["10", "Projection"] == 24.5
    assert by_id.loc["10", "Sleeper"] == 24.5
    assert by_id.loc["2", "Injury"] == "OUT"
    assert is_inactive_injury(by_id.loc["2", "Injury"])
    # DraftKings OUT stays OUT when Sleeper only says questionable.
    assert by_id.loc["3", "Injury"] == "OUT"
    assert is_inactive_injury(by_id.loc["3", "Injury"])
    assert by_id.loc["4", "Projection"] == 8.4
    assert by_id.loc["5", "Injury"] == "DOUBTFUL"
    assert by_id.loc["6", "Projection"] == 1.5
    assert pd.isna(by_id.loc["6", "Sleeper"])

    active = drop_inactive_players(updated)
    assert "2" not in set(active["ID"])
    assert "5" not in set(active["ID"])
    assert "1" in set(active["ID"])
    assert "3" not in set(active["ID"])


def test_apply_sleeper_accepts_integer_draftkings_projections():
    index = index_projections([_record("Josh", "Allen", "BUF", "QB", 21.92)])
    pool = pd.DataFrame(
        [
            {
                "ID": "1",
                "Name": "Josh Allen",
                "Position": "QB",
                "TeamAbbrev": "BUF",
                "Projection": 9,
                "Injury": "",
            }
        ]
    )
    updated, matched = apply_sleeper_index(pool, index)
    assert matched == 1
    assert updated.loc[0, "Projection"] == 21.92
    assert updated.loc[0, "Sleeper"] == 21.92


def test_overlay_uses_cache_and_survives_errors(tmp_path, monkeypatch):
    cache = tmp_path / "sleeper_cache.json"
    calls: list[str] = []
    schedule = [
        {
            "game_date": "2025-09-07",
            "season": "2025",
            "week": 1,
            "season_type": "regular",
            "away": "KC",
            "home": "BUF",
        }
    ]

    def _ok(url: str, timeout: float = 30):
        calls.append(url)
        if "/state/nfl" in url:
            raise AssertionError("current week endpoint")
        if "/projections/nfl/2025/1" in url and "season_type=regular" in url:
            row = _record("Josh", "Allen", "BUF", "QB", 21.0, "Questionable")
            row.update(
                {
                    "season": "2025",
                    "week": 1,
                    "season_type": "regular",
                    "date": "2025-09-07",
                    "opponent": "KC",
                    "updated_at": 1759765502622,
                }
            )
            return [row]
        if url.endswith("/players/nfl"):
            return {
                "1": {
                    "first_name": "Josh",
                    "last_name": "Allen",
                    "position": "QB",
                    "team": "BUF",
                    "depth_chart_position": "QB",
                    "depth_chart_order": 1,
                    "injury_status": None,
                    "player_id": "1",
                },
                "2": {
                    "first_name": "Mitchell",
                    "last_name": "Trubisky",
                    "position": "QB",
                    "team": "BUF",
                    "depth_chart_position": "QB",
                    "depth_chart_order": 2,
                    "injury_status": None,
                    "player_id": "2",
                },
            }
        raise AssertionError(url)

    monkeypatch.setattr("src.sleeper._http_get", _ok)
    pool = pd.DataFrame(
        [
            {
                "ID": "1",
                "Name": "Josh Allen",
                "Position": "QB",
                "TeamAbbrev": "BUF",
                "Projection": 1.0,
                "Injury": "",
                "Game Info": "KC@BUF 09/07/2025 01:00PM ET",
            }
        ]
    )
    now = datetime(2026, 10, 5, 18, 0)
    updated, summary = overlay_sleeper_projections(
        pool,
        force_refresh=True,
        cache_path=cache,
        now=now,
        schedule_games=schedule,
    )
    assert updated.loc[0, "Projection"] == 21.0
    assert updated.loc[0, "Sleeper"] == 21.0
    assert updated.loc[0, "DepthOrder"] == 1
    # Blank depth injury does not clear the projection-feed questionable tag.
    assert updated.loc[0, "Injury"] == "QUESTIONABLE"
    assert updated.loc[0, "PreLock"] == "Q"
    assert summary["week"] == 1
    assert summary["season"] == "2025"
    assert summary["matched"] == 1
    assert summary["has_depth"] is True
    assert summary["ok"] is True
    assert summary["injury_updated_at"] is None
    assert not any("/state/nfl" in url for url in calls)
    assert len(calls) == 2
    saved = json.loads(cache.read_text(encoding="utf-8"))
    assert saved["match_schema"] == 1
    assert saved["index"]["projections"][0]["name"] == "josh allen"

    def _boom(url: str, timeout: float = 30):
        raise URLError("down")

    monkeypatch.setattr("src.sleeper._http_get", _boom)
    cached_index, meta = load_sleeper_index(
        pool=pool,
        force_refresh=True,
        cache_path=cache,
        now=datetime(2026, 10, 5, 20, 0),
        schedule_games=schedule,
    )
    assert cached_index["projections"][0]["name"] == "josh allen"
    assert meta["from_cache"] is True
    assert str(meta["error"]).startswith("fetch_failed")
    assert meta["week"] == 1


_GATE_GAME = "KC@BUF 09/07/2025 01:00PM ET"
_GATE_SCHEDULE = [
    {
        "game_date": "2025-09-07",
        "season": "2025",
        "week": 1,
        "season_type": "regular",
        "away": "KC",
        "home": "BUF",
    }
]


def _gate_feed_row(first, last, team, position, points, player_id):
    stats = {} if points is None else {"pts_ppr": points}
    return {
        "team": team,
        "player_id": player_id,
        "season": "2025",
        "week": 1,
        "season_type": "regular",
        "date": "2025-09-07",
        "opponent": "BUF" if team == "KC" else "KC",
        "updated_at": 1759765502622,
        "player": {
            "first_name": first,
            "last_name": last,
            "position": position,
            "team": team,
            "injury_status": None,
            "player_id": player_id,
        },
        "stats": stats,
    }


def _gate_slate(specs):
    rows = []
    for index, (name, position, team, fppg) in enumerate(specs, start=1):
        roster = position if position in {"QB", "DST"} else f"{position}/FLEX"
        rows.append(
            {
                "ID": str(index),
                "Name": name,
                "Position": position,
                "TeamAbbrev": team,
                "Salary": 4000,
                "Roster Position": roster,
                "AvgPointsPerGame": fppg,
                "Projection": fppg,
                "Injury": "",
                "Game Info": _GATE_GAME,
            }
        )
    return pd.DataFrame(rows)


def _skill_specs(count):
    positions = ["QB", "RB", "WR", "TE"]
    specs = []
    for index in range(count):
        team = "BUF" if index % 2 == 0 else "KC"
        specs.append((f"Skill{index} Player", positions[index % 4], team, 5.0 + index))
    return specs


def _feed_for(specs, points_for):
    rows = []
    for index, (name, position, team, _fppg) in enumerate(specs):
        parts = name.split(" ", 1)
        first = parts[0]
        last = parts[1] if len(parts) > 1 else "Dst"
        points = points_for(index)
        rows.append(_gate_feed_row(first, last, team, position, points, str(1000 + index)))
    return rows


def _scripted_get(feeds):
    calls = []
    cursor = {"n": 0}

    def getter(url, timeout=30):
        calls.append(url)
        if "/projections/" in url:
            feed = feeds[min(cursor["n"], len(feeds) - 1)]
            cursor["n"] += 1
            return feed
        if url.endswith("/players/nfl"):
            return {}
        raise AssertionError(url)

    return getter, calls


def test_skill_coverage_threshold_ignores_defenses_and_blank_rows():
    assert MIN_SKILL_PROJECTION_COVERAGE == 0.40
    specs = _skill_specs(10)
    pool = _gate_slate(specs)
    indexed = index_projections(_feed_for(specs, lambda index: 10.0 if index < 4 else None))
    report = skill_projection_coverage(pool, indexed["projections"])
    assert report["covered"] == 4
    assert report["eligible"] == 10
    assert report["ok"] is True

    low = index_projections(_feed_for(specs, lambda index: 10.0 if index < 3 else None))
    assert skill_projection_coverage(pool, low["projections"])["ok"] is False

    with_defenses = specs[:1] + [
        ("Bills", "DST", "BUF", 6.0),
        ("Chiefs", "DST", "KC", 6.0),
    ]
    defense_pool = _gate_slate(with_defenses)
    one_skill = index_projections(_feed_for(specs[:1], lambda _index: 12.0))
    defense_report = skill_projection_coverage(defense_pool, one_skill["projections"])
    assert defense_report["eligible"] == 1
    assert defense_report["covered"] == 1
    assert defense_report["ok"] is True

    showdown = pd.concat([pool.iloc[[0]], pool.iloc[[0]].assign(**{"Roster Position": "FLEX"})], ignore_index=True)
    showdown.loc[1, "ID"] = "99"
    both = index_projections(_feed_for(specs[:1], lambda _index: 12.0))
    once = skill_projection_coverage(showdown, both["projections"])
    assert once["eligible"] == 1
    assert once["covered"] == 1


def test_empty_projection_feed_is_not_applied_or_cached(tmp_path):
    specs = _skill_specs(10)
    pool = _gate_slate(specs)
    getter, calls = _scripted_get([_feed_for(specs, lambda _index: None)])
    cache = tmp_path / "sleeper_cache.json"
    updated, summary = overlay_sleeper_projections(
        pool,
        cache_path=cache,
        now=datetime(2026, 12, 6, 2, 0, tzinfo=timezone.utc),
        schedule_games=_GATE_SCHEDULE,
        http_get=getter,
    )
    assert summary["error"] == "projection_feed_incomplete"
    assert summary["applied"] is False
    assert summary["from_cache"] is False
    assert "below the 40% minimum" in summary["message"]
    assert "not applied and was not saved" in summary["message"]
    assert list(updated["Projection"]) == list(pool["Projection"])
    assert "MatchStatus" not in updated.columns
    assert not cache.exists()
    assert not any(url.endswith("/players/nfl") for url in calls)


def test_empty_feed_then_populated_feed_recovers_without_waiting(tmp_path):
    specs = _skill_specs(10)
    pool = _gate_slate(specs)
    empty = _feed_for(specs, lambda _index: None)
    populated = _feed_for(specs, lambda index: 15.0 + index)
    getter, calls = _scripted_get([empty, populated])
    cache = tmp_path / "sleeper_cache.json"
    start = datetime(2026, 12, 6, 2, 0, tzinfo=timezone.utc)
    kwargs = {
        "cache_path": cache,
        "schedule_games": _GATE_SCHEDULE,
        "http_get": getter,
    }
    first, first_summary = overlay_sleeper_projections(pool, now=start, **kwargs)
    assert first_summary["error"] == "projection_feed_incomplete"
    assert first_summary["applied"] is False
    assert not cache.exists()

    second, second_summary = overlay_sleeper_projections(
        pool,
        now=start + timedelta(minutes=30),
        **kwargs,
    )
    assert second_summary["applied"] is True
    assert second_summary["from_cache"] is False
    assert second_summary["error"] is None
    assert list(second["Projection"]) == [15.0 + index for index in range(10)]
    assert cache.exists()
    saved = json.loads(cache.read_text(encoding="utf-8"))
    assert saved["index"]["projections"][0]["stats"]["pts_ppr"] == 15.0
    assert sum("/projections/" in url for url in calls) == 2
    assert list(first["Projection"]) == list(pool["Projection"])


def test_normal_coverage_feed_applies_with_the_current_messages(tmp_path):
    specs = _skill_specs(20) + [("Bills", "DST", "BUF", 8.0), ("Chiefs", "DST", "KC", 7.0)]
    pool = _gate_slate(specs)

    def points_for(index):
        if index >= 20:
            return 6.0
        return 11.0 + index if index < 17 else None

    getter, calls = _scripted_get([_feed_for(specs, points_for)])
    cache = tmp_path / "sleeper_cache.json"
    updated, summary = overlay_sleeper_projections(
        pool,
        cache_path=cache,
        now=datetime(2026, 12, 6, 2, 0, tzinfo=timezone.utc),
        schedule_games=_GATE_SCHEDULE,
        http_get=getter,
    )
    assert summary["error"] is None
    assert summary["applied"] is True
    assert summary["from_cache"] is False
    assert summary["skill_projection_covered"] == 17
    assert summary["skill_projection_eligible"] == 20
    assert summary["skill_projection_coverage"] == 0.85
    assert "projection_feed_incomplete" not in (summary["message"] or "")
    assert "below the 40% minimum" not in (summary["message"] or "")
    caption = sleeper_status_caption(summary, updated)
    assert "Projection coverage: 19 of 22 players" in caption
    assert "DraftKings scoring from Sleeper component stats" in caption
    skill = updated.iloc[:20]
    assert list(skill["Projection"].iloc[:17]) == [11.0 + index for index in range(17)]
    assert list(skill["Projection"].iloc[17:]) == list(pool["Projection"].iloc[17:20])
    assert list(skill["MatchStatus"].iloc[17:]) == ["no_projection", "no_projection", "no_projection"]
    warning = non_sleeper_projection_warning(updated, summary)
    assert warning.startswith("3 players not using a Sleeper projection:")
    assert warning.count("no weekly Sleeper score, using FPPG") == 3
    assert cache.exists()
    assert any(url.endswith("/players/nfl") for url in calls)


def test_low_coverage_cache_is_not_reused_for_the_hour(tmp_path):
    specs = _skill_specs(10)
    pool = _gate_slate(specs)
    healthy = _feed_for(specs, lambda index: 20.0 + index)
    getter, _calls = _scripted_get([healthy])
    cache = tmp_path / "sleeper_cache.json"
    start = datetime(2026, 12, 6, 2, 0, tzinfo=timezone.utc)
    overlay_sleeper_projections(
        pool,
        cache_path=cache,
        now=start,
        schedule_games=_GATE_SCHEDULE,
        http_get=getter,
    )
    payload = json.loads(cache.read_text(encoding="utf-8"))
    for row in payload["index"]["projections"]:
        row["stats"] = {}
    before = json.dumps(payload)
    cache.write_text(before, encoding="utf-8")

    recovered = _feed_for(specs, lambda index: 30.0 + index)
    getter, calls = _scripted_get([recovered])
    updated, summary = overlay_sleeper_projections(
        pool,
        cache_path=cache,
        now=start + timedelta(minutes=10),
        schedule_games=_GATE_SCHEDULE,
        http_get=getter,
    )
    assert summary["from_cache"] is False
    assert summary["applied"] is True
    assert list(updated["Projection"]) == [30.0 + index for index in range(10)]
    assert sum("/projections/" in url for url in calls) == 1

    payload = json.loads(cache.read_text(encoding="utf-8"))
    for row in payload["index"]["projections"]:
        row["stats"] = {}
    stale_bad = json.dumps(payload)
    cache.write_text(stale_bad, encoding="utf-8")
    getter, _calls = _scripted_get([_feed_for(specs, lambda _index: None)])
    kept, kept_summary = overlay_sleeper_projections(
        pool,
        cache_path=cache,
        now=start + timedelta(minutes=20),
        schedule_games=_GATE_SCHEDULE,
        http_get=getter,
    )
    assert kept_summary["error"] == "projection_feed_incomplete"
    assert kept_summary["applied"] is False
    assert kept_summary["from_cache"] is False
    assert list(kept["Projection"]) == list(pool["Projection"])
    assert cache.read_text(encoding="utf-8") == stale_bad


def test_incomplete_feed_falls_back_to_a_prior_healthy_cache(tmp_path):
    specs = _skill_specs(10)
    pool = _gate_slate(specs)
    getter, _calls = _scripted_get([_feed_for(specs, lambda index: 21.0 + index)])
    cache = tmp_path / "sleeper_cache.json"
    start = datetime(2026, 12, 6, 2, 0, tzinfo=timezone.utc)
    overlay_sleeper_projections(
        pool,
        cache_path=cache,
        now=start,
        schedule_games=_GATE_SCHEDULE,
        http_get=getter,
    )
    saved = cache.read_text(encoding="utf-8")
    getter, _calls = _scripted_get([_feed_for(specs, lambda _index: None)])
    updated, summary = overlay_sleeper_projections(
        pool,
        cache_path=cache,
        now=start + timedelta(hours=2),
        schedule_games=_GATE_SCHEDULE,
        http_get=getter,
    )
    assert summary["applied"] is True
    assert summary["from_cache"] is True
    assert summary["error"] == "projection_feed_incomplete"
    assert "saved copy" in summary["message"].lower()
    assert list(updated["Projection"]) == [21.0 + index for index in range(10)]
    assert cache.read_text(encoding="utf-8") == saved
