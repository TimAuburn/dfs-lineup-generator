"""Flags for projections that did not come from Sleeper.

The number itself stays on the salary-file average, or stays missing, when
the match fails. These tests check the source, the team note, and the warning.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.dk_scoring import SCORING_VERSION
from src.player_pool import collapse_for_editor
from src.projection_source import flagged_players, projection_sources
from src.sleeper import (
    MATCH_CACHE_VERSION,
    index_projections,
    match_sleeper_pool,
    non_sleeper_projection_warning,
)
from src.slate_week import slate_games_from_pool, slate_key

GAME = "CAR@TB 11/24/2025 08:15PM ET"


def _record(first, last, team, position, points, player_id=None):
    return {
        "team": team,
        "player_id": player_id,
        "player": {
            "first_name": first,
            "last_name": last,
            "position": position,
            "team": team,
            "player_id": player_id,
        },
        "stats": {"pts_ppr": points},
    }


def _row(**overrides):
    row = {
        "ID": "1",
        "Name": "Darren Waller",
        "Position": "TE",
        "TeamAbbrev": "TB",
        "Salary": 3000,
        "Roster Position": "TE",
        "AvgPointsPerGame": 8.9,
        "Projection": 8.9,
        "Injury": "",
        "Game Info": GAME,
    }
    row.update(overrides)
    return row


def _contract(pool: pd.DataFrame) -> dict:
    key = slate_key(slate_games_from_pool(pool)) if "Game Info" in pool.columns else ""
    pool.attrs["scoring_version"] = SCORING_VERSION
    pool.attrs["match_schema"] = MATCH_CACHE_VERSION
    pool.attrs["slate_key"] = key
    pool.attrs["fingerprint"] = f"test|{key}"
    return {
        "ok": True,
        "applied": True,
        "matching_ran": True,
        "scoring": SCORING_VERSION,
        "match_schema": MATCH_CACHE_VERSION,
        "season": "2025",
        "week": 12,
        "season_type": "regular",
        "fingerprint": pool.attrs["fingerprint"],
        "slate_key": key,
        "rows": int(len(pool)),
    }


def _waller_index():
    return index_projections(
        [
            _record("Darren", "Waller", "CAR", "TE", 8.4, player_id="2505"),
            _record("Josh", "Allen", "BUF", "QB", 22.0, player_id="4984"),
            _record("Tampa Bay", "Buccaneers", "TB", "DEF", 7.0, player_id="TB"),
        ]
    )


def test_matched_player_has_no_flag_and_keeps_the_sleeper_number():
    pool = pd.DataFrame(
        [
            _row(
                ID="4984",
                Name="Josh Allen",
                Position="QB",
                TeamAbbrev="BUF",
                **{"Roster Position": "QB"},
                AvgPointsPerGame=20.0,
                Projection=20.0,
            )
        ]
    )
    updated, _report = match_sleeper_pool(pool, _waller_index())
    sources = projection_sources(updated)

    assert updated.loc[0, "MatchStatus"] == "projection"
    assert float(updated.loc[0, "Projection"]) == pytest.approx(22.0)
    assert sources.loc[0, "source"] == "sleeper"
    assert bool(sources.loc[0, "flagged"]) is False
    assert updated.loc[0, "ProjectionSource"] == ""
    assert flagged_players(updated) == []
    assert non_sleeper_projection_warning(updated, _contract(updated)) == ""


def test_unmatched_player_is_flagged_with_the_fppg_source():
    pool = pd.DataFrame(
        [
            _row(ID="9", Name="Unlisted Rookie", Position="WR", TeamAbbrev="TB", AvgPointsPerGame=3.0, Projection=3.0)
        ]
    )
    updated, report = match_sleeper_pool(pool, _waller_index())
    sources = projection_sources(updated)

    assert updated.loc[0, "MatchStatus"] == "unmatched"
    assert float(updated.loc[0, "Projection"]) == pytest.approx(3.0)
    assert sources.loc[0, "source"] == "fppg"
    assert "using FPPG" in sources.loc[0, "reason"]
    assert updated.loc[0, "ProjectionSource"] == "FPPG"
    assert [item["name"] for item in report["unmatched"]] == ["Unlisted Rookie"]
    warning = non_sleeper_projection_warning(updated, _contract(updated))
    assert warning.startswith("1 player not using a Sleeper projection.")
    assert "Unmatched: Unlisted Rookie: using FPPG" in warning
    assert "3000" not in warning


def test_team_mismatch_names_both_teams_and_keeps_fppg():
    """Darren Waller is TB on the DK row and CAR on Sleeper. The 8.4 is not used."""
    pool = pd.DataFrame([_row()])
    updated, report = match_sleeper_pool(pool, _waller_index())
    sources = projection_sources(updated)

    assert updated.loc[0, "MatchStatus"] == "unmatched"
    assert float(updated.loc[0, "Projection"]) == pytest.approx(8.9)
    assert float(updated.loc[0, "AvgPointsPerGame"]) == pytest.approx(8.9)
    assert pd.isna(updated.loc[0, "Sleeper"])
    assert updated.loc[0, "SleeperTeam"] == "CAR"
    assert sources.loc[0, "source"] == "fppg"
    assert sources.loc[0, "reason"] == "DK TB vs Sleeper CAR, using FPPG"
    assert updated.loc[0, "ProjectionSource"] == "FPPG"
    warning = non_sleeper_projection_warning(updated, _contract(updated))
    assert warning == (
        "1 player not using a Sleeper projection: "
        "Darren Waller: DK TB vs Sleeper CAR, using FPPG."
    )
    assert report["projection_rows"] == 0
    assert "8.4" not in warning


def test_same_team_name_is_not_a_mismatch_when_another_team_has_that_name():
    index = index_projections(
        [
            _record("Josh", "Johnson", "WAS", "QB", 3.0, player_id="1"),
            _record("Josh", "Johnson", "BAL", "QB", 18.0, player_id="2"),
        ]
    )
    pool = pd.DataFrame(
        [
            _row(
                Name="Josh Johnson",
                Position="QB",
                TeamAbbrev="WAS",
                AvgPointsPerGame=5.0,
                Projection=5.0,
            )
        ]
    )
    updated, _report = match_sleeper_pool(pool, index)
    sources = projection_sources(updated)

    assert float(updated.loc[0, "Projection"]) == pytest.approx(3.0)
    assert updated.loc[0, "SleeperTeam"] == ""
    assert sources.loc[0, "source"] == "sleeper"
    assert bool(sources.loc[0, "flagged"]) is False


def test_depth_only_keeps_fppg_and_is_flagged():
    from src.sleeper import index_depth_chart

    depth = index_depth_chart(
        {
            "9": {
                "player_id": "9",
                "first_name": "Drew",
                "last_name": "Lock",
                "position": "RB",
                "team": "SEA",
                "depth_chart_position": "RB",
                "depth_chart_order": 2,
                "injury_status": "",
            }
        }
    )
    pool = pd.DataFrame(
        [
            _row(
                ID="2",
                Name="Drew Lock",
                Position="RB",
                TeamAbbrev="SEA",
                AvgPointsPerGame=17.0,
                Projection=17.0,
            )
        ]
    )
    updated, report = match_sleeper_pool(pool, depth)
    sources = projection_sources(updated)

    assert updated.loc[0, "MatchStatus"] == "depth_only"
    assert float(updated.loc[0, "Projection"]) == pytest.approx(17.0)
    assert pd.isna(updated.loc[0, "Sleeper"])
    assert report["depth_only_players"] == 1
    assert sources.loc[0, "source"] == "fppg"
    assert sources.loc[0, "reason"] == "depth chart only, using FPPG"
    assert updated.loc[0, "ProjectionSource"] == "FPPG"


def test_same_name_on_two_positions_flags_only_the_unmatched_one():
    index = index_projections(
        [
            _record("Michael", "Carter", "ARI", "RB", 20.0, player_id="rb"),
        ]
    )
    pool = pd.DataFrame(
        [
            _row(ID="rb", Name="Michael Carter", Position="RB", TeamAbbrev="ARI", AvgPointsPerGame=1.0, Projection=1.0),
            _row(ID="wr", Name="Michael Carter", Position="WR", TeamAbbrev="ARI", AvgPointsPerGame=4.0, Projection=4.0),
        ]
    )
    updated, _report = match_sleeper_pool(pool, index)
    people = flagged_players(updated)

    assert float(updated.loc[updated["ID"].astype(str).eq("rb"), "Projection"].iloc[0]) == pytest.approx(20.0)
    assert float(updated.loc[updated["ID"].astype(str).eq("wr"), "Projection"].iloc[0]) == pytest.approx(4.0)
    assert [person["name"] for person in people] == ["Michael Carter"]
    assert people[0]["position"] == "WR"
    warning = non_sleeper_projection_warning(updated, _contract(updated))
    assert warning.count("Michael Carter") == 1
    assert "using FPPG" in warning


def test_two_sleeper_teams_are_not_treated_as_one_mismatch():
    index = index_projections(
        [
            _record("Darren", "Waller", "CAR", "TE", 8.4, player_id="2505"),
            _record("Darren", "Waller", "NYG", "TE", 4.0, player_id="2506"),
        ]
    )
    pool = pd.DataFrame([_row()])
    updated, _report = match_sleeper_pool(pool, index)

    assert float(updated.loc[0, "Projection"]) == pytest.approx(8.9)
    assert updated.loc[0, "SleeperTeam"] == ""
    reason = projection_sources(updated).loc[0, "reason"]
    assert "vs Sleeper" not in reason
    assert reason == "using FPPG"


def test_showdown_captain_and_flex_are_listed_once():
    pool = pd.DataFrame(
        [
            _row(
                ID="cpt",
                **{"Roster Position": "CPT"},
                Salary=4500,
            ),
            _row(
                ID="flex",
                **{"Roster Position": "FLEX"},
                Salary=3000,
            ),
        ]
    )
    updated, _report = match_sleeper_pool(pool, _waller_index())
    people = flagged_players(updated)
    warning = non_sleeper_projection_warning(updated, _contract(updated))

    assert list(updated["Projection"]) == pytest.approx([8.9, 8.9])
    assert list(updated["ProjectionSource"]) == ["FPPG", "FPPG"]
    assert [person["name"] for person in people] == ["Darren Waller"]
    assert warning.count("Darren Waller") == 1
    assert warning.startswith("1 player ")
    editor = collapse_for_editor(updated, showdown=True)
    assert list(editor["Name"]) == ["Darren Waller"]
    assert list(editor["ProjectionSource"]) == ["FPPG"]


def test_dst_still_matches_by_team_and_is_not_flagged():
    pool = pd.DataFrame(
        [
            _row(
                ID="dst",
                Name="Buccaneers",
                Position="DST",
                TeamAbbrev="TB",
                **{"Roster Position": "DST"},
                AvgPointsPerGame=4.0,
                Projection=4.0,
                Salary=2800,
            )
        ]
    )
    updated, report = match_sleeper_pool(pool, _waller_index())
    sources = projection_sources(updated)

    assert updated.loc[0, "MatchStatus"] == "projection"
    assert float(updated.loc[0, "Projection"]) == pytest.approx(7.0)
    assert sources.loc[0, "source"] == "sleeper"
    assert bool(sources.loc[0, "flagged"]) is False
    assert report["unmatched"] == []
    assert non_sleeper_projection_warning(updated, _contract(updated)) == ""


def test_missing_projection_and_fppg_stays_missing_and_is_flagged():
    pool = pd.DataFrame(
        [
            _row(
                ID="blank",
                Name="No Numbers",
                Position="WR",
                TeamAbbrev="TB",
                AvgPointsPerGame=float("nan"),
                Projection=float("nan"),
            )
        ]
    )
    before = pool["Projection"].copy()
    updated, _report = match_sleeper_pool(pool, _waller_index())
    sources = projection_sources(updated)

    assert pd.isna(before.iloc[0])
    assert pd.isna(updated.loc[0, "Projection"])
    assert pd.isna(updated.loc[0, "AvgPointsPerGame"])
    assert sources.loc[0, "source"] == "none"
    assert sources.loc[0, "reason"] == "no Sleeper projection and no FPPG"
    assert updated.loc[0, "ProjectionSource"] == "None"
    warning = non_sleeper_projection_warning(updated, _contract(updated))
    assert "No Numbers: no Sleeper projection and no FPPG" in warning


def test_ambiguous_match_is_flagged_and_keeps_fppg():
    index = index_projections(
        [
            _record("Josh", "Johnson", "WAS", "QB", 3.0, player_id="1"),
            _record("Josh", "Johnson", "WAS", "QB", 18.0, player_id="2"),
        ]
    )
    pool = pd.DataFrame(
        [
            _row(
                Name="Josh Johnson",
                Position="QB",
                TeamAbbrev="WAS",
                AvgPointsPerGame=5.0,
                Projection=5.0,
            )
        ]
    )
    updated, _report = match_sleeper_pool(pool, index)
    sources = projection_sources(updated)

    assert updated.loc[0, "MatchStatus"] == "ambiguous"
    assert float(updated.loc[0, "Projection"]) == pytest.approx(5.0)
    assert sources.loc[0, "source"] == "fppg"
    assert sources.loc[0, "reason"] == "ambiguous Sleeper match, using FPPG"


def test_warning_is_empty_for_a_different_slate_or_when_matching_did_not_run():
    pool = pd.DataFrame([_row()])
    updated, _report = match_sleeper_pool(pool, _waller_index())
    summary = _contract(updated)
    other = dict(summary)
    other["slate_key"] = "other-slate"
    assert non_sleeper_projection_warning(updated, other) == ""

    not_run = dict(summary)
    not_run["matching_ran"] = False
    assert non_sleeper_projection_warning(updated, not_run) == ""
    assert non_sleeper_projection_warning(updated, None) == ""
    bare = updated.drop(columns=["MatchStatus"])
    assert non_sleeper_projection_warning(bare, summary) == ""


def test_warning_renders_above_generate():
    app_test = pytest.importorskip("streamlit.testing.v1")
    from src.data_loader import lines_to_frame
    from src.vegas_cache import CACHE_SCHEMA_VERSION

    pool = pd.DataFrame(
        [
            _row(),
            _row(
                ID="4984",
                Name="Josh Allen",
                Position="QB",
                TeamAbbrev="BUF",
                **{"Roster Position": "QB"},
                AvgPointsPerGame=20.0,
                Projection=20.0,
                Salary=7400,
            ),
        ]
    )
    updated, _report = match_sleeper_pool(pool, _waller_index())
    summary = _contract(updated)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = app_test.AppTest.from_file(str(app_path), default_timeout=90)
    empty_fetch = json.dumps({}, sort_keys=True, default=str)
    at.session_state["app_view"] = "Optimizer"
    at.session_state["contest_preset"] = "classic_cash"
    at.session_state["contest_format"] = "classic"
    at.session_state["player_pool"] = updated
    at.session_state["sleeper_summary"] = summary
    at.session_state["pool_signature"] = "waller"
    at.session_state["vegas_schema"] = CACHE_SCHEMA_VERSION
    at.session_state["vegas_source_json"] = empty_fetch
    at.session_state["vegas_editor_version"] = 1
    at.session_state["vegas_frame"] = lines_to_frame({})
    at.session_state["weather_by_home"] = {}
    at.session_state["weather_source_json"] = empty_fetch
    at.run(timeout=90)
    assert not at.exception, at.exception

    order = []
    for node in at.main:
        kind = getattr(node, "type", "")
        if kind == "warning":
            order.append(("warning", node.value))
        elif kind == "button":
            order.append(("button", getattr(node, "label", "")))
    warning_at = next(
        index
        for index, (kind, text) in enumerate(order)
        if kind == "warning" and "Darren Waller: DK TB vs Sleeper CAR, using FPPG" in text
    )
    generate_at = next(
        index
        for index, (kind, text) in enumerate(order)
        if kind == "button" and text == "Generate Lineups"
    )
    assert warning_at < generate_at
    assert "Josh Allen" not in order[warning_at][1]

    at.session_state["app_view"] = "Player pool"
    at.run(timeout=90)
    assert not at.exception, at.exception
    editor = next(
        item
        for item in at.data_editor
        if item.value is not None and "ProjectionSource" in item.value.columns
    )
    table = editor.value
    waller = table.loc[table["Name"].astype(str).eq("Darren Waller"), "ProjectionSource"]
    allen = table.loc[table["Name"].astype(str).eq("Josh Allen"), "ProjectionSource"]
    assert list(waller) == ["FPPG"]
    assert list(allen) == [""]
    pool_warning = next(
        item.value
        for item in at.warning
        if "Darren Waller: DK TB vs Sleeper CAR, using FPPG" in item.value
    )
    assert "1 player not using a Sleeper projection" in pool_warning


def _blank(first, last, team, position, player_id):
    row = _record(first, last, team, position, 0, player_id=player_id)
    row["stats"] = {}
    return row


def test_excluded_players_are_left_out_of_the_warning():
    index = index_projections(
        [
            _blank("Out", "Owen", "SEA", "WR", "1"),
            _blank("Bench", "Guy", "SEA", "WR", "2"),
        ]
    )
    pool = pd.DataFrame(
        [
            _row(
                ID="1",
                Name="Out Owen",
                Position="WR",
                TeamAbbrev="SEA",
                Salary=15000,
                AvgPointsPerGame=12.0,
                Projection=12.0,
                Injury="OUT",
            ),
            _row(
                ID="2",
                Name="Bench Guy",
                Position="WR",
                TeamAbbrev="SEA",
                Salary=3000,
                AvgPointsPerGame=1.0,
                Projection=1.0,
            ),
        ]
    )
    updated, _report = match_sleeper_pool(pool, index)
    warning = non_sleeper_projection_warning(updated, _contract(updated))

    assert float(updated.loc[0, "Projection"]) == pytest.approx(12.0)
    assert "Out Owen" not in warning
    assert "IR" not in warning
    assert warning.startswith("1 player not using a Sleeper projection.")
    assert "1 other player is not listed" in warning
    assert "Bench Guy" not in warning


def test_relevant_players_are_named_in_salary_order_and_the_rest_are_a_count():
    index = index_projections(
        [
            _blank("Mac", "Jones", "SF", "QB", "1"),
            _blank("Mack", "Hollins", "NE", "WR", "2"),
            _blank("Bench", "Guy", "SEA", "WR", "3"),
            _blank("Jalen", "McMillan", "TB", "WR", "4"),
        ]
    )
    pool = pd.DataFrame(
        [
            _row(ID="2", Name="Mack Hollins", Position="WR", TeamAbbrev="NE", Salary=4100, AvgPointsPerGame=10.0, Projection=10.0),
            _row(ID="3", Name="Bench Guy", Position="WR", TeamAbbrev="SEA", Salary=3000, AvgPointsPerGame=1.0, Projection=1.0),
            _row(
                ID="4",
                Name="Jalen McMillan",
                Position="WR",
                TeamAbbrev="TB",
                Salary=3200,
                AvgPointsPerGame=1.0,
                Projection=1.0,
                Injury="Q",
            ),
            _row(ID="1", Name="Mac Jones", Position="QB", TeamAbbrev="SF", Salary=5400, AvgPointsPerGame=1.0, Projection=1.0),
        ]
    )
    updated, _report = match_sleeper_pool(pool, index)
    warning = non_sleeper_projection_warning(updated, _contract(updated))
    named, _, _rest = warning.partition(". ")

    assert warning.startswith("4 players not using a Sleeper projection:")
    assert named.index("Mac Jones") < named.index("Mack Hollins") < named.index("Jalen McMillan")
    assert "Bench Guy" not in warning
    assert "1 other player is not listed" in warning
    assert float(updated.loc[updated["Name"].eq("Mac Jones"), "Projection"].iloc[0]) == pytest.approx(1.0)


def test_high_salary_healthy_player_without_a_projection_is_still_named():
    index = index_projections([_blank("Mac", "Jones", "SF", "QB", "1")])
    pool = pd.DataFrame(
        [
            _row(
                ID="1",
                Name="Mac Jones",
                Position="QB",
                TeamAbbrev="SF",
                Salary=8000,
                AvgPointsPerGame=4.0,
                Projection=4.0,
                Injury="",
            )
        ]
    )
    updated, _report = match_sleeper_pool(pool, index)
    warning = non_sleeper_projection_warning(updated, _contract(updated))

    assert updated.loc[0, "MatchStatus"] == "no_projection"
    assert float(updated.loc[0, "Projection"]) == pytest.approx(4.0)
    assert warning.startswith("1 player not using a Sleeper projection: Mac Jones:")
    assert "no weekly Sleeper score, using FPPG" in warning


def test_unmatched_reasons_name_the_knowable_cause_and_do_not_take_the_points():
    index = index_projections(
        [
            _record("Travis", "Hunter", "JAX", "DB", 19.0, player_id="h"),
            _record("Nick", "Mullens", "SEA", "QB", 14.0, player_id="m"),
            _record("Josh", "Allen", "BUF", "QB", 22.0, player_id="a"),
        ]
    )
    index["notes"] = [
        {"name": "jk dobbins", "team": "", "position": "RB", "player_id": "6806"},
        {"name": "jauan jennings", "team": "", "position": "WR", "player_id": "7049"},
    ]
    pool = pd.DataFrame(
        [
            _row(ID="d", Name="J.K. Dobbins", Position="RB", TeamAbbrev="DEN", Salary=4500, AvgPointsPerGame=6.25, Projection=6.25),
            _row(ID="j", Name="Jauan Jennings", Position="WR", TeamAbbrev="MIN", Salary=3800, AvgPointsPerGame=2.3, Projection=2.3),
            _row(ID="h", Name="Travis Hunter", Position="WR", TeamAbbrev="JAX", Salary=3400, AvgPointsPerGame=2.93, Projection=2.93),
            _row(ID="m", Name="Nick Mullens", Position="QB", TeamAbbrev="JAX", Salary=4000, AvgPointsPerGame=1.0, Projection=1.0),
            _row(ID="a", Name="Josh Allen", Position="QB", TeamAbbrev="BUF", Salary=7000, AvgPointsPerGame=20.0, Projection=20.0),
        ]
    )
    updated, _report = match_sleeper_pool(pool, index)
    by_name = updated.set_index("Name")
    warning = non_sleeper_projection_warning(updated, _contract(updated))
    named, _, unmatched = warning.partition(" Unmatched: ")

    assert float(by_name.loc["J.K. Dobbins", "Projection"]) == pytest.approx(6.25)
    assert float(by_name.loc["Travis Hunter", "Projection"]) == pytest.approx(2.93)
    assert float(by_name.loc["Nick Mullens", "Projection"]) == pytest.approx(1.0)
    assert float(by_name.loc["Josh Allen", "Projection"]) == pytest.approx(22.0)
    assert by_name.loc["J.K. Dobbins", "MatchStatus"] == "unmatched"
    assert by_name.loc["Travis Hunter", "MatchStatus"] == "unmatched"
    assert "J.K. Dobbins: no team in Sleeper, using FPPG" in named
    assert "Jauan Jennings: no team in Sleeper, using FPPG" in unmatched
    assert "Travis Hunter: position mismatch, Sleeper DB, using FPPG" in unmatched
    assert "Nick Mullens: DK JAX vs Sleeper SEA, using FPPG" in unmatched
    assert "Josh Allen" not in warning
