"""Player Pool editor columns, hidden-column write-back, and injury visibility."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.ownership_model import player_pool_export_frame
from src.player_pool import apply_pool_edits, collapse_for_editor
from src.pool_editor import (
    POS_TEAM_COLUMN,
    compact_injury_status,
    excluded_inactive_players,
    hide_inactive_editor_rows,
    merge_editor_writeback,
    player_pool_count_caption,
    player_pool_editor_columns,
    pos_team_label,
    with_compact_injury,
    with_pos_team,
)

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_cash_default_columns_use_sleeper_for_showdown_and_classic():
    showdown = player_pool_editor_columns(showdown=True, num_lineups=1)
    classic = player_pool_editor_columns(showdown=False, num_lineups=1)
    assert showdown == [
        "Name",
        "Pos/Team",
        "Injury",
        "Salary",
        "Sleeper",
        "Ownership %",
        "CPT Own %",
        "Include",
        "Captain",
        "Lock",
    ]
    assert classic == [
        "Name",
        "Pos/Team",
        "Injury",
        "Salary",
        "Sleeper",
        "Ownership %",
        "Include",
        "Lock",
    ]
    assert len(showdown) == 10
    assert len(classic) == 8
    assert "Projection" not in showdown
    assert "Projection" not in classic
    assert "Max Exp %" not in classic
    assert "Captain %" not in showdown


def test_multi_entry_columns_add_max_exposure_and_captain_share():
    showdown = player_pool_editor_columns(showdown=True, num_lineups=2)
    classic = player_pool_editor_columns(showdown=False, num_lineups=20)
    assert showdown == [
        "Name",
        "Pos/Team",
        "Injury",
        "Salary",
        "Sleeper",
        "Ownership %",
        "CPT Own %",
        "Include",
        "Captain",
        "Lock",
        "Max Exp %",
        "Captain %",
    ]
    assert classic == [
        "Name",
        "Pos/Team",
        "Injury",
        "Salary",
        "Sleeper",
        "Ownership %",
        "Include",
        "Lock",
        "Max Exp %",
    ]
    assert len(showdown) == 12
    assert len(classic) == 9


def test_show_model_details_reveals_diagnostic_columns_that_exist():
    available = [
        "Name",
        "Position",
        "TeamAbbrev",
        "Salary",
        "Sleeper",
        "Ownership %",
        "Include",
        "Lock",
        "Projection",
        "Own Low %",
        "Own High %",
        "ProjectionSource",
        "Delta",
        "CPT Own %",
    ]
    hidden = player_pool_editor_columns(
        showdown=False,
        num_lineups=1,
        show_model_details=False,
        available=available,
    )
    shown = player_pool_editor_columns(
        showdown=False,
        num_lineups=1,
        show_model_details=True,
        available=available,
    )
    for column in ("Projection", "Own Low %", "Own High %", "ProjectionSource", "Delta"):
        assert column not in hidden
        assert column in shown
    missing_delta = player_pool_editor_columns(
        showdown=False,
        num_lineups=1,
        show_model_details=True,
        available=[column for column in available if column != "Delta"],
    )
    assert "Delta" not in missing_delta
    assert "Projection" in missing_delta
    assert "Injury" not in hidden
    assert "Injury" not in shown


def test_injury_follows_pos_team_and_respects_available_filter():
    classic_cash = player_pool_editor_columns(showdown=False, num_lineups=1)
    showdown_cash = player_pool_editor_columns(showdown=True, num_lineups=1)
    classic_multi = player_pool_editor_columns(showdown=False, num_lineups=20)
    showdown_multi = player_pool_editor_columns(showdown=True, num_lineups=2)
    for columns in (classic_cash, showdown_cash, classic_multi, showdown_multi):
        assert columns[1] == "Pos/Team"
        assert columns[2] == "Injury"
    available = [
        "Name",
        "Pos/Team",
        "Salary",
        "Sleeper",
        "Ownership %",
        "Include",
        "Lock",
        "CPT Own %",
        "Captain",
        "Max Exp %",
        "Captain %",
    ]
    missing_classic = player_pool_editor_columns(
        showdown=False,
        num_lineups=1,
        available=available,
    )
    missing_showdown = player_pool_editor_columns(
        showdown=True,
        num_lineups=2,
        available=available,
    )
    assert "Injury" not in missing_classic
    assert "Injury" not in missing_showdown
    assert missing_classic[:2] == ["Name", "Pos/Team"]
    with_injury = player_pool_editor_columns(
        showdown=False,
        num_lineups=1,
        available=[*available, "Injury"],
    )
    assert with_injury[:3] == ["Name", "Pos/Team", "Injury"]


def test_pos_team_label_is_compact_and_read_only_display():
    assert pos_team_label("WR", "phi") == "WR · PHI"
    frame = with_pos_team(
        pd.DataFrame(
            [{"Name": "A.J. Brown", "Position": "WR", "TeamAbbrev": "PHI", "Salary": 7000}]
        )
    )
    assert list(frame[POS_TEAM_COLUMN]) == ["WR · PHI"]


def _showdown_editor_pool() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ID": "1",
                "Name": "Josh Allen",
                "TeamAbbrev": "BUF",
                "Position": "QB",
                "RosterSlot": "CPT",
                "Salary": 12000,
                "Projection": 20.0,
                "Sleeper": 20.0,
                "Ownership": 0.22,
                "MaxExposure": 0.40,
                "CaptainExposure": 0.35,
                "Include": True,
                "Captain": True,
                "Lock": False,
            },
            {
                "ID": "2",
                "Name": "Josh Allen",
                "TeamAbbrev": "BUF",
                "Position": "QB",
                "RosterSlot": "FLEX",
                "Salary": 8000,
                "Projection": 20.0,
                "Sleeper": 20.0,
                "Ownership": 0.22,
                "MaxExposure": 0.40,
                "CaptainExposure": 0.35,
                "Include": True,
                "Captain": True,
                "Lock": False,
            },
            {
                "ID": "3",
                "Name": "Stefon Diggs",
                "TeamAbbrev": "BUF",
                "Position": "WR",
                "RosterSlot": "CPT",
                "Salary": 9000,
                "Projection": 15.0,
                "Sleeper": 15.0,
                "Ownership": 0.18,
                "MaxExposure": 0.55,
                "CaptainExposure": 0.10,
                "Include": True,
                "Captain": True,
                "Lock": False,
            },
            {
                "ID": "4",
                "Name": "Stefon Diggs",
                "TeamAbbrev": "BUF",
                "Position": "WR",
                "RosterSlot": "FLEX",
                "Salary": 6000,
                "Projection": 15.0,
                "Sleeper": 15.0,
                "Ownership": 0.18,
                "MaxExposure": 0.55,
                "CaptainExposure": 0.10,
                "Include": True,
                "Captain": True,
                "Lock": False,
            },
        ]
    )


def test_hidden_columns_survive_write_back_and_pos_team_stays_out_of_the_pool():
    pool = _showdown_editor_pool()
    original = collapse_for_editor(pool, showdown=True)
    displayed = with_pos_team(original)
    visible = player_pool_editor_columns(showdown=True, num_lineups=1)
    edited = displayed.loc[:, [column for column in visible if column in displayed.columns]].copy()
    edited.loc[edited["Name"].eq("Josh Allen"), "Include"] = False
    edited.loc[edited["Name"].eq("Josh Allen"), "Ownership %"] = 12.5
    edited.loc[edited["Name"].eq("Stefon Diggs"), "Lock"] = True

    merged = merge_editor_writeback(original, edited)
    assert POS_TEAM_COLUMN not in merged.columns
    assert list(merged["Position"]) == list(original["Position"])
    assert list(merged["TeamAbbrev"]) == list(original["TeamAbbrev"])
    allen = merged.loc[merged["Name"].eq("Josh Allen")].iloc[0]
    diggs = merged.loc[merged["Name"].eq("Stefon Diggs")].iloc[0]
    assert bool(allen["Include"]) is False
    assert float(allen["Ownership %"]) == pytest.approx(12.5)
    assert bool(diggs["Lock"]) is True
    assert float(allen["Projection"]) == pytest.approx(20.0)
    assert float(allen["Max Exp %"]) == pytest.approx(40.0)
    assert float(allen["Captain %"]) == pytest.approx(35.0)
    assert float(diggs["Projection"]) == pytest.approx(15.0)
    assert float(diggs["Max Exp %"]) == pytest.approx(55.0)
    assert float(diggs["Captain %"]) == pytest.approx(10.0)

    updated = apply_pool_edits(pool, merged, original, showdown=True)
    assert POS_TEAM_COLUMN not in updated.columns
    allen_rows = updated.loc[updated["Name"].eq("Josh Allen")]
    diggs_rows = updated.loc[updated["Name"].eq("Stefon Diggs")]
    assert list(allen_rows["Include"]) == [False, False]
    assert list(allen_rows["Ownership"]) == pytest.approx([0.125, 0.125])
    assert list(allen_rows["MaxExposure"]) == pytest.approx([0.40, 0.40])
    assert list(allen_rows["CaptainExposure"]) == pytest.approx([0.35, 0.35])
    assert list(allen_rows["Projection"]) == pytest.approx([20.0, 20.0])
    assert list(diggs_rows["Lock"]) == [True, True]
    assert list(diggs_rows["MaxExposure"]) == pytest.approx([0.55, 0.55])
    export = player_pool_export_frame(
        collapse_for_editor(updated, showdown=True),
        contest_type="cash",
    )
    assert POS_TEAM_COLUMN not in export.columns
    assert "Projection" in export.columns
    assert float(export.loc[export["Name"].eq("Josh Allen"), "Projection"].iloc[0]) == pytest.approx(
        20.0
    )


def test_apply_pool_edits_does_not_clear_hidden_exposure_or_projection():
    pool = _showdown_editor_pool()
    displayed = collapse_for_editor(pool, showdown=True)
    edited = displayed.drop(
        columns=["Projection", "Max Exp %", "Captain %", "Position", "TeamAbbrev"]
    )
    edited.loc[edited["Name"].eq("Josh Allen"), "Include"] = False
    # Restore identity columns the way merge_editor_writeback does, then also
    # prove apply_pool_edits itself leaves omitted exposure columns alone.
    keyed = edited.copy()
    keyed["Position"] = displayed["Position"].to_numpy()
    keyed["TeamAbbrev"] = displayed["TeamAbbrev"].to_numpy()
    updated = apply_pool_edits(pool, keyed, displayed, showdown=True)
    allen = updated.loc[updated["Name"].eq("Josh Allen")]
    assert list(allen["Include"]) == [False, False]
    assert list(allen["MaxExposure"]) == pytest.approx([0.40, 0.40])
    assert list(allen["CaptainExposure"]) == pytest.approx([0.35, 0.35])
    assert list(allen["Projection"]) == pytest.approx([20.0, 20.0])
    assert "ProjectionOverride" not in pool.columns or updated["ProjectionOverride"].isna().all()


def test_exclude_inactive_hides_out_ir_and_doubtful_and_include_everyone_restores_them():
    frame = pd.DataFrame(
        [
            {"Name": "Active WR", "Injury": "", "Include": True, "Captain": True},
            {"Name": "Saquon Barkley", "Injury": "OUT", "Include": True, "Captain": True},
            {"Name": "Will Shipley", "Injury": "IR", "Include": True, "Captain": True},
            {"Name": "Questionable TE", "Injury": "Q", "Include": True, "Captain": True},
            {"Name": "Doubtful DST", "Injury": "Doubtful", "Include": True, "Captain": True},
        ]
    )
    hidden, hidden_count = hide_inactive_editor_rows(frame, exclude_inactive=True)
    assert hidden_count == 3
    assert list(hidden["Name"]) == ["Active WR", "Questionable TE"]
    restored, restored_hidden = hide_inactive_editor_rows(frame, exclude_inactive=False)
    assert restored_hidden == 0
    assert list(restored["Name"]) == list(frame["Name"])
    assert list(frame["Include"]) == [True, True, True, True, True]


def test_compact_injury_status_is_blank_when_healthy_and_short_when_listed():
    assert compact_injury_status("") == ""
    assert compact_injury_status(None) == ""
    assert compact_injury_status(float("nan")) == ""
    assert compact_injury_status("OUT") == "OUT"
    assert compact_injury_status("IR") == "IR"
    assert compact_injury_status("Doubtful") == "D"
    assert compact_injury_status("D") == "D"
    assert compact_injury_status("QUESTIONABLE") == "Q"
    assert compact_injury_status("Q") == "Q"
    frame = with_compact_injury(
        pd.DataFrame(
            [
                {"Name": "Healthy", "Injury": ""},
                {"Name": "Out", "Injury": "OUT"},
                {"Name": "Questionable", "Injury": "QUESTIONABLE"},
                {"Name": "Missing", "Injury": pd.NA},
            ]
        )
    )
    assert list(frame["Injury"]) == ["", "OUT", "Q", ""]


def test_excluded_inactive_players_dedupes_showdown_rows_and_sorts_by_team():
    frame = pd.DataFrame(
        [
            {
                "Name": "Healthy WR",
                "Position": "WR",
                "TeamAbbrev": "PHI",
                "Injury": "",
                "RosterSlot": "FLEX",
            },
            {
                "Name": "Saquon Barkley",
                "Position": "RB",
                "TeamAbbrev": "PHI",
                "Injury": "OUT",
                "RosterSlot": "CPT",
            },
            {
                "Name": "Saquon Barkley",
                "Position": "RB",
                "TeamAbbrev": "PHI",
                "Injury": "OUT",
                "RosterSlot": "FLEX",
            },
            {
                "Name": "Questionable TE",
                "Position": "TE",
                "TeamAbbrev": "DAL",
                "Injury": "Q",
                "RosterSlot": "FLEX",
            },
            {
                "Name": "CeeDee Lamb",
                "Position": "WR",
                "TeamAbbrev": "DAL",
                "Injury": "Doubtful",
                "RosterSlot": "CPT",
            },
            {
                "Name": "CeeDee Lamb",
                "Position": "WR",
                "TeamAbbrev": "DAL",
                "Injury": "DOUBTFUL",
                "RosterSlot": "FLEX",
            },
            {
                "Name": "Will Shipley",
                "Position": "RB",
                "TeamAbbrev": "PHI",
                "Injury": "IR",
                "RosterSlot": "FLEX",
            },
            {
                "Name": "Dak Prescott",
                "Position": "QB",
                "TeamAbbrev": "DAL",
                "Injury": "D",
                "RosterSlot": "FLEX",
            },
        ]
    )
    excluded = excluded_inactive_players(frame)
    assert [item["name"] for item in excluded] == [
        "Dak Prescott",
        "CeeDee Lamb",
        "Saquon Barkley",
        "Will Shipley",
    ]
    assert [item["label"] for item in excluded] == [
        "Dak Prescott — QB · DAL (D)",
        "CeeDee Lamb — WR · DAL (D)",
        "Saquon Barkley — RB · PHI (OUT)",
        "Will Shipley — RB · PHI (IR)",
    ]
    assert excluded[0]["status"] == "D"
    assert excluded[1]["position"] == "WR"
    assert excluded[1]["team"] == "DAL"
    names = {item["name"] for item in excluded}
    assert "Healthy WR" not in names
    assert "Questionable TE" not in names
    assert excluded_inactive_players(frame.drop(columns=["Injury"])) == []
    assert excluded_inactive_players(pd.DataFrame()) == []


def test_compact_injury_display_does_not_overwrite_stored_status():
    original = pd.DataFrame(
        [
            {
                "Name": "A.J. Brown",
                "Position": "WR",
                "TeamAbbrev": "PHI",
                "Injury": "QUESTIONABLE",
                "Include": True,
                "Lock": False,
                "Ownership %": 18.0,
            }
        ]
    )
    displayed = with_compact_injury(with_pos_team(original))
    assert list(displayed["Injury"]) == ["Q"]
    edited = displayed.copy()
    edited.loc[0, "Include"] = False
    merged = merge_editor_writeback(original, edited)
    assert list(merged["Injury"]) == ["QUESTIONABLE"]
    assert bool(merged.loc[0, "Include"]) is False


def test_pool_count_caption_reports_hidden_injuries_and_filters():
    assert (
        player_pool_count_caption(
            visible_count=42,
            pool_count=42,
            hidden_inactive=13,
            exclude_inactive=True,
        )
        == "Showing 42 active players (13 OUT/IR/Doubtful hidden)"
    )
    assert (
        player_pool_count_caption(
            visible_count=42,
            pool_count=42,
            hidden_inactive=0,
            exclude_inactive=True,
        )
        == "Showing 42 active players"
    )
    assert (
        player_pool_count_caption(
            visible_count=10,
            pool_count=42,
            hidden_inactive=13,
            exclude_inactive=True,
            filters_active=True,
        )
        == "Showing 10 of 42 active players (13 OUT/IR/Doubtful hidden)"
    )
    assert (
        player_pool_count_caption(
            visible_count=10,
            pool_count=55,
            exclude_inactive=False,
            filters_active=True,
        )
        == "Showing 10 of 55 players."
    )


def _as_current_scoring(pool: pd.DataFrame) -> pd.DataFrame:
    from src.dk_scoring import SCORING_VERSION
    from src.slate_week import slate_games_from_pool, slate_key
    from src.sleeper import MATCH_CACHE_VERSION

    frame = pool.copy()
    frame["PPR"] = pd.Series(pd.NA, index=frame.index, dtype="Float64")
    frame["Scoring"] = ""
    frame["ScoringNote"] = ""
    key = slate_key(slate_games_from_pool(frame)) if "Game Info" in frame.columns else ""
    frame.attrs["scoring_version"] = SCORING_VERSION
    frame.attrs["match_schema"] = MATCH_CACHE_VERSION
    frame.attrs["slate_key"] = key
    frame.attrs["fingerprint"] = f"test|{key}"
    return frame


def _current_sleeper_summary(pool: pd.DataFrame) -> dict:
    from src.dk_scoring import SCORING_VERSION
    from src.sleeper import MATCH_CACHE_VERSION

    return {
        "ok": True,
        "applied": True,
        "scoring": SCORING_VERSION,
        "match_schema": MATCH_CACHE_VERSION,
        "season": "2026",
        "week": 9,
        "season_type": "regular",
        "fingerprint": pool.attrs.get("fingerprint") or "",
        "slate_key": pool.attrs.get("slate_key") or "",
        "matched": 0,
        "rows": int(len(pool)),
        "inactive_rows": 0,
        "ppr_fallback_rows": 0,
    }


def _player_editor(at):
    for editor in at.data_editor:
        value = editor.value
        if value is not None and "Name" in value.columns and "Include" in value.columns:
            return editor
    raise AssertionError("player editor was not on the page")


def _classic_injury_pool() -> pd.DataFrame:
    game = "PHI@DAL 11/01/2026 04:25PM ET"
    return pd.DataFrame(
        [
            {
                "ID": "1",
                "Name": "A.J. Brown",
                "Position": "WR",
                "TeamAbbrev": "PHI",
                "Salary": 7000,
                "AvgPointsPerGame": 16.0,
                "Projection": 16.0,
                "Sleeper": 16.0,
                "Injury": "",
                "Game Info": game,
            },
            {
                "ID": "2",
                "Name": "Saquon Barkley",
                "Position": "RB",
                "TeamAbbrev": "PHI",
                "Salary": 8000,
                "AvgPointsPerGame": 18.0,
                "Projection": 18.0,
                "Sleeper": 18.0,
                "Injury": "OUT",
                "Game Info": game,
            },
            {
                "ID": "3",
                "Name": "Will Shipley",
                "Position": "RB",
                "TeamAbbrev": "PHI",
                "Salary": 4500,
                "AvgPointsPerGame": 6.0,
                "Projection": 6.0,
                "Sleeper": 6.0,
                "Injury": "IR",
                "Game Info": game,
            },
            {
                "ID": "4",
                "Name": "DeVonta Smith",
                "Position": "WR",
                "TeamAbbrev": "PHI",
                "Salary": 6500,
                "AvgPointsPerGame": 14.0,
                "Projection": 14.0,
                "Sleeper": 14.0,
                "Injury": "QUESTIONABLE",
                "Game Info": game,
            },
        ]
    )


def _excluded_expander(at):
    matches = [
        item for item in at.expander if str(item.label).startswith("Excluded players")
    ]
    return matches


def test_player_pool_page_hides_injured_rows_and_keeps_cash_columns():
    app_test = pytest.importorskip("streamlit.testing.v1")
    at = app_test.AppTest.from_file(str(APP), default_timeout=90)
    scored = _as_current_scoring(_classic_injury_pool())
    at.session_state["app_view"] = "Player pool"
    at.session_state["contest_preset"] = "classic_cash"
    at.session_state["contest_format"] = "classic"
    at.session_state["player_pool"] = scored
    at.session_state["sleeper_summary"] = _current_sleeper_summary(scored)
    at.session_state["pool_signature"] = "injury-pool"
    at.session_state["vegas_schema"] = 1
    at.session_state["vegas_source_json"] = json.dumps({}, sort_keys=True)
    at.session_state["weather_by_home"] = {}
    at.session_state["weather_source_json"] = json.dumps({}, sort_keys=True)
    at.run(timeout=90)
    assert not at.exception, at.exception
    captions = " ".join(item.value for item in at.caption)
    assert "Showing 2 active players (2 OUT/IR/Doubtful hidden)" in captions
    assert "Leaving out 2: Saquon Barkley, Will Shipley" in captions
    expander = _excluded_expander(at)
    assert len(expander) == 1
    assert expander[0].label == "Excluded players (2)"
    assert expander[0].proto.expanded is False
    excluded_labels = [item.value for item in expander[0].caption]
    assert excluded_labels == [
        "Saquon Barkley — RB · PHI (OUT)",
        "Will Shipley — RB · PHI (IR)",
    ]
    editor = _player_editor(at)
    assert set(editor.value["Name"]) == {"A.J. Brown", "DeVonta Smith"}
    visible_status = dict(zip(editor.value["Name"], editor.value["Injury"].fillna("")))
    assert visible_status["A.J. Brown"] == ""
    assert visible_status["DeVonta Smith"] == "Q"
    assert list(editor.proto.column_order) == [
        "Name",
        "Pos/Team",
        "Injury",
        "Salary",
        "Sleeper",
        "Ownership %",
        "Include",
        "Lock",
    ]
    assert "Show model details" in [item.label for item in at.checkbox]
    stored = at.session_state["player_pool"]
    assert set(stored["Name"]) == {
        "A.J. Brown",
        "Saquon Barkley",
        "Will Shipley",
        "DeVonta Smith",
    }
    assert bool(stored.loc[stored["Name"].eq("Saquon Barkley"), "Include"].iloc[0]) is True
    assert stored.loc[stored["Name"].eq("DeVonta Smith"), "Injury"].iloc[0] == "QUESTIONABLE"

    at.session_state["injury_choice"] = "include"
    at.run(timeout=90)
    assert not at.exception, at.exception
    editor = _player_editor(at)
    assert set(editor.value["Name"]) == {
        "A.J. Brown",
        "Saquon Barkley",
        "Will Shipley",
        "DeVonta Smith",
    }
    restored_status = dict(zip(editor.value["Name"], editor.value["Injury"].fillna("")))
    assert restored_status["A.J. Brown"] == ""
    assert restored_status["Saquon Barkley"] == "OUT"
    assert restored_status["Will Shipley"] == "IR"
    assert restored_status["DeVonta Smith"] == "Q"
    assert _excluded_expander(at) == []
    captions = " ".join(item.value for item in at.caption)
    assert "Showing 4 of 4 players." in captions
    stored = at.session_state["player_pool"]
    assert bool(stored.loc[stored["Name"].eq("Saquon Barkley"), "Include"].iloc[0]) is True
    assert stored.loc[stored["Name"].eq("Saquon Barkley"), "Injury"].iloc[0] == "OUT"
    assert stored.loc[stored["Name"].eq("DeVonta Smith"), "Injury"].iloc[0] == "QUESTIONABLE"
    assert POS_TEAM_COLUMN not in stored.columns

    details = next(item for item in at.checkbox if item.label == "Show model details")
    details.check()
    at.run(timeout=90)
    assert not at.exception, at.exception
    editor = _player_editor(at)
    order = list(editor.proto.column_order)
    for column in ("Projection", "Own Low %", "Own High %", "ProjectionSource", "Delta"):
        if column in editor.value.columns:
            assert column in order
