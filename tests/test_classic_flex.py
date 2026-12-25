"""Classic FLEX takes the latest-starting player at that FLEX position.

Showdown slot order is left alone. Missing Game Info is a no-op.
"""

from __future__ import annotations

import pandas as pd

from src.classic_flex import order_classic_flex, with_lineup_game_info
from src.exporter import CLASSIC_UPLOAD_COLUMNS, lineups_to_dk_upload_csv
from src.lineup_view import lineup_detail_frame
from src.optimizer import NFLClassicOptimizer, NFLShowdownOptimizer
from src.parser import parse_dk_csv
from src.presets import ContestFormat, ContestPreset, apply_preset
from src.slate_games import kickoff_datetime
from pathlib import Path

MOCK_CLASSIC = Path(__file__).parent / "mock_dk_salaries.csv"
MOCK_SHOWDOWN = Path(__file__).parent / "mock_dk_showdown.csv"

EARLY = "NYJ@NE 09/10/2025 01:00PM ET"
MID = "PHI@DAL 09/10/2025 04:25PM ET"
LATE = "KC@BUF 09/10/2025 08:20PM ET"
NEXT_DAY = "LAR@SEA 09/11/2025 08:15PM ET"
NOON = "MIA@IND 09/10/2025 12:00PM ET"
MIDNIGHT = "LAR@SEA 09/11/2025 12:00AM ET"


def _row(slot, name, player_id, position, salary, projection, game, team="BUF") -> dict:
    return {
        "Slot": slot,
        "ID": str(player_id),
        "Name": name,
        "Name + ID": f"{name} ({player_id})",
        "Position": position,
        "Team": team,
        "Salary": salary,
        "Projection": projection,
        "Game Info": game,
    }


def _classic_lineup(*, flex_pos: str, games: dict[str, str]) -> pd.DataFrame:
    """Nine-player Classic roster. ``games`` maps player id to Game Info."""
    rows = [
        _row("QB", "QB One", "1", "QB", 7000, 20.0, games.get("1", MID), "KC"),
        _row("RB", "RB Early", "2", "RB", 6000, 15.0, games.get("2", EARLY), "NYJ"),
        _row("RB", "RB Mid", "3", "RB", 5800, 14.0, games.get("3", MID), "PHI"),
        _row("WR", "WR Early", "4", "WR", 5600, 13.0, games.get("4", EARLY), "NYJ"),
        _row("WR", "WR Mid", "5", "WR", 5400, 12.0, games.get("5", MID), "DAL"),
        _row("WR", "WR Late", "6", "WR", 5200, 11.0, games.get("6", LATE), "KC"),
        _row("TE", "TE Early", "7", "TE", 4000, 9.0, games.get("7", EARLY), "NYJ"),
        _row("FLEX", "FLEX Player", "8", flex_pos, 5000, 10.0, games.get("8", EARLY), "TB"),
        _row("DST", "Bears", "9", "DST", 2500, 6.0, games.get("9", EARLY), "CHI"),
    ]
    if flex_pos == "RB":
        rows[7] = _row("FLEX", "RB Flex", "8", "RB", 5000, 10.0, games.get("8", EARLY), "TB")
    elif flex_pos == "WR":
        rows[7] = _row("FLEX", "WR Flex", "8", "WR", 5000, 10.0, games.get("8", EARLY), "TB")
    else:
        rows[7] = _row("FLEX", "TE Flex", "8", "TE", 5000, 10.0, games.get("8", EARLY), "TB")
    frame = pd.DataFrame(rows)
    frame.attrs["salary"] = int(frame["Salary"].sum())
    frame.attrs["projection"] = float(frame["Projection"].sum())
    return frame


def _slot_names(lineup: pd.DataFrame) -> list[tuple[str, str]]:
    return list(zip(lineup["Slot"].astype(str), lineup["Name"].astype(str)))


def test_kickoff_parser_handles_dk_clock_timezone_and_cross_day():
    evening = kickoff_datetime("LAR@SEA 12/25/2026 08:15PM ET")
    afternoon = kickoff_datetime("LAR@SEA 12/25/2026 04:25PM ET")
    midnight = kickoff_datetime(MIDNIGHT)
    noon = kickoff_datetime(NOON)
    pacific = kickoff_datetime("LAR@SEA 12/25/2026 05:15PM PT")
    next_day = kickoff_datetime(NEXT_DAY)
    same_evening = kickoff_datetime("LAR@SEA 09/10/2025 08:15PM ET")
    assert evening is not None and afternoon is not None
    assert evening > afternoon
    assert midnight is not None and noon is not None
    assert midnight > noon
    assert pacific is not None and evening is not None
    assert pacific == evening
    assert next_day is not None and same_evening is not None
    assert next_day > same_evening
    assert kickoff_datetime("KC@BUF 01:00PM ET") is None
    assert kickoff_datetime("TB@ATL In Progress") is None
    assert kickoff_datetime("not a game") is None
    assert kickoff_datetime("") is None
    assert kickoff_datetime(None) is None


def test_rb_flex_moves_the_latest_running_back():
    lineup = _classic_lineup(
        flex_pos="RB",
        games={"2": EARLY, "3": MID, "8": EARLY},
    )
    ordered = order_classic_flex(lineup)
    assert list(ordered["Slot"]) == list(CLASSIC_UPLOAD_COLUMNS)
    rbs = ordered.loc[ordered["Position"].eq("RB")]
    assert list(rbs["Name"]) == ["RB Early", "RB Flex", "RB Mid"]
    assert ordered.loc[ordered["Slot"].eq("FLEX"), "Name"].iloc[0] == "RB Mid"
    assert set(ordered["ID"]) == set(lineup["ID"])
    assert int(ordered["Salary"].sum()) == int(lineup["Salary"].sum())
    assert float(ordered["Projection"].sum()) == float(lineup["Projection"].sum())
    assert ordered.attrs["salary"] == lineup.attrs["salary"]


def test_wr_flex_moves_the_latest_wide_receiver():
    lineup = _classic_lineup(
        flex_pos="WR",
        games={"4": EARLY, "5": MID, "6": LATE, "8": EARLY},
    )
    ordered = order_classic_flex(lineup)
    wrs = ordered.loc[ordered["Position"].eq("WR")]
    assert list(wrs["Name"]) == ["WR Early", "WR Mid", "WR Flex", "WR Late"]
    assert ordered.loc[ordered["Slot"].eq("FLEX"), "Name"].iloc[0] == "WR Late"
    dedicated = ordered.loc[ordered["Slot"].eq("WR"), "Name"].tolist()
    assert dedicated == ["WR Early", "WR Mid", "WR Flex"]
    assert set(ordered["ID"]) == set(lineup["ID"])


def test_te_flex_moves_the_latest_tight_end():
    lineup = _classic_lineup(
        flex_pos="TE",
        games={"7": LATE, "8": EARLY},
    )
    ordered = order_classic_flex(lineup)
    tes = ordered.loc[ordered["Position"].eq("TE")]
    assert list(tes["Name"]) == ["TE Flex", "TE Early"]
    assert ordered.loc[ordered["Slot"].eq("TE"), "Name"].iloc[0] == "TE Flex"
    assert ordered.loc[ordered["Slot"].eq("FLEX"), "Name"].iloc[0] == "TE Early"
    assert set(ordered["ID"]) == set(lineup["ID"])


def test_tied_kickoffs_keep_the_existing_order():
    lineup = _classic_lineup(
        flex_pos="RB",
        games={"2": MID, "3": MID, "8": MID},
    )
    ordered = order_classic_flex(lineup)
    assert ordered is lineup
    assert _slot_names(ordered) == _slot_names(lineup)


def test_flex_already_latest_is_a_noop_even_when_dedicated_slots_are_unsorted():
    lineup = _classic_lineup(
        flex_pos="WR",
        games={"4": LATE, "5": EARLY, "6": MID, "8": LATE},
    )
    ordered = order_classic_flex(lineup)
    assert ordered is lineup
    assert list(ordered.loc[ordered["Slot"].eq("WR"), "Name"]) == ["WR Early", "WR Mid", "WR Late"]


def test_tied_later_dedicated_players_pick_the_first_in_existing_order():
    lineup = _classic_lineup(
        flex_pos="RB",
        games={"2": LATE, "3": LATE, "8": EARLY},
    )
    ordered = order_classic_flex(lineup)
    assert ordered.loc[ordered["Slot"].eq("FLEX"), "Name"].iloc[0] == "RB Early"
    assert list(ordered.loc[ordered["Slot"].eq("RB"), "Name"]) == ["RB Mid", "RB Flex"]


def test_missing_or_malformed_game_info_is_a_safe_noop():
    lineup = _classic_lineup(flex_pos="RB", games={"2": EARLY, "3": MID, "8": EARLY})
    missing = lineup.drop(columns=["Game Info"])
    assert order_classic_flex(missing) is missing

    blank = lineup.copy()
    blank["Game Info"] = ""
    assert order_classic_flex(blank) is blank

    malformed = lineup.copy()
    malformed["Game Info"] = "not a kickoff"
    ordered = order_classic_flex(malformed)
    assert ordered is malformed

    partial = lineup.copy()
    partial.loc[partial["ID"].eq("3"), "Game Info"] = "In Progress"
    partial.loc[partial["ID"].eq("8"), "Game Info"] = MID
    # FLEX already has a parseable kickoff, and the only later dedicated RB
    # lost its clock, so the unranked player is not promoted.
    kept = order_classic_flex(partial)
    assert kept is partial


def test_unranked_flex_promotes_the_latest_parseable_peer():
    lineup = _classic_lineup(
        flex_pos="RB",
        games={"2": EARLY, "3": LATE, "8": EARLY},
    )
    lineup.loc[lineup["Slot"].eq("FLEX"), "Game Info"] = ""
    ordered = order_classic_flex(lineup)
    assert ordered.loc[ordered["Slot"].eq("FLEX"), "Name"].iloc[0] == "RB Mid"
    assert list(ordered.loc[ordered["Slot"].eq("RB"), "Name"]) == ["RB Early", "RB Flex"]


def test_classic_upload_csv_exports_latest_flex_and_keeps_membership():
    lineup = _classic_lineup(
        flex_pos="WR",
        games={"4": EARLY, "5": MID, "6": LATE, "8": EARLY},
    )
    csv_text = lineups_to_dk_upload_csv([lineup], contest_format="classic")
    lines = csv_text.strip().splitlines()
    assert lines[0] == "QB,RB,RB,WR,WR,WR,TE,FLEX,DST"
    cells = lines[1].split(",")
    assert cells == [
        "QB One (1)",
        "RB Early (2)",
        "RB Mid (3)",
        "WR Early (4)",
        "WR Mid (5)",
        "WR Flex (8)",
        "TE Early (7)",
        "WR Late (6)",
        "Bears (9)",
    ]
    exported_ids = {cell[cell.rfind("(") + 1 : -1] for cell in cells}
    assert exported_ids == set(lineup["ID"])
    assert int(lineup["Salary"].sum()) == 46500
    assert float(lineup["Projection"].sum()) == 110.0

    view = lineup_detail_frame(lineup, None)
    assert list(view["Slot"]) == list(CLASSIC_UPLOAD_COLUMNS)
    assert view.loc[view["Slot"].eq("FLEX"), "Name"].iloc[0] == "WR Late"


def test_display_fills_game_info_from_the_pool_when_the_lineup_omits_it():
    lineup = _classic_lineup(
        flex_pos="TE",
        games={"7": LATE, "8": EARLY},
    )
    bare = lineup.drop(columns=["Game Info"])
    pool = lineup.rename(columns={"Team": "TeamAbbrev"})[
        ["ID", "Name", "Position", "TeamAbbrev", "Salary", "Projection", "Game Info"]
    ]
    filled = with_lineup_game_info(bare, pool)
    assert list(filled["Game Info"]) == list(lineup["Game Info"])
    view = lineup_detail_frame(bare, pool)
    assert view.loc[view["Slot"].eq("FLEX"), "Name"].iloc[0] == "TE Early"
    assert "Game Info" not in view.columns


def test_showdown_order_and_export_are_unchanged():
    rows = [
        _row("CPT", "Captain", "10", "QB", 15000, 30.0, LATE, "KC"),
        _row("FLEX", "Cheap", "11", "RB", 3000, 8.0, EARLY, "NYJ"),
        _row("FLEX", "Mid", "12", "WR", 7000, 12.0, MID, "PHI"),
        _row("FLEX", "Top", "13", "WR", 11000, 18.0, LATE, "KC"),
        _row("FLEX", "Next", "14", "TE", 9000, 14.0, EARLY, "NYJ"),
        _row("FLEX", "Low", "15", "DST", 4000, 7.0, MID, "PHI"),
    ]
    lineup = pd.DataFrame(rows)
    ordered = order_classic_flex(lineup)
    assert ordered is lineup
    csv_text = lineups_to_dk_upload_csv([lineup], contest_format="showdown")
    assert csv_text.splitlines()[0] == "CPT,FLEX,FLEX,FLEX,FLEX,FLEX"
    # Showdown export still uses salary order, not kickoff order.
    assert csv_text.splitlines()[1] == "10,13,14,12,15,11"


def test_generated_classic_lineups_place_late_flex_and_keep_showdown_hashes():
    classic = parse_dk_csv(MOCK_CLASSIC)
    cash = NFLClassicOptimizer()
    cash.load_from_dataframe(classic)
    apply_preset(cash, ContestPreset.CLASSIC_CASH, jitter_seed=42)
    cash_lineup = cash.generate_lineups()[0]
    assert "Game Info" in cash_lineup.columns
    flex = cash_lineup.loc[cash_lineup["Slot"].eq("FLEX")].iloc[0]
    flex_pos = str(flex["Position"]).split("/")[0]
    peers = cash_lineup.loc[cash_lineup["Position"].astype(str).str.split("/").str[0].eq(flex_pos)]
    flex_kick = kickoff_datetime(flex["Game Info"])
    peer_kicks = [kickoff_datetime(value) for value in peers["Game Info"]]
    known = [kick for kick in peer_kicks if kick is not None]
    if flex_kick is not None and known:
        assert flex_kick == max(known)

    small = NFLClassicOptimizer()
    small.load_from_dataframe(classic)
    apply_preset(small, ContestPreset.CLASSIC_SMALL_GPP, jitter_seed=42)
    for lineup in small.generate_lineups():
        flex = lineup.loc[lineup["Slot"].eq("FLEX")].iloc[0]
        flex_pos = str(flex["Position"]).split("/")[0]
        peers = lineup.loc[lineup["Position"].astype(str).str.split("/").str[0].eq(flex_pos)]
        known = [kickoff_datetime(value) for value in peers["Game Info"]]
        known = [kick for kick in known if kick is not None]
        flex_kick = kickoff_datetime(flex["Game Info"])
        if flex_kick is not None and known:
            assert flex_kick == max(known)
        csv_text = lineups_to_dk_upload_csv([lineup])
        exported_flex = csv_text.splitlines()[1].split(",")[7]
        assert exported_flex == str(flex["Name + ID"])

    showdown_pool = parse_dk_csv(MOCK_SHOWDOWN, contest_format=ContestFormat.SHOWDOWN)
    showdown = NFLShowdownOptimizer()
    showdown.load_from_dataframe(showdown_pool)
    apply_preset(showdown, ContestPreset.SHOWDOWN_CASH, jitter_seed=42)
    show_lineup = showdown.generate_lineups()[0]
    assert "Game Info" not in show_lineup.columns
    assert list(show_lineup["Slot"]) == ["CPT", "FLEX", "FLEX", "FLEX", "FLEX", "FLEX"]
