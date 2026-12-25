"""Tiered salary windows derived from Standard min and Discount min."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import app_test

from src.optimizer import (
    DK_SALARY_CAP,
    NFLClassicOptimizer,
    derive_tiered_salary_ranges,
    format_tiered_salary_caption,
    optimize_tiered_salaries,
    resolve_tiered_salary_windows,
    tiered_lineup_counts,
)
from src.presets import ContestFormat, ContestPreset, get_preset_config

APP = Path(__file__).resolve().parents[1] / "app.py"
MOCK_CSV = Path(__file__).parent / "mock_dk_salaries.csv"


def test_default_two_field_ranges_match_the_example():
    ranges = derive_tiered_salary_ranges(49_500, 47_000)
    assert ranges.standard_min == 49_500
    assert ranges.standard_max == DK_SALARY_CAP
    assert ranges.discount_min == 47_000
    assert ranges.discount_max == 49_400


def test_large_gpp_preset_ranges_stay_on_the_previous_windows():
    cfg = get_preset_config(ContestPreset.CLASSIC_LARGE_GPP)
    ranges = derive_tiered_salary_ranges(
        int(cfg.standard_tier_floor),
        int(cfg.tiered_discount_floor),
    )
    assert ranges.standard_min == 49_800
    assert ranges.standard_max == 50_000
    assert ranges.discount_min == 49_200
    assert ranges.discount_max == 49_700
    assert int(cfg.tiered_discount_cap) == ranges.discount_max


@pytest.mark.parametrize(
    "standard_min, discount_min, expected_discount_min, expected_discount_max",
    [
        (49_500, 49_500, 49_400, 49_400),
        (49_500, 49_400, 49_400, 49_400),
        (49_500, 49_600, 49_400, 49_400),
        (50_000, 49_900, 49_900, 49_900),
        (50_000, 50_000, 49_900, 49_900),
        (49_900, 49_850, 49_800, 49_800),
        (49_000, 49_200, 48_900, 48_900),
    ],
)
def test_clamping_keeps_discount_min_at_or_under_the_derived_ceiling(
    standard_min,
    discount_min,
    expected_discount_min,
    expected_discount_max,
):
    ranges = derive_tiered_salary_ranges(standard_min, discount_min)
    assert ranges.standard_min == min(standard_min, DK_SALARY_CAP)
    assert ranges.discount_min == expected_discount_min
    assert ranges.discount_max == expected_discount_max
    assert ranges.discount_min <= ranges.discount_max
    assert ranges.standard_min <= DK_SALARY_CAP


def test_standard_min_above_the_cap_is_clamped():
    ranges = derive_tiered_salary_ranges(50_100, 47_000)
    assert ranges.standard_min == DK_SALARY_CAP
    assert ranges.discount_max == 49_900
    assert ranges.discount_min == 47_000


def test_lowering_standard_min_below_discount_min_does_not_raise():
    ranges = derive_tiered_salary_ranges(48_000, 49_200)
    assert ranges.standard_min == 48_000
    assert ranges.discount_max == 47_900
    assert ranges.discount_min == 47_900
    assert ranges.discount_min <= ranges.discount_max


def test_caption_lists_both_tiers_and_omits_empty_ones():
    ranges = derive_tiered_salary_ranges(49_500, 47_000)
    assert (
        format_tiered_salary_caption(105, 45, ranges)
        == "105 lineups at $49,500–$50,000; 45 lineups at $47,000–$49,400"
    )
    assert (
        format_tiered_salary_caption(1, 0, ranges)
        == "1 lineup at $49,500–$50,000"
    )
    assert (
        format_tiered_salary_caption(0, 1, ranges)
        == "1 lineup at $47,000–$49,400"
    )
    standard_n, discount_n = tiered_lineup_counts(150, 0.0)
    assert format_tiered_salary_caption(standard_n, discount_n, ranges) == (
        "150 lineups at $49,500–$50,000"
    )
    standard_n, discount_n = tiered_lineup_counts(150, 1.0)
    assert format_tiered_salary_caption(standard_n, discount_n, ranges) == (
        "150 lineups at $47,000–$49,400"
    )


def test_resolve_clamps_a_discount_floor_above_standard_min_minus_100():
    standard_floor, discount_floor, discount_cap = resolve_tiered_salary_windows(
        49_500,
        49_600,
        49_500,
    )
    assert standard_floor == 49_500
    assert discount_floor <= discount_cap
    assert discount_cap == 49_400
    assert discount_floor == 49_400


def test_optimizer_never_sees_min_salary_above_max_when_discount_min_is_too_high():
    optimizer = NFLClassicOptimizer()
    optimizer.load_from_csv(MOCK_CSV)
    optimizer.set_qb_stack(enabled=False)
    optimizer.set_max_repeating_players(None)
    lineups = optimize_tiered_salaries(
        optimizer,
        total_n=4,
        leave_money_ratio=0.5,
        standard_floor=49_500,
        discount_floor=49_600,
        discount_cap=49_500,
    )
    assert len(lineups) == 4
    salaries = [int(lu.attrs["salary"]) for lu in lineups]
    assert all(49_500 <= salary <= DK_SALARY_CAP for salary in salaries[:2])
    assert all(49_400 <= salary <= 49_400 for salary in salaries[2:])
    shortfall = getattr(optimizer, "last_shortfall", None)
    message = "" if shortfall is None else str(getattr(shortfall, "message", shortfall))
    assert "Min salary greater than max budget" not in message


def _salary_input(app, label: str):
    return next(item for item in app.number_input if item.label == label)


def test_large_gpp_ui_uses_two_salary_fields_and_the_derived_caption():
    at = app_test.AppTest.from_file(str(APP), default_timeout=90)
    at.session_state["contest_format"] = ContestFormat.CLASSIC.value
    at.session_state["contest_preset"] = ContestPreset.CLASSIC_LARGE_GPP.value
    at.run(timeout=90)
    assert not at.exception
    labels = [item.label for item in at.number_input]
    assert "Standard min salary" in labels
    assert "Discount min salary" in labels
    assert "Discount floor" not in labels
    assert "Discount Cap Ceiling" not in labels
    assert "Standard salary floor" not in labels
    assert int(_salary_input(at, "Standard min salary").value) == 49_800
    assert int(_salary_input(at, "Discount min salary").value) == 49_200
    captions = [str(item.value) for item in at.caption]
    assert any(
        "12 lineups at $49,800–$50,000; 8 lineups at $49,200–$49,700" in caption
        for caption in captions
    )


def test_lowering_standard_min_clamps_a_stale_discount_min_without_error():
    at = app_test.AppTest.from_file(str(APP), default_timeout=90)
    at.session_state["contest_format"] = ContestFormat.CLASSIC.value
    at.session_state["contest_preset"] = ContestPreset.CLASSIC_LARGE_GPP.value
    at.run(timeout=90)
    assert not at.exception
    _salary_input(at, "Discount min salary").set_value(49_700).run(timeout=90)
    assert not at.exception
    assert int(_salary_input(at, "Discount min salary").value) == 49_700
    _salary_input(at, "Standard min salary").set_value(49_000).run(timeout=90)
    assert not at.exception
    assert int(_salary_input(at, "Standard min salary").value) == 49_000
    assert int(_salary_input(at, "Discount min salary").value) <= 48_900
    captions = [str(item.value) for item in at.caption]
    assert any("$49,000–$50,000" in caption for caption in captions)
    assert any("$48,900" in caption for caption in captions)


def test_switching_presets_loads_clean_tiered_salary_defaults():
    at = app_test.AppTest.from_file(str(APP), default_timeout=90)
    at.session_state["contest_format"] = ContestFormat.CLASSIC.value
    at.session_state["contest_preset"] = ContestPreset.CLASSIC_CASH.value
    at.run(timeout=90)
    assert not at.exception
    toggle = next(
        item for item in at.toggle if item.label == "Enable Tiered Salary Distribution"
    )
    toggle.set_value(True).run(timeout=90)
    assert not at.exception
    _salary_input(at, "Standard min salary").set_value(49_000).run(timeout=90)
    _salary_input(at, "Discount min salary").set_value(48_500).run(timeout=90)
    assert not at.exception
    preset = next(item for item in at.selectbox if item.label == "Contest Preset")
    preset.set_value(ContestPreset.CLASSIC_LARGE_GPP.value).run(timeout=90)
    assert not at.exception
    assert int(_salary_input(at, "Standard min salary").value) == 49_800
    assert int(_salary_input(at, "Discount min salary").value) == 49_200
    captions = [str(item.value) for item in at.caption]
    assert any(
        "12 lineups at $49,800–$50,000; 8 lineups at $49,200–$49,700" in caption
        for caption in captions
    )
