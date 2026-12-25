"""Contest preset definitions and solver configuration for Classic / Showdown."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

from .cash_rules import pass_catcher_rule_label, qb_rb_rule_label
from .showdown_rules import (
    DEFAULT_MAX_UNUSED_SALARY,
    DEFAULT_MIN_PLAYERS_PER_TEAM,
    DEFAULT_SHOWDOWN_CAP,
    captain_rule_label,
    salary_floor_label,
    team_rule_label,
)

if TYPE_CHECKING:
    from .optimizer import BaseNFLOptimizer


class ContestFormat(str, Enum):
    CLASSIC = "classic"
    SHOWDOWN = "showdown"


class ContestPreset(str, Enum):
    CLASSIC_CASH = "classic_cash"
    CLASSIC_SMALL_GPP = "classic_small_gpp"
    CLASSIC_LARGE_GPP = "classic_large_gpp"
    SHOWDOWN_GPP = "showdown_gpp"
    SHOWDOWN_CASH = "showdown_cash"


CLASSIC_PRESETS = (
    ContestPreset.CLASSIC_CASH,
    ContestPreset.CLASSIC_SMALL_GPP,
    ContestPreset.CLASSIC_LARGE_GPP,
)

SHOWDOWN_PRESETS = (
    ContestPreset.SHOWDOWN_CASH,
    ContestPreset.SHOWDOWN_GPP,
)

PRESET_LABELS = {
    ContestPreset.CLASSIC_CASH: "Cash (50/50s & Double-Ups)",
    ContestPreset.CLASSIC_SMALL_GPP: "Small-Field / Single-Entry GPP",
    ContestPreset.CLASSIC_LARGE_GPP: "Large-Field Multi-Entry GPP (1–150 Max)",
    ContestPreset.SHOWDOWN_GPP: "Showdown GPP",
    ContestPreset.SHOWDOWN_CASH: "Showdown Cash",
}

# Position-specific relative SDs for large-field Classic GPP (within ~12–18%).
LARGE_FIELD_POSITION_SDS = {
    "QB": 0.12,
    "RB": 0.15,
    "WR": 0.18,
    "TE": 0.16,
    "DST": 0.14,
    "K": 0.14,
}


@dataclass(frozen=True)
class PresetConfig:
    """Declarative solver rules for a contest preset."""

    format: ContestFormat
    label: str
    lineup_count_range: Tuple[int, int]
    default_lineup_count: int
    # Jitter: either fixed 0.0, a (min, max) uniform relative band, or position SDs.
    jitter_pct: Optional[Tuple[float, float]] = None
    position_jitter_sds: Optional[Dict[str, float]] = None
    enable_qb_stack: bool = False
    stack_pass_catchers: int = 1
    enable_bring_back: bool = False
    bring_back_position: str = "WR"
    # Double stacks are QB + WR + WR/TE. Single stacks stay QB + WR/TE.
    require_wr_in_stack: bool = False
    # FLEX eligibility. None keeps RB, WR, and TE. ("RB", "WR") blocks a second tight end.
    flex_positions: Optional[Tuple[str, ...]] = None
    # Hard cap on tight ends in one lineup, captain included on Showdown.
    # None leaves the count uncapped. Classic presets default to 1.
    max_tes: Optional[int] = None
    # Classic cash drops WR/RB/TE under this salary unless the user locks them.
    min_skill_salary: Optional[int] = None
    # Classic cash only. At most one WR or TE from a team unless its QB is rostered.
    # Strict mode keeps that cap even when the quarterback is in the lineup.
    pass_catcher_team_cap: bool = False
    strict_pass_catcher_cap: bool = False
    # Classic cash only. A quarterback and a running back from one team cannot
    # share a lineup, including when the running back is in FLEX.
    ban_same_team_qb_rb: bool = False
    # Fewer than 10 games tightens the repeating-player cap; 4 games lowers stack exposure.
    slate_aware_gpp: bool = False
    # Independent short-slate rules. Large-Field GPP turns both on with slate_aware_gpp.
    # When the stack cap is on: 30% on <=4-game slates, 40% otherwise. Off: no cap.
    short_slate_stack_cap: bool = False
    short_slate_overlap_clamp: bool = False
    # Classic drops backup skill players. Off keeps them in the solve pool.
    drop_backup_players: bool = True
    # Off keeps every construction rule and reports a shortfall instead of dropping one.
    relax_construction: bool = True
    # Full-cap tier floor when tiered salary is on. Must stay at or under the cap.
    standard_tier_floor: int = 49_800
    # Projection adjustments. Both stay on unless the user turns one off.
    apply_vegas_adjustments: bool = True
    apply_weather_adjustments: bool = True
    exclude_vs_dst: bool = False
    max_repeating_players: Optional[int] = None
    # Cumulative ownership cap as a fraction (1.25 == 125%). None = do not apply.
    max_cumulative_ownership: Optional[float] = None
    # Fraction of the batch one player may occupy. None leaves exposure uncapped.
    max_player_exposure: Optional[float] = None
    tiered_salary: bool = False
    tiered_leave_ratio: float = 0.40
    tiered_discount_floor: int = 48_000
    # Discount ceiling is derived as standard_tier_floor - 100. Large-Field GPP
    # keeps $49,700 because its standard floor is $49,800.
    tiered_discount_cap: int = 49_700
    # Showdown-specific
    min_salary_cap: Optional[int] = None
    max_salary_cap: Optional[int] = None
    min_teams: Optional[int] = None
    game_script_correlation: bool = False
    cpt_qb_pass_catchers: int = 2
    max_k_dst_combined: Optional[int] = None
    # Showdown roster cap. 1 blocks both teams' kickers in one lineup. None = no cap.
    max_kickers: Optional[int] = None
    # Showdown cash: at most one defense, same idea as the kicker cap.
    max_dst: Optional[int] = None
    # Showdown cash removes every defense from the pool.
    ban_dst: bool = False
    # Showdown cash: at most this many players priced under the threshold.
    max_below_salary_players: Optional[int] = None
    below_salary_threshold: Optional[int] = None
    # Showdown cash: at most this many running backs from one team. None = no cap.
    max_rbs_per_team: Optional[int] = None
    # Showdown cash tries to roster both starting QBs and both starting RBs.
    require_starting_core: bool = False
    allow_kicker_captain: bool = False
    # Showdown lineup rules. Off on Classic. They do not change a projection.
    # K and DST stay eligible at FLEX and are never CPT while the ban is on.
    ban_k_dst_captain: bool = False
    # At least this many players from each team. CPT and FLEX each count as one.
    # Off leaves DraftKings' cap of five from one team in place, so a 5-1
    # lineup is legal and a 6-0 lineup is not.
    min_players_per_team_enabled: bool = False
    min_players_per_team: int = DEFAULT_MIN_PLAYERS_PER_TEAM
    # Maximum salary left unused. Spend must reach the slate cap minus this.
    salary_floor: bool = False
    max_unused_salary: int = DEFAULT_MAX_UNUSED_SALARY
    # Large-field lineup construction. Off on every preset except Large-Field GPP.
    # These choose roster shape. They do not change a projection.
    primary_stack: bool = False
    primary_pass_catchers: int = 2
    primary_bring_backs: int = 1
    primary_game_min: int = 4
    primary_game_max: int = 5
    primary_bring_back_wr1: bool = False
    mini_stack: bool = False
    mini_stack_count: int = 1
    rb_dst_favorite: bool = False
    favorite_margin: float = 7.0
    ban_underdog_rbs: bool = False
    underdog_margin: float = 7.0
    # Leave out unlocked QBs favored by this inclusive window. Off except Large GPP.
    ban_qb_favorite_window: bool = False
    qb_favorite_low: float = 7.0
    qb_favorite_high: float = 9.5
    # None leaves DST salary uncapped. Large GPP defaults to $3,400.
    max_dst_salary: Optional[int] = None
    # Large GPP lets a favorite RB + DST pairing exceed that cap. Other presets
    # leave the exemption off. The checkbox is disabled while the cap is blank.
    exempt_favorite_dst_salary: bool = False
    # Portfolio shares. 0 applies the preference to no lineups.
    own_wr1_share: float = 0.0
    bring_back_top_share: float = 0.0
    # Showdown cash captain pool. None keeps the default CPT positions.
    captain_positions: Optional[Tuple[str, ...]] = None
    captain_min_salary: Optional[int] = None
    flex_min_salary: Optional[int] = None
    description: str = ""


PRESET_CONFIGS: Dict[ContestPreset, PresetConfig] = {
    ContestPreset.CLASSIC_CASH: PresetConfig(
        format=ContestFormat.CLASSIC,
        label=PRESET_LABELS[ContestPreset.CLASSIC_CASH],
        lineup_count_range=(1, 1),
        default_lineup_count=1,
        jitter_pct=(0.0, 0.0),
        enable_qb_stack=False,
        flex_positions=("RB", "WR"),
        max_tes=1,
        min_skill_salary=4_200,
        pass_catcher_team_cap=True,
        strict_pass_catcher_cap=False,
        ban_same_team_qb_rb=True,
        exclude_vs_dst=False,
        max_repeating_players=None,
        description=(
            "Single deterministic cash lineup. No stacks. FLEX is WR or RB. "
            "WR, RB, and TE under $4,200 are excluded unless locked. "
            "At most one WR or TE from a team unless that team's quarterback is rostered. "
            "A quarterback is never rostered with a running back from the same team, including FLEX. "
            "At most one tight end."
        ),
    ),
    ContestPreset.CLASSIC_SMALL_GPP: PresetConfig(
        format=ContestFormat.CLASSIC,
        label=PRESET_LABELS[ContestPreset.CLASSIC_SMALL_GPP],
        lineup_count_range=(1, 5),
        default_lineup_count=3,
        jitter_pct=(0.05, 0.08),
        enable_qb_stack=True,
        stack_pass_catchers=1,
        enable_bring_back=False,
        exclude_vs_dst=True,
        max_repeating_players=6,
        max_tes=1,
        description=(
            "Small-field GPP: light jitter, QB + 1 WR/TE, exclude vs DST, "
            "max 6 repeats, at most one tight end."
        ),
    ),
    ContestPreset.CLASSIC_LARGE_GPP: PresetConfig(
        format=ContestFormat.CLASSIC,
        label=PRESET_LABELS[ContestPreset.CLASSIC_LARGE_GPP],
        lineup_count_range=(1, 150),
        default_lineup_count=20,
        jitter_pct=(0.12, 0.18),
        position_jitter_sds=LARGE_FIELD_POSITION_SDS,
        enable_qb_stack=True,
        stack_pass_catchers=2,
        enable_bring_back=True,
        bring_back_position="SKILL",
        require_wr_in_stack=True,
        flex_positions=("RB", "WR"),
        max_tes=1,
        slate_aware_gpp=True,
        short_slate_stack_cap=True,
        short_slate_overlap_clamp=True,
        exclude_vs_dst=True,
        max_repeating_players=5,
        max_cumulative_ownership=1.25,
        max_player_exposure=0.50,
        primary_stack=True,
        primary_pass_catchers=2,
        primary_bring_backs=1,
        primary_game_min=4,
        primary_game_max=5,
        primary_bring_back_wr1=False,
        mini_stack=True,
        mini_stack_count=1,
        rb_dst_favorite=True,
        favorite_margin=7.0,
        ban_underdog_rbs=False,
        underdog_margin=7.0,
        ban_qb_favorite_window=True,
        qb_favorite_low=7.0,
        qb_favorite_high=9.5,
        max_dst_salary=3_400,
        exempt_favorite_dst_salary=True,
        own_wr1_share=0.0,
        bring_back_top_share=0.0,
        tiered_salary=True,
        tiered_leave_ratio=0.40,
        tiered_discount_floor=49_200,
        tiered_discount_cap=49_700,
        description=(
            "Large-field multi-entry: QB + WR + WR/TE, skill bring-back, "
            "4–5 players from the quarterback's game, one other two-player "
            "same-game stack, and a favorite's DST paired with that team's RB. "
            "Quarterbacks favored by 7–9.5 are left out. A DST over $3,400 is left "
            "out unless that favorite pairing uses it. "
            "FLEX is WR or RB, at most one tight end, slate-aware overlap, 50% player exposure, "
            "salary from $49,200 to $50,000."
        ),
    ),
    ContestPreset.SHOWDOWN_GPP: PresetConfig(
        format=ContestFormat.SHOWDOWN,
        label=PRESET_LABELS[ContestPreset.SHOWDOWN_GPP],
        lineup_count_range=(1, 150),
        default_lineup_count=10,
        jitter_pct=(0.08, 0.14),
        min_salary_cap=48_000,
        max_salary_cap=49_800,
        min_teams=2,
        game_script_correlation=True,
        cpt_qb_pass_catchers=2,
        max_k_dst_combined=2,
        max_kickers=1,
        max_repeating_players=3,
        allow_kicker_captain=False,
        ban_k_dst_captain=True,
        min_players_per_team_enabled=False,
        min_players_per_team=2,
        salary_floor=False,
        max_unused_salary=DEFAULT_MAX_UNUSED_SALARY,
        flex_min_salary=1_200,
        description=(
            "Showdown GPP: salary window, both teams, at least one player from each team, "
            "CPT QB needs 2 WR/TE plus an opposing skill player, no K or DST captains, "
            "at most one kicker, no FLEX under $1,200, drop players at 1.0 points or less, "
            "max 3 repeats. The salary floor is off; turning it on leaves at most $1,500 unused."
        ),
    ),
    ContestPreset.SHOWDOWN_CASH: PresetConfig(
        format=ContestFormat.SHOWDOWN,
        label=PRESET_LABELS[ContestPreset.SHOWDOWN_CASH],
        lineup_count_range=(1, 5),
        default_lineup_count=1,
        jitter_pct=(0.0, 0.0),
        min_salary_cap=49_600,
        max_salary_cap=50_000,
        min_teams=2,
        game_script_correlation=False,
        max_k_dst_combined=2,
        max_kickers=1,
        ban_dst=True,
        max_repeating_players=None,
        allow_kicker_captain=False,
        ban_k_dst_captain=True,
        min_players_per_team_enabled=False,
        min_players_per_team=2,
        salary_floor=True,
        max_unused_salary=DEFAULT_MAX_UNUSED_SALARY,
        captain_positions=("QB", "RB", "WR"),
        captain_min_salary=8_000,
        flex_min_salary=3_500,
        max_below_salary_players=1,
        below_salary_threshold=4_500,
        max_rbs_per_team=1,
        require_starting_core=True,
        description=(
            "Showdown Cash: spend $49,600–$50,000, no defense, at most one kicker, "
            "at least one player from each team, no K or DST captain, "
            "at most one running back from each team, FLEX at $3,500+, "
            "at most one player under $4,500, and both starting quarterbacks "
            "and running backs when they fit. The salary floor allows at most "
            "$1,500 unused; the $49,600 window is the tighter spend floor."
        ),
    ),
}


def presets_for_format(contest_format: ContestFormat) -> Tuple[ContestPreset, ...]:
    if contest_format is ContestFormat.SHOWDOWN:
        return SHOWDOWN_PRESETS
    return CLASSIC_PRESETS


def get_preset_config(preset: ContestPreset) -> PresetConfig:
    return PRESET_CONFIGS[preset]


# Identity fields stay on the preset. Lineup count is applied separately.
_LOCKED_OVERRIDE_FIELDS = frozenset(
    {"format", "label", "description", "lineup_count_range", "default_lineup_count"}
)


def config_with_overrides(
    config: PresetConfig,
    *,
    lineup_count: int,
    overrides: Dict[str, Any],
) -> PresetConfig:
    """
    Copy ``config`` with solver fields replaced by UI overrides.

    Unknown keys are ignored. ``lineup_count`` becomes the count shown as the
    actual lineup count (the allowed range stays the preset's).
    """
    allowed = {f.name for f in fields(PresetConfig)} - _LOCKED_OVERRIDE_FIELDS
    updates = {key: overrides[key] for key in allowed if key in overrides}
    updates["default_lineup_count"] = int(lineup_count)
    return replace(config, **updates)


def _fmt_pct_band(band: Optional[Tuple[float, float]]) -> str:
    if band is None:
        return "None"
    lo, hi = float(band[0]), float(band[1])
    if lo == 0.0 and hi == 0.0:
        return "None (deterministic)"
    if lo == hi:
        return f"{lo * 100:.0f}%"
    return f"{lo * 100:.0f}–{hi * 100:.0f}%"


FLEX_POSITION_LABELS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("WR or RB", ("RB", "WR")),
    ("WR", ("WR",)),
    ("RB", ("RB",)),
    ("Any", ("RB", "TE", "WR")),
)


def flex_positions_for_label(label: str) -> Tuple[str, ...]:
    """Map a flex radio label to the positions allowed in the FLEX slot."""
    for name, positions in FLEX_POSITION_LABELS:
        if name == label:
            return positions
    raise ValueError("flex label must be WR or RB, WR, RB, or Any")


def flex_position_label(positions: Optional[Tuple[str, ...]]) -> str:
    """Label for a flex-position tuple. An empty value means the full DraftKings flex."""
    if not positions:
        return "Any"
    wanted = frozenset(str(pos).upper() for pos in positions)
    for name, allowed in FLEX_POSITION_LABELS:
        if frozenset(allowed) == wanted:
            return name
    return ", ".join(sorted(wanted))


def max_tes_label(value: Optional[int]) -> str:
    """Settings-table label. None is Off."""
    if value is None:
        return "Off"
    return str(int(value))


def max_te_choices(contest_format: ContestFormat) -> Tuple[str, ...]:
    """Max TEs labels. Classic has the TE spot plus Flex. Showdown has six spots."""
    if contest_format is ContestFormat.SHOWDOWN:
        return ("1", "2", "3", "4", "5", "6", "Off")
    return ("1", "2", "Off")


def max_tes_from_choice(choice: str) -> Optional[int]:
    """Parse a Max TEs label. Off means no cap."""
    label = str(choice).strip()
    if label == "Off":
        return None
    if label not in {"1", "2", "3", "4", "5", "6"}:
        raise ValueError("Max TEs must be 1–6 or Off")
    return int(label)


def flex_allows_tight_end(positions: Optional[Tuple[str, ...]]) -> bool:
    """None is the full DraftKings flex, which includes a tight end."""
    if not positions:
        return True
    return "TE" in {str(pos).upper() for pos in positions}


def max_te_flex_note(
    flex_positions: Optional[Tuple[str, ...]],
    max_tes: Optional[int],
) -> Optional[str]:
    """Caption when Flex and Max TEs disagree about a second tight end.

    Flex that includes TE, with a cap of 1, still blocks that second tight end.
    Flex that excludes TE already leaves only the TE spot, so 2 or Off does not add one.
    """
    allows = flex_allows_tight_end(flex_positions)
    if allows and max_tes == 1:
        return (
            "Flex can be a tight end. Max TEs still keeps each lineup to 1 tight end."
        )
    if not allows and (max_tes is None or int(max_tes) > 1):
        return (
            "Flex does not include a tight end, so a lineup already has at most 1 tight end."
        )
    return None


def format_preset_summary(config: PresetConfig) -> List[Tuple[str, str]]:
    """
    Build readable (setting, value) rows for UI display from a PresetConfig.

    Single source of truth: derive labels from the config fields / description,
    do not hardcode per-preset copy beyond PresetConfig itself.
    """
    lo, hi = config.lineup_count_range
    rows: List[Tuple[str, str]] = [
        (
            "Lineup count",
            f"{config.default_lineup_count} (allowed {lo}–{hi})",
        ),
    ]

    if config.position_jitter_sds:
        band = _fmt_pct_band(config.jitter_pct)
        rows.append(
            (
                "Projection jitter",
                f"Position SDs (~{band} relative)",
            )
        )
    else:
        rows.append(("Projection jitter", _fmt_pct_band(config.jitter_pct)))

    if config.format is ContestFormat.CLASSIC:
        if config.enable_qb_stack:
            if config.require_wr_in_stack and config.stack_pass_catchers >= 2:
                stack = f"QB + WR + {config.stack_pass_catchers - 1} WR/TE"
            else:
                stack = f"QB + {config.stack_pass_catchers} WR/TE"
            if config.enable_bring_back:
                bring = "skill" if config.bring_back_position == "SKILL" else config.bring_back_position
                stack += f" + {bring} bring-back"
            rows.append(("Stacks", stack))
        else:
            rows.append(("Stacks", "None"))
        rows.extend(_construction_summary_rows(config))
        rows.append(("Flex", flex_position_label(config.flex_positions)))
        rows.append(("Max TEs", max_tes_label(config.max_tes)))
        if config.min_skill_salary is not None:
            rows.append(("Skill salary floor", f"${config.min_skill_salary:,}"))
        if config.pass_catcher_team_cap:
            rows.append(
                ("Pass catchers", pass_catcher_rule_label(config.strict_pass_catcher_cap))
            )
        if config.ban_same_team_qb_rb:
            rows.append(("QB and RB", qb_rb_rule_label()))
        rows.append(("Exclude vs DST", "Yes" if config.exclude_vs_dst else "No"))
        rows.append(
            (
                "Per-team stack cap",
                "On" if config.short_slate_stack_cap else "Off",
            )
        )
        rows.append(
            (
                "Short-slate overlap clamp",
                "On" if config.short_slate_overlap_clamp else "Off",
            )
        )
        rows.append(
            (
                "Backup players",
                "Dropped" if config.drop_backup_players else "Kept",
            )
        )
        rows.append(
            (
                "Relax construction on shortfall",
                "On" if config.relax_construction else "Off",
            )
        )
        rows.append(
            (
                "Standard salary floor",
                f"${int(config.standard_tier_floor):,}",
            )
        )
        rows.append(
            (
                "Max player exposure",
                (
                    f"{config.max_player_exposure * 100:.0f}%"
                    if config.max_player_exposure is not None
                    else "Off"
                ),
            )
        )
    else:
        min_sal = config.min_salary_cap
        max_sal = config.max_salary_cap
        if min_sal is not None and max_sal is not None:
            rows.append(("Salary window", f"${min_sal:,}–${max_sal:,}"))
        elif min_sal is not None:
            rows.append(("Salary window", f"min ${min_sal:,}"))
        elif max_sal is not None:
            rows.append(("Salary window", f"max ${max_sal:,}"))
        else:
            rows.append(("Salary window", "Full cap"))
        rows.append(
            (
                "Salary floor",
                salary_floor_label(
                    config.salary_floor,
                    config.max_unused_salary,
                    config.min_salary_cap,
                    config.max_salary_cap,
                    cap=DEFAULT_SHOWDOWN_CAP,
                ),
            )
        )

        rows.append(
            (
                "Min teams",
                str(config.min_teams) if config.min_teams is not None else "No minimum",
            )
        )
        rows.append(
            (
                "Minimum players per team",
                team_rule_label(
                    config.min_players_per_team_enabled,
                    config.min_players_per_team,
                ),
            )
        )
        rows.append(
            (
                "Game-script correlation",
                "Yes" if config.game_script_correlation else "No",
            )
        )
        if config.game_script_correlation:
            rows.append(
                ("CPT QB pass-catchers", str(config.cpt_qb_pass_catchers))
            )
        rows.append(
            (
                "Kicker captain",
                "Yes" if config.allow_kicker_captain else "No",
            )
        )
        rows.append(
            (
                "No kicker or DST captain",
                captain_rule_label(config.ban_k_dst_captain),
            )
        )
        if config.captain_positions:
            captain = ", ".join(config.captain_positions)
            if config.captain_min_salary is not None:
                captain = f"{captain} at ${config.captain_min_salary:,}+"
            rows.append(("Captain", captain))
        if config.flex_min_salary is not None:
            rows.append(("Flex floor", f"${config.flex_min_salary:,}"))
        if config.ban_dst:
            rows.append(("DST", "Banned"))
        elif config.max_dst is not None:
            rows.append(("Max DST", str(config.max_dst)))
        if config.below_salary_threshold is not None:
            cheap = (
                f"At most {config.max_below_salary_players}"
                if config.max_below_salary_players is not None
                else "No limit"
            )
            rows.append(
                (
                    f"Players under ${config.below_salary_threshold:,}",
                    cheap,
                )
            )
        if config.max_rbs_per_team is not None:
            rows.append(("Same-team RBs", f"At most {config.max_rbs_per_team}"))
        if config.require_starting_core:
            rows.append(("Starting core", "Both starting QBs and RBs"))
        elif (
            config.format is ContestFormat.SHOWDOWN
            and (
                config.below_salary_threshold is not None
                or config.max_rbs_per_team is not None
            )
        ):
            rows.append(("Starting core", "Off"))
        rows.append(
            (
                "Max K+DST combined",
                (
                    str(config.max_k_dst_combined)
                    if config.max_k_dst_combined is not None
                    else "No limit"
                ),
            )
        )
        rows.append(
            (
                "Max kickers",
                str(config.max_kickers) if config.max_kickers is not None else "No limit",
            )
        )
        rows.append(("Max TEs", max_tes_label(config.max_tes)))

    rows.append(
        (
            "Max repeating players",
            (
                str(config.max_repeating_players)
                if config.max_repeating_players is not None
                else "No limit"
            ),
        )
    )

    if config.max_cumulative_ownership is not None:
        rows.append(
            (
                "Ownership cap",
                f"{config.max_cumulative_ownership * 100:.0f}% cumulative",
            )
        )
    else:
        rows.append(("Ownership cap", "None"))

    rows.append(("Tiered salary", _tiered_salary_label(config)))
    rows.append(
        (
            "Vegas adjustments",
            "On" if config.apply_vegas_adjustments else "Off",
        )
    )
    rows.append(
        (
            "Weather adjustments",
            "On" if config.apply_weather_adjustments else "Off",
        )
    )

    if config.description:
        rows.append(("Strategy notes", config.description))

    return rows


def _points_label(value: float) -> str:
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:g}"


def _construction_summary_rows(config: PresetConfig) -> List[Tuple[str, str]]:
    """Lineup-construction rows. Cash and small-field stay Off unless overridden."""
    if config.primary_stack:
        primary = (
            f"QB + at least {int(config.primary_pass_catchers)} WR/TE + "
            f"at least {int(config.primary_bring_backs)} bring-back (RB/WR/TE). "
            "DST is not a pass catcher or a bring-back."
        )
        window = (
            f"{int(config.primary_game_min)}–{int(config.primary_game_max)}, including DST"
        )
        if config.primary_bring_back_wr1:
            wr1 = "Yes — highest-salary WR on the opposing team"
        else:
            wr1 = "No"
    else:
        primary = "Off"
        window = "Off"
        wr1 = "Off"
    if config.mini_stack:
        count = int(config.mini_stack_count)
        if count == 0:
            mini = "On, at least 0 (no extra stack required)"
        else:
            mini = (
                f"At least {count} game(s) with 2 offensive players "
                "outside the QB's game"
            )
    else:
        mini = "Off"
    if config.rb_dst_favorite:
        favorite = (
            "DST paired with a same-team RB, favored by at least "
            f"{_points_label(config.favorite_margin)}"
        )
    else:
        favorite = "Off"
    if config.ban_underdog_rbs:
        dogs = (
            "Exclude RBs on teams that are underdogs by at least "
            f"{_points_label(config.underdog_margin)}"
        )
    else:
        dogs = "Off"
    if config.ban_qb_favorite_window:
        qb_window = (
            "Exclude unlocked QBs favored by "
            f"{_points_label(config.qb_favorite_low)}–{_points_label(config.qb_favorite_high)}"
        )
    else:
        qb_window = "Off"
    if config.max_dst_salary is None:
        dst_salary = "Off"
    else:
        dst_salary = f"${int(config.max_dst_salary):,}"
    if config.max_dst_salary is not None and config.exempt_favorite_dst_salary:
        dst_exemption = "On — favorite RB + DST"
    else:
        dst_exemption = "Off"
    if float(config.own_wr1_share) <= 0:
        own_wr1 = "Off"
    else:
        own_wr1 = f"{float(config.own_wr1_share) * 100:.0f}% of lineups"
    if float(config.bring_back_top_share) <= 0:
        bring_top = "Off"
    else:
        bring_top = f"{float(config.bring_back_top_share) * 100:.0f}% of lineups"
    return [
        ("Primary stack", primary),
        ("QB game players", window),
        ("Bring-back WR1", wr1),
        ("QB's own WR1", own_wr1),
        ("Bring-back WR1 or RB1", bring_top),
        ("Secondary mini-stack", mini),
        ("Favorite RB + DST", favorite),
        ("Underdog RB restriction", dogs),
        ("QB favorite window", qb_window),
        ("Max DST salary", dst_salary),
        ("DST salary exemption", dst_exemption),
    ]


def _tiered_salary_label(config: PresetConfig) -> str:
    if not config.tiered_salary:
        return "Off"
    from .optimizer import derive_tiered_salary_ranges

    total = int(config.default_lineup_count)
    standard_n = int(round((1.0 - float(config.tiered_leave_ratio)) * total))
    standard_n = max(0, min(total, standard_n))
    discount_n = total - standard_n
    ranges = derive_tiered_salary_ranges(
        int(config.standard_tier_floor),
        int(config.tiered_discount_floor),
    )
    return (
        f"{standard_n} at ${ranges.standard_min:,}–${ranges.standard_max:,}; "
        f"{discount_n} at ${ranges.discount_min:,}–${ranges.discount_max:,}"
    )


def format_settings_comparison(
    preset: PresetConfig,
    actual: PresetConfig,
    extra_rows: Optional[List[Tuple[str, str, str]]] = None,
) -> List[Tuple[str, str, str]]:
    """
    Align preset defaults with the settings that will actually be solved.

    Each row is ``(setting, preset default, actual)``. Strategy notes stay on
    the preset description, not in this comparison. ``extra_rows`` appends
    UI-only settings (exposure, non-default jitter seed) in the same shape.
    """
    actual_map = dict(format_preset_summary(actual))
    rows = [
        (setting, default, actual_map.get(setting, "—"))
        for setting, default in format_preset_summary(preset)
        if setting != "Strategy notes"
    ]
    if extra_rows:
        rows.extend(extra_rows)
    return rows


def apply_preset(
    optimizer: "BaseNFLOptimizer",
    preset: ContestPreset,
    *,
    lineup_count: Optional[int] = None,
    jitter_seed: Optional[int] = 42,
) -> PresetConfig:
    """
    Configure ``optimizer`` from a contest preset.

    Jitter is applied later (at generate time) using ``optimizer.jitter_*`` fields
    so editable projections in the UI remain the baseline.
    """
    config = get_preset_config(preset)
    if config.format.value != optimizer.contest_format:
        raise ValueError(
            f"Preset {preset.value} is for {config.format.value}, "
            f"but optimizer is {optimizer.contest_format}"
        )

    lo, hi = config.lineup_count_range
    count = config.default_lineup_count if lineup_count is None else int(lineup_count)
    count = max(lo, min(hi, count))
    optimizer.set_lineup_count(count)

    optimizer.jitter_pct = config.jitter_pct
    optimizer.position_jitter_sds = (
        dict(config.position_jitter_sds) if config.position_jitter_sds else None
    )
    optimizer.jitter_seed = jitter_seed

    optimizer.set_max_repeating_players(config.max_repeating_players)
    optimizer.exclude_vs_dst = config.exclude_vs_dst
    optimizer.max_cumulative_ownership = config.max_cumulative_ownership

    if hasattr(optimizer, "set_qb_stack"):
        optimizer.set_qb_stack(
            enabled=config.enable_qb_stack,
            pass_catchers=config.stack_pass_catchers,
            bring_back=config.enable_bring_back,
            bring_back_position=config.bring_back_position,
        )
    if hasattr(optimizer, "require_wr_in_stack"):
        optimizer.require_wr_in_stack = bool(config.require_wr_in_stack)
        optimizer.slate_aware_gpp = bool(config.slate_aware_gpp)
    if hasattr(optimizer, "short_slate_stack_cap"):
        optimizer.short_slate_stack_cap = bool(config.short_slate_stack_cap)
    if hasattr(optimizer, "short_slate_overlap_clamp"):
        optimizer.short_slate_overlap_clamp = bool(config.short_slate_overlap_clamp)
    if hasattr(optimizer, "drop_backup_players"):
        optimizer.drop_backup_players = bool(config.drop_backup_players)
    if hasattr(optimizer, "relax_construction"):
        optimizer.relax_construction = bool(config.relax_construction)
    if hasattr(optimizer, "standard_tier_floor"):
        optimizer.standard_tier_floor = int(config.standard_tier_floor)
    if hasattr(optimizer, "flex_positions"):
        optimizer.flex_positions = config.flex_positions
    if hasattr(optimizer, "max_tes"):
        optimizer.max_tes = None if config.max_tes is None else int(config.max_tes)
    if hasattr(optimizer, "min_skill_salary"):
        optimizer.min_skill_salary = config.min_skill_salary
    if hasattr(optimizer, "pass_catcher_team_cap"):
        optimizer.pass_catcher_team_cap = bool(config.pass_catcher_team_cap)
        optimizer.strict_pass_catcher_cap = bool(config.strict_pass_catcher_cap)
    if hasattr(optimizer, "ban_same_team_qb_rb"):
        optimizer.ban_same_team_qb_rb = bool(config.ban_same_team_qb_rb)
    if hasattr(optimizer, "primary_stack"):
        optimizer.primary_stack = bool(config.primary_stack)
        optimizer.primary_pass_catchers = int(config.primary_pass_catchers)
        optimizer.primary_bring_backs = int(config.primary_bring_backs)
        optimizer.primary_game_min = int(config.primary_game_min)
        optimizer.primary_game_max = int(config.primary_game_max)
        optimizer.primary_bring_back_wr1 = bool(config.primary_bring_back_wr1)
        optimizer.mini_stack = bool(config.mini_stack)
        optimizer.mini_stack_count = int(config.mini_stack_count)
        optimizer.rb_dst_favorite = bool(config.rb_dst_favorite)
        optimizer.favorite_margin = float(config.favorite_margin)
        optimizer.ban_underdog_rbs = bool(config.ban_underdog_rbs)
        optimizer.underdog_margin = float(config.underdog_margin)
        optimizer.ban_qb_favorite_window = bool(config.ban_qb_favorite_window)
        optimizer.qb_favorite_low = float(config.qb_favorite_low)
        optimizer.qb_favorite_high = float(config.qb_favorite_high)
        optimizer.max_dst_salary = (
            None if config.max_dst_salary is None else int(config.max_dst_salary)
        )
        optimizer.exempt_favorite_dst_salary = bool(config.exempt_favorite_dst_salary)
        optimizer.own_wr1_share = float(config.own_wr1_share)
        optimizer.bring_back_top_share = float(config.bring_back_top_share)
        optimizer.own_wr1 = False
        optimizer.bring_back_top = False

    if hasattr(optimizer, "configure_showdown_rules"):
        optimizer.configure_showdown_rules(
            min_salary_cap=config.min_salary_cap,
            max_salary_cap=config.max_salary_cap,
            min_teams=config.min_teams,
            game_script_correlation=config.game_script_correlation,
            cpt_qb_pass_catchers=config.cpt_qb_pass_catchers,
            max_k_dst_combined=config.max_k_dst_combined,
            max_kickers=config.max_kickers,
            allow_kicker_captain=config.allow_kicker_captain,
            ban_k_dst_captain=config.ban_k_dst_captain,
            min_players_per_team_enabled=config.min_players_per_team_enabled,
            min_players_per_team=config.min_players_per_team,
            salary_floor=config.salary_floor,
            max_unused_salary=config.max_unused_salary,
            captain_positions=config.captain_positions,
            captain_min_salary=config.captain_min_salary,
            flex_min_salary=config.flex_min_salary,
            max_dst=config.max_dst,
            ban_dst=config.ban_dst,
            max_below_salary_players=config.max_below_salary_players,
            below_salary_threshold=config.below_salary_threshold,
            max_rbs_per_team=config.max_rbs_per_team,
            require_starting_core=config.require_starting_core,
        )

    return config
