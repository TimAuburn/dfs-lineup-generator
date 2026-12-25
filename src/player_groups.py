"""Player-group lineup rules for Classic and Showdown.

These rules choose who can share a lineup. They do not change a projection.
A named player is one person. On Showdown that person has a captain row and a
flex row, and the indicator is the sum of those two solver variables. Person
uniqueness already keeps that sum in ``{0, 1}``.

Classic ``No same-team RBs`` is the same kind of cap: at most one running
back from each team.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Mapping, Optional, Sequence
from uuid import uuid4

import pandas as pd
from pydfs_lineup_optimizer.rules import OptimizerRule
from pydfs_lineup_optimizer.solvers.constants import SolverSign

from .names import person_key, player_person_key
from .portfolio import position_tokens
from .slate_week import dk_team

RULE_AT_MOST = "at_most"
RULE_AT_LEAST = "at_least"
RULE_IF_AT_LEAST = "if_at_least"
RULE_IF_AT_MOST = "if_at_most"
RULE_KINDS = (RULE_AT_MOST, RULE_AT_LEAST, RULE_IF_AT_LEAST, RULE_IF_AT_MOST)
CONDITIONAL_KINDS = frozenset({RULE_IF_AT_LEAST, RULE_IF_AT_MOST})

RULE_KIND_LABELS = {
    RULE_AT_MOST: "At most N of",
    RULE_AT_LEAST: "At least N of",
    RULE_IF_AT_LEAST: "If player, then at least N of",
    RULE_IF_AT_MOST: "If player, then at most N of",
}

NO_SAME_TEAM_RBS_LABEL = "No same-team RBs"
PLAYER_GROUPS_LABEL = "Player Groups"
CONSTRAINT_PREFIX = "player_group_"
SAME_TEAM_RB_PREFIX = "no_same_team_rb_"

_SLOT_POSITIONS = frozenset({"CPT", "FLEX", "UTIL"})
_DST_POSITIONS = frozenset({"DST", "DEF"})


@dataclass(frozen=True)
class PlayerRef:
    """One named player. ``key`` is ``person_key`` (name + team, or DST team)."""

    name: str
    team: str
    position: str
    key: tuple[str, str]

    @property
    def label(self) -> str:
        return player_choice_label(self.name, self.position, self.team)


@dataclass(frozen=True)
class PlayerGroupRule:
    """One group rule. Disabled rules stay in the list and add no constraint."""

    rule_id: str
    kind: str
    n: int
    players: tuple[PlayerRef, ...]
    trigger: Optional[PlayerRef] = None
    enabled: bool = True

    @property
    def summary(self) -> str:
        return format_rule(self)


@dataclass(frozen=True)
class PoolPerson:
    """One person on the current slate, after Showdown CPT/FLEX rows collapse."""

    ref: PlayerRef
    ids: tuple[str, ...]
    included: bool
    locked: bool


@dataclass(frozen=True)
class GroupValidation:
    """Pre-solve findings. Errors block the solve. Warnings do not."""

    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    ignored: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors


def player_choice_label(name: object, position: object, team: object) -> str:
    """``Name (Pos · Team)`` for the searchable picker."""
    shown_name = str(name or "").strip() or "Unknown"
    shown_pos = _football_position(position) or "?"
    shown_team = dk_team(team) or str(team or "").strip().upper() or "?"
    return f"{shown_name} ({shown_pos} · {shown_team})"


def new_rule_id() -> str:
    return uuid4().hex[:12]


def player_ref(
    name: object,
    team: object,
    position: object = None,
) -> PlayerRef:
    football = _football_position(position)
    club = dk_team(team) or str(team or "").strip().upper()
    shown = str(name or "").strip()
    return PlayerRef(
        name=shown,
        team=club,
        position=football,
        key=person_key(shown, club, football or position),
    )


def make_rule(
    kind: str,
    n: int,
    players: Sequence[PlayerRef],
    *,
    trigger: Optional[PlayerRef] = None,
    enabled: bool = True,
    rule_id: Optional[str] = None,
) -> PlayerGroupRule:
    """Build a rule and strip the trigger out of the target list."""
    cleaned_kind = str(kind or "").strip()
    if cleaned_kind not in RULE_KINDS:
        raise ValueError(f"Unknown player-group rule type: {kind}")
    try:
        count = int(n)
    except (TypeError, ValueError) as exc:
        raise ValueError("N must be an integer.") from exc
    if count < 0:
        raise ValueError("N must be 0 or greater.")
    targets = _unique_refs(players)
    cleaned_trigger = trigger
    if cleaned_kind in CONDITIONAL_KINDS:
        if cleaned_trigger is None:
            raise ValueError("A conditional rule needs a trigger player.")
        targets = tuple(player for player in targets if player.key != cleaned_trigger.key)
    else:
        cleaned_trigger = None
    if not targets:
        raise ValueError("Pick at least one player for the group.")
    return PlayerGroupRule(
        rule_id=str(rule_id or new_rule_id()),
        kind=cleaned_kind,
        n=count,
        players=targets,
        trigger=cleaned_trigger,
        enabled=bool(enabled),
    )


def format_rule(rule: PlayerGroupRule) -> str:
    """Plain-English summary of one rule."""
    names = _join_names(rule.players)
    count = int(rule.n)
    if rule.kind == RULE_AT_MOST:
        return f"At most {count} of [{names}]"
    if rule.kind == RULE_AT_LEAST:
        return f"At least {count} of [{names}]"
    trigger = rule.trigger.label if rule.trigger is not None else "the trigger player"
    if rule.kind == RULE_IF_AT_LEAST:
        return f"If {trigger}, then at least {count} of [{names}]"
    if rule.kind == RULE_IF_AT_MOST:
        return f"If {trigger}, then at most {count} of [{names}]"
    return f"Player group ({rule.kind})"


def rule_to_dict(rule: PlayerGroupRule) -> dict:
    return {
        "rule_id": rule.rule_id,
        "kind": rule.kind,
        "n": int(rule.n),
        "enabled": bool(rule.enabled),
        "players": [_ref_to_dict(player) for player in rule.players],
        "trigger": None if rule.trigger is None else _ref_to_dict(rule.trigger),
    }


def rule_from_dict(raw: Mapping[str, object]) -> PlayerGroupRule:
    trigger_raw = raw.get("trigger")
    trigger = _ref_from_dict(trigger_raw) if isinstance(trigger_raw, Mapping) else None
    players = [
        _ref_from_dict(item)
        for item in (raw.get("players") or [])
        if isinstance(item, Mapping)
    ]
    return make_rule(
        str(raw.get("kind") or ""),
        int(raw.get("n") or 0),
        players,
        trigger=trigger,
        enabled=bool(raw.get("enabled", True)),
        rule_id=str(raw.get("rule_id") or new_rule_id()),
    )


def rules_from_session(raw: object) -> tuple[PlayerGroupRule, ...]:
    if not raw:
        return ()
    found: list[PlayerGroupRule] = []
    for item in raw:
        if isinstance(item, PlayerGroupRule):
            found.append(item)
            continue
        if isinstance(item, Mapping):
            try:
                found.append(rule_from_dict(item))
            except (TypeError, ValueError):
                continue
    return tuple(found)


def pool_people(
    pool: Optional[pd.DataFrame],
    *,
    locked_ids: Optional[Iterable[str]] = None,
) -> tuple[PoolPerson, ...]:
    """Unique people on this slate. Showdown CPT and FLEX rows collapse."""
    if pool is None or getattr(pool, "empty", True):
        return ()
    locked = {str(player_id) for player_id in (locked_ids or [])}
    grouped: dict[tuple[str, str], dict] = {}
    order: list[tuple[str, str]] = []
    for _, row in pool.iterrows():
        ref = _ref_from_row(row)
        if not ref.name and ref.key[0] != "dst":
            continue
        bucket = grouped.get(ref.key)
        player_id = str(row.get("ID", "") or "")
        included = _as_bool(row.get("Include"), default=True)
        is_locked = player_id in locked or _as_bool(row.get("Lock"), default=False)
        if bucket is None:
            grouped[ref.key] = {
                "ref": ref,
                "ids": [player_id] if player_id else [],
                "included": included,
                "locked": is_locked,
            }
            order.append(ref.key)
            continue
        if player_id and player_id not in bucket["ids"]:
            bucket["ids"].append(player_id)
        bucket["included"] = bool(bucket["included"] or included)
        bucket["locked"] = bool(bucket["locked"] or is_locked)
        if not bucket["ref"].position and ref.position:
            bucket["ref"] = ref
    return tuple(
        PoolPerson(
            ref=grouped[key]["ref"],
            ids=tuple(grouped[key]["ids"]),
            included=bool(grouped[key]["included"]),
            locked=bool(grouped[key]["locked"]),
        )
        for key in order
    )


def player_choices(pool: Optional[pd.DataFrame]) -> tuple[PlayerRef, ...]:
    """Picker options, deduplicated by person and sorted by label."""
    people = pool_people(pool)
    ordered = sorted(people, key=lambda person: (person.ref.label.casefold(), person.ref.key))
    return tuple(person.ref for person in ordered)


def rules_for_slate(
    rules: Sequence[PlayerGroupRule],
    pool: Optional[pd.DataFrame],
) -> tuple[PlayerGroupRule, ...]:
    """Keep rules whose named players are on this slate. Others are ignored."""
    slate = {person.ref.key for person in pool_people(pool)}
    if not slate:
        return ()
    kept: list[PlayerGroupRule] = []
    for rule in rules:
        named = list(rule.players)
        if rule.trigger is not None:
            named.append(rule.trigger)
        if named and all(player.key in slate for player in named):
            kept.append(rule)
    return tuple(kept)


def active_rules(rules: Sequence[PlayerGroupRule]) -> tuple[PlayerGroupRule, ...]:
    return tuple(rule for rule in rules if rule.enabled)


def active_rule_summaries(rules: Sequence[PlayerGroupRule]) -> tuple[str, ...]:
    return tuple(format_rule(rule) for rule in active_rules(rules))


def validate_player_groups(
    rules: Sequence[PlayerGroupRule],
    pool: Optional[pd.DataFrame],
    *,
    locked_ids: Optional[Iterable[str]] = None,
    slate_keys: Optional[Iterable[tuple[str, str]]] = None,
) -> GroupValidation:
    """Obvious conflicts with locked, excluded, or missing players.

    When ``slate_keys`` is given, a rule that names someone who is not on
    that slate is ignored. A named player who is on the slate but missing
    from ``pool`` is treated as excluded.
    """
    errors: list[str] = []
    warnings: list[str] = []
    ignored: list[str] = []
    people = {person.ref.key: person for person in pool_people(pool, locked_ids=locked_ids)}
    slate = set(slate_keys) if slate_keys is not None else None
    for rule in rules:
        if not rule.enabled:
            continue
        named = list(rule.players)
        if rule.trigger is not None:
            named.append(rule.trigger)
        if slate is not None:
            missing = [player for player in named if player.key not in slate]
            if missing:
                ignored.append(
                    f"{format_rule(rule)} is ignored because "
                    f"{_join_names(missing)} "
                    f"{'is' if len(missing) == 1 else 'are'} not on this slate."
                )
                continue
        resolved = dict(people)
        for player in named:
            if player.key not in resolved:
                resolved[player.key] = PoolPerson(
                    ref=player,
                    ids=(),
                    included=False,
                    locked=False,
                )
        finding = _rule_conflict(rule, resolved)
        if finding:
            errors.append(finding)
        empty = _rule_structure_error(rule)
        if empty:
            errors.append(empty)
    return GroupValidation(
        errors=tuple(dict.fromkeys(errors)),
        warnings=tuple(dict.fromkeys(warnings)),
        ignored=tuple(dict.fromkeys(ignored)),
    )


def infeasible_group_message(
    rules: Sequence[PlayerGroupRule],
    *,
    no_same_team_rbs: bool = False,
) -> str:
    """User-facing message when the LP cannot satisfy the active group rules."""
    summaries = list(active_rule_summaries(rules))
    if no_same_team_rbs:
        summaries.append(NO_SAME_TEAM_RBS_LABEL)
    if not summaries:
        return (
            "No lineup could be built with the current lineup rules. "
            "Turn a Player Group rule off or change the group."
        )
    listed = "; ".join(summaries)
    return (
        "No lineup could be built with the active Player Group rule(s): "
        f"{listed}. Turn a rule off or change the group."
    )


def lineup_group_violations(
    lineup: pd.DataFrame,
    rules: Sequence[PlayerGroupRule],
) -> tuple[str, ...]:
    """Rules a built lineup does not satisfy. CPT and FLEX count as one person."""
    selected = _lineup_keys(lineup)
    found: list[str] = []
    for rule in active_rules(rules):
        count = sum(1 for player in rule.players if player.key in selected)
        trigger_on = rule.trigger is not None and rule.trigger.key in selected
        if rule.kind == RULE_AT_MOST and count > int(rule.n):
            found.append(format_rule(rule))
        elif rule.kind == RULE_AT_LEAST and count < int(rule.n):
            found.append(format_rule(rule))
        elif rule.kind == RULE_IF_AT_LEAST and trigger_on and count < int(rule.n):
            found.append(format_rule(rule))
        elif rule.kind == RULE_IF_AT_MOST and trigger_on and count > int(rule.n):
            found.append(format_rule(rule))
    return tuple(found)


def lineup_same_team_rb_violations(lineup: pd.DataFrame) -> tuple[str, ...]:
    """Teams that roster two or more running backs. FLEX counts."""
    if lineup is None or getattr(lineup, "empty", True):
        return ()
    counts: dict[str, int] = {}
    seen: set[tuple[str, str]] = set()
    team_col = "Team" if "Team" in lineup.columns else "TeamAbbrev"
    for _, row in lineup.iterrows():
        position = _football_position(row.get("Position"))
        if position != "RB":
            continue
        team = dk_team(row.get(team_col))
        key = person_key(row.get("Name"), team, position)
        if key in seen:
            continue
        seen.add(key)
        if team:
            counts[team] = counts.get(team, 0) + 1
    return tuple(
        f"{team} has {count} running backs"
        for team, count in sorted(counts.items())
        if count > 1
    )


def install_player_group_rules(optimizer, rules: Sequence[PlayerGroupRule]) -> None:
    """Attach enabled group rules to a pydfs optimizer. Projections stay put."""
    enabled = active_rules(rules)
    optimizer._player_group_rules = enabled
    if enabled:
        optimizer.add_new_rule(PlayerGroupRuleSet)


def install_no_same_team_rbs(optimizer, enabled: bool) -> None:
    """Classic cap of one running back per team. Off adds nothing."""
    optimizer._no_same_team_rbs = bool(enabled)
    if enabled:
        optimizer.add_new_rule(NoSameTeamRbRule)


class PlayerGroupRuleSet(OptimizerRule):
    """Linear form of every enabled player-group rule.

    Each named person contributes every solver row for that person. On
    Showdown that is ``x_CPT + x_FLEX``.
    """

    def apply(self, solver):
        rules = getattr(self.optimizer, "_player_group_rules", ()) or ()
        if not rules:
            return
        grouped = _variables_by_person(self.players_dict)
        for index, rule in enumerate(rules):
            if not getattr(rule, "enabled", True):
                continue
            self._apply_rule(solver, grouped, rule, index)

    def _apply_rule(self, solver, grouped, rule: PlayerGroupRule, index: int) -> None:
        targets = _flatten_variables(grouped, rule.players)
        name = f"{CONSTRAINT_PREFIX}{index}"
        if rule.kind == RULE_AT_MOST:
            if targets:
                solver.add_constraint(
                    targets, None, SolverSign.LTE, int(rule.n), name=name
                )
            return
        if rule.kind == RULE_AT_LEAST:
            if int(rule.n) <= 0:
                return
            if not targets:
                dummy = solver.add_variable(f"{name}_missing")
                solver.add_constraint([dummy], None, SolverSign.EQ, 1, name=f"{name}_on")
                solver.add_constraint([dummy], None, SolverSign.EQ, 0, name=f"{name}_off")
                return
            solver.add_constraint(
                targets, None, SolverSign.GTE, int(rule.n), name=name
            )
            return
        trigger_vars = _flatten_variables(
            grouped, () if rule.trigger is None else (rule.trigger,)
        )
        if rule.kind == RULE_IF_AT_LEAST:
            _if_then_at_least(solver, targets, trigger_vars, int(rule.n), name)
            return
        if rule.kind == RULE_IF_AT_MOST:
            _if_then_at_most(solver, targets, trigger_vars, int(rule.n), name)


class NoSameTeamRbRule(OptimizerRule):
    """``sum(RB of team T) <= 1`` for every team with two or more backs."""

    def apply(self, solver):
        if not getattr(self.optimizer, "_no_same_team_rbs", False):
            return
        grouped: dict[str, list] = {}
        seen: dict[str, set[tuple[str, str]]] = {}
        for player, variable in self.players_dict.items():
            if _solver_football_position(player) != "RB":
                continue
            team = dk_team(getattr(player, "team", ""))
            if not team:
                continue
            grouped.setdefault(team, []).append(variable)
            seen.setdefault(team, set()).add(player_person_key(player))
        for team in sorted(grouped):
            if len(seen.get(team, ())) < 2:
                continue
            solver.add_constraint(
                grouped[team],
                None,
                SolverSign.LTE,
                1,
                name=f"{SAME_TEAM_RB_PREFIX}{team}",
            )


def _if_then_at_least(solver, targets, trigger_vars, minimum: int, name: str) -> None:
    """``sum(targets) >= N * x_trigger``."""
    if minimum <= 0:
        return
    if not trigger_vars:
        return
    coefficients: dict = {}
    for variable in targets:
        coefficients[variable] = coefficients.get(variable, 0.0) + 1.0
    for variable in trigger_vars:
        coefficients[variable] = coefficients.get(variable, 0.0) - float(minimum)
    if not coefficients:
        return
    solver.add_constraint(
        list(coefficients),
        list(coefficients.values()),
        SolverSign.GTE,
        0,
        name=name,
    )


def _if_then_at_most(solver, targets, trigger_vars, maximum: int, name: str) -> None:
    """``sum(targets) <= N + (len(targets) - N) * (1 - x_trigger)``."""
    width = len(targets)
    if width <= 0:
        return
    slack = width - int(maximum)
    if slack <= 0 or not trigger_vars:
        if targets:
            solver.add_constraint(
                targets, None, SolverSign.LTE, int(maximum), name=name
            )
        return
    coefficients: dict = {}
    for variable in targets:
        coefficients[variable] = coefficients.get(variable, 0.0) + 1.0
    for variable in trigger_vars:
        coefficients[variable] = coefficients.get(variable, 0.0) + float(slack)
    solver.add_constraint(
        list(coefficients),
        list(coefficients.values()),
        SolverSign.LTE,
        float(width),
        name=name,
    )


def _rule_structure_error(rule: PlayerGroupRule) -> Optional[str]:
    if rule.kind in {RULE_AT_LEAST, RULE_IF_AT_LEAST} and int(rule.n) > len(rule.players):
        return (
            f"{format_rule(rule)} cannot be met: the group has only "
            f"{len(rule.players)} player(s)."
        )
    if rule.kind in CONDITIONAL_KINDS and rule.trigger is None:
        return f"{format_rule(rule)} is missing its trigger player."
    return None


def _rule_conflict(rule: PlayerGroupRule, people: Mapping[tuple[str, str], PoolPerson]) -> Optional[str]:
    locked = [player for player in rule.players if people[player.key].locked]
    available = [player for player in rule.players if people[player.key].included]
    excluded = [player for player in rule.players if not people[player.key].included]
    trigger_locked = bool(rule.trigger is not None and people[rule.trigger.key].locked)
    trigger_excluded = bool(rule.trigger is not None and not people[rule.trigger.key].included)
    summary = format_rule(rule)

    if rule.kind == RULE_AT_MOST and len(locked) > int(rule.n):
        return (
            f"{summary} conflicts with locked players: "
            f"{_join_names(locked)} are locked, which is more than {int(rule.n)}."
        )
    if rule.kind == RULE_AT_LEAST and len(available) < int(rule.n):
        detail = _join_names(excluded) if excluded else "not enough players remain"
        return (
            f"{summary} cannot be met: {detail} "
            f"{'is' if len(excluded) == 1 else 'are'} excluded or unavailable."
        )
    if rule.kind == RULE_IF_AT_LEAST and trigger_locked and len(available) < int(rule.n):
        detail = _join_names(excluded) if excluded else "not enough target players remain"
        return (
            f"{summary} cannot be met: {rule.trigger.label} is locked and {detail}."
        )
    if rule.kind == RULE_IF_AT_MOST and trigger_locked and len(locked) > int(rule.n):
        return (
            f"{summary} conflicts with locked players: {rule.trigger.label} is locked "
            f"and {_join_names(locked)} "
            f"{'is' if len(locked) == 1 else 'are'} locked, which is more than {int(rule.n)}."
        )
    if trigger_excluded and rule.kind in CONDITIONAL_KINDS:
        return None
    return None


def _variables_by_person(players_dict) -> dict[tuple[str, str], list]:
    grouped: dict[tuple[str, str], list] = {}
    seen: set[int] = set()
    for player, variable in players_dict.items():
        marker = id(variable)
        if marker in seen:
            continue
        seen.add(marker)
        grouped.setdefault(player_person_key(player), []).append(variable)
    return grouped


def _flatten_variables(grouped, players: Sequence[PlayerRef]) -> list:
    found: list = []
    seen: set[int] = set()
    for player in players:
        for variable in grouped.get(player.key, ()):
            marker = id(variable)
            if marker in seen:
                continue
            seen.add(marker)
            found.append(variable)
    return found


def _lineup_keys(lineup: Optional[pd.DataFrame]) -> set[tuple[str, str]]:
    if lineup is None or getattr(lineup, "empty", True):
        return set()
    team_col = "Team" if "Team" in lineup.columns else "TeamAbbrev"
    keys: set[tuple[str, str]] = set()
    for _, row in lineup.iterrows():
        keys.add(person_key(row.get("Name"), row.get(team_col), row.get("Position")))
    return keys


def _ref_from_row(row: pd.Series) -> PlayerRef:
    team = row.get("TeamAbbrev", row.get("Team"))
    return player_ref(row.get("Name"), team, row.get("Position"))


def _ref_to_dict(player: PlayerRef) -> dict:
    return {"name": player.name, "team": player.team, "position": player.position}


def _ref_from_dict(raw: Mapping[str, object]) -> PlayerRef:
    return player_ref(raw.get("name"), raw.get("team"), raw.get("position"))


def _unique_refs(players: Sequence[PlayerRef]) -> tuple[PlayerRef, ...]:
    found: list[PlayerRef] = []
    seen: set[tuple[str, str]] = set()
    for player in players:
        if player.key in seen:
            continue
        seen.add(player.key)
        found.append(player)
    return tuple(found)


def _join_names(players: Sequence[PlayerRef]) -> str:
    labels = [player.name or player.label for player in players]
    return ", ".join(labels)


def _football_position(value: object) -> str:
    tokens = position_tokens(value)
    if tokens & _DST_POSITIONS:
        return "DST"
    for token in ("QB", "RB", "WR", "TE", "K"):
        if token in tokens:
            return token
    text = str(value or "").split("/")[0].strip().upper()
    if text in _SLOT_POSITIONS:
        return ""
    if text == "DEF":
        return "DST"
    return text


def _solver_football_position(player: object) -> str:
    original = getattr(player, "original_positions", None) or ()
    if original:
        return _football_position(original[0])
    positions = getattr(player, "positions", None) or ()
    if positions:
        return _football_position(positions[0])
    return ""


def _as_bool(value: object, default: bool = False) -> bool:
    if value is None:
        return default
    try:
        if value != value:  # NaN
            return default
    except TypeError:
        pass
    if isinstance(value, str):
        text = value.strip().casefold()
        if text in {"1", "true", "yes", "y"}:
            return True
        if text in {"0", "false", "no", "n", ""}:
            return False
    return bool(value)


def with_enabled(rule: PlayerGroupRule, enabled: bool) -> PlayerGroupRule:
    return replace(rule, enabled=bool(enabled))
