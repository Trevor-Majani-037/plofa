"""
PLOFA 26/27 - CANONICAL SHOT ACCOUNTING (Phase 0)
=================================================
shot_accounting.py

Why this exists:
    A shot is ONE thing that can appear in the timeline as several events.
    A goal is normally emitted as SHOT_ON_TARGET (or HIT_WOODWORK) and then
    GOAL; a direct free kick is a FREEKICK_DIRECT marker and then a SHOT_*;
    a penalty is one PENALTY_* event with an optional following SAVE.
    Every consumer that counted those rows independently got a different
    answer: the exporter counted the shot AND the goal (double xG, double
    SOT), the chance ledger counted the free-kick marker as a second shot,
    and a missed penalty was always recorded as "saved". Stored season
    totals therefore disagreed with each other (raw xG 1.896 vs ledger
    1.645 per team-match) while every individual number looked plausible.

    This module is the single, pure answer to "which timeline rows are
    shots?". It reads a timeline and returns one ShotRecord per real
    attempt - no RNG, no mutation, no dependency on the event chain or the
    match loop. The exporter and ChanceCreationLedger both consume it, so
    they cannot disagree about what a shot is.

Pairing rules (in order, from docs/CHANCE_CREATION_REALISM_PLAN.md §2.1):
    1. SHOT_ON_TARGET / SHOT_OFF_TARGET / SHOT_BLOCKED / HIT_WOODWORK open
       a shot.
    2. An immediately following GOAL by the same team and player is the
       OUTCOME of that shot, never a second shot. An orphan GOAL is one
       shot and is counted as `orphan_goal`.
    3. PENALTY_SCORED is one shot (goal). PENALTY_MISSED is one shot whose
       on-target flag comes from its physics metadata, never from a default
       "saved".
    4. FREEKICK_DIRECT is a MARKER, not a shot: it pairs to the following
       same-team/same-taker shot outcome, which inherits DIRECT_FREEKICK.
       An unpaired marker is counted as `orphan_freekick_marker`.
    5. SAVE, CORNER_TAKEN, passes, carries and FREEKICK_WON are never shots.

Read-only by construction: `canonical_shots` never writes to an event, and
the optional `counters` dict is caller-owned (a local import in a probe or
a test), never module state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from match_engine import EventType


# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────

#: xG at which a shot is a Big Chance (clear 1v1 / tap-in). The chance
#: ledger re-exports this so there is one floor, not two.
BIG_CHANCE_XG_FLOOR: float = 0.45

#: Pitch length, metres. Attack-frame depth is measured against this.
PITCH_LENGTH_M: float = 105.0

#: Real 18-yard box depth, metres - the definition the StatsBomb benchmark
#: uses for both engines (`battlefield/BATTLEFIELD_REPORT.md`), NOT the sim's
#: internal 22 m "box" threshold.
BOX_DEPTH_M: float = 16.5

#: How many events a FREEKICK_DIRECT marker may look ahead for its outcome.
FK_PAIR_WINDOW: int = 6

#: The four open-play shot rows that OPEN a shot (rule 1).
OPEN_SHOT_EVENTS = (
    EventType.SHOT_ON_TARGET,
    EventType.SHOT_OFF_TARGET,
    EventType.SHOT_BLOCKED,
    EventType.HIT_WOODWORK,
)

#: One-event shots (each is a whole attempt on its own).
PENALTY_EVENTS = (EventType.PENALTY_SCORED, EventType.PENALTY_MISSED)

#: Rows that are never shots (rule 5). Listed for documentation and for the
#: diagnostic's "never a shot" assertion; canonical_shots simply ignores them.
NEVER_SHOT_EVENTS = (
    EventType.SAVE, EventType.CORNER_TAKEN, EventType.FREEKICK_WON,
    EventType.PASS, EventType.PROGRESSIVE_PASS, EventType.SWITCH_OF_PLAY,
    EventType.THROUGH_BALL, EventType.CROSS_ATTEMPT, EventType.CROSS_SUCCESS,
    EventType.CARRY, EventType.DRIBBLE_SUCCESS, EventType.DRIBBLE_FAIL,
)

#: Canonical outcome vocabulary.
OUTCOME_GOAL = "goal"
OUTCOME_SAVE = "save"
OUTCOME_MISS = "miss"
OUTCOME_BLOCK = "block"
OUTCOME_WOODWORK = "woodwork"

#: Set-piece situation NAMES (the ledger's vocabulary; enum names).
SETPIECE_SITUATION_NAMES = frozenset(
    {"CORNER", "DIRECT_FREEKICK", "CROSSED_FREEKICK", "THROW_IN"}
)


# ─────────────────────────────────────────────
# FLAG
# ─────────────────────────────────────────────

def enabled() -> bool:
    """PLOFA_SHOT_ACCOUNTING_V2 - default OFF.

    Read lazily (per call) so a test or an A/B child process can flip it
    without depending on import order.
    """
    import os
    return os.environ.get("PLOFA_SHOT_ACCOUNTING_V2", "0") in ("1", "true", "True")


# ─────────────────────────────────────────────
# RECORD
# ─────────────────────────────────────────────

@dataclass
class ShotRecord:
    """One real shot attempt, however many timeline rows it spans."""
    shot_id: int
    team: str
    shooter: str
    situation: str            # SituationType NAME, e.g. "OPEN_PLAY"
    x: float
    y: float
    distance: float           # metres to the centre of the attacked goal
    origin_depth: float       # attack-frame x: 0 = own goal line, 105 = opponent goal line
    body_part: str
    xg: float
    outcome: str              # goal | save | miss | block | woodwork
    is_shot_on_target: bool
    is_inside_box: bool
    is_big_chance: bool
    source_event_index: int   # the timeline row that IS the shot (outcome row)
    goal_event_index: Optional[int] = None
    pair_rule: str = ""       # how the record was assembled, for the audit
    source_event_type: str = ""
    marker_event_index: Optional[int] = None   # paired FREEKICK_DIRECT marker

    @property
    def is_goal(self) -> bool:
        return self.outcome == OUTCOME_GOAL

    @property
    def is_non_goal_woodwork(self) -> bool:
        return self.outcome == OUTCOME_WOODWORK


# ─────────────────────────────────────────────
# SMALL READERS (never mutate the event)
# ─────────────────────────────────────────────

def _situation_name(event) -> str:
    """Situation as an enum NAME ("OPEN_PLAY"), defaulting like MatchEvent."""
    situation = getattr(event, "situation", None)
    if situation is None:
        return "OPEN_PLAY"
    name = getattr(situation, "name", None)
    if name:
        return name
    return str(situation).upper()


def _event_xg(event) -> float:
    try:
        return float(getattr(event, "xg", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _event_xy(event):
    x = getattr(event, "location_x", None)
    y = getattr(event, "location_y", None)
    try:
        x = float(x) if x is not None else None
    except (TypeError, ValueError):
        x = None
    try:
        y = float(y) if y is not None else None
    except (TypeError, ValueError):
        y = None
    return x, y


def attacks_right(x: float, end_x: Optional[float]) -> bool:
    """Which goal the shot attacks.

    The resolved endpoint is the best evidence (it points at the target);
    without one, a shot is taken from the half it attacks in. Pure and
    deterministic - no team identity is needed, so the function works on a
    bare timeline.
    """
    if end_x is not None and abs(float(end_x) - x) > 1.0:
        return float(end_x) > x
    return x >= PITCH_LENGTH_M / 2.0


def attack_depth(x: float, right: bool) -> float:
    """Attack-frame x: 0 at his own goal line, 105 at the goal he attacks."""
    return x if right else PITCH_LENGTH_M - x


def distance_to_goal(x: float, y: float, right: bool) -> float:
    gx = PITCH_LENGTH_M if right else 0.0
    return ((gx - x) ** 2 + (34.0 - y) ** 2) ** 0.5


def is_big_chance(xg: float, *events) -> bool:
    """xG floor, an explicit metadata flag, or a six-yard-box zone stamp."""
    if xg >= BIG_CHANCE_XG_FLOOR:
        return True
    for event in events:
        meta = getattr(event, "metadata", None) or {}
        if meta.get("is_big_chance"):
            return True
        if meta.get("zone") == "six_yard_box":
            return True
    return False


def _penalty_on_target(event) -> bool:
    """Was a missed penalty actually on target?

    Read from the recorded goal-plane point when the chain wrote one
    (`physics.target_x/y/z`, from `aim_penalty_placement`): posts at
    34 +/- 3.66 m and a 2.44 m bar. Without physics, an explicit
    `penalty_outcome` stamp is the only acceptable evidence - a following
    SAVE is NOT, because the legacy chain emitted one after every miss.
    """
    meta = getattr(event, "metadata", None) or {}
    physics = meta.get("physics") or {}
    ty = physics.get("target_y")
    tz = physics.get("target_z")
    if ty is None:
        return False
    try:
        ty = float(ty)
        tz = float(tz) if tz is not None else 0.0
    except (TypeError, ValueError):
        return False
    return (34.0 - 3.66) <= ty <= (34.0 + 3.66) and 0.0 <= tz <= 2.44


# ─────────────────────────────────────────────
# RECORD BUILDERS
# ─────────────────────────────────────────────

def _base_record(event, index: int, shot_id: int, counters: Dict[str, int]) -> ShotRecord:
    x, y = _event_xy(event)
    if x is None:
        counters["missing_origin"] = counters.get("missing_origin", 0) + 1
    x = 50.0 if x is None else x
    y = 34.0 if y is None else y
    right = attacks_right(x, getattr(event, "end_x", None))
    depth = attack_depth(x, right)
    return ShotRecord(
        shot_id=shot_id,
        team=getattr(event, "team", "") or "",
        shooter=getattr(event, "player", "") or "",
        situation=_situation_name(event),
        x=round(x, 2),
        y=round(y, 2),
        distance=round(distance_to_goal(x, y, right), 2),
        origin_depth=round(depth, 2),
        body_part=getattr(event, "body_part", "") or "",
        xg=_event_xg(event),
        outcome=OUTCOME_MISS,
        is_shot_on_target=False,
        is_inside_box=depth >= (PITCH_LENGTH_M - BOX_DEPTH_M),
        is_big_chance=False,
        source_event_index=index,
        source_event_type=getattr(getattr(event, "event_type", None), "name", ""),
    )


def _close_record(rec: ShotRecord, *events) -> ShotRecord:
    """Derive the derived flags from the final outcome."""
    rec.is_shot_on_target = rec.outcome in (OUTCOME_GOAL, OUTCOME_SAVE)
    rec.is_big_chance = is_big_chance(rec.xg, *events)
    return rec


def canonical_shots(timeline,
                    counters: Optional[Dict[str, int]] = None) -> List[ShotRecord]:
    """One ShotRecord per real shot attempt, in timeline order.

    `counters` (caller-owned, optional) receives the audit tallies:
    orphan_goal, orphan_freekick_marker, freekick_paired, goal_attached,
    penalty_on_target, penalty_off_target, missing_origin.
    """
    if counters is None:
        counters = {}
    records: List[ShotRecord] = []
    last: Optional[ShotRecord] = None
    last_event_index = -1
    # A FREEKICK_DIRECT marker waiting for its same-taker outcome.
    pending_fk: Optional[dict] = None

    for i, e in enumerate(timeline):
        t = getattr(e, "event_type", None)

        # ── rule 1: an open shot row ───────────────────────────────
        if t in OPEN_SHOT_EVENTS:
            rec = _base_record(e, i, len(records), counters)
            if t == EventType.SHOT_ON_TARGET:
                rec.outcome = OUTCOME_SAVE
                rec.pair_rule = "open_shot"
            elif t == EventType.SHOT_OFF_TARGET:
                rec.outcome = OUTCOME_MISS
                rec.pair_rule = "open_shot"
            elif t == EventType.SHOT_BLOCKED:
                rec.outcome = OUTCOME_BLOCK
                rec.pair_rule = "open_shot"
            else:
                rec.outcome = OUTCOME_WOODWORK
                rec.pair_rule = "open_shot"
            # rule 4: does a direct free-kick marker claim this outcome?
            if (pending_fk is not None
                    and i - pending_fk["index"] <= FK_PAIR_WINDOW
                    and pending_fk["team"] == rec.team
                    and pending_fk["player"] == rec.shooter):
                rec.situation = "DIRECT_FREEKICK"
                rec.marker_event_index = pending_fk["index"]
                rec.pair_rule = "freekick_direct+outcome"
                counters["freekick_paired"] = counters.get("freekick_paired", 0) + 1
                pending_fk = None
            elif pending_fk is not None:
                # The marker's window ended at a shot that is not his.
                counters["orphan_freekick_marker"] = (
                    counters.get("orphan_freekick_marker", 0) + 1)
                pending_fk = None
            records.append(_close_record(rec, e))
            last, last_event_index = rec, i
            continue

        # ── rule 2: a GOAL is an outcome, never a second shot ─────
        if t == EventType.GOAL:
            if (pending_fk is not None
                    and i - pending_fk["index"] <= FK_PAIR_WINDOW
                    and pending_fk["team"] == (getattr(e, "team", "") or "")
                    and pending_fk["player"] == (getattr(e, "player", "") or "")):
                # A direct free kick can in principle be recorded as the
                # marker and the goal with no separate SHOT_* row. It is
                # still ONE shot and it is still a direct free kick.
                rec = _base_record(e, i, len(records), counters)
                rec.situation = "DIRECT_FREEKICK"
                rec.marker_event_index = pending_fk["index"]
                rec.outcome = OUTCOME_GOAL
                rec.pair_rule = "freekick_direct+goal"
                counters["freekick_paired"] = counters.get("freekick_paired", 0) + 1
                pending_fk = None
                records.append(_close_record(rec, e))
                last, last_event_index = rec, i
                continue
            if pending_fk is not None:
                # Any other goal means the free-kick sequence is over.
                counters["orphan_freekick_marker"] = (
                    counters.get("orphan_freekick_marker", 0) + 1)
                pending_fk = None
            if (last is not None
                    and not last.is_goal
                    and last.team == getattr(e, "team", "")
                    and last.shooter == getattr(e, "player", "")
                    and i == last_event_index + 1):
                last.goal_event_index = i
                last.outcome = OUTCOME_GOAL
                if last.xg <= 0.0:
                    last.xg = _event_xg(e)
                last.pair_rule = last.pair_rule + "+goal"
                counters["goal_attached"] = counters.get("goal_attached", 0) + 1
                _close_record(last, e)
                last_event_index = i
                continue
            rec = _base_record(e, i, len(records), counters)
            rec.outcome = OUTCOME_GOAL
            rec.pair_rule = "orphan_goal"
            counters["orphan_goal"] = counters.get("orphan_goal", 0) + 1
            records.append(_close_record(rec, e))
            last, last_event_index = rec, i
            continue

        # ── rule 3: penalties ─────────────────────────────────────
        if t in PENALTY_EVENTS:
            rec = _base_record(e, i, len(records), counters)
            rec.situation = "PENALTY"
            if t == EventType.PENALTY_SCORED:
                rec.outcome = OUTCOME_GOAL
                rec.pair_rule = "penalty_scored"
            else:
                on_target = _penalty_on_target(e)
                rec.outcome = OUTCOME_SAVE if on_target else OUTCOME_MISS
                rec.pair_rule = ("penalty_missed_on_target" if on_target
                                 else "penalty_missed_off_target")
                counters["penalty_on_target" if on_target
                        else "penalty_off_target"] = counters.get(
                            "penalty_on_target" if on_target
                            else "penalty_off_target", 0) + 1
            records.append(_close_record(rec, e))
            last, last_event_index = rec, i
            continue

        # ── rule 4: the marker itself is not a shot ──────────────
        if t == EventType.FREEKICK_DIRECT:
            if pending_fk is not None:
                counters["orphan_freekick_marker"] = (
                    counters.get("orphan_freekick_marker", 0) + 1)
            pending_fk = {
                "index": i,
                "team": getattr(e, "team", "") or "",
                "player": getattr(e, "player", "") or "",
            }
            last = None   # a new phase: a following goal is not an attached shot
            continue

        # Anything else keeps `last` only while it cannot be an intervening
        # action between a shot and its goal. A SAVE or a restart means the
        # shot is over.
        if t in (EventType.SAVE, EventType.CORNER_TAKEN, EventType.TURNOVER,
                 EventType.DISPOSSESSED, EventType.INTERCEPTION,
                 EventType.CLEARANCE):
            last = None

    if pending_fk is not None:
        counters["orphan_freekick_marker"] = (
            counters.get("orphan_freekick_marker", 0) + 1)

    return records


# ─────────────────────────────────────────────
# AGGREGATION
# ─────────────────────────────────────────────

def _blank_totals() -> Dict:
    return {
        "shots": 0,
        "shots_on_target": 0, "shots_off_target": 0,
        "shots_blocked_att": 0, "hit_woodwork": 0,
        "xg": 0.0, "npxg": 0.0,
        "xg_open_play": 0.0, "xg_setpiece": 0.0, "xg_penalty": 0.0,
        "shots_inside_box": 0, "shots_outside_box": 0,
        "big_chances_received": 0, "big_chances_scored": 0,
    }


def summarize_by_player(records: List[ShotRecord]) -> Dict[str, Dict]:
    """Per-shooter canonical totals.

    The bucket assignment is exhaustive and mutually exclusive, which is the
    whole invariant: every record lands in exactly one of
    SOT / off-target / blocked / non-goal woodwork.
    """
    out: Dict[str, Dict] = {}
    for r in records:
        if not r.shooter:
            continue
        s = out.setdefault(r.shooter, _blank_totals())
        s["shots"] += 1
        if r.outcome in (OUTCOME_GOAL, OUTCOME_SAVE):
            s["shots_on_target"] += 1
        elif r.outcome == OUTCOME_MISS:
            s["shots_off_target"] += 1
        elif r.outcome == OUTCOME_BLOCK:
            s["shots_blocked_att"] += 1
        elif r.outcome == OUTCOME_WOODWORK:
            s["hit_woodwork"] += 1
        s["xg"] += r.xg
        if r.situation == "PENALTY":
            s["xg_penalty"] += r.xg
        else:
            s["npxg"] += r.xg
            if r.situation in SETPIECE_SITUATION_NAMES:
                s["xg_setpiece"] += r.xg
            else:
                s["xg_open_play"] += r.xg
        if r.is_inside_box:
            s["shots_inside_box"] += 1
        else:
            s["shots_outside_box"] += 1
        if r.is_big_chance:
            s["big_chances_received"] += 1
            if r.outcome == OUTCOME_GOAL:
                s["big_chances_scored"] += 1
    for s in out.values():
        for key in ("xg", "npxg", "xg_open_play", "xg_setpiece", "xg_penalty"):
            s[key] = round(s[key], 6)
    return out


def check_invariants(totals: Dict[str, Dict]) -> List[str]:
    """Return a list of human-readable invariant failures (empty = PASS)."""
    failures: List[str] = []
    for player, s in sorted(totals.items()):
        parts = (s["shots_on_target"] + s["shots_off_target"]
                 + s["shots_blocked_att"] + s["hit_woodwork"])
        if s["shots"] != parts:
            failures.append(
                f"{player}: shots {s['shots']} != SOT+off+blocked+woodwork {parts}")
        if abs(s["xg"] - (s["xg_penalty"] + s["xg_open_play"] + s["xg_setpiece"])) > 1e-6:
            failures.append(f"{player}: xg != penalty+open+setpiece")
        if abs(s["npxg"] - (s["xg_open_play"] + s["xg_setpiece"])) > 1e-6:
            failures.append(f"{player}: npxg != open+setpiece")
    return failures


def summary(timeline, counters: Optional[Dict[str, int]] = None) -> Dict:
    """A compact, JSON-able audit of one timeline (used by the diagnostic)."""
    records = canonical_shots(timeline, counters)
    totals = summarize_by_player(records)
    by_outcome: Dict[str, int] = {}
    by_situation: Dict[str, int] = {}
    goals = 0
    xg = 0.0
    sot = 0
    inside = 0
    for r in records:
        by_outcome[r.outcome] = by_outcome.get(r.outcome, 0) + 1
        by_situation[r.situation] = by_situation.get(r.situation, 0) + 1
        goals += 1 if r.is_goal else 0
        xg += r.xg
        sot += 1 if r.is_shot_on_target else 0
        inside += 1 if r.is_inside_box else 0
    return {
        "shots": len(records),
        "goals": goals,
        "xg": round(xg, 6),
        "shots_on_target": sot,
        "inside_box": inside,
        "by_outcome": by_outcome,
        "by_situation": by_situation,
        "invariant_failures": check_invariants(totals),
        "counters": dict(counters or {}),
    }
