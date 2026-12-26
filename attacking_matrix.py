"""
PLOFA 26/27 — HIGH-DENSITY ATTACKING MATRIX (Checkpoint 10)
===========================================================
Each ball carrier evaluates the pitch as a dynamic spatial network:

    shooting window   -> shot_score  (distance decay × pressure tax × angle × finishing)
    passing corridors -> lane_clearance (defender blocking along the carrier→target segment)
    teammate value    -> strategic_value (lane × [w_progress·progress + w_freedom·freedom + w_depth·depth],
                                          weights in MATRIX_WEIGHTS)

and resolves one of:
    SHOOT            — take the shot (hands off to AttackChain's existing pipeline)
    KEY_PASS         — play the killer ball (counter through-ball)
    PROGRESSIVE_PASS — advance the play cleanly (build-up / open progress)
    RECYCLE_PASS     — keep the ball (no good option)

The decision cascade is steered by the team's tactical scenario:

    counter   (fluid_counter, route_one)       -> hunt the far runner
    low_block (park_the_bus, ultra_defensive, defensive) -> panic shot from range
    build_up  (tiki_taka, structured_possession, vertical_tiki_taka, possession) -> clean progression
    balanced  (everything else)

Consumption rules
-----------------
- The matrix CONSUMES PositionEngine state; it never mutates it.
- No position engine wired in => the matrix returns a fallback decision
  (RECYCLE_PASS with target None) so existing receiver/destination logic
  runs byte-for-byte unchanged.
- All geometry is direction-aware: a team attacking left (away side) has
  its goal at x=0, so every distance/angle/depth term is mirrored.
"""

import math
import os
from dataclasses import dataclass, field
from typing import List, Optional, Any

from position_engine import ELLIPSE_COMPOSE_FLOOR
from block_awareness import BlockNavigationEngine

# ─────────────────────────────────────────────
# PITCH GEOMETRY CONSTANTS
# ─────────────────────────────────────────────

GOAL_CENTER_Y = 34.0
POST_OFFSET_Y = 3.66          # 7.32m goal mouth -> posts at 34 ± 3.66
GOAL_X_ATTACKING = 105.0      # attacking right (home)
GOAL_X_DEFENDING = 0.0        # attacking left (away)

# Reference: a shooter standing dead central on the penalty spot line sees
# the goal mouth under 2·atan(3.66/11.0). This normalises the angle term.
REFERENCE_ANGLE = 2.0 * math.atan2(3.66, 11.0)

# ─────────────────────────────────────────────────────────────────────
# RECEIVER-SCORING WEIGHTS  (learnable — see `fit_matrix_weights.py`)
# ─────────────────────────────────────────────────────────────────────
# These numbers decide who receives the ball on ~80% of all passes
# (`_diag_receiver_layer_split.py`: AttackingMatrix 1178 targets vs
# TacticalPhase 296). They were INLINE LITERALS in `_build_options`, which is
# part of why nobody fitted them: you cannot evolve a number you cannot name.
# Lifted here verbatim — values IDENTICAL to the previous literals, so this is
# behaviourally a no-op and the incumbent is `dict(MATRIX_WEIGHTS)`.
#
# They are a GUESS today, not a measurement, and the bonus block is the most
# responsive part of the whole expression: doubling it flips 13.9% of all
# receivers (`_diag_matrix_sensitivity.py`). Responsiveness is not evidence a
# value is wrong — but it does mark these as the values most likely to be.
MATRIX_WEIGHTS: Dict[str, float] = {
    # ANTI-STRIKER-BALL-MAGNET REBALANCE (2026-10-25): measured that the
    # striker was the top-2 most-involved player on the pitch because
    # `w_progress + w_depth` (0.30 + 0.20 = 0.50) structurally rewarded the
    # DEEPEST / furthest-forward receiver on every touch, funnelling the
    # ball into the striker who then had to recycle it (a false-nine effect
    # with the flag OFF). Those two terms are halved and the freed share
    # moved into `w_freedom` (unmarked / support recycle), so the ball
    # circulates through unmarked support instead of cramming into the
    # deepest man. `strategic_value()` reads these dict values directly, so
    # the two can no longer drift apart (the 2026-12-11 verticality fix
    # overrides progress/freedom/depth further down this module).
    "w_progress": 0.05,        # forward gain toward the goal (0.30 -> 0.15 -> 0.05)
    "w_freedom": 0.72,         # unmarked / support (0.45 -> 0.60 -> 0.72)
    "w_depth": 0.04,           # absolute penetration of the pitch (0.20 -> 0.10 -> 0.04)
    "w_same_flank": 0.06,      # LB->LW / RB->RW
    "w_winger_flank": 0.12,    # winger standing in a dangerous wide zone
    "w_mid_halfspace": 0.06,   # CDM/CM/CAM in a half-space, not central traffic
    "w_mid_ahead": 0.04,       # midfielder between ball and goal
    "w_mid_width": 0.04,       # midfielder's distance from the centre line
    "w_false_nine": 0.12,      # deep striker pulling a midfielder forward
    # EXPERIMENT (2026-11-26), OFF by default. A receiver-side hub term: it
    # lets the team route the final ball through its best creator instead of
    # handing it to whoever is most open. Set PLOFA_CREATOR_BIAS=0.10..0.25
    # to run the A/B gate. NOT a permanent belief: the player's scalar is
    # intentionally stored on the player (`_creator_form`) so a future
    # training/teammate-learning loop can own this number instead of a table.
    "w_creator": float(os.environ.get("PLOFA_CREATOR_BIAS", "0.0") or 0.0),
    # Checkpoint 24 (2026-10-xx) suppresses a FLANK carrier aiming INTO the
    # box so the generic pass path stops stamping every wide disposal as a
    # cross. It was tuned to fix cross double-counting, but it is also the
    # only gate in front of open-play crossing: with no dedicated cross
    # option, the shipped 0.12 is the cross volume. Env-gated so the
    # clearance/cross A/B can measure it without editing code:
    #   PLOFA_FLANK_BOX_SUPPRESS=1.0  restores the pre-Checkpoint-24 aim.
    "w_flank_box_suppress": float(
        os.environ.get("PLOFA_FLANK_BOX_SUPPRESS", "0.12") or 0.12),
    # ── THE CROSS OPTION (2026-12-04) ────────────────────────────────
    # A delivery into the box from the wide attacking third is a CROSS: it is
    # lofted OVER the corridor, so the ground `lane` gate (zero as soon as any
    # defender is within 1.2 m of the carrier->target segment) is the wrong
    # test for it. Measured on Oxton-Natrican: 0 of 103 wide-final-third
    # decisions offered a box target at all, and every box target that WAS
    # offered carried lane 0.0, so it could never be chosen. This weight is
    # the value of a genuine cross option; the suppression above still applies
    # to every NON-cross box pass from a wide carrier (Checkpoint 24's
    # anti-double-count rule is unchanged).
    #   PLOFA_CROSS_OPTION=0  switches the cross option off for A/B work.
    "w_cross_option": float(os.environ.get("PLOFA_CROSS_OPTION", "1.0") or 0.0),
    # ── WIDE PENETRATION (2026-12-07, OFF by default) ────────────────
    # Measured: the attack gives a wide player only ~15 final-third touches
    # per team-match, so even a saturated cross rate yields ~7 crosses/team
    # (real: 15-20). The ball circulates in midfield because the matrix values
    # targets near the ball. This term rewards a receiver who is BOTH wide
    # (|y-34| > 10) and high (attack-frame x > 52.5) and ahead of the carrier,
    # scaling with how deep the target already is. It exists to be measured,
    # not believed: default 0.0 is byte-identical to the shipped behaviour.
    #   PLOFA_WIDE_PUSH=0.15..0.50  run the A/B gate.
    "w_wide_push": float(os.environ.get("PLOFA_WIDE_PUSH", "0.0") or 0.0),
    # ── THE SWITCH OPTION (2026-12-10) ───────────────────────────────
    # Measured on Natrican v Rodice: a CB saw a genuine long lateral target
    # (>=22m, >=15m across) on 97% of his touches and that target was
    # lane-clear 83% of the time, yet the pass map was almost entirely <10m
    # with a CB/GK receiver mix of ~65%. Two structural reasons: (a) `lane`
    # is the GROUND corridor, and a cross-field ball is lofted OVER the block,
    # so the option is valued as blocked; (b) the RECYCLE rule returns
    # `best_close` whenever ANY close option exists, so a far option can
    # never win on value. This weight values a deliberate switch on the
    # DELIVERY lane (like the cross option) and the new `switch_of_play` rule
    # lets a clean switch beat a short square ball. Deep distributors only —
    # a winger almost never launches one (Doku: ~1 long ball per 90).
    #   PLOFA_SWITCH_OPTION=0  switches the option off for A/B work.
    "w_switch_option": float(os.environ.get("PLOFA_SWITCH_OPTION", "0.20") or 0.0),
}

# ── MIDFIELD VERTICALITY FIX (2026-12-11) ─────────────────────────────
# The 2026-10-25 "anti-striker-ball-magnet" rebalance cut `w_progress` to
# 0.05 and `w_depth` to 0.04 while raising `w_freedom` to 0.72. The intent
# was "still progressive, just not direct-on-touch". The measurement says it
# inverted the engine: over the 32k-pass season census (118 stored exports)
# midfielders play 50-56% of passes BACKWARD (CAM 47%, CDM 50%, CM 56%) and
# only 12-13% advance the ball 10m+; the median pass is 8-12m and 30-45% are
# under 8m. A live Hartwell v Thornfield decision audit (1,582 mid touches,
# 3 matches) shows why: a CLEAN far option existed on 82-90% of touches but a
# short (<15m) ball was chosen on 57-72% of them, and the best clean switch
# (value 0.24-0.42) was always beaten by the best close square ball
# (0.62-0.67) because the unmarked man behind the ball scores 0.72 for being
# unmarked alone.
#
# The fix is NOT "force the ball forward". It is to stop pricing a pass
# almost entirely by "is the receiver unmarked" (which the deepest defender
# always is) and to make the forward-selection rules pick the forward option
# they actually tested for:
#   1. `w_progress` 0.05 -> 0.16, `w_depth` 0.04 -> 0.08,
#      `w_freedom` 0.72 -> 0.60. Progression is still the smaller term, so
#      the false-nine funnel stays fixed, but a clean 20m ball now competes
#      with a 6m square one.
#   2. Rules 2/4/5 compute their TRIGGER on progress but used to SELECT
#      `best_far`/`best_close` by VALUE — so a rule named "counter through
#      ball" could pass BACKWARD to the unmarked centre-back 60-90m behind
#      the ball (measured: 335 of 819 passes >=60m went backward to a CB).
#      They now select from the option set that satisfies the trigger.
#   3. Rule 8's close-before-far gate gets a bounded forward override.
# `PLOFA_MID_VERTICALITY=0` restores the pre-2026-12-11 behaviour exactly
# for A/B work.
MID_VERTICALITY = os.environ.get("PLOFA_MID_VERTICALITY", "1") != "0"
if MID_VERTICALITY:
    MATRIX_WEIGHTS["w_progress"] = 0.16
    MATRIX_WEIGHTS["w_freedom"] = 0.60
    MATRIX_WEIGHTS["w_depth"] = 0.08

# A selection rule that claims to play forward must pick a receiver that
# actually advances the ball. `progress` is 0.5 for a level pass and rises
# 1/30 per metre advanced, so 0.62 is ~3.6m forward: enough to exclude the
# unmarked man behind the ball, weak enough not to demand a line-breaker.
FORWARD_RULE_MIN_PROGRESS = 0.62

# Positional FACTOR, not a permanent role truth — it only decides how much of
# a player's own vision counts while the hub behaviour is being measured.
_CREATOR_ROLE_FACTOR = {
    "CAM": 1.00, "AM": 1.00,
    "LW": 0.85, "RW": 0.85,
    "CM": 0.65, "CDM": 0.55,
    "LB": 0.55, "RB": 0.55,
    "ST": 0.45, "CF": 0.45,
    "CB": 0.15, "GK": 0.00,
}

# Read-only instrumentation for the creator-bias gate. reset_creator_probe()
# before a match, creator_probe() afterwards. Zero cost when the bias is off
# beyond the counter increments, and no engine state is mutated.
_CREATOR_PROBE = {
    "options": 0,
    "biased_options": 0,
    "weight_sum": 0.0,
    "weight_max": 0.0,
}


def reset_creator_probe() -> None:
    _CREATOR_PROBE.update(options=0, biased_options=0, weight_sum=0.0, weight_max=0.0)


def creator_probe() -> Dict[str, float]:
    snap = dict(_CREATOR_PROBE)
    snap["weight_mean"] = (snap["weight_sum"] / snap["options"]) if snap["options"] else 0.0
    return snap


def _creator_weight(tm: Any) -> float:
    """The player's own share of the team's chance-creation duty (0..1).

    Today this is derived from his VISION and his position. That is a
    scaffold, not the final design: the user's intent is that a player
    learns how good he is at creating by playing and training with his
    teammates. The hook for that learner is `_creator_form` — if anything
    ever writes that attribute on the player, it wins outright and this
    function becomes a fallback for unlearned players only.
    """
    learned = getattr(tm, "_creator_form", None)
    if learned is not None:
        return max(0.0, min(1.0, float(learned)))
    dna = getattr(tm, "dna", None)
    mental = getattr(dna, "mental", None)
    vision = float(getattr(mental, "vision", 60.0) or 60.0)
    base = max(0.0, min(1.0, (vision - 45.0) / 50.0))
    pos = (getattr(tm, "position", "") or "").strip().rstrip("0123456789").upper()
    return base * _CREATOR_ROLE_FACTOR.get(pos, 0.30)


def matrix_weights() -> Dict[str, float]:
    """A defensive copy, so a caller cannot mutate the module defaults."""
    return dict(MATRIX_WEIGHTS)


def set_matrix_weights(**kw: float) -> None:
    """Override selected weights (used by the fitter and by probes).

    Unknown keys are REJECTED rather than ignored: a typo'd parameter name that
    silently does nothing is the same failure shape as a guard that matches
    nothing -- and that is how this whole investigation started.
    """
    unknown = set(kw) - set(MATRIX_WEIGHTS)
    if unknown:
        raise KeyError(f"unknown matrix weight(s): {sorted(unknown)}")
    MATRIX_WEIGHTS.update({k: float(v) for k, v in kw.items()})

# Lane blocking ramp: a defender ≤1.2m off the passing lane blocks it,
# ≥3.0m clears it, linear between.
LANE_BLOCK_DIST = 1.2
LANE_CLEAR_DIST = 3.0

# Pressure: a defender within 1.5m of the carrier applies pressure.
PRESSURE_DIST = 1.5

# Network split: teammates < 15m are "close" (recycle/progress), ≥ 15m "far".
CLOSE_NETWORK_M = 15.0

# ── FORWARD DELIVERY LANE (2026-12-20, OFF by default) ────────────────
# Measured by tools/diag/_diag_value_decomp.py (seed 123, 1,243 option sets):
# a FAR forward option (target > 15 m ahead of the carrier) exists on only
# 25 % of decisions, and clearing its GROUND lane is worth 0.13 of its 0.18
# value gap -- after that counterfactual it would OUTVALUE the best option.
# Most are not fully lane-zeroed (21 %), they are PARTIALLY obstructed, so
# the ground corridor underestimate is the binding constraint, not the
# weight balance. A long ball to a runner is lofted over the line, so price
# it on the DELIVERY lane (only a man close enough to charge the kick down
# blocks it) exactly as the cross and switch options already do.
#   PLOFA_FWD_DELIVERY=1  arms it for A/B work; unset/0 is byte-identical.
FWD_DELIVERY = os.environ.get("PLOFA_FWD_DELIVERY", "0") in ("1", "true", "True")
FWD_DELIVERY_MIN_M = 15.0
_FWD_DELIVERY_PROBE = {"options": 0, "armed": 0, "lane_gain_x1000": 0}

# ── LINE-BREAK DELIVERY (2026-12-20, ON by default) ──────────────────
# The recycle rule (8) measures every candidate on the GROUND lane and a
# value margin over the best close option, so a free final-third receiver
# whose ball must be lofted over the line (ground lane zeroed by a defender
# standing on the segment) is never chosen, and 58 % of decisions fall through
# to the best close ball.  Measured over one seed-123 match at the same
# decision point: a final-third receiver existed on 193 of 1,155 decisions,
# 75 with a real lead (>= 15 m) and real separation - 35 of them the striker,
# with the short game already having no accepted forward option.  This rule
# turns those into the ball the possession side is missing: the ball over the
# line to a free man in the final third, gated on the DELIVERY lane (only a
# defender close enough to charge the kick down blocks it), receiver separation
# and a genuine lead.  It only runs once rules 1-7 have declined the ball, so
# a good short progressive pass, a switch, a shot or the press-escape to the
# keeper all keep priority.  `PLOFA_LINE_BREAK=0` restores the old path.
LINE_BREAK = os.environ.get("PLOFA_LINE_BREAK", "1") in ("1", "true", "True")
LINE_BREAK_MIN_X = 70.0          # receiver in the final third (105 m frame)
LINE_BREAK_MIN_LEAD = 15.0       # and at least this far ahead of the carrier
LINE_BREAK_MIN_FREEDOM = 0.30    # nearest defender >= 1.6 m (not smothered)
LINE_BREAK_MIN_DELIVERY = 0.55   # delivery lane clean enough to play
_LINE_BREAK_PROBE = {"candidates": 0, "fired": 0, "st": 0}

# ── SWITCH OF PLAY (2026-12-10) ──────────────────────────────────────
# A switch is a deliberately LONG, LATERAL delivery over the block. Below
# the distance/lateral floor it is an ordinary lateral square ball and must
# stay on the ground; at or above it the delivery is lofted and valued on the
# delivery lane. `SWITCH_ELLIPSE_FLOOR` stops the ball-centric "stay near the
# ball" ellipse from erasing the deliberate far-side target. `SWITCH_CHOOSE_*`
# bound the new decide rule: only a switch that is genuinely good (and beats
# the short square ball) is selected, so the map gains a diagonal family
# without turning every CB touch into a 40m ball.
SWITCH_MIN_DIST = 22.0
SWITCH_MAX_DIST = 60.0
SWITCH_MIN_LATERAL = 15.0
SWITCH_ELLIPSE_FLOOR = 0.55
SWITCH_CHOOSE_MIN = float(os.environ.get("PLOFA_SWITCH_MIN", "0.30") or 0.0)
SWITCH_CHOOSE_MARGIN = float(os.environ.get("PLOFA_SWITCH_MARGIN", "1.10") or 1.0)
SWITCH_CARRIER_POSITIONS = ("CB", "LB", "RB", "CDM")

# ── FORWARD-OPTION OVERRIDE (2026-12-10, env-gated) ───────────────────
# Rule 8 (`RECYCLE`) structurally prefers ANY close (<15m) option over ANY
# far one: `best_close if best_close is not None else best_far`. In the
# middle third a close option almost always exists, so a 6m square ball
# always beats a clean 20m ball into the half-space. Measured over the
# 32k-pass season census (118 stored exports): midfielders play 50-56% of
# passes BACKWARD and only 12-13% advance the ball 10m+, with a median pass
# of 8-12m. The value function reinforces it — progression carries 0.05
# (`w_progress`) + 0.04 (`w_depth`) against 0.72 for `w_freedom`, and in a
# possession side the free man is usually the one BEHIND the ball.
# So: when a far option is genuinely clean AND materially more progressive
# than the best close one, let it win. Bounded by a value margin so this is
# a decision, not a default, and the final third is unaffected because there
# the far set is blocked (AGENTS.md 2026-12-08: 85% of attacking-third
# RECYCLE decisions had no forward target — that recycle is correct).
FORWARD_OVERRIDE_ON = os.environ.get(
    "PLOFA_FWD_OVERRIDE", "1" if MID_VERTICALITY else "0") != "0"
FORWARD_OVERRIDE_LANE = float(os.environ.get("PLOFA_FWD_LANE", "0.55") or 0.0)
FORWARD_OVERRIDE_PROGRESS = float(os.environ.get("PLOFA_FWD_PROGRESS", "0.12") or 0.0)
FORWARD_OVERRIDE_MARGIN = float(os.environ.get("PLOFA_FWD_MARGIN", "0.85") or 0.0)

# The keeper release valve is a SHORT SAFE RESET: it only exists for a keeper
# that is actually a short back-pass away. Mirror the phase engine's
# `_reachable` cap (45m) so a carrier in the opponent's third cannot ping a
# 90m diagonal all the way back to his own box — that is not a release, it is
# a surrendered turnover.
GK_RELEASE_MAX_DIST = 28.0


def _goal_x(attacks_right: bool) -> float:
    return GOAL_X_ATTACKING if attacks_right else GOAL_X_DEFENDING


def _attacking_third(x: float, attacks_right: bool) -> bool:
    return x > 70 if attacks_right else x < 35

# Reference to satisfy static analysis that this helper is intentionally available
# for external callers or reflective use elsewhere.
_ = _attacking_third


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def _shooter_quality(dna: Optional[Any]) -> float:
    """0..1 — the better of the player's close and long shooting DNA."""
    technical = getattr(dna, "technical", None)
    if technical is None:
        return 0.5
    fin = getattr(technical, "finishing", 50.0)
    ls = getattr(technical, "long_shots", 45.0)
    if fin is None:
        fin = 50.0
    if ls is None:
        ls = 45.0
    return _clamp01(max(fin, ls) / 100.0)


# ─────────────────────────────────────────────
# GEOMETRY PRIMITIVES
# ─────────────────────────────────────────────

def nearest_defender_dist(
    x: float, y: float,
    defenders: Optional[List[Any]], position_engine: Any,
) -> Optional[float]:
    """
    Distance from (x, y) to the nearest outfield defender.
    Returns None when there is no spatial information (no engine / no outfield
    defenders) — callers treat None as "no pressure / no blocking".
    """
    if position_engine is None or not defenders:
        return None
    best = None
    for d in defenders:
        if getattr(d, "position", None) == "GK":
            continue
        dx, dy = position_engine.get_position(d.name)
        dist = math.hypot(dx - x, dy - y)
        if best is None or dist < best:
            best = dist
    return best


def shooting_angle_degrees(x: float, y: float, attacks_right: bool = True) -> float:
    """
    The shooter's angle off the goal-centre line, mirroring the pitch-level
    `_select_action_from_position` geometry: 0° = dead central, 90° = level
    with the goal line. Delegated to by AttackChain's selector.
    """
    gx = _goal_x(attacks_right)
    dist_from_line = abs(gx - x)
    if dist_from_line <= 0.01:
        return 90.0
    return math.degrees(math.atan2(abs(y - GOAL_CENTER_Y), dist_from_line))


def _angle_multiplier(x: float, y: float, attacks_right: bool) -> float:
    """
    Visible goal-mouth angular width as seen from (x, y), normalised by the
    penalty-spot reference. Central close-range positions dominate; acute
    wide positions are sharply penalised.
    """
    gx = _goal_x(attacks_right)
    d = abs(gx - x)
    if d <= 0.01:
        return 1.0
    top = GOAL_CENTER_Y + POST_OFFSET_Y
    bottom = GOAL_CENTER_Y - POST_OFFSET_Y
    a_top = math.atan2(top - y, d)
    a_bottom = math.atan2(bottom - y, d)
    visible = abs(a_top - a_bottom)
    return max(0.05, min(3.0, visible / REFERENCE_ANGLE))


def shot_score(
    x: float, y: float,
    defenders: Optional[List[Any]], position_engine: Any,
    attacks_right: bool = True,
    dna=None,
) -> float:
    """
    S_viability = distance_decay × pressure_tax × angle_multiplier × finishing.

    distance_decay : 1/(1+(dist/12)^1.8)  — dies fast past ~15m.
    pressure_tax   : 0.30 when a defender is within 1.5m, softened by
                     composure (100 composure ~ 0.965, 0 ~ 0.335); else 1.0.
    angle_multiplier : visible goal mouth / REFERENCE_ANGLE.
    finishing      : 0.60 + 0.55·max(finishing, long_shots)/100.
    """
    gx = _goal_x(attacks_right)
    dist = max(0.5, math.hypot(x - gx, y - GOAL_CENTER_Y))
    distance_decay = 1.0 / (1.0 + (dist / 12.0) ** 1.8)

    nd = nearest_defender_dist(x, y, defenders, position_engine)
    if nd is not None and nd < PRESSURE_DIST:
        comp = 0.5
        mental = getattr(dna, "mental", None)
        if mental is not None:
            comp = _clamp01(getattr(mental, "composure", 50.0) / 100.0)
        pressure_tax = 0.30 + 0.70 * comp
    else:
        pressure_tax = 1.0

    angle_mult = _angle_multiplier(x, y, attacks_right)

    finish_mult = 1.0
    if dna is not None:
        finish_mult = 0.60 + 0.55 * _shooter_quality(dna)

    return distance_decay * pressure_tax * angle_mult * finish_mult


def lane_clearance(
    x: float, y: float, tx: float, ty: float,
    defenders: Optional[List[Any]], position_engine,
    block_dist: float = LANE_BLOCK_DIST,
    clear_dist: float = LANE_CLEAR_DIST,
) -> float:
    """
    How clear is the corridor from (x, y) to (tx, ty)?
    Uses the minimum perpendicular distance from any outfield defender to the
    carrier→target segment: ≤block_dist => 0 (blocked), ≥clear_dist => 1,
    linear between. No spatial info => 1 (unblocked).
    Checkpoint 25: the execution path passes a tighter block_dist (0.8m) —
    the 1.2m planning radius is right for DECISIONS (avoid the corridor) but
    too punishing for RESOLUTION (a defender only reacts to what is truly
    within his reach).
    """
    if position_engine is None or not defenders:
        return 1.0
    seg_len = math.hypot(tx - x, ty - y)
    best = None
    for d in defenders:
        if getattr(d, "position", None) == "GK":
            continue
        dx, dy = position_engine.get_position(d.name)
        if seg_len < 1e-6:
            dist = math.hypot(dx - x, dy - y)
        else:
            t = ((dx - x) * (tx - x) + (dy - y) * (ty - y)) / (seg_len * seg_len)
            t = max(0.0, min(1.0, t))
            px = x + t * (tx - x)
            py = y + t * (ty - y)
            dist = math.hypot(dx - px, dy - py)
        if best is None or dist < best:
            best = dist
    if best is None:
        return 1.0
    if best <= block_dist:
        return 0.0
    if best >= clear_dist:
        return 1.0
    return (best - block_dist) / (clear_dist - block_dist)


def _cross_delivery(x: float, y: float, tx: float, ty: float,
                    attacks_right: bool) -> bool:
    """Is this pass a DELIVERY from the wide attacking third into the box?

    Exactly the geometry the cross detector stamps (`origin_is_wide` +
    `point_in_box`), read here so the matrix can value a cross as a cross
    instead of valuing it as a blocked ground pass.
    """
    from cross_detector import origin_is_wide, point_in_box
    return (origin_is_wide(x, y, attacks_right)
            and point_in_box(tx, ty, attacks_right))


#: A defender this close to the carrier can charge the delivery down. Beyond
#: it he is in the flight path, not in the kick.
DELIVERY_BLOCK_DIST: float = 5.0


def _delivery_lane(x: float, y: float, defenders: Optional[List[Any]],
                   position_engine) -> float:
    """How clean is the DELIVERY (as opposed to the ground corridor)?

    `lane_clearance` returns 0 when any defender is within 1.2 m of the
    carrier->target segment, which is right for a ground pass and wrong for a
    cross: the corridor into the box always runs past defenders, and the ball
    is going over them. What actually blocks a cross is a man close enough to
    the CARRIER to close the kick down.
    """
    if position_engine is None or not defenders:
        return 1.0
    best = None
    for d in defenders:
        if getattr(d, "position", None) == "GK":
            continue
        dx, dy = position_engine.get_position(d.name)
        dist = math.hypot(dx - x, dy - y)
        if best is None or dist < best:
            best = dist
    if best is None or best >= DELIVERY_BLOCK_DIST:
        return 1.0
    return max(0.15, best / DELIVERY_BLOCK_DIST)


def network_zone(dist: float) -> str:
    """'close' when the teammate is within 15m, 'far' beyond."""
    return "close" if dist < CLOSE_NETWORK_M else "far"


def strategic_value(
    x: float, y: float, tx: float, ty: float,
    defenders: Optional[List], position_engine,
    attacks_right: bool = True,
) -> float:
    """
    V_strategic = lane × (w_progress·progress + w_freedom·freedom + w_depth·depth)
    with weights read from MATRIX_WEIGHTS (0.16/0.60/0.08 since 2026-12-11).

    progress : how much closer to the goal this pass takes the ball
               (softened ramp: saturates only 30m+ closer, not 10m).
    freedom  : 1.0 if no opponent within 3m of the target, else ramps down.
               Still the dominant term (it is what stops the false-nine funnel
               from becoming a ball magnet), but no longer 8:1 over progress.
    depth    : how deep into the attacking third the target sits.
    """
    lane = lane_clearance(x, y, tx, ty, defenders, position_engine)
    if lane <= 0.0:
        return 0.0

    freedom = 1.0
    if position_engine is not None and defenders:
        nd = nearest_defender_dist(tx, ty, defenders, position_engine)
        if nd is not None and nd < 3.0:
            freedom = max(0.15, (nd - 1.0) / 2.0)
        else:
            freedom = 1.0

    gx = _goal_x(attacks_right)
    d_ag = math.hypot(x - gx, y - GOAL_CENTER_Y)
    d_tg = math.hypot(tx - gx, ty - GOAL_CENTER_Y)
    progress = _clamp01(0.5 + (d_ag - d_tg) / 30.0)

    depth = _clamp01((tx - 35.0) / 70.0) if attacks_right else _clamp01((35.0 - tx) / 70.0)

    # VERTICALITY RE-BALANCE: the option score used to be dominated by
    # forward terms (0.45·progress + 0.20·depth), which funneled the ball
    # toward the deepest receiver on nearly every touch. The weights now
    # prize an UNMARKED receiver (freedom) over simply being the furthest
    # forward one, and the progress ramp is softened (/30 rather than /20)
    # so a runner 10m upfield no longer saturates the forward preference.
    # Support / lateral recycle options stay fully alive.
    #
    # ANTI-STRIKER-BALL-MAGNET (2026-10-25): progress/depth were cut to the
    # SMALLEST core terms (0.05/0.04) and freedom (unmarked support) made
    # dominant (0.72). Kept in lock-step with MATRIX_WEIGHTS.
    # 2026-12-11 MIDFIELD VERTICALITY FIX: 0.05/0.72/0.04 -> 0.16/0.60/0.08
    # (see the MID_VERTICALITY block near MATRIX_WEIGHTS). Read from the dict
    # so the two can no longer drift apart.
    return lane * (MATRIX_WEIGHTS["w_progress"] * progress
                   + MATRIX_WEIGHTS["w_freedom"] * freedom
                   + MATRIX_WEIGHTS["w_depth"] * depth)


def shot_threshold(dna, scenario: str) -> float:
    """
    Base shooting threshold per scenario, nudged by DNA:
        base           : balanced 0.55, counter 0.50, low_block 0.52, build_up 0.62
        shooting_quality: −0.16·max(finishing,long_shots)/100
        decisions      : −0.06·decisions/100
        plays_safe     : +0.10·plays_safe
        confidence     : −0.05·min(1, confidence/100)
        base nudge     : +0.02

    FIX (scoreline realism): the previous thresholds (counter 0.42,
    low_block 0.45) were far too permissive — a carrier in the final
    third resolved to SHOOT on nearly every touch, inflating shot volume
    and feeding the 8-8 / 10-4 scorelines. The thresholds are raised so
    only genuinely high-viability windows trigger a shot; marginal
    windows recycle through the pass network instead.
    """
    base = {
        "counter": 0.50,
        "low_block": 0.52,
        "build_up": 0.62,
        "balanced": 0.55,
    }.get(scenario, 0.55)

    if dna is None:
        return base

    mental = getattr(dna, "mental", None)
    tendencies = getattr(dna, "tendencies", None)
    form = getattr(dna, "form", None)
    conf = _clamp01(getattr(form, "confidence", 50.0) / 100.0) if form is not None else 0.5
    decisions = _clamp01(getattr(mental, "decisions", 50.0) / 100.0) if mental is not None else 0.5
    plays_safe = getattr(tendencies, "plays_safe", 0.5) if tendencies is not None else 0.5
    plays_safe = max(0.0, min(1.0, plays_safe))

    threshold = base - 0.16 * _shooter_quality(dna) - 0.06 * decisions + 0.10 * plays_safe - 0.05 * conf + 0.02

    # Soul shot FREQUENCY. A lower threshold means the carrier SHOOTS more
    # often, which is the honest way to express "this player takes more shots"
    # — it changes the engine's own decision rather than adding shots to a
    # total afterwards. Bounded to a 25% reduction so a soul cannot shoot on
    # every touch regardless of quality, which is what the threshold comment
    # above says this function exists to prevent.
    try:
        from player_soul import SoulApplicator
        mult = SoulApplicator.shot_frequency_threshold(getattr(dna, "soul", None))
        threshold *= mult
    except Exception:
        pass

    return max(0.05, min(0.95, threshold))


# ─────────────────────────────────────────────
# SCENARIO
# ─────────────────────────────────────────────

COUNTER_STYLES = {
    "fluid_counter", "route_one",
}
LOW_BLOCK_STYLES = {
    "park_the_bus", "ultra_defensive", "defensive",
}
BUILD_UP_STYLES = {
    "tiki_taka", "structured_possession", "possession", "vertical_tiki_taka",
}


def scenario_for(team_profile) -> str:
    """Map a team's tactical identity to a decision scenario."""
    style = getattr(team_profile, "style", None)
    value = getattr(style, "value", style)
    value = value or ""
    if value in COUNTER_STYLES:
        return "counter"
    if value in LOW_BLOCK_STYLES:
        return "low_block"
    if value in BUILD_UP_STYLES:
        return "build_up"
    return "balanced"


# ─────────────────────────────────────────────
# DECISION MODEL
# ─────────────────────────────────────────────

@dataclass
class AttackingDecision:
    """The carrier's resolved action for one touch."""
    action: str = "RECYCLE_PASS"          # SHOOT / KEY_PASS / PROGRESSIVE_PASS / RECYCLE_PASS
    target: Optional[object] = None       # PlayerProfile
    target_x: float = 0.0
    target_y: float = 0.0
    shot_score: float = 0.0
    scenario: str = "balanced"
    reason: str = ""
    fallback: bool = False
    x: float = 0.0
    y: float = 0.0

    # ── PROVENANCE FOR TARGET AUTHORITY (2026-10-19) ──────────────────────
    # `value` is the matrix's OWN score for the option it chose; `scores`
    # maps every candidate teammate name to theirs. Both are additive and
    # defaulted, so every existing construction site is unaffected.
    #
    # They exist so the on-ball policy's preferred receiver can be compared
    # against the matrix's choice IN THE MATRIX'S OWN UNITS, which is the
    # only fair way to ask "is the policy's target roughly as good as the
    # one the structure picked?". See EventChain.POLICY_TARGET_DEFERENCE.
    # Populated on pass decisions only; 0.0/{} on a shot.
    value: float = 0.0
    scores: dict = field(default_factory=dict)

    @property
    def is_pass(self) -> bool:
        return self.action in ("KEY_PASS", "PROGRESSIVE_PASS", "RECYCLE_PASS")


@dataclass
class _Option:
    target: object
    lane: float
    progress: float
    freedom: float
    depth: float
    value: float
    dist: float
    zone: str
    # True when this candidate is a genuine switch of play (long + lateral)
    # selected by the 2026-12-10 switch-option rule. Additive/defaulted so
    # every existing construction site is unaffected.
    is_switch: bool = False


#: Hard cap on the rung-2 preference multiplier (the v10 cap, reused).
PREFERENCE_CAP = 1.6
#: The attacking third boundary, in the attacking frame (105 m pitch).
ATTACKING_THIRD_X = 70.0


def blend_scores(
    scores: Dict[str, float],
    pref_name: Optional[str],
    w: float,
    cap: float = PREFERENCE_CAP,
) -> Dict[str, float]:
    """The rung-2 bounded blend, in the matrix's own units.

        score(r) = base(r) * (1 + w * [r == pref_name])

    The preferred receiver's multiplier is hard-capped at ``cap`` so a large
    ``w`` cannot make one man a black hole.  ``w <= 0``, no preference, or a
    preference the matrix never scored returns an untouched COPY - the
    identity arm is exact, and the caller's dict is never mutated.

    Pure: no RNG, no engine state.  See docs/HUMAN_LAYER_PLAN_2026-12-14.md,
    rung 2 (``score(receiver) = matrix_score(receiver) * (1 + w * pref)``).
    """
    out = dict(scores)
    if w <= 0.0 or not pref_name or pref_name not in out:
        return out
    out[pref_name] = float(out[pref_name]) * min(1.0 + float(w), float(cap))
    return out


class AttackingMatrix:
    """
    Per-touch decision engine. Pure: reads PositionEngine state, writes nothing.
    """

    @staticmethod
    def _release_lane_clearance(
        x: float, y: float, tx: float, ty: float,
        defenders: Optional[List], position_engine,
    ) -> float:
        """
        Corridor check for a SHORT SAFE RESET (keeper release / recycle).

        Same perpendicular-distance model as lane_clearance(), except a
        defender whose projection onto the segment lands within 15% of the
        pass origin (i.e. a man PRESSING the carrier, t≈0) is ignored — he
        presses the ball, he does not screen the keeper. Only defenders
        actually between the carrier and the target (0.15 ≤ t ≤ 1.0) block.
        """
        if position_engine is None or not defenders:
            return 1.0
        seg_len = math.hypot(tx - x, ty - y)
        if seg_len < 1e-6:
            return 1.0
        best = None
        for d in defenders:
            if getattr(d, "position", None) == "GK":
                continue
            dx, dy = position_engine.get_position(d.name)
            t = ((dx - x) * (tx - x) + (dy - y) * (ty - y)) / (seg_len * seg_len)
            if t < 0.15:
                continue
            t = max(0.0, min(1.0, t))
            px = x + t * (tx - x)
            py = y + t * (ty - y)
            dist = math.hypot(dx - px, dy - py)
            if best is None or dist < best:
                best = dist
        if best is None:
            return 1.0
        if best <= LANE_BLOCK_DIST:
            return 0.0
        if best >= LANE_CLEAR_DIST:
            return 1.0
        return (best - LANE_BLOCK_DIST) / (LANE_CLEAR_DIST - LANE_BLOCK_DIST)

    @staticmethod
    def _build_options(
        carrier, teammates, defenders,
        x: float, y: float, position_engine, attacks_right: bool,
        team_profile=None,
    ) -> List[_Option]:
        # Read the weights ONCE per option set, not per candidate: the fitter
        # mutates `MATRIX_WEIGHTS` between matches, never mid-call, so binding
        # here is safe and keeps the inner loop a plain dict lookup.
        W = MATRIX_WEIGHTS
        opts: List[_Option] = []
        for tm in teammates or []:
            if getattr(tm, "position", None) == "GK":
                continue
            if getattr(tm, "name", None) == getattr(carrier, "name", None):
                continue
            tx, ty = position_engine.get_position(tm.name)
            dist = math.hypot(tx - x, ty - y)
            lane = lane_clearance(x, y, tx, ty, defenders, position_engine)

            freedom = 1.0
            if defenders:
                nd = nearest_defender_dist(tx, ty, defenders, position_engine)
                if nd is not None and nd < 3.0:
                    freedom = max(0.15, (nd - 1.0) / 2.0)

            # Perceived motion cue (logical-parallel offball cognition layer):
            # reward seen/remembered movement that shows for the ball / opens play.
            motion_show_bonus = 0.0
            try:
                import os as _os
                _cog_on = _os.environ.get("PLOFA_OFFBALL_COGNITION", "1") == "1"
                if _cog_on and hasattr(position_engine, "motion_cue"):
                    mvx, mvy, mconf = position_engine.motion_cue(getattr(tm, "name", ""))
                    if mconf > 0.05:
                        # toward carrier?
                        to_cx, to_cy = (x - tx), (y - ty)
                        to_d = math.hypot(to_cx, to_cy)
                        toward = 0.0
                        if to_d > 1e-6:
                            toward = max(0.0, min(1.0, (mvx * to_cx + mvy * to_cy) / (math.hypot(mvx, mvy) * to_d + 1e-6)))
                        # forward in attack direction
                        fwd = (mvx if attacks_right else -mvx)
                        fwd_n = max(0.0, min(1.0, fwd / 4.0))
                        motion_show_bonus = 0.03 * float(mconf) * (0.6 * toward + 0.4 * fwd_n)
                # Offball intent snapshot (data-only layer): small nudge for a
                # teammate actively showing as support option.
                if _cog_on:
                    _it = getattr(position_engine, "_offball_intents", {}).get(getattr(tm, "name", ""), None)
                    if isinstance(_it, dict) and _it.get("intent") == "show":
                        motion_show_bonus += 0.01
            except Exception:
                motion_show_bonus = 0.0

            gx = _goal_x(attacks_right)
            d_ag = math.hypot(x - gx, y - GOAL_CENTER_Y)
            d_tg = math.hypot(tx - gx, ty - GOAL_CENTER_Y)
            # VERTICALITY RE-BALANCE: softened progress ramp (/30 rather than
            # /20) — a receiver must be further upfield to earn the same
            # forward preference as before.
            progress = _clamp01(0.5 + (d_ag - d_tg) / 30.0)
            depth = _clamp01((tx - 35.0) / 70.0) if attacks_right else _clamp01((35.0 - tx) / 70.0)

            # ── WIDE PENETRATION (OFF by default) ────────────────────────
            # Reward a receiver who is BOTH wide and high and ahead of the
            # carrier, scaling with depth. See `w_wide_push` above.
            wide_push_bonus = 0.0
            if W["w_wide_push"] > 0.0:
                tx_att = tx if attacks_right else (105.0 - tx)
                if (ty < 24.0 or ty > 44.0) and tx_att > 52.5 and progress > 0.5:
                    wide_push_bonus = W["w_wide_push"] * _clamp01(
                        (tx_att - 52.5) / 40.0)

            # Encourage wide fullback-to-wing combinations when the fullback
            # is genuinely on the flank. This keeps build-up flow on the same
            # side instead of overly centralising a safe/fullback recycle.
            same_flank_bonus = 0.0
            if carrier.position == "LB" and y < 34.0 and tm.position == "LW" and ty < 34.0:
                same_flank_bonus = W["w_same_flank"]
            elif carrier.position == "RB" and y > 34.0 and tm.position == "RW" and ty > 34.0:
                same_flank_bonus = W["w_same_flank"]
            # NOTE: a CB same-side corridor rule (`_cb_same_side_corridor`) was
            # added here and then REVERTED after measurement.  The premise
            # ("a CB has no same-side preference") was TRUE -- same_flank_bonus
            # fired only for LB->LW and RB->RW -- but the baseline it was meant
            # to improve was already saturated: CBs passed same-side 94.5% of
            # the time WITHOUT it, and the change moved that to 94.1% while
            # costing 2.4 points of completion (93.1% -> 90.7%).  Sensitivity
            # to a coefficient is not evidence the coefficient is wrong.
            # See AGENTS.md "RECEIVERS" for the full trail.

            # Checkpoint 18: modern winger flank geometry — modern wingers
            # (Vini Jr, Saka, Salah) are touchline-hugging flank attackers.
            # Their strategic value is highest when they're in the dangerous
            # wide zones — the touchline→byline corridor and the wide box-entry
            # channels. A winger standing on the touchline in the attacking
            # third is a MUCH more valuable receiver than one drifted into
            # midfield traffic.
            winger_flank_bonus = 0.0
            if tm.position in ("LW", "RW") and position_engine is not None:
                winger_profile = position_engine.winger_registry.get(tm.name)
                if winger_profile is not None:
                    danger = winger_profile.danger_zone_score(tx, ty, attacks_right)
                    # Checkpoint 24 — do NOT feed the corner-camping winger:
                    # the feed loop (bonus → receives at the goal line →
                    # box-bound disposal stamped as a cross) is what kept
                    # winger cross counts at 20-30/match. The cutback
                    # station is reachable; the goal line is not.
                    goal_line = 88.0 if attacks_right else 17.0
                    cutback_station = (tx > goal_line) if attacks_right else (tx < goal_line)
                    if cutback_station:
                        danger = 0.0
                    winger_flank_bonus = danger * W["w_winger_flank"]

            # Checkpoint 6.2 — midfield geometric coverage: reward midfielders
            # (CDM/CM/CAM) who occupy half-spaces, modelling Enzo/Rice/Pedri
            # style space occupation. A midfielder in a half-space is a more
            # valuable receiver than one stuck in central traffic.
            midfield_coverage_bonus = 0.0
            if tm.position in ("CDM", "CM", "CAM"):
                if ty < 22.0 or ty > 46.0:
                    midfield_coverage_bonus += W["w_mid_halfspace"]
                between_ball_and_goal = (
                    (x < tx < gx) if attacks_right else (gx < tx < x)
                )
                if between_ball_and_goal:
                    midfield_coverage_bonus += W["w_mid_ahead"]
                width_factor = max(0.0, (abs(ty - 34.0) - 8.0) / 18.0)
                midfield_coverage_bonus += width_factor * W["w_mid_width"]

            # Checkpoint 18.1 — false nine triangle overload (Barcelona-style).
            # When a midfielder passes to a deep striker, it creates a numerical
            # overload in midfield — the classic false nine pattern. Only active
            # when the team profile explicitly opts in via uses_false_nine.
            false_nine_bonus = 0.0
            if getattr(team_profile, "uses_false_nine", False):
                if carrier.position in ("CM", "CAM", "CDM") and tm.position in ("ST", "CF"):
                    target_state = position_engine.states.get(tm.name) if position_engine is not None else None
                    if target_state is not None:
                        if attacks_right:
                            is_deep = target_state.current_x < 52.5
                            depth_ratio = max(0.0, min(1.0, (52.5 - target_state.current_x) / 25.0))
                        else:
                            is_deep = target_state.current_x > 52.5
                            depth_ratio = max(0.0, min(1.0, (target_state.current_x - 52.5) / 25.0))
                        if is_deep:
                            false_nine_bonus = depth_ratio * W["w_false_nine"]
            # Checkpoint 20 — ball-centric elliptical weighting: the receive
            # pool is an anisotropic ellipse anchored just ahead of the ball
            # along the axis of play. A runner 25m upfield is a live option;
            # a player 25m out to the side is not. Composed on the option's
            # value with a floor so deliberate lateral/backward recycle and
            # half-space support options keep a real chance (a team must be
            # able to go backwards under the press).
            ellipse = position_engine.ball_centric_weight(tm.name, x, y)

            # VERTICALITY RE-BALANCE (see strategic_value): the option value
            # used to be dominated by forward progression (0.45·progress +
            # 0.20·depth), which pushed nearly every touch at the deepest
            # receiver. Progress weight is cut to 0.30 and the unmarked /
            # support term (freedom) raised to 0.45 so the ball circulates
            # more before trying the killer ball — still progressive, just
            # not direct-on-touch.
            _core = (W["w_progress"] * progress
                     + W["w_freedom"] * freedom
                     + W["w_depth"] * depth
                     + same_flank_bonus + winger_flank_bonus
                     + midfield_coverage_bonus + false_nine_bonus
                     + wide_push_bonus + motion_show_bonus)
            value = lane * _core
            # ── THE CROSS OPTION (2026-12-04) ────────────────────────
            # A wide carrier in the attacking half aiming INTO the box is
            # delivering a cross, and a cross is lofted: the ground `lane`
            # (0 as soon as any defender is within 1.2 m of the segment)
            # cannot judge it. Measured: 0 of 103 wide-final-third decisions
            # offered a box target, and every one that was offered carried
            # lane 0.0 -- so the option was valued at zero before the
            # Checkpoint-24 suppression even applied. Value it on the
            # DELIVERY lane instead, and skip the suppression that exists to
            # stop a NON-cross box pass being stamped as a cross.
            cross_opt = (
                W["w_cross_option"] > 0.0
                and _cross_delivery(x, y, tx, ty, attacks_right)
            )
            if cross_opt:
                _lane_used = _delivery_lane(x, y, defenders, position_engine)
                value = _lane_used * (_core + W["w_cross_option"])
            else:
                _lane_used = lane
            # ── FORWARD DELIVERY LANE (2026-12-20, OFF by default) ──
            # Price a FAR forward option on the delivery lane, like a cross:
            # a runner 15 m+ ahead is reached by a lofted/driven ball over the
            # line, and the ground corridor zeroes the option as soon as any
            # defender stands on the segment. Only the man who can charge the
            # kick down blocks a delivery. Identity when disarmed.
            if FWD_DELIVERY and not cross_opt:
                _lead = (tx - x) if attacks_right else (x - tx)
                _FWD_DELIVERY_PROBE["options"] += 1
                if _lead > FWD_DELIVERY_MIN_M:
                    _fwd_lane = _delivery_lane(x, y, defenders, position_engine)
                    if _fwd_lane > _lane_used:
                        _FWD_DELIVERY_PROBE["armed"] += 1
                        _FWD_DELIVERY_PROBE["lane_gain_x1000"] += int(
                            (_fwd_lane - _lane_used) * _core * 1000)
                        _lane_used = _fwd_lane
                        value = _fwd_lane * _core
            # ── CREATOR-HUB EXPERIMENT (env-gated, OFF by default) ──
            # Applied only to a receiver already in the ATTACKING THIRD, so
            # build-up circulation and recycling stay byte-identical when the
            # flag is off. This is the matrix's job (it owns the noun: who
            # receives), not the brain's — the brain still owns the verb.
            _CREATOR_PROBE["options"] += 1
            creator_bonus = 0.0
            if W["w_creator"] > 0.0 and _attacking_third(tx, attacks_right):
                _cw = _creator_weight(tm)
                creator_bonus = W["w_creator"] * _cw
                _CREATOR_PROBE["biased_options"] += 1
                _CREATOR_PROBE["weight_sum"] += _cw
                _CREATOR_PROBE["weight_max"] = max(_CREATOR_PROBE["weight_max"], _cw)
            value += _lane_used * creator_bonus
            # ── BUILD-UP ROLE / DEPTH TAPER & CB-CDM CIRCULATION (2026-12-25) ──
            # 1. In build-up (ball_nx < 68), a non-false-nine striker should not
            #    act as a deep wall-pass hub, nor bounce endlessly with a 2nd ST.
            # 2. CBs find each other (CB<->CB), their CDM/CM/FBs, and act as
            #    real reset outlets for midfielders/fullbacks (like Dias/Rodri).
            _ball_nx = x if attacks_right else (105.0 - x)
            _t_nx = tx if attacks_right else (105.0 - tx)
            _cpos = getattr(carrier, "position", "")
            _tpos = getattr(tm, "position", "")
            if _ball_nx < 68.0:
                if (_tpos in ("ST", "CF")
                        and not getattr(team_profile, "uses_false_nine", False)):
                    if _t_nx < 66.0:
                        value *= 0.25
                    elif _ball_nx < 62.0:
                        value *= 0.45
                if (_cpos in ("ST", "CF") and _tpos in ("ST", "CF")
                        and _ball_nx < 84.0):
                    value *= 0.45
            if _ball_nx < 64.0:
                if _cpos == "CB" and _tpos == "CB":
                    value += _lane_used * 0.28
                elif _cpos == "CB" and _tpos in ("CDM", "CM", "LB", "RB"):
                    value += _lane_used * 0.16
                elif _cpos in ("GK", "CDM", "CM", "LB", "RB") and _tpos == "CB":
                    value += _lane_used * 0.24
                elif _cpos in ("GK", "CB", "LB", "RB", "CM") and _tpos in ("CDM", "CM"):
                    value += _lane_used * 0.16
            elif _ball_nx < 74.0 and _cpos in ("CAM", "CM", "LW", "RW", "LB", "RB"):
                if _tpos in ("CB", "CDM"):
                    value += _lane_used * 0.16
            # Checkpoint 24 — a WIDE carrier playing INTO the box is the
            # cross mechanism's job; the generic pass path must stop aiming
            # there or every disposal gets stamped (and counted) as a cross.
            flank_carrier = (
                (carrier.position in ("LW", "LB") and y < 24)
                or (carrier.position in ("RW", "RB") and y > 44)
            )
            if flank_carrier and not cross_opt:
                box_line = 88.0 if attacks_right else 17.0
                in_box = (tx > box_line) if attacks_right else (tx < box_line)
                if in_box:
                    value *= W["w_flank_box_suppress"]
            _ellipse_floor = (
                0.85 if (_ball_nx < 74.0 and _tpos in ("CB", "CDM"))
                else ELLIPSE_COMPOSE_FLOOR
            )
            value *= (_ellipse_floor + (1.0 - _ellipse_floor) * ellipse)
            _clarity_fn = getattr(position_engine, "clarity_for", None)
            if callable(_clarity_fn):
                _clarity = max(0.25, min(1.0, float(_clarity_fn(tm.name))))
                value *= (0.45 + 0.55 * _clarity)

            # ── THE SWITCH OPTION (2026-12-10) ──────────────────────────
            # A deep distributor facing a far-side target is not making a
            # blocked GROUND pass — the ball is lofted over the block. Value
            # it on the delivery lane and lift the ball-centric ellipse floor
            # so the deliberate far-side receiver is not erased for being
            # "far from the ball". Only genuine long-lateral candidates that
            # advance the ball qualify; everything else keeps its value.
            is_switch_opt = (
                W["w_switch_option"] > 0.0
                and getattr(carrier, "position", "") in SWITCH_CARRIER_POSITIONS
                and dist >= SWITCH_MIN_DIST
                and dist <= SWITCH_MAX_DIST
                and abs(ty - y) >= SWITCH_MIN_LATERAL
                and progress >= 0.40
            )
            if is_switch_opt:
                _switch_lane = max(
                    lane,
                    0.65 * _delivery_lane(x, y, defenders, position_engine),
                )
                _switch_ellipse = max(
                    SWITCH_ELLIPSE_FLOOR,
                    ELLIPSE_COMPOSE_FLOOR + (1.0 - ELLIPSE_COMPOSE_FLOOR) * ellipse,
                )
                value = _switch_lane * (
                    _core + W["w_switch_option"]) * _switch_ellipse

            opts.append(_Option(
                target=tm, lane=lane, progress=progress, freedom=freedom,
                depth=depth, value=value, dist=dist,
                zone=network_zone(dist),
                is_switch=is_switch_opt,
            ))
        return opts

    @staticmethod
    def _keeper_release_option(
        carrier, teammates, defenders,
        x: float, y: float, position_engine, attacks_right: bool,
    ) -> Optional[_Option]:
        """
        The press-escape release valve to the unmarked goalkeeper.

        Modern build-up (Guardiola/Arteta) treats the keeper as an unmarked
        eleventh outfield player — a permanent numerical overload against the
        press. The GK is deliberately excluded from `_build_options` (so it
        never competes as a routine receiver), and is surfaced HERE only as a
        deliberate safety valve for when the carrier is bottled up.

        The back-pass is the single safest outlet when forward corridors are
        shut: it resets the attack, drags the pressing front forward (and away
        from the CB/CDM build-up lanes), and buys the back line time to slide
        into space. Only offered when the corridor to the keeper is actually
        open — a keeper with a defender on his release line isn't an outlet.
        """
        gk = next(
            (tm for tm in (teammates or [])
             if getattr(tm, "position", None) == "GK"),
            None,
        )
        if gk is None:
            return None
        gx, gy = position_engine.get_position(gk.name)
        # Reachability gate: the release is only a safe reset when the keeper
        # is genuinely close. A keeper 60m+ away (carrier deep in the opponent
        # third) is NOT an outlet — force the carrier to resolve the touch
        # with his outfield options instead of dumping a doomed 80m lob back.
        if math.hypot(gx - x, gy - y) > GK_RELEASE_MAX_DIST:
            return None
        # Release-corridor check. The generic lane_clearance() would treat the
        # presser ON the carrier (t≈0) as blocking every lane out of the
        # carrier — including the 22m back-pass to an UNMARKED keeper behind
        # the ball — which made the intense-pressure release valve dead code
        # in exactly the scenario it exists for. A man screening the keeper
        # (between the ball and the keeper) still blocks; a man pressing the
        # carrier does not.
        lane = AttackingMatrix._release_lane_clearance(
            x, y, gx, gy, defenders, position_engine)
        if lane < 0.5:
            return None
        return _Option(
            target=gk, lane=lane, progress=0.0, freedom=1.0,
            depth=0.0, value=0.5 + 0.4 * lane,
            dist=math.hypot(gx - x, gy - y), zone="close",
        )

    @classmethod
    def decide(
        cls,
        carrier,
        teammates,
        defenders,
        x: float,
        y: float,
        position_engine=None,
        attacks_right: bool = True,
        scenario: Optional[str] = None,
        team_profile=None,
        under_pressure: bool = False,
        dna=None,
        danger_level: float = 0.0,
        block_shape=None,
    ) -> AttackingDecision:
        """
        Resolve the carrier's action for this touch.

        Returns an AttackingDecision. With no position engine, returns a
        fallback RECYCLE_PASS (target None) so existing selection logic runs
        unchanged.

        Checkpoint 17 — GK/defender threat awareness: the attacking matrix
        now reads the same danger level defenders use. Under HIGH/CRITICAL
        danger the shoot threshold is raised because a defence that is
        already organised and under pressure is harder to break down — a
        marginal shot now recycles instead of forcing a low-percentage
        attempt that inflates scorelines.

        Checkpoint 29 — block_shape (the opponent's live BlockShape) is the
        MACRO layer over the micro lane_clearance: option values are
        reshaped by how each candidate pass navigates the whole defensive
        shape (around = bonus, through = penalty), so the matrix's chosen
        target respects the orbital passing pattern.
        """
        if position_engine is None:
            return AttackingDecision(
                action="RECYCLE_PASS", scenario=scenario or "balanced",
                reason="no_position_engine", fallback=True,
                x=x, y=y,
            )

        if scenario is None:
            scenario = scenario_for(team_profile) if team_profile is not None else "balanced"

        dna = dna if dna is not None else getattr(carrier, "dna", None)
        shot = shot_score(x, y, defenders, position_engine,
                          attacks_right=attacks_right, dna=dna)
        threshold = shot_threshold(dna, scenario)

        # Threat-aware threshold: under HIGH/CRITICAL danger the defence is
        # organised and compact, so marginal shots should recycle.
        if danger_level >= 75.0:
            threshold += 0.10
        elif danger_level >= 55.0:
            threshold += 0.05
        threshold = min(0.85, threshold)
        gx = _goal_x(attacks_right)
        dist_to_goal = math.hypot(x - gx, y - GOAL_CENTER_Y)

        opts = cls._build_options(
            carrier, teammates, defenders, x, y, position_engine, attacks_right,
            team_profile=team_profile,
        )
        if block_shape is not None and position_engine is not None:
            cls._apply_block_navigation(
                opts, carrier, x, y, position_engine, attacks_right, block_shape,
            )
        close_opts = [o for o in opts if o.zone == "close"]
        far_opts = [o for o in opts if o.zone == "far"]

        close_val = max((o.value for o in close_opts), default=0.0)
        close_prog = max((o.progress for o in close_opts), default=0.0)
        far_val = max((o.value for o in far_opts), default=0.0)
        far_lane = max((o.lane for o in far_opts), default=0.0)
        best_far = max(far_opts, key=lambda o: o.value) if far_opts else None
        best_close = max(close_opts, key=lambda o: o.value) if close_opts else None

        # 2026-12-11 — the forward rules used to TEST one criterion and then
        # SELECT by value, so `counter_through_ball` / `clean_build_up` /
        # `progressive_pass` could pick a lateral or BACKWARD receiver (the
        # unmarked man behind the ball wins on `freedom`). Each rule now
        # selects from the set that satisfies its own trigger.
        _fwd_far = [o for o in far_opts
                    if o.progress >= FORWARD_RULE_MIN_PROGRESS]
        _fwd_close = [o for o in close_opts
                      if o.progress >= FORWARD_RULE_MIN_PROGRESS]
        best_far_fwd = max(_fwd_far, key=lambda o: o.value) if _fwd_far else None
        best_close_fwd = (max(_fwd_close, key=lambda o: o.value)
                          if _fwd_close else None)

        # Pressure / forward-corridor state for the GK back-pass release valve.
        # `intense_pressure` — a defender sits within PRESSURE_DIST (1.5m) of the
        # carrier (the spatial "man on" state), OR the chain already flagged the
        # touch as pressured. `forward_open` — at least one corridor genuinely
        # advances the ball: a clean through/counter lane or a clear progressive
        # close receiver. When intense pressure coincides with NO forward lane,
        # the unmarked keeper is the highest-value, safest outlet.
        intense_pressure = under_pressure
        _nd = nearest_defender_dist(x, y, defenders, position_engine)
        if _nd is not None:
            intense_pressure = intense_pressure or (_nd < PRESSURE_DIST)
        # A corridor is only "forward open" when its LANE is actually clear —
        # a progressive receiver smothered by a goalside defender (lane 0.0)
        # is not an option. Without this gate, a lane-blocked close option's
        # high progress kept the GK press-escape (rule 7) from ever firing.
        best_close_lane = best_close.lane if best_close is not None else 0.0
        forward_open = (far_lane >= 0.55) or (
            close_prog >= 0.60 and best_close_lane >= 0.40
        )

        def _pass(option: Optional[_Option], action: str, reason: str) -> AttackingDecision:
            if option is None:
                return AttackingDecision(
                    action="RECYCLE_PASS", scenario=scenario, reason=reason,
                    fallback=False, x=x, y=y, shot_score=shot,
                )
            tx, ty = position_engine.get_position(option.target.name)
            return AttackingDecision(
                action=action, target=option.target,
                target_x=tx, target_y=ty,
                shot_score=shot, scenario=scenario, reason=reason,
                fallback=False, x=x, y=y,
                # The matrix's own scoring of every candidate it weighed,
                # so a higher layer can ask "is the policy's option within
                # a margin of the one I chose?" without re-running `decide`.
                value=float(option.value),
                scores={o.target.name: float(o.value) for o in opts},
            )

        def _shoot(reason: str) -> AttackingDecision:
            return AttackingDecision(
                action="SHOOT", shot_score=shot, scenario=scenario,
                reason=reason, fallback=False, x=x, y=y,
            )

        # 1. ELITE SHOT — close range, high viability, no clearly better pass.
        # 2026-12-11: under MID_VERTICALITY only a FORWARD far option can veto
        # an elite shot; consulting all-far `far_val` allowed an unmarked CB
        # 50m behind the carrier to suppress a clear strike inside 20m.
        if MID_VERTICALITY:
            _pass_beats_shot = (
                best_far_fwd is not None
                and best_far_fwd.lane >= 0.55
                and best_far_fwd.value >= shot
            )
        else:
            _pass_beats_shot = (far_lane >= 0.55 and far_val >= shot)
        if (dist_to_goal < 20.0 and shot >= max(0.50, threshold)
                and not _pass_beats_shot):
            return _shoot("elite_shot")

        # 2. COUNTER CHANCE — a clean far option into space.
        # VERTICALITY RE-BALANCE: the far-option threshold follows the new
        # option-value scale (progress weight 0.45→0.30 lower every far
        # value), so the counter trigger is eased 0.50→0.42 — a counter's
        # verticality is correct football and must survive the softening.
        # 2026-12-11: select a FORWARD far option AND gate the trigger on that
        # option's own lane/value. The old code tested the max lane/value over
        # ALL far options — which could belong to the unmarked centre-back
        # 60-90m BEHIND the ball — then passed to `best_far` by value, i.e.
        # usually that same backward centre-back, stamped
        # `counter_through_ball`.
        if scenario == "counter" and not under_pressure:
            if MID_VERTICALITY:
                counter_target = best_far_fwd
                counter_ok = (counter_target is not None
                              and counter_target.lane >= 0.55
                              and counter_target.value >= 0.42)
            else:
                counter_target = best_far
                counter_ok = far_lane >= 0.55 and far_val >= 0.42
            if counter_ok:
                return _pass(counter_target, "KEY_PASS", "counter_through_ball")

        # 3. LOW-BLOCK PANIC — parked-bus sides still have a go from range.
        if scenario == "low_block" and dist_to_goal < 35.0 and shot >= 0.42:
            return _shoot("low_block_panic_shot")

        # 4. CLEAN BUILD-UP — possession sides progress through a clean far lane.
        if scenario == "build_up":
            if MID_VERTICALITY:
                build_target = best_far_fwd
                build_ok = (build_target is not None
                            and build_target.lane >= 0.70
                            and build_target.value >= 0.55)
            else:
                build_target = best_far
                build_ok = far_lane >= 0.70 and far_val >= 0.55
            if build_ok:
                return _pass(build_target, "PROGRESSIVE_PASS", "clean_build_up")

        # 5. PROGRESSIVE — a genuinely forward close option.
        # 2026-12-11: `close_prog` is the best progress among close options;
        # `best_close` is the best VALUE among them. Selecting the latter let
        # a lateral 6m ball be stamped `progressive_pass`. Select the forward
        # close option the trigger actually tested, and gate on ITS value.
        if MID_VERTICALITY:
            prog_close_target = best_close_fwd
            prog_ok = (prog_close_target is not None
                       and prog_close_target.value >= 0.40)
        else:
            prog_close_target = best_close
            prog_ok = close_val >= 0.40 and close_prog >= 0.60
        if prog_ok:
            return _pass(prog_close_target, "PROGRESSIVE_PASS",
                         "progressive_pass")

        # 5b. SWITCH OF PLAY — a deep distributor with a genuine far-side
        # delivery. Rule 8 below structurally prefers ANY close option over
        # ANY far one (`best_close if best_close is not None`), so a well
        # valued switch could never be selected; this rule lets a clean,
        # long-lateral ball beat a short square one. Bounded by a value floor
        # and a margin over the best close option so it is a decision, not a
        # default.
        best_switch = max(
            (o for o in far_opts if getattr(o, "is_switch", False)),
            key=lambda o: o.value, default=None,
        )
        if (best_switch is not None
                and best_switch.value >= SWITCH_CHOOSE_MIN
                and best_switch.value > close_val * SWITCH_CHOOSE_MARGIN):
            return _pass(best_switch, "PROGRESSIVE_PASS", "switch_of_play")

        # 6. PRESSED PANIC — pressured low-block carrier lets fly from range.
        if under_pressure and scenario == "low_block" and dist_to_goal < 45.0:
            return _shoot("pressed_panic_shot")

        # 7. BACK-PASS RELEASE VALVE — press escape to the goalkeeper.
        # A carrier is "under intense pressure" when a defender sits within
        # PRESSURE_DIST (1.5m). Combined with every forward corridor blocked
        # (no clean progressive/through lane, no viable shot window), the
        # unmarked keeper becomes the highest-value, safest outlet on the
        # pitch instead of forcing an errant forward pass. This is exactly
        # the modern CB/CDM/LB "reset to the keeper" trigger: it lifts the
        # keeper's participation to a real outfield sweep-keeper's level.
        if intense_pressure and not forward_open:
            gk_opt = cls._keeper_release_option(
                carrier, teammates, defenders, x, y, position_engine, attacks_right,
            )
            if gk_opt is not None:
                return _pass(gk_opt, "RECYCLE_PASS", "back_to_keeper_under_pressure")

        # 7b. LINE-BREAK DELIVERY — the ball over the line into the final
        # third (2026-12-20).  Rules 1-7 have declined the ball: there is no
        # shot, counter, clean build-up pass, progressive close pass, switch
        # or press-escape worth taking.  Rule 8 would then play the best
        # close option (often backward) because a far receiver is measured on
        # the GROUND lane, which a defender on the segment zeroes.  A ball
        # lofted over the line to a free final-third receiver is how a
        # possession side breaks that line: priced on the DELIVERY lane (only
        # a man close enough to charge the kick down blocks it), requiring a
        # real lead over the carrier, real separation from the nearest
        # defender, and selection by delivery quality x forwardness.
        if LINE_BREAK and far_opts:
            _carrier_ax = x if attacks_right else 105.0 - x
            _lb_best = None
            _lb_score = 0.0
            for _o in far_opts:
                _tx, _ty = position_engine.get_position(_o.target.name)
                _tax = _tx if attacks_right else 105.0 - _tx
                if _tax < LINE_BREAK_MIN_X:
                    continue
                if _tax - _carrier_ax < LINE_BREAK_MIN_LEAD:
                    continue
                if _o.freedom < LINE_BREAK_MIN_FREEDOM:
                    continue
                _dl = _delivery_lane(x, y, defenders, position_engine)
                if _dl < LINE_BREAK_MIN_DELIVERY:
                    continue
                _LINE_BREAK_PROBE["candidates"] += 1
                _sc = _dl * (0.5 + 0.5 * _o.progress) * (0.5 + 0.5 * _o.freedom)
                if _sc > _lb_score:
                    _lb_score = _sc
                    _lb_best = _o
            if _lb_best is not None:
                _LINE_BREAK_PROBE["fired"] += 1
                if getattr(_lb_best.target, "position", "") in ("ST", "CF"):
                    _LINE_BREAK_PROBE["st"] += 1
                return _pass(_lb_best, "PROGRESSIVE_PASS", "line_break_delivery")

        # 8. RECYCLE — keep the ball through the best available option.
        target_opt = best_close if best_close is not None else best_far
        # 2026-12-10 — FORWARD-OPTION OVERRIDE. Rule 8 above prefers ANY close
        # option over ANY far one, which is the middle-third short-ball trap:
        # a square 6m ball always beats a clean 20m ball into the half-space.
        # Let a clean, materially more progressive far option win (see the
        # FORWARD_OVERRIDE_* block near CLOSE_NETWORK_M for the measurements).
        if (FORWARD_OVERRIDE_ON
                and best_close is not None and best_far_fwd is not None
                and best_far_fwd.lane >= FORWARD_OVERRIDE_LANE
                and (best_far_fwd.progress - best_close.progress)
                >= FORWARD_OVERRIDE_PROGRESS
                and best_far_fwd.value >= best_close.value * FORWARD_OVERRIDE_MARGIN):
            return _pass(best_far_fwd, "PROGRESSIVE_PASS",
                         "forward_option_over_close")
        if target_opt is None:
            gk_opt = cls._keeper_release_option(
                carrier, teammates, defenders, x, y, position_engine, attacks_right,
            )
            if gk_opt is not None:
                return _pass(gk_opt, "RECYCLE_PASS", "back_to_keeper_recycle")
        return _pass(target_opt, "RECYCLE_PASS", "no_clear_option")

    @staticmethod
    def _apply_block_navigation(
        opts: List["_Option"],
        carrier,
        x: float,
        y: float,
        position_engine,
        attacks_right: bool,
        block_shape,
    ) -> None:
        """
        Checkpoint 29 — reshape option values by how each candidate pass
        navigates the opponent's BLOCK (macro layer over micro lane checks).

        lane_clearance asks "is THIS corridor open right NOW?"; the block
        engine asks "does this pass go AROUND their shape or THROUGH it?".
        Against a compact mid-block the orbital pattern (Modric/Tanaka)
        emerges because through-the-heart options lose value while
        half-space/wide/recycle options gain it, scaled by the carrier's
        vision and composure. Broken/spread shapes self-gate to 1.0 inside
        the engine, so transition moments play unchanged.
        """
        _pmt = getattr(getattr(carrier, "dna", None), "mental", None)
        _vision = float(getattr(_pmt, "vision", 60.0)) if _pmt else 60.0
        _composure = float(getattr(_pmt, "composure", 50.0)) if _pmt else 50.0
        # High composure → patient → prefers safe orbital routes
        _risk_tol = max(0.10, min(0.90, 1.0 - _composure / 100.0))

        for opt in opts:
            tx, ty = position_engine.get_position(opt.target.name)
            orbital = BlockNavigationEngine.pass_orbital_score(
                (x, y), (tx, ty), block_shape,
                passer_vision=_vision,
                passer_risk_tolerance=_risk_tol,
                passer_position=getattr(carrier, "position", ""),
                is_progressive=(tx > x + 8 if attacks_right else tx < x - 8),
            )
            channel = BlockNavigationEngine.channel_bonus((tx, ty), block_shape)
            recycle = BlockNavigationEngine.recycle_tendency_score(
                carrier, opt.target, block_shape, receiver_pos=(tx, ty),
            )
            opt.value *= orbital * channel * recycle
