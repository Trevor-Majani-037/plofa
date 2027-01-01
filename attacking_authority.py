"""OFFENSIVE PLAYER AUTHORITY: own eyes -> own read -> own decision (2027-01-01).

The mirror of ``defensive_authority``.  A carrier decides from what HE
perceived and from his own football attributes, not from a structure that
hands him the best option:

    own eyes (onball_vision: seen/remembered team-mates; seen/remembered
              opponents only, never true positions of men he cannot know)
        -> own read (lane quality, receiver openness, progress, distance)
        -> own football brain (intent from the neural brain + DNA passing /
                              vision / decisions / composure / tendencies)
        -> own decision (score options from HIS read, sample with HIS
                        decision sharpness; assess his own shot chance)
        -> engine resolves physics / laws.

No matrix receiver, no matrix shot trigger/veto, no wide-combo role override,
no true-coordinate lane clearance: an unseen defender does not change the
read, and two players in the same moment can choose different balls because
they see and value them differently.

Flags (both default OFF for paired A/B work; read lazily)
---------------------------------------------------------
``PLOFA_ATTACK_AUTHORITY``
    Carrier-owned passing + shooting.  The attacking matrix is not consulted
    to name a receiver or trigger/veto a shot; phase directives become advice
    (telemetry) only; the brain's SHOOT intent is vetted by the player's own
    shot assessment.  OFF restores the legacy engine byte-for-byte.
``PLOFA_SHOT_SELECTION_V2``
    Shot-only lever: even on the legacy path, the shooter's take decision is
    his own assessment (perceived chance quality + finishing / long-shots /
    composure / decisions) rather than the fixed matrix-score threshold.
"""
from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Pitch / goal geometry (same physical dimensions the engine uses).
PITCH_X = 105.0
PITCH_Y = 68.0
GOAL_CENTER_Y = 34.0
POST_OFFSET_Y = 3.66
_REFERENCE_ANGLE = 2.0 * math.atan2(POST_OFFSET_Y, 11.0)


def _flag_on(name: str, default: str = "0") -> bool:
    return str(os.environ.get(name, default)).strip().lower() in (
        "1", "true", "yes", "on")


def attack_authority_enabled() -> bool:
    """PLOFA_ATTACK_AUTHORITY (default ON; =0 restores the legacy path)."""
    return _flag_on("PLOFA_ATTACK_AUTHORITY", "1")


def shot_selection_v2_enabled() -> bool:
    """PLOFA_SHOT_SELECTION_V2 (default ON; =0 restores the legacy path)."""
    return _flag_on("PLOFA_SHOT_SELECTION_V2", "1")


# ─────────────────────────────────────────────
# Probe counters (diagnostics, never gameplay)
# ─────────────────────────────────────────────

_PROBE: Dict[str, Any] = {
    "reads": 0,
    "read_none": 0,
    "options": 0,
    "choices": 0,
    "shot_assessments": 0,
    "shot_takes": 0,
    "errors": 0,
    "chosen": {},
    "intents": {},
}


def reset_probe() -> None:
    for k in ("reads", "read_none", "options", "choices",
              "shot_assessments", "shot_takes", "errors"):
        _PROBE[k] = 0
    _PROBE["chosen"] = {}
    _PROBE["intents"] = {}


def note_shot_taken() -> None:
    _PROBE["shot_takes"] += 1


def note_error() -> None:
    _PROBE["errors"] += 1


def probe_snapshot() -> Dict[str, Any]:
    return {
        "reads": _PROBE["reads"],
        "read_none": _PROBE["read_none"],
        "options": _PROBE["options"],
        "choices": _PROBE["choices"],
        "shot_assessments": _PROBE["shot_assessments"],
        "shot_takes": _PROBE["shot_takes"],
        "errors": _PROBE["errors"],
        "chosen": dict(_PROBE["chosen"]),
        "intents": dict(_PROBE["intents"]),
    }


# ─────────────────────────────────────────────
# Small helpers
# ─────────────────────────────────────────────

def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(v)))


def _dna_attr(player: Any, group: str, attr: str, default: float = 50.0) -> float:
    dna = getattr(player, "dna", None)
    grp = getattr(dna, group, None)
    if grp is None:
        return float(default)
    v = getattr(grp, attr, default)
    try:
        return float(v)
    except Exception:
        return float(default)


def _tend(player: Any, name: str, default: float = 0.0) -> float:
    dna = getattr(player, "dna", None)
    ten = getattr(dna, "tendencies", None)
    if ten is None:
        return float(default)
    v = getattr(ten, name, default)
    try:
        return float(v)
    except Exception:
        return float(default)


def _attack_x(x: float, attacks_right: bool) -> float:
    return x if attacks_right else (PITCH_X - x)


def _world_x(ax: float, attacks_right: bool) -> float:
    return ax if attacks_right else (PITCH_X - ax)


def _goal_x(attacks_right: bool) -> float:
    return PITCH_X if attacks_right else 0.0


def _seg_dist(px: float, py: float, ax: float, ay: float,
              bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    vv = vx * vx + vy * vy
    if vv <= 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / vv))
    qx = ax + t * vx
    qy = ay + t * vy
    return math.hypot(px - qx, py - qy)


def _motion_of(position_pe: Any, name: str) -> Tuple[float, float, float]:
    """Perceived motion cue (vx, vy, confidence) for a known actor.

    Comes from the observer's own sighting history
    (``onball_vision._OnballPerceivedPitch.motion_cue``), never the engine's
    true velocity.  An engine without cues (or an unseen actor) is still.
    """
    if position_pe is None or not name:
        return (0.0, 0.0, 0.0)
    fn = getattr(position_pe, "motion_cue", None)
    if fn is None:
        return (0.0, 0.0, 0.0)
    try:
        v = fn(name)
        return (float(v[0]), float(v[1]), float(v[2]))
    except Exception:
        return (0.0, 0.0, 0.0)


def _clarity_of(position_pe: Any, name: str) -> float:
    """How crisp the carrier's read of this actor is (1.0 = clear sight)."""
    if position_pe is None or not name:
        return 1.0
    fn = getattr(position_pe, "clarity_for", None)
    if fn is None:
        return 1.0
    try:
        return _clamp(float(fn(name)))
    except Exception:
        return 1.0


def _pe_pos(pe: Any, name: str):
    if pe is None or not name:
        return None
    try:
        if hasattr(pe, "knows"):
            pos = pe.get_position(name, allow_unknown=False)
        else:
            pos = pe.get_position(name)
    except Exception:
        return None
    if not pos or len(pos) < 2:
        return None
    return float(pos[0]), float(pos[1])


def perceived_opponents(vision_meta: Optional[Dict[str, Any]],
                        def_players: Optional[Sequence[Any]],
                        position_pe: Any) -> List[Tuple[str, float, float, str]]:
    """Return ONLY the opponents the carrier knows (seen or remembered).

    ``vision_meta['known_opponents']`` is built by ``onball_vision`` from the
    carrier's own cone/range and short working memory.  Opponents outside that
    set are deliberately excluded: the player cannot read a lane around a man
    he does not know is there.  If the vision layer is disabled (no meta key),
    fall back to the true squad so the lever still runs standalone in tests.
    """
    if position_pe is None:
        return []
    if isinstance(vision_meta, dict) and "known_opponents" in vision_meta:
        src = list(vision_meta.get("known_opponents") or [])
    else:
        src = list(def_players or [])
    out: List[Tuple[str, float, float, str]] = []
    for op in src:
        name = getattr(op, "name", "")
        if not name:
            continue
        pos = _pe_pos(position_pe, name)
        if pos is None:
            continue
        ox, oy = pos
        out.append((name, float(ox), float(oy), str(getattr(op, "position", ""))))
    return out


# ─────────────────────────────────────────────
# Passing read
# ─────────────────────────────────────────────

@dataclass
class PassOption:
    """One team-mate as the carrier perceives and values him."""

    name: str
    position: str
    x: float
    y: float
    distance: float
    progress: float           # attack-frame metres ahead of the carrier
    lane: float               # 0..1 openness of the pass corridor (known opps)
    receiver_open: float      # 0..1 nearest known marker distance
    score: float = 0.0
    clarity: float = 1.0      # 1.0 = clear sight, lower = fuzzy memory
    lead: float = 0.0         # metres the runner will gain during the pass


@dataclass
class AttackRead:
    """What the carrier believes about his passing options right now."""

    player: str
    x: float
    y: float
    attacks_right: bool
    under_pressure: bool
    pressure_dist: float
    options: List[PassOption] = field(default_factory=list)
    known_opponents: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)


def build_attack_read(player: Any, x: float, y: float,
                      teammates: Sequence[Any],
                      known_opps: Sequence[Tuple[str, float, float, str]],
                      position_pe: Any,
                      attacks_right: bool = True,
                      under_pressure: bool = False,
                      minute: float = 0.0) -> AttackRead:
    """Build the carrier's own read from perceived positions only."""
    pname = getattr(player, "name", "")
    ppos = str(getattr(player, "position", ""))
    sign = 1.0 if attacks_right else -1.0
    opp_xy = [(ox, oy) for (_n, ox, oy, _p) in (known_opps or ())]
    # Motion cues for the known opponents (perceived only; zero if unseen).
    opp_motion = []
    for (_n, _ox, _oy, _p) in (known_opps or ()):
        ovx, ovy, oconf = _motion_of(position_pe, _n)
        opp_motion.append((ovx, ovy, oconf))
    near_carrier = 99.0
    for idx, (ox, oy) in enumerate(opp_xy):
        ovx, ovy, oconf = opp_motion[idx]
        # Closing speed compresses the space the carrier feels: read the man
        # a fraction of a second ahead, not his frozen coordinate.
        px = ox + ovx * oconf * 0.25
        py = oy + ovy * oconf * 0.25
        d = math.hypot(px - x, py - y)
        if d < near_carrier:
            near_carrier = d

    options: List[PassOption] = []
    if position_pe is not None:
        for tm in teammates or ():
            tname = getattr(tm, "name", "")
            if not tname or tname == pname:
                continue
            tpos = _pe_pos(position_pe, tname)
            if tpos is None:
                continue
            tx, ty = tpos
            tx, ty = float(tx), float(ty)
            dist = math.hypot(tx - x, ty - y)
            if dist < 0.5:
                continue
            vx, vy, vconf = _motion_of(position_pe, tname)
            clarity = _clarity_of(position_pe, tname)
            # How long the ball takes to arrive (~15 m/s ground pass).
            t_arr = min(1.2, dist / 15.0)
            # A runner's motion cue: where he is heading while the ball
            # travels.  Confidence scales with how well the carrier reads him.
            lead = float(vx * sign) * t_arr * vconf
            # Lane: only against KNOWN opponents (never true unseen men),
            # projected forward by their perceived motion over the flight.
            if opp_xy:
                min_lane = 99.0
                for idx, (ox, oy) in enumerate(opp_xy):
                    ovx, ovy, oconf = opp_motion[idx]
                    px = ox + ovx * oconf * t_arr * 0.6
                    py = oy + ovy * oconf * t_arr * 0.6
                    dl = _seg_dist(px, py, x, y, tx, ty)
                    if dl < min_lane:
                        min_lane = dl
                lane = _clamp((min_lane - 0.8) / 3.0)
                min_mark = 99.0
                for idx, (ox, oy) in enumerate(opp_xy):
                    ovx, ovy, oconf = opp_motion[idx]
                    # How close the marker will be when the ball arrives.
                    px = ox + ovx * oconf * t_arr
                    py = oy + ovy * oconf * t_arr
                    dm = math.hypot(px - tx, py - ty)
                    if dm < min_mark:
                        min_mark = dm
                receiver_open = _clamp((min_mark - 1.2) / 5.0)
            else:
                lane = 1.0
                receiver_open = 1.0
            progress = (tx - x) * sign
            options.append(PassOption(
                name=tname,
                position=str(getattr(tm, "position", "")),
                x=tx, y=ty,
                distance=dist,
                progress=progress,
                lane=lane,
                receiver_open=receiver_open,
                clarity=clarity,
                lead=lead,
            ))
    _PROBE["reads"] += 1
    _PROBE["options"] += len(options)
    return AttackRead(
        player=pname, x=x, y=y,
        attacks_right=bool(attacks_right),
        under_pressure=bool(under_pressure),
        pressure_dist=near_carrier,
        options=options,
        known_opponents=len(opp_xy),
        meta={"position": ppos, "minute": float(minute or 0.0)},
    )


def _intent_value(intent: Any) -> str:
    val = getattr(intent, "value", intent) if intent is not None else ""
    return str(val or "").upper()


def score_pass_options(read: AttackRead, player: Any,
                       intent: Any = None) -> List[PassOption]:
    """Score each perceived option with the carrier's own attributes/read.

    Returns the same option objects with ``score`` set (order preserved).
    """
    intent_name = _intent_value(intent)
    short_p = _dna_attr(player, "passing", "short_passing")
    long_p = _dna_attr(player, "passing", "long_passing")
    through_p = _dna_attr(player, "passing", "through_balls")
    switch_p = _dna_attr(player, "passing", "switch_play")
    vision = _dna_attr(player, "mental", "vision")
    decisions = _dna_attr(player, "mental", "decisions")
    composure = _dna_attr(player, "mental", "composure")
    plays_safe = _clamp(_tend(player, "plays_safe", 0.5))
    plays_through = _clamp(_tend(player, "plays_through_ball", 0.1))
    switches = _clamp(_tend(player, "switches_play", 0.1))

    # Intent-derived weights: the brain says WHAT he wants to do; the player
    # still reads every option himself.  No intent gets a hard-coded target.
    w_prog, w_open, w_lane, w_comfort = 0.50, 0.55, 0.45, 0.20
    w_back, w_switch, w_through = 0.0, 0.0, 0.0
    if intent_name == "SAFE_PASS":
        w_prog *= 0.45
        w_open *= 1.45
        w_lane *= 1.30
        w_comfort *= 1.40
        w_back = 0.18 + 0.28 * plays_safe
    elif intent_name == "RECYCLE":
        w_prog *= 0.20
        w_open *= 1.45
        w_lane *= 1.35
        w_comfort *= 1.20
        w_back = 0.38 + 0.34 * plays_safe
    elif intent_name == "PROGRESSIVE_PASS":
        w_prog *= 1.45
        w_lane *= 1.15
        w_through = 0.10 + 0.22 * plays_through
    elif intent_name == "THROUGH_BALL":
        w_prog *= 1.85
        w_lane *= 1.25
        w_open *= 0.85
        w_through = 0.22 + 0.38 * plays_through
    elif intent_name == "SWITCH":
        w_prog *= 0.30
        w_switch = 0.40 + 0.70 * (switch_p / 100.0) + 0.35 * switches
    elif intent_name == "CROSS":
        w_prog *= 1.55
        w_open *= 1.05
        w_comfort *= 0.85
    elif intent_name in ("SHOOT", "CARRY", "DRIBBLE", "PROTECT_POSSESSION", ""):
        # A fallback pass when the brain did not ask for a pass: keep it
        # sensible with the same self-read (safe support).
        w_prog *= 0.65
        w_open *= 1.30
        w_lane *= 1.20
        w_back = 0.08 + 0.15 * plays_safe

    # Under pressure a cool head still sees the forward ball; a nervous one
    # leans on the safe outlet.
    if read.under_pressure:
        nerve = 0.5 * (composure / 100.0) + 0.5 * (decisions / 100.0)
        shift = 1.0 - nerve
        w_prog *= max(0.25, 1.0 - 0.45 * shift)
        w_back += 0.28 * shift
        w_open += 0.15 * shift
        w_lane += 0.10 * shift

    # A sharper reader weights the lane/openness he sees more accurately; a
    # poor reader over-trusts forward progress.
    read_quality = _clamp(0.40 + 0.60 * ((0.6 * vision + 0.4 * decisions) / 100.0))
    w_prog *= (1.15 - 0.30 * read_quality)
    w_lane *= (0.70 + 0.45 * read_quality)
    w_open *= (0.70 + 0.45 * read_quality)

    own_goal_x = 0.0 if read.attacks_right else PITCH_X
    for opt in read.options:
        # A runner's perceived motion adds/subtracts value: the ball can be
        # played into the space he is heading for, not only where he stands.
        eff_progress = opt.progress + 0.75 * opt.lead
        progress_val = _clamp((eff_progress + 6.0) / 34.0)
        back_val = _clamp((-eff_progress + 4.0) / 20.0)
        # A fuzzy memory of a man is not a crisp read: pull lane/openness
        # toward the neutral 0.5 in proportion to how unclear the sighting is.
        c = _clamp(opt.clarity)
        lane_read = opt.lane * c + 0.5 * (1.0 - c)
        open_read = opt.receiver_open * c + 0.5 * (1.0 - c)
        if opt.distance <= 18.0:
            dist_skill = short_p
        elif opt.distance >= 26.0:
            dist_skill = long_p
        else:
            t = (opt.distance - 18.0) / 8.0
            dist_skill = short_p * (1.0 - t) + long_p * t
        pass_range = 22.0 + 30.0 * (dist_skill / 100.0)
        comfort = _clamp(1.15 - opt.distance / (2.0 * pass_range))
        # Harder pass into traffic: a sharp passer backs it more than a poor
        # one (his comfort shrinks with a blocked lane for weak technicians).
        lane_val = lane_read * (0.55 + 0.45 * (_clamp(dist_skill / 100.0)
                                                if lane_read < 0.6 else 1.0))
        switch_val = 0.0
        if w_switch > 0.0:
            lateral = abs(opt.y - read.y)
            switch_val = _clamp((lateral - 10.0) / 25.0) * _clamp(opt.distance / 40.0)
        through_val = 0.0
        if w_through > 0.0 and eff_progress >= 4.0:
            through_val = _clamp(eff_progress / 30.0) * (0.55 + 0.45 * through_p / 100.0)
        # Preferred foot/role quality is already in the passing attributes.
        score = (w_prog * progress_val
                 + w_open * open_read
                 + w_lane * lane_val
                 + w_comfort * comfort
                 + w_back * back_val
                 + w_switch * switch_val
                 + w_through * through_val)
        # Playing out from the keeper: no cheap deep-square-for-progress bias;
        # the keeper's own long passing/vision decides what he backs.
        if str(getattr(player, "position", "")) == "GK":
            score += 0.25 * _clamp(opt.progress / 40.0) * (long_p / 100.0)
        opt.score = max(0.001, float(score))
    return list(read.options)


def choose_pass_target(read: AttackRead, player: Any,
                       intent: Any = None,
                       rng: Any = None,
                       minute: float = 0.0) -> Tuple[Optional[PassOption], Dict[str, Any]]:
    """Sample one perceived option by the carrier's own assessment.

    Decision sharpness (decisions + composure) sets the softmax temperature:
    a sharp, composed player commits firmly to his best read; a rattled or
    low-decisions player's choice is noisier.  No matrix score is consulted.
    """
    rng = rng or random
    opts = score_pass_options(read, player, intent)
    if not opts:
        _PROBE["read_none"] += 1
        return None, {
            "enabled": True,
            "chosen": None,
            "intent": _intent_value(intent),
            "options": [],
        }
    decisions = _dna_attr(player, "mental", "decisions")
    composure = _dna_attr(player, "mental", "composure")
    sharp = 0.5 * decisions + 0.5 * composure
    temp = _clamp(0.80 - 0.45 * (sharp / 100.0)
                  + (0.15 if read.under_pressure else 0.0), 0.15, 1.0)
    mx = max(o.score for o in opts)
    exps = [math.exp((o.score - mx) / temp) for o in opts]
    total = sum(exps) or 1.0
    probs = [e / total for e in exps]
    r = float(rng.random())
    acc = 0.0
    chosen = opts[-1]
    for opt, p in zip(opts, probs):
        acc += p
        if r <= acc:
            chosen = opt
            break
    intent_name = _intent_value(intent)
    _PROBE["choices"] += 1
    _PROBE["chosen"][chosen.name] = _PROBE["chosen"].get(chosen.name, 0) + 1
    _PROBE["intents"][intent_name or "NONE"] = (
        _PROBE["intents"].get(intent_name or "NONE", 0) + 1)
    meta = {
        "enabled": True,
        "intent": intent_name,
        "temperature": round(temp, 3),
        "known_opponents": read.known_opponents,
        "pressure_dist": round(read.pressure_dist, 2),
        "chosen": chosen.name,
        "chosen_score": round(chosen.score, 3),
        "options": [
            {
                "name": o.name,
                "score": round(o.score, 3),
                "prob": round(p, 3),
                "distance_m": round(o.distance, 1),
                "progress_m": round(o.progress, 1),
                "lane": round(o.lane, 2),
                "open": round(o.receiver_open, 2),
                "clarity": round(o.clarity, 2),
                "lead_m": round(o.lead, 2),
            }
            for o, p in zip(opts, probs)
        ],
    }
    return chosen, meta


# ─────────────────────────────────────────────
# Shooting read
# ─────────────────────────────────────────────

@dataclass
class ShotAssessment:
    quality: float         # 0..1+ perceived chance quality (situation)
    belief: float          # quality * self-belief multiplier
    take_prob: float       # 0..1 personal decision to back the shot
    distance: float
    nearest_opp: float
    meta: Dict[str, Any] = field(default_factory=dict)


def assess_shot(player: Any, x: float, y: float,
                attacks_right: bool,
                known_opps: Sequence[Tuple[str, float, float, str]],
                under_pressure: bool = False,
                minute: float = 0.0,
                position_pe: Any = None) -> ShotAssessment:
    """The shooter's own assessment of the chance he perceives.

    Reads ONLY the opponents he knows (seen or remembered): goal distance,
    visible goal mouth, perceived pressure, perceived bodies in the shooting
    lane and (if seen) the keeper's position.  Motion cues let him read a
    closing defender or a shifting keeper (projected over the shot's flight);
    an engine without cues is treated as a static picture.  His self-belief
    comes from his own finishing / long-shots / composure / decisions /
    tendencies.
    """
    gx = _goal_x(attacks_right)
    dist = max(0.5, math.hypot(x - gx, y - GOAL_CENTER_Y))
    distance_decay = 1.0 / (1.0 + (dist / 12.0) ** 1.8)

    d_line = abs(gx - x)
    if d_line <= 0.01:
        angle_mult = 1.0
    else:
        top = GOAL_CENTER_Y + POST_OFFSET_Y
        bottom = GOAL_CENTER_Y - POST_OFFSET_Y
        visible = abs(math.atan2(top - y, d_line) - math.atan2(bottom - y, d_line))
        angle_mult = max(0.05, min(3.0, visible / _REFERENCE_ANGLE))

    comp = _dna_attr(player, "mental", "composure")
    decisions = _dna_attr(player, "mental", "decisions")
    finishing = _dna_attr(player, "technical", "finishing")
    long_shots = _dna_attr(player, "technical", "long_shots")
    plays_safe = _clamp(_tend(player, "plays_safe", 0.5))
    shoots_dist = _clamp(_tend(player, "shoots_from_distance", 0.15))

    nearest = 99.0
    lane_min = 99.0
    gk_off = None
    gk_lateral = 0.0
    motion_used = False
    # Time for the ball to reach the goal (~22 m/s shot).
    t_shot = min(1.0, dist / 22.0)
    for _n, ox, oy, opos in (known_opps or ()):
        vx, vy, vconf = _motion_of(position_pe, _n)
        moving = vconf > 0.0 and (abs(vx) + abs(vy)) > 0.05
        if moving:
            motion_used = True
        # Pressure: a defender closing on the shooter feels nearer; one
        # retreating feels farther.
        near_x = ox + vx * vconf * 0.25
        near_y = oy + vy * vconf * 0.25
        d = math.hypot(near_x - x, near_y - y)
        if d < nearest:
            nearest = d
        if opos == "GK":
            gk_off = math.hypot(ox - gx, oy - GOAL_CENTER_Y)
            # Lateral keeper movement (along the goal line, y) opens the
            # other side of the mouth to a shooter who reads it.
            gk_lateral = abs(vy) * vconf
        else:
            # Bodies in the lane are read at where they are heading during
            # the shot's flight, not their frozen coordinate.
            px = ox + vx * vconf * t_shot
            py = oy + vy * vconf * t_shot
            seg = _seg_dist(px, py, x, y, gx, GOAL_CENTER_Y)
            if seg < lane_min:
                lane_min = seg

    if nearest < 4.0:
        low = 0.35 + 0.65 * (comp / 100.0)
        prox = _clamp((4.0 - nearest) / 3.0)
        pressure_factor = 1.0 - prox * (1.0 - low)
    else:
        pressure_factor = 1.0

    if lane_min < 99.0:
        block_factor = _clamp(0.35 + 0.65 * ((lane_min - 0.6) / 2.6), 0.35, 1.0)
    else:
        block_factor = 1.0

    if gk_off is not None:
        keeper_factor = 0.82 + 0.40 * _clamp(gk_off / 9.0)
        keeper_factor *= 1.0 + 0.10 * _clamp(gk_lateral / 5.0)
    else:
        keeper_factor = 1.0

    situation = distance_decay * angle_mult * pressure_factor * block_factor * keeper_factor

    shot_skill = finishing if dist <= 18.0 else max(finishing, long_shots)
    belief = situation * (0.65 + 0.55 * (shot_skill / 100.0))

    threshold = 0.42
    threshold -= 0.12 * ((shot_skill - 50.0) / 100.0)
    threshold -= 0.10 * ((comp - 50.0) / 100.0)
    threshold -= 0.05 * ((decisions - 50.0) / 100.0)
    threshold += 0.12 * plays_safe
    if dist > 16.0:
        threshold -= 0.16 * shoots_dist * _clamp((dist - 16.0) / 16.0)
    threshold = _clamp(threshold, 0.20, 0.70)

    take_prob = _clamp((belief - threshold) / 0.35)
    _PROBE["shot_assessments"] += 1
    meta = {
        "distance_m": round(dist, 1),
        "quality": round(situation, 3),
        "belief": round(belief, 3),
        "take_prob": round(take_prob, 3),
        "nearest_known_opp": round(nearest, 2) if nearest < 99.0 else None,
        "pressure_factor": round(pressure_factor, 2),
        "block_factor": round(block_factor, 2),
        "keeper_factor": round(keeper_factor, 2),
        "threshold": round(threshold, 3),
        "motion_used": bool(motion_used),
    }
    return ShotAssessment(
        quality=float(situation), belief=float(belief),
        take_prob=float(take_prob), distance=float(dist),
        nearest_opp=float(nearest), meta=meta,
    )
