"""ON-BALL VISION (2026-12-11) — human vision, scanning, and pitch understanding.

Why this module exists
----------------------
The perception stack (`perception.py`, `ball_vision.py`) already gates the
neural brain's world and the off-ball vision lists, but the attacking matrix
and engine selectors were handed the WHOLE squad with exact coordinates.  So
pass CHOICES were made by an omniscient engine while the player's eyes were
modelled elsewhere.  Measured on 117 stored matches: with the cone on the
attacking direction, 64.5% of the 32,047 midfield passes left it and 57.5%
were behind the carrier.  Those passes were being played without a look.

Human model (four layers)
-------------------------
1. **Body shape & unified gaze.** A player's body at a touch points where the
   reception left it (toward the passer he tracked in, or along his carry),
   falling back to `ball_vision.facing_for` for a ball won in a chase.  The
   clear-vision cone is narrower than the actor perception FOV (74%).  His
   resulting gaze is published back via `ball_vision.set_held_facing` so
   off-ball and on-ball share one physical head.
2. **Contextual, attribute-scaled shoulder check.** Unpressed players with time
   scan before/at the touch.  Scan speed scales with perception power
   (vision + anticipation, fatigue-degraded): elite readers scan quicker
   (`~0.38s` flight, `~0.75s` gap) than poor readers (`~0.72s`, `~1.45s`).
   The check is intentional: near a touchline he checks infield first; on an
   angled reception he checks the blind flank first; centrally he alternates.
3. **Short-term working memory & reading uncertainty.** Teammates seen in the
   last `0.70–1.75s` remain in working memory at their *last-seen* position
   with decaying clarity (`_OnballPerceivedPitch`), rather than vanishing
   instantly when the head turns — while low-vision/fatigued players carry
   realistic spatial reading noise (`sigma`) on distant targets.  Physical
   pass resolution still runs on the true engine, so passing to a stale
   recalled runner who sprinted away carries real human mis-read risk.
4. **Diagnostics.** `meta` records `seen`, `hidden`, `memory_seen`,
   `forward_seen`, `forward_hidden`, `facing_deg`, `checked`, `check_side`,
   `turn_deg`, `fov_deg`, `range_m`, and `chosen_seen`.

Env
---
`PLOFA_ONBALL_VISION=1` (default since 2026-12-12) enables it.  Set `0` for
the identity: every teammate visible, byte-identical to the pre-2026-12-11
engine.

Scope (deliberate): teammates only.  Defenders are NOT gated — a carrier can
see the block in front of him, and hiding the men in a lane would make every
long pass look clean.  The goalkeeper is visible within 35 m (communication
and the safety valve, not discovery).
"""
from __future__ import annotations

import math
import os
import weakref
import zlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import ball_vision
from perception import (PerceptionConfig, _bearing_diff, _clamp, _mental_scale,
                        _resolve_profile, _tunnel_vision_fov,
                        get_perception_config)

#: 2026-12-12: ON by default. The gate was measured on the Hartwell-Thornfield
#: probes (seed 500-502): it removes the omniscient receiver, drops the deep
#: midfielder's median pass from 10.2m to 7.8m, lifts CAM touches 112 -> 134
#: and moves the scoreline from 6.0 to 2.0 goals/match (n=3, directional).
#: Set PLOFA_ONBALL_VISION=0 to restore the byte-identical legacy engine for
#: A/B work.
ONBALL_VISION = os.environ.get("PLOFA_ONBALL_VISION", "1") != "0"


def unified_perception_enabled() -> bool:
    """PLOFA_UNIFIED_PERCEPTION (default ON; =0 restores the old gate): ONE carrier world.

    Today the carrier is perceived twice per touch: ``onball_vision`` builds
    the world the pass/shot selectors read, and the neural brain re-runs
    ``perception.perceive`` (its own role cone, range, top-k, noise and actor
    memory) inside ``SituationalDecisionBrain.decide``.  The brain can
    therefore 'see' a man the carrier's eyes did not, and vice versa.

    ON: the decision pipeline consumes the SAME scene ``onball_vision``
    already built for this touch (seen/remembered teammates, seen/remembered
    opponents, and the perceived engine with clarity/motion cues) and skips
    ``perceive`` entirely.  The brain still owns the verb; the selectors still
    own the noun.  The brain's weights were distilled on the role-cone corpus,
    so this is a watched experiment, not a default.
    """
    return str(os.environ.get("PLOFA_UNIFIED_PERCEPTION", "1")).strip().lower() in (
        "1", "true", "yes", "on")


def vision_realism_enabled() -> bool:
    """PLOFA_VISION_REALISM (default ON; =0 restores the old gate): close the remaining 'cleaner than
    real vision' gaps in the on-ball percept.

    OFF is byte-identical to the legacy gate:
      * seen opponents are exact true coordinates;
      * near-field awareness is crisp (clarity 0.85, no noise);
      * working-memory recall serves a frozen last-seen point.

    ON:
      * seen opponents carry the same attribute/distance reading noise as
        teammates, with extra uncertainty for near-field (out-of-cone) cues;
      * near-field awareness is a fuzzy sense, not an exact fix;
      * remembered teammates/opponents are recalled at a velocity-predicted
        point with residual error growing with age (a footballer reads where
        a man is going, not just where he was).
    """
    return str(os.environ.get("PLOFA_VISION_REALISM", "1")).strip().lower() in (
        "1", "true", "yes", "on")


_PITCH_X = 105.0
_PITCH_Y = 68.0


def _pitch_clamp(x: float, y: float) -> Tuple[float, float]:
    return (max(0.0, min(_PITCH_X, float(x))),
            max(0.0, min(_PITCH_Y, float(y))))


def _recall_point(mem: "_MemoryEntry", age_s: float,
                  acc: float) -> Tuple[float, float]:
    """Predict where a remembered actor is now from his last sighting.

    Constant-velocity extrapolation with an exponential decay (a footballer
    turns).  The extrapolation horizon scales with the reader's accuracy.
    """
    tau = 0.90 + 0.75 * _clamp(acc)
    eff = tau * (1.0 - math.exp(-max(0.0, age_s) / max(tau, 1e-3)))
    return _pitch_clamp(mem.x + float(mem.vx) * eff,
                        mem.y + float(mem.vy) * eff)


def _reading_noise(pname: str, name: str, now_s: float, cfg: Any,
                   sigma: float) -> Tuple[float, float]:
    ident = f"{pname}:{name}:{now_s:.1f}:{int(cfg.seed)}"
    rng = np.random.default_rng(zlib.crc32(ident.encode("utf-8")) & 0xFFFFFFFF)
    return (float(rng.normal(0.0, sigma)), float(rng.normal(0.0, sigma)))


def _perceived_motion(pname: str, name: str, now_s: float, cfg: Any,
                      dx: float, dy: float, dt: float,
                      clarity: float, acc: float,
                      dist: float, radius: float,
                      realism: bool) -> Tuple[float, float, float]:
    """Perceived movement cue from two sightings (no engine velocity).

    Players do not read true m/s; they read that someone is moving in a
    direction, at some rate.  We derive displacement over time from the
    observer's own sightings, then (realism ON) perturb direction/speed by
    perception quality and sampling interval.  Confidence carries that
    uncertainty.
    """
    dt = max(float(dt), 1e-6)
    vx = float(dx) / dt
    vy = float(dy) / dt
    base_clarity = _clamp(float(clarity))
    if not realism:
        return (vx, vy, base_clarity)
    speed = math.hypot(vx, vy)
    if speed <= 1e-6:
        return (0.0, 0.0, base_clarity * 0.5)
    dt_q = _clamp((dt - MIN_VEL_DT_S) / 0.25)  # short window => noisier read
    q = _clamp(0.25 + 0.55 * _clamp(acc) + 0.20 * base_clarity)
    dist_f = _clamp(float(dist) / max(float(radius), 1.0))
    ident = f"mv:{pname}:{name}:{now_s:.2f}:{int(cfg.seed)}"
    rng = np.random.default_rng(zlib.crc32(ident.encode("utf-8")) & 0xFFFFFFFF)
    angle_sigma = (1.0 - q) * (0.18 + 0.55 * dist_f) * (0.55 + 0.45 * (1.0 - dt_q))
    speed_sigma = (1.0 - q) * (0.10 + 0.35 * dist_f) * (0.55 + 0.45 * (1.0 - dt_q))
    direction = math.atan2(vy, vx) + float(rng.normal(0.0, angle_sigma))
    # speed is a perceived rate (never exact m/s), bounded to plausible play.
    perceived_speed = min(12.0, max(0.0, speed * (1.0 + float(rng.normal(0.0, speed_sigma)))))
    conf = _clamp(base_clarity * q * (0.45 + 0.55 * dt_q))
    return (math.cos(direction) * perceived_speed,
            math.sin(direction) * perceived_speed,
            conf)

#: Clear vision is narrower than the actor-perception FOV (150 deg for a CM).
#: The rest is peripheral: good for noticing a shape, useless for picking a
#: receiver out at range.
CLEAR_FOV_SCALE = 0.74
#: A torso check is not a narrow cone: turning to one shoulder gives you that
#: whole side of the pitch.  The checked wedge therefore uses most of the
#: actor FOV; the restriction is having the time/space to check at all.
CHECK_FOV_SCALE = 0.95
#: A check looks over a shoulder TOWARD THE PITCH, not away from it.  The
#: head turns forward-left or forward-right, so the checked wedge is centred
#: this many degrees off the attacking direction.
CHECK_FLANK_RAD = math.radians(45.0)

#: Near-field awareness.  A player knows where the men around him are from
#: peripheral vision, communication and the pass he just played/received; he
#: does not need to stare at a teammate 6 m away.
NEAR_AWARENESS_NEAR_M = 9.0
NEAR_AWARENESS_FAR_M = 15.0

#: You know where your keeper is, but a 55 m back-pass is not an option just
#: because you can see him.  Beyond this he is out of the picture.
GK_AWARE_M = 35.0

#: Reference scan flight / cadence constants (mid-power player; scaled per
#: player by perception power from 0.38..0.72 s flight and 0.75..1.45 s gap).
CHECK_MIN_FLIGHT_S = 0.55
CHECK_MIN_GAP_S = 1.1

#: Short-term working memory horizon (seconds) for a teammate seen on a prior
#: scan/touch before turning away or coming under pressure.
MEMORY_MIN_S = 0.70
MEMORY_MAX_S = 1.75

#: Minimum elapsed time between sightings for a perceived motion cue.  The
#: engine reads scenes at 10 Hz (often several times per 0.1 s tick: shape,
#: marking refresh), so the old 0.2 s floor produced zero velocity in live
#: play.  Repeated reads at the same clock preserve the last genuine cue
#: instead of dividing by ~0 and wiping it.
MIN_VEL_DT_S = 0.08
MAX_VEL_DT_S = 3.0

#: Touchline margin inside which a player looks infield first rather than out
#: toward the crowd.
TOUCHLINE_MARGIN_M = 16.0
PITCH_WIDTH_M = 68.0

#: How far a player can genuinely pick a teammate out, at the extremes of
#: perception power.  Beyond this he is a shape on the horizon.
RANGE_NEAR_M = 34.0
RANGE_FAR_M = 68.0

#: "Forward" for diagnostics at the same ~3.6 m the matrix uses.
FORWARD_MIN_M = 3.6


class _MemoryEntry:
    """Remembered teammate sighting in the carrier's short-term mental map."""

    __slots__ = ("x", "y", "seen_at_s", "clarity", "via", "vx", "vy")

    def __init__(self, x: float, y: float, seen_at_s: float,
                 clarity: float, via: str, vx: float = 0.0, vy: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)
        self.seen_at_s = float(seen_at_s)
        self.clarity = float(clarity)
        self.via = via
        self.vx = float(vx)
        self.vy = float(vy)


class _Head:
    """Per-player on-ball cognitive head and short-term pitch map."""

    __slots__ = ("last_check_s", "last_side", "last_gaze", "count", "memory")

    def __init__(self) -> None:
        self.last_check_s = -1e9
        self.last_side = 0
        self.last_gaze: Optional[float] = None
        self.count = 0
        self.memory: Dict[str, _MemoryEntry] = {}


class _OnballPerceivedPitch:
    """Perceived-world proxy handed to decision/option selectors.

    Replaces true teammate coordinates with the carrier's remembered position
    (for working-memory recalls) or attribute-degraded read (for distant direct
    sightings), and exposes ``clarity_for(name)`` so option evaluators naturally
    discount fuzzy memory against crisp direct eyes.  All non-position queries
    delegate cleanly to the underlying ``PositionEngine``.
    """

    def __init__(
        self,
        engine: Any,
        overrides: Dict[str, Tuple[float, float]],
        offsets: Dict[str, Tuple[float, float]],
        clarities: Dict[str, float],
        motions: Optional[Dict[str, Tuple[float, float, float]]] = None,
    ) -> None:
        self._engine = engine
        self._overrides = overrides
        self._offsets = offsets
        self._clarities = clarities
        self._motions = motions or {}

    def knows(self, name: str) -> bool:
        return (name in self._overrides or name in self._offsets
                or name in self._clarities)

    def get_position(self, name: str, *, allow_unknown: bool = True):
        if name in self._overrides:
            return self._overrides[name]
        if (not allow_unknown) and (not self.knows(name)):
            return None
        px, py = self._engine.get_position(name)
        off = self._offsets.get(name)
        if off is not None:
            return (px + off[0], py + off[1])
        return (px, py)

    def clarity_for(self, name: str) -> float:
        return self._clarities.get(name, 1.0)

    def motion_cue(self, name: str) -> Tuple[float, float, float]:
        """Perceived motion cue (vx,vy,confidence) in m/s-like pitch units.

        Derived from seen position change over time (not true engine velocity).
        Confidence fades when memory is stale or actor is not seen.
        """
        m = self._motions.get(name)
        if m is not None:
            return m
        return (0.0, 0.0, 0.0)

    def get_velocity(self, name: str) -> Tuple[float, float]:
        # Perceived velocity cue only; unknown -> zero.
        vx, vy, conf = self.motion_cue(name)
        if conf <= 0.0:
            return (0.0, 0.0)
        return (vx * conf, vy * conf)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._engine, item)


#: position_engine -> {player_name: _Head}.  WeakKey so season runs drop it.
_HEADS: Any = weakref.WeakKeyDictionary()


def clear_state() -> None:
    """Drop all per-engine scan and memory state (tests)."""
    _HEADS.clear()


def enabled() -> bool:
    return ONBALL_VISION


def _heads_for(position_engine: Any) -> Dict[str, _Head]:
    pe = ball_vision._unwrap_pe(position_engine)
    try:
        return _HEADS.setdefault(pe, {})
    except TypeError:            # non-weakrefable engine
        return {}


def _forward(attacks_right: bool) -> float:
    return 0.0 if attacks_right else math.pi


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _fatigue(player: Any, minute: float) -> float:
    phys = getattr(getattr(player, "dna", None), "physical", None)
    stamina = _clamp(float(getattr(phys, "stamina", 65.0) or 65.0) / 100.0)
    match_frac = max(0.0, min(1.15, float(minute) / 90.0))
    return max(0.0, min(1.0, match_frac * (1.35 - stamina)))


def _in_wedge(x: float, y: float, tx: float, ty: float,
              facing: float, half: float) -> bool:
    return abs(_bearing_diff(x, y, tx, ty, facing)) <= half


def _choose_check_side(
    y: float,
    attacks_right: bool,
    base_facing: float,
    fwd: float,
    head: _Head,
) -> int:
    """Choose which forward shoulder (+1 or -1) a human player checks.

    1. Near a touchline, look infield toward the pitch rather than out of bounds
       (unless the immediately preceding check was already that infield side).
    2. On a fresh/first angled reception, check the opposite (blind) flank
       instead of re-checking the flank the ball just arrived from.
    3. Otherwise alternate shoulders (+1 then -1) so both sides stay mapped.
    """
    if y < TOUCHLINE_MARGIN_M:
        infield = 1 if attacks_right else -1
        if head.last_side != infield:
            return infield
    elif y > (PITCH_WIDTH_M - TOUCHLINE_MARGIN_M):
        infield = -1 if attacks_right else 1
        if head.last_side != infield:
            return infield

    if head.last_side == 0:
        delta = _wrap(base_facing - fwd)
        if abs(math.sin(delta)) > 0.35:
            return -1 if delta > 0.0 else 1

    return 1 if head.last_side != 1 else -1


def _hidden_meta(total: int) -> Dict[str, Any]:
    return {
        "enabled": False,
        "seen": total,
        "hidden": 0,
        "memory_seen": 0,
        "forward_seen": 0,
        "forward_hidden": 0,
        "facing_deg": 0.0,
        "checked": False,
        "check_side": None,
        "turn_deg": None,
        "fov_deg": 0.0,
        "check_fov_deg": 0.0,
        "near_m": 0.0,
        "range_m": 0.0,
    }


def offball_scan_gaze(
    player: Any,
    x: float,
    y: float,
    attacks_right: bool,
    now_s: float,
    minute: float,
    under_pressure: bool = False,
    position_engine: Any = None,
    cfg: Optional[PerceptionConfig] = None,
    flight_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Shoulder-check/head-state routine for an off-ball observer.

    Reuses the same scan cadence, side choice and held-facing publication as
    the carrier path, but does not filter pass options. Returns gaze/meta so
    perception.perceive_offball_scene can share one head/scan state.
    """
    if not ONBALL_VISION:
        return {"gaze": None, "checked": False, "check_side": None}
    try:
        cfg = cfg or get_perception_config()
        fatigue = _fatigue(player, minute)
        power, _acc = _mental_scale(player, fatigue=fatigue)
        prof = _resolve_profile(getattr(player, "position", ""), cfg)
        fov_deg = _tunnel_vision_fov(float(prof["fov_deg"]) * CLEAR_FOV_SCALE, 0.0, under_pressure)
        half = math.radians(fov_deg) / 2.0
        min_flight_s = 0.72 - 0.34 * _clamp(power)
        min_gap_s = 1.45 - 0.70 * _clamp(power)

        pname = getattr(player, "name", "")
        heads = _heads_for(position_engine)
        head = heads.setdefault(pname, _Head())
        fwd = _forward(attacks_right)
        held = (ball_vision.facing_for(position_engine, pname, default=None)
                if position_engine is not None else None)
        base_facing = fwd if held is None else float(held)

        checked = False
        check_side = None
        check_facing = None
        if (not under_pressure and (flight_s is None or flight_s >= min_flight_s)):
            if now_s - head.last_check_s >= min_gap_s:
                side = _choose_check_side(y, attacks_right, base_facing, fwd, head)
                head.last_side = side
                head.count += 1
                head.last_check_s = now_s
                check_facing = _wrap(fwd + side * CHECK_FLANK_RAD)
                check_side = "right" if side > 0 else "left"
                checked = True

        active_gaze = check_facing if checked and check_facing is not None else base_facing
        head.last_gaze = float(active_gaze)
        if position_engine is not None and pname:
            ball_vision.set_held_facing(position_engine, pname, active_gaze)
        return {
            "gaze": float(active_gaze),
            "checked": checked,
            "check_side": check_side,
            "base_facing": float(base_facing),
            "half_rad": half,
        }
    except Exception:
        return {"gaze": None, "checked": False, "check_side": None}


def view_for_scene(
    player: Any,
    teammates: List[Any],
    x: float,
    y: float,
    attacks_right: bool,
    now_s: float,
    minute: float,
    facing: Optional[float] = None,
    under_pressure: bool = False,
    flight_s: Optional[float] = None,
    position_engine: Any = None,
    cfg: Optional[PerceptionConfig] = None,
    opponents: Optional[List[Any]] = None,
) -> Tuple[List[Any], Dict[str, Any], Any]:
    """Gate ``teammates`` and believe ``opponents``.

    ``opponents`` are never removed from any list -- lane clearance must
    still account for the block -- but their POSITIONS served through the
    returned perceived engine are what the carrier saw or remembers, not
    true coordinates.
    """
    teammates = list(teammates or [])
    if not ONBALL_VISION or not teammates:
        return teammates, _hidden_meta(len(teammates)), position_engine

    realism = vision_realism_enabled()
    try:
        cfg = cfg or get_perception_config()
        fatigue = _fatigue(player, minute)
        power, acc = _mental_scale(player, fatigue=fatigue)
        prof = _resolve_profile(getattr(player, "position", ""), cfg)
        fov_deg = _tunnel_vision_fov(
            float(prof["fov_deg"]) * CLEAR_FOV_SCALE, 0.0, under_pressure)
        half = math.radians(fov_deg) / 2.0
        check_fov_deg = _tunnel_vision_fov(
            float(prof["fov_deg"]) * CHECK_FOV_SCALE, 0.0, under_pressure)
        check_half = math.radians(check_fov_deg) / 2.0
        near_m = (NEAR_AWARENESS_NEAR_M
                  + (NEAR_AWARENESS_FAR_M - NEAR_AWARENESS_NEAR_M)
                  * _clamp(power))
        radius = RANGE_NEAR_M + (RANGE_FAR_M - RANGE_NEAR_M) * _clamp(power)

        pname = getattr(player, "name", "")
        heads = _heads_for(position_engine)
        head = heads.setdefault(pname, _Head())

        fwd = _forward(attacks_right)
        if facing is not None:
            base_facing = float(facing)
        elif head.last_gaze is not None and 0.0 <= (now_s - head.last_check_s) <= 2.5:
            base_facing = float(head.last_gaze)
        else:
            held = (ball_vision.facing_for(position_engine, pname, default=None)
                    if position_engine is not None else None)
            base_facing = fwd if held is None else float(held)

        # ── Attribute-scaled shoulder check ──────────────────────────
        # Elite scanners (high vision + anticipation, fresh legs) need less
        # flight time and a shorter cadence between checks.
        min_flight_s = 0.72 - 0.34 * _clamp(power)
        min_gap_s = 1.45 - 0.70 * _clamp(power)

        checked = False
        check_side: Optional[str] = None
        check_facing: Optional[float] = None
        check_turn_deg: Optional[float] = None
        if (not under_pressure
                and (flight_s is None or flight_s >= min_flight_s)):
            if now_s - head.last_check_s >= min_gap_s:
                side = _choose_check_side(
                    y, attacks_right, base_facing, fwd, head)
                head.last_side = side
                head.count += 1
                head.last_check_s = now_s
                # The gaze goes to a forward shoulder, not to the sideline.
                check_facing = _wrap(fwd + side * CHECK_FLANK_RAD)
                check_side = "right" if side > 0 else "left"
                check_turn_deg = round(math.degrees(
                    abs(_wrap(check_facing - base_facing))), 1)
                checked = True

        # Publish unified gaze back to ball_vision so off-ball/on-ball share
        # one physical head.
        active_gaze = check_facing if checked and check_facing is not None else base_facing
        head.last_gaze = float(active_gaze)
        if position_engine is not None and pname:
            ball_vision.set_held_facing(position_engine, pname, active_gaze)

        mem_window_s = MEMORY_MIN_S + (MEMORY_MAX_S - MEMORY_MIN_S) * _clamp(power)
        if under_pressure:
            mem_window_s *= 0.65

        seen: List[Any] = []
        hidden: List[Any] = []
        memory_seen = 0
        overrides: Dict[str, Tuple[float, float]] = {}
        offsets: Dict[str, Tuple[float, float]] = {}
        clarities: Dict[str, float] = {}
        motions: Dict[str, Tuple[float, float, float]] = {}

        for tm in teammates:
            tm_name = getattr(tm, "name", "")
            if tm_name == pname:
                continue
            if getattr(tm, "position", "") == "GK":
                if position_engine is None:
                    seen.append(tm)
                    clarities[tm_name] = 0.90
                    continue
                try:
                    gx, gy = position_engine.get_position(tm_name)
                except Exception:
                    seen.append(tm)
                    clarities[tm_name] = 0.90
                    continue
                if math.hypot(gx - x, gy - y) <= GK_AWARE_M:
                    seen.append(tm)
                    clarities[tm_name] = 0.90
                else:
                    hidden.append(tm)
                continue
            if position_engine is None:
                seen.append(tm)
                clarities[tm_name] = 1.0
                continue
            try:
                tx, ty = position_engine.get_position(tm_name)
            except Exception:
                seen.append(tm)
                clarities[tm_name] = 1.0
                continue
            dist = math.hypot(tx - x, ty - y)
            in_cone = _in_wedge(x, y, tx, ty, base_facing, half) or (
                checked and _in_wedge(x, y, tx, ty,
                                      float(check_facing), check_half)
            )
            in_near = dist <= near_m

            if dist <= radius and (in_cone or in_near):
                via = "clear" if in_cone else "near"
                if in_cone:
                    clarity = 1.0
                else:
                    # Realism: a man behind/beside you is a fuzzy near-field
                    # sense, not a crisp fix.
                    clarity = 0.72 if realism else 0.85
                # Subtle deterministic positional reading noise for distant
                # teammates when accuracy < 1.0 (0.0 m for elite readers).
                sigma = max(0.0, 1.0 - _clamp(acc)) * (
                    0.25 + 0.75 * dist / max(radius, 1.0)) * 1.4
                if realism and not in_cone:
                    # Peripheral/near-field presence carries its own floor:
                    # even a sharp reader does not have an exact fix on a
                    # man he is not looking at.
                    sigma = max(
                        sigma,
                        0.30 + 0.35 * dist / max(near_m, 1.0)
                        + 0.25 * (1.0 - _clamp(acc)),
                    )
                off = (0.0, 0.0)
                if sigma > 0.05:
                    off = _reading_noise(pname, tm_name, now_s, cfg, sigma)
                    offsets[tm_name] = off
                # The player remembers what he perceived, not engine truth.
                seen_x, seen_y = ((tx + off[0], ty + off[1]) if realism
                                  else (tx, ty))
                prev = head.memory.get(tm_name)
                vx = vy = 0.0
                vconf = 0.0
                if prev is not None:
                    dt = now_s - prev.seen_at_s
                    if 0.0 <= dt < MIN_VEL_DT_S:
                        # Same-tick / repeated read: keep the last real cue.
                        vx = float(getattr(prev, "vx", 0.0))
                        vy = float(getattr(prev, "vy", 0.0))
                        vconf = _clamp(getattr(prev, "clarity", clarity))
                    elif MIN_VEL_DT_S <= dt <= MAX_VEL_DT_S:
                        # Movement perceived from displacement over time.
                        base_x = float(prev.x)
                        base_y = float(prev.y)
                        vx, vy, vconf = _perceived_motion(
                            pname, tm_name, now_s, cfg,
                            seen_x - base_x, seen_y - base_y, dt,
                            clarity, acc, dist, radius, realism)
                head.memory[tm_name] = _MemoryEntry(
                    seen_x, seen_y, now_s, clarity, via, vx=vx, vy=vy)
                motions[tm_name] = (vx, vy, vconf if prev is not None and vconf > 0.0 else (clarity if (prev is not None and 0.0 <= (now_s - prev.seen_at_s) < MIN_VEL_DT_S) else 0.0))
                clarities[tm_name] = clarity
                seen.append(tm)
                continue

            # Not currently in the cone: check short-term working memory.
            mem = head.memory.get(tm_name)
            if mem is not None:
                age = now_s - mem.seen_at_s
                if 0.0 < age <= mem_window_s:
                    mem_dist = math.hypot(mem.x - x, mem.y - y)
                    if realism:
                        rec_x, rec_y = _recall_point(mem, age, acc)
                        rec_dist = math.hypot(rec_x - x, rec_y - y)
                    else:
                        rec_x, rec_y = mem.x, mem.y
                        rec_dist = mem_dist
                    if rec_dist <= radius:
                        rec_clarity = max(
                            0.30, mem.clarity * (1.0 - 0.60 * age / mem_window_s))
                        if realism:
                            age_sigma = (0.15 + 0.28 * age
                                         * (1.0 - 0.45 * _clamp(acc))
                                         + 0.25 * (1.0 - _clamp(acc)))
                            off = _reading_noise(
                                pname, tm_name, now_s, cfg, age_sigma)
                            overrides[tm_name] = _pitch_clamp(
                                rec_x + off[0], rec_y + off[1])
                        else:
                            overrides[tm_name] = (mem.x, mem.y)
                        clarities[tm_name] = rec_clarity
                        # Motion cue decays with memory age (no true tracking).
                        mvx = float(getattr(mem, 'vx', 0.0)) * max(0.0, 1.0 - age / mem_window_s)
                        mvy = float(getattr(mem, 'vy', 0.0)) * max(0.0, 1.0 - age / mem_window_s)
                        motions[tm_name] = (mvx, mvy, rec_clarity * 0.7)
                        memory_seen += 1
                        seen.append(tm)
                        continue

            hidden.append(tm)

        # ── OPPONENTS: believed, not hidden ──────────────────────────
        # The block is always roughly known (shape, communication, the pass
        # just played), but exact positions are beliefs.  A defender seen
        # now is recorded; one who left the cone is served at his last-seen
        # position for the short working-memory window.  Never removed from
        # the list, so lane clearance still faces the block -- it just faces
        # the block the carrier BELIEVES in.
        opp_seen = opp_memory = 0
        known_opps: List[Any] = []
        for op in opponents or []:
            op_name = getattr(op, "name", "")
            if not op_name or op_name == pname or position_engine is None:
                known_opps.append(op)
                continue
            try:
                ox, oy = position_engine.get_position(op_name)
            except Exception:
                continue
            o_dist = math.hypot(ox - x, oy - y)
            o_in_cone = _in_wedge(x, y, ox, oy, base_facing, half) or (
                checked and _in_wedge(x, y, ox, oy,
                                      float(check_facing), check_half))
            o_in_near = o_dist <= near_m
            if o_dist <= radius and (o_in_cone or o_in_near):
                _oc = 1.0 if o_in_cone else (0.62 if realism else 0.85)
                _o_off = (0.0, 0.0)
                if realism:
                    # Opponents are read, not copied: the same attribute and
                    # distance noise as teammates, and a wider margin when
                    # the cue comes from near-field awareness out of the cone.
                    o_sigma = max(0.0, 1.0 - _clamp(acc)) * (
                        0.25 + 0.75 * o_dist / max(radius, 1.0)) * 1.4
                    if not o_in_cone:
                        o_sigma = max(
                            o_sigma,
                            0.35 + 0.45 * o_dist / max(near_m, 1.0)
                            + 0.30 * (1.0 - _clamp(acc)),
                        )
                    if o_sigma > 0.05:
                        _o_off = _reading_noise(
                            pname, op_name, now_s, cfg, o_sigma)
                        offsets[op_name] = _o_off
                clarities[op_name] = _oc
                seen_ox, seen_oy = ((ox + _o_off[0], oy + _o_off[1]) if realism
                                    else (ox, oy))
                _prev = head.memory.get(op_name)
                _vx = _vy = 0.0
                _vconf = 0.0
                if _prev is not None:
                    _dt = now_s - _prev.seen_at_s
                    if 0.0 <= _dt < MIN_VEL_DT_S:
                        # Same-tick / repeated read: keep the last real cue.
                        _vx = float(getattr(_prev, "vx", 0.0))
                        _vy = float(getattr(_prev, "vy", 0.0))
                        _vconf = _clamp(getattr(_prev, "clarity", 1.0))
                    elif MIN_VEL_DT_S <= _dt <= MAX_VEL_DT_S:
                        _vx, _vy, _vconf = _perceived_motion(
                            pname, op_name, now_s, cfg,
                            seen_ox - float(_prev.x), seen_oy - float(_prev.y), _dt,
                            _oc, acc, o_dist, radius, realism)
                head.memory[op_name] = _MemoryEntry(
                    seen_ox, seen_oy, now_s, _oc,
                    "clear" if o_in_cone else "near", vx=_vx, vy=_vy)
                motions[op_name] = (_vx, _vy, _vconf if _prev is not None and _vconf > 0.0 else (_oc if (_prev is not None and 0.0 <= (now_s - _prev.seen_at_s) < MIN_VEL_DT_S) else 0.0))
                opp_seen += 1
                known_opps.append(op)
                continue
            o_mem = head.memory.get(op_name)
            if o_mem is not None:
                o_age = now_s - o_mem.seen_at_s
                if 0.0 < o_age <= mem_window_s:
                    if realism:
                        o_rec_x, o_rec_y = _recall_point(o_mem, o_age, acc)
                        o_age_sigma = (0.15 + 0.28 * o_age
                                       * (1.0 - 0.45 * _clamp(acc))
                                       + 0.25 * (1.0 - _clamp(acc)))
                        o_off = _reading_noise(
                            pname, op_name, now_s, cfg, o_age_sigma)
                        overrides[op_name] = _pitch_clamp(
                            o_rec_x + o_off[0], o_rec_y + o_off[1])
                    else:
                        overrides[op_name] = (o_mem.x, o_mem.y)
                    clarities[op_name] = max(
                        0.30, o_mem.clarity * (1.0 - 0.60 * o_age / mem_window_s))
                    _mvx = float(getattr(o_mem, 'vx', 0.0)) * max(0.0, 1.0 - o_age / mem_window_s)
                    _mvy = float(getattr(o_mem, 'vy', 0.0)) * max(0.0, 1.0 - o_age / mem_window_s)
                    motions[op_name] = (_mvx, _mvy, clarities[op_name] * 0.7)
                    opp_memory += 1
                    known_opps.append(op)

        sign = 1.0 if attacks_right else -1.0

        def _is_fwd(tm: Any) -> bool:
            tm_name = getattr(tm, "name", "")
            if tm_name in overrides:
                tx = overrides[tm_name][0]
            else:
                try:
                    tx, _ty = position_engine.get_position(tm_name)
                except Exception:
                    return False
            return (tx - x) * sign > FORWARD_MIN_M

        meta = {
            "enabled": True,
            "known_opponents": known_opps,
            "seen": len(seen),
            "hidden": len(hidden),
            "memory_seen": memory_seen,
            "forward_seen": sum(1 for t in seen if _is_fwd(t)),
            "forward_hidden": sum(1 for t in hidden if _is_fwd(t)),
            "facing_deg": round(math.degrees(_wrap(base_facing - fwd)), 1),
            "checked": checked,
            "check_side": check_side,
            "turn_deg": check_turn_deg,
            "fov_deg": round(fov_deg, 1),
            "check_fov_deg": round(check_fov_deg, 1),
            "near_m": round(near_m, 1),
            "range_m": round(radius, 1),
            "opp_seen": opp_seen,
            "opp_memory": opp_memory,
            "vision_realism": bool(realism),
        }
        perceived_pe = (
            _OnballPerceivedPitch(position_engine, overrides, offsets, clarities, motions)
            if position_engine is not None else position_engine
        )
        return seen, meta, perceived_pe
    except Exception:
        # A bug inside the vision model must NEVER silently restore
        # omniscience. Returning the whole squad here would make every
        # downstream selector omniscient again for that touch while the
        # flag still claimed to be on — the exact failure this module
        # exists to remove. Degrade to what a player can feel around him:
        # the nearest few teammates inside the near-field band. `fallback`
        # marks the degraded touch for analytics.
        emergency: List[Any] = []
        if position_engine is not None:
            try:
                ranked = []
                for tm in teammates:
                    try:
                        tx, ty = position_engine.get_position(
                            getattr(tm, "name", ""))
                    except Exception:
                        continue
                    ranked.append((math.hypot(tx - x, ty - y), tm))
                emergency = [tm for _d, tm in
                             sorted(ranked, key=lambda z: z[0])[:3]
                             if _d <= NEAR_AWARENESS_FAR_M]
            except Exception:
                emergency = []
        if not emergency:
            emergency = teammates[:1]
        meta = _hidden_meta(len(teammates))
        meta["fallback"] = "error"
        return emergency, meta, position_engine


def view_for(
    player: Any,
    teammates: List[Any],
    x: float,
    y: float,
    attacks_right: bool,
    now_s: float,
    minute: float,
    facing: Optional[float] = None,
    under_pressure: bool = False,
    flight_s: Optional[float] = None,
    position_engine: Any = None,
    cfg: Optional[PerceptionConfig] = None,
    opponents: Optional[List[Any]] = None,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Gate ``teammates`` by what this carrier sees and remembers."""
    seen, meta, _pe = view_for_scene(
        player, teammates, x, y, attacks_right, now_s, minute,
        facing=facing, under_pressure=under_pressure, flight_s=flight_s,
        position_engine=position_engine, cfg=cfg, opponents=opponents,
    )
    return seen, meta
