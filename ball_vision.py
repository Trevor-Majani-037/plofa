"""Ball-vision (2026-09-20): a real player's knowledge of the ball.

The engine feeds every off-ball decision the TRUE ball coordinates — as if
every player always knew exactly where the ball is.  A real player only
knows that if he can SEE it right now (his FOV cone + range, facing the
opponent goal like the actor gate), and otherwise plays off a "last known"
estimate whose uncertainty grows with every second it stays out of view.

This module replaces slots 0-1 of the off-ball vector with that perceived
ball.  Only the DECISION input becomes honest — the chase/close-down
geometry in the engine keeps the true ball, because a player pressing does
know the ball is in his zone.  The on-ball path is untouched (the ball is
at the carrier's feet; his own position IS the ball).

Deterministic per (seed, player, snapshot): the same situation draws the
same noise, exactly like the actor-position noise in perception.perceive.
Any missing geometry, malformed state or exception returns the TRUE ball —
ball-vision must NEVER kill a match.
"""

from __future__ import annotations

import os
import weakref
import zlib
from typing import Any, Dict, Optional, Tuple

import numpy as np

from perception import (get_perception_config, _bearing_diff,
                        _facing_angle, _MAX_HEAD_TURN_RAD,
                        _mental_scale, _tunnel_vision_fov,
                        _peripheral_glimpse)


class _BallTrack:
    """Per-player last-known ball state, with head-scan timing.

    A player does not stare rigidly forward.  At a cadence set by his
    mental attributes (vision + anticipation) he sweeps his head to
    re-check blind spots.  The scan widens his effective FOV for a brief
    window, and if the ball is found the ``last_seen`` clock resets so
    uncertainty stays low.

    UNITS (fixed 2026-11-05).  Every field on this object is in SECONDS of
    match clock.  They used to be compared against `minute` — the match
    MINUTE — so a "0.35 s shoulder check" lasted 21 s of play and the
    cadence below fired about once every two minutes.  See
    ``tests/test_scanning.py``.
    """

    __slots__ = ("x", "y", "t", "seen", "last_scan_time", "scan_duration",
                 "in_scan", "scan_busy_until", "facing",
                 "pending_found", "pending_facing")

    def __init__(self) -> None:
        self.x = 0.0
        self.y = 0.0
        self.t = -1e9          # match SECOND it was last SEEN
        self.seen = False
        # --- SCAN STATE ---
        self.last_scan_time: float = -1e9   # match-second of the last head sweep
        self.scan_duration: float = 0.35    # seconds a scan lasts (quick shoulder-check)
        self.in_scan: bool = False          # currently mid-sweep
        self.scan_busy_until: float = -1e9  # match-second until responsiveness returns
        # A sweep is a movement of the head that TAKES TIME.  What it found is
        # held here until the sweep completes (PLOFA_SCAN_COMMIT_DELAY).
        self.pending_found: bool = False
        self.pending_facing: float | None = None
        # HELD HEADING (2026-12-01, step 1 of the carrier-facing seam).
        # Absolute world bearing in radians of the direction this player's
        # head LAST checked.  It is a STATE, not a per-frame function:
        # while the ball is in view he tracks it; when it reaches his feet
        # the last check is frozen, so the carrier's cone at reception is
        # the result of the check he made two seconds earlier.
        self.facing: Optional[float] = None


# engine -> {player_name: _BallTrack}.  WeakKey ensures per-match trackers
# are dropped once the engine is garbage collected (seasons run thousands).
_TRACK: Any = weakref.WeakKeyDictionary()

# The held heading is published under the MATCH'S POSITION ENGINE, not the
# MatchEngine.  The decision path receives the former; ball vision receives
# the latter and can reach the former through ``engine.position_engine``.
# Keying both by the same object means no plumbing change at the call site.
_FACING: Any = weakref.WeakKeyDictionary()   # position_engine -> {name: radians}


def _publish_facing(engine: Any, pname: str, track: "_BallTrack") -> None:
    """Make this player's held heading visible to the on-ball decision path."""
    if track.facing is None:
        return
    try:
        pe = getattr(engine, "position_engine", None)
        if pe is None:
            return
        _FACING.setdefault(pe, {})[pname] = float(track.facing)
    except (TypeError, AttributeError):
        # Non-weakrefable position engine — degrade to the old forward cone.
        return


def _unwrap_pe(position_engine: Any) -> Any:
    """Resolve the underlying real PositionEngine if wrapped in a perception proxy."""
    seen = set()
    cur = position_engine
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        inner = getattr(cur, "_engine", None)
        if inner is None:
            break
        cur = inner
    return cur


def facing_for(position_engine: Any, pname: str,
               default: Optional[float] = None) -> Optional[float]:
    """The player's last held head bearing (world radians), or ``default``.

    ``default=None`` is the honest answer for a player who has never scanned
    (on-ball carrier, GK, fresh substitute): the caller then keeps the old
    constant forward cone, so an unlearned head is byte-identical to legacy.
    """
    pe = _unwrap_pe(position_engine)
    try:
        held = _FACING.get(pe)
    except (TypeError, AttributeError):
        return default
    if not held:
        return default
    return held.get(pname, default)


def clear_caches() -> None:
    """Drop all per-engine ball trackers and held headings (tests)."""
    _TRACK.clear()
    _FACING.clear()


def set_held_facing(position_engine: Any, pname: str, radians: float) -> None:
    """Publish a head direction the ON-BALL scan produced (2026-12-11).

    The off-ball tracker keeps the heading while the ball is in flight; once
    the ball is at his feet the carrier stops tracking it and starts looking
    at the space (that is the whole point of a shoulder check). The sweep
    ends with the head WHERE IT ENDED, so the next touch begins from that
    bearing instead of snapping back to the last ball position.
    """
    pe = _unwrap_pe(position_engine)
    try:
        _FACING.setdefault(pe, {})[pname] = float(radians)
    except (TypeError, AttributeError):
        return


def _tracks_for(engine: Any) -> Dict[str, _BallTrack]:
    try:
        return _TRACK.setdefault(engine, {})
    except TypeError:
        # Non-weakrefable engine (shouldn't happen) — degrade gracefully.
        return {}


def perceive_ball(
    engine: Any,
    pname: str,
    player: Any,
    attacks_right: bool,
    true_x: float,
    true_y: float,
    minute: float,
) -> Tuple[float, float, bool, float]:
    """The player's perceived ball ``(px, py, visible_now, sigma)``.

    When ball-vision is disabled (or geometry is missing / an exception
    occurs) returns the TRUE ball with ``visible_now=True`` — byte-identical
    to the pre-ball-vision engine.  ``sigma`` is the running uncertainty (m).
    """
    cfg = get_perception_config()
    if not cfg.ball_vision:
        return true_x, true_y, True, 0.0
    try:
        st = engine.position_engine.states.get(pname)
        if st is None:
            return true_x, true_y, True, 0.0
        rx, ry = st.current_x, st.current_y
    except Exception:
        return true_x, true_y, True, 0.0

    track = _tracks_for(engine).setdefault(pname, _BallTrack())

    # ── Visibility (head-turn + scan-aware + peripheral) (2026-10-27) ──
    # Previously this used the constant `_forward_angle`, so a defender
    # with the ball behind him was permanently blind and never checked his
    # shoulder.  Now the full human perception stack:
    #   1. Head turns toward the ball when it's behind (shoulder check).
    #   2. Periodic full scan sweeps widen effective FOV for ~0.35 s.
    #   3. Peripheral vision catches movement outside the central FOV.
    #   4. Fatigue degrades scan cadence, perception power, and accuracy.
    #   5. Sprinting narrows the FOV (tunnel vision).
    #   6. Scanning costs a brief window of reduced forward responsiveness.
    try:
        dist = float(np.hypot(true_x - rx, true_y - ry))
        base_fov_deg = float(cfg.ball_fov_deg)
        # Fatigue (0-1): derived from stamina attribute + match minute so a
        # player deep in the second half with poor stamina perceives worse.
        _dna = getattr(player, "dna", None)
        _phys = getattr(_dna, "physical", None)
        _stamina = float(getattr(_phys, "stamina", 65.0))
        _stamina_norm = max(0.0, min(1.0, _stamina / 100.0))
        _match_frac = max(0.0, min(1.15, minute / 90.0))
        fatigue = max(0.0, min(1.0, _match_frac * (1.35 - _stamina_norm)))
        # Approximate sprint speed from spatial state velocity if available.
        st_obj = engine.position_engine.states.get(pname)
        spd = float(np.hypot(
            getattr(st_obj, "velocity_x", 0.0),
            getattr(st_obj, "velocity_y", 0.0),
        )) if st_obj is not None else 0.0
        # Sprint + pressure tunnel vision
        fov_deg = _tunnel_vision_fov(base_fov_deg, spd)
        fov_rad = np.deg2rad(fov_deg)
        # Mental scale with fatigue degradation
        power, acc = _mental_scale(player, fatigue=fatigue)
        radius = float(cfg.ball_radius) * (0.5 + 0.5 * power)
        # Per-player head-turn toward the LAST-KNOWN ball position, not
        # the true position.  A player who has seen the ball before turns
        # his head toward where he REMEMBERS it being — trying to re-acquire
        # it.  A player who has never seen it faces forward (attacking
        # direction) by default.  This is critical: the true ball at 169°
        # behind is unreachable by neck turn; the last-known ball (which is
        # at a more recent, closer position) is a realistic look target.
        _look_x = track.x if track.seen else true_x
        _look_y = track.y if track.seen else true_y
        _head_facing = _facing_angle(player, rx, ry,
                                     _look_x, _look_y, attacks_right,
                                     fov_half=fov_rad / 2.0)
        bearing = _bearing_diff(rx, ry, true_x, true_y, _head_facing)
        visible = (dist <= radius) and abs(bearing) <= fov_rad / 2.0
        # HELD HEADING: while the ball is in view and more than a body-length
        # away, the eyes track it.  When it arrives at his feet the last
        # check is FROZEN — a fresh neck twist toward the ball at his feet
        # is exactly the fiction the carrier-facing seam removes.  A scan
        # overwrite below is the only other writer.
        # Only a REAL player (with DNA) sets the held heading.  The movement
        # integrator calls perceive_ball with a name/position stub and no
        # mental attributes; letting that stub overwrite the heading would
        # quietly replace an elite reader's check with a default 60/60 neck.
        _has_dna = hasattr(player, "dna")
        if visible and dist >= 2.0 and _has_dna:
            track.facing = float(_head_facing)
            _publish_facing(engine, pname, track)
        # Seconds of match clock.  `minute` arrives as MINUTES (and used to
        # arrive as a whole number, which quantised every timer on this
        # object to 60 s); every cadence below is written in seconds because
        # that is the unit a shoulder check is described in.
        now = float(minute) * 60.0
        # ── Peripheral glimpse: even outside the central FOV, the
        # periphery catches movement.  Checked BEFORE the scan cadence
        # because it is passive (no head movement required).
        # Seeded on the TICK, not the minute: this used to be
        # f"{pname}:glimpse:{minute:.0f}", one seed per match-minute, so the
        # same player either glimpsed for a whole minute or never — a
        # "random glance" that was frozen in place.
        if not visible:
            _glimpse_rng = np.random.default_rng(
                (int(cfg.seed) * 2654435761
                 + zlib.crc32(f"{pname}:glimpse:{now:.0f}".encode("utf-8")))
                & 0xFFFFFFFF)
            visible = _peripheral_glimpse(
                bearing, fov_rad, power, rng=_glimpse_rng)
        # ── Scan cadence: periodic head sweeps to check blind spots.
        # Fatigue slows the cadence: a gassed player scans less often.
        #
        # THE CADENCE IS THE REAL ONE, ONCE THE UNITS ARE RIGHT.  The old
        # expression 1/(0.2 + 0.6*power) evaluates to ~1.7 for a typical
        # player, which is 0.6 sweeps per SECOND — the elite rate from
        # Jordet et al.  It was being compared against `minute`, so it fired
        # 0.6 times per minute instead.  Same formula, unit bug.
        fatigue_scan_mult = 1.0 - 0.50 * fatigue  # 0.5x at max fatigue
        scan_interval_s = 1.0 / max(0.05, (0.2 + power * 0.6) * fatigue_scan_mult)
        # A scan is a movement of the head that TAKES TIME: the sweep's finding
        # may only be used once the sweep has completed (scan_busy_until).  A
        # decision made at the instant the sweep starts cannot already know
        # what it found.  PLOFA_SCAN_COMMIT_DELAY=0 restores immediate use.
        _commit_delay = os.environ.get("PLOFA_SCAN_COMMIT_DELAY", "1") != "0"
        if track.in_scan and (now - track.last_scan_time >= track.scan_duration):
            track.in_scan = False  # sweep complete
            if _commit_delay:
                if track.pending_found:
                    _pb = _bearing_diff(rx, ry, true_x, true_y,
                                        float(track.pending_facing))
                    if abs(_pb) <= fov_rad / 2.0:
                        visible = True
                if _has_dna and track.pending_facing is not None:
                    track.facing = float(track.pending_facing)
                    _publish_facing(engine, pname, track)
            track.pending_found = False
            track.pending_facing = None
        if (not visible) and (now - track.last_scan_time >= scan_interval_s):
            # Start a scan: wider FOV sweep, costs forward responsiveness.
            track.last_scan_time = now
            track.in_scan = True
            track.scan_busy_until = now + track.scan_duration
            # During a scan the player sweeps his head in an arc, checking
            # both shoulders.  The scan checks three bearings: the current
            # head-facing direction, plus separate left and right extreme
            # sweeps (each capped by the max head-turn limit).  If the ball
            # is visible at ANY of these bearings, the scan finds it.
            #
            # THE DETECTION CONE IS HIS REAL ONE.  This used to test each
            # sweep with a 90° half-angle, i.e. ±170° of coverage from three
            # bearings — a sweep that could not fail, which made scanning a
            # formality rather than a glance.  The cone below is the same
            # fov_rad/2 the forward view uses, so a ball in the wedge
            # directly behind is genuinely not found by a neck turn.
            scan_fov_half = fov_rad / 2.0
            # Maximum head turn from the forward axis that the player can
            # achieve during a deliberate scan sweep.
            _max_turn = _MAX_HEAD_TURN_RAD
            _forward = 0.0 if attacks_right else np.pi
            _look_toward = np.arctan2(_look_y - ry, _look_x - rx)
            _look_diff = (_look_toward - _forward + np.pi) % (2 * np.pi) - np.pi
            # Sweep: the player checks in three directions — a left extreme,
            # a right extreme, and the natural head-turn direction.
            _sweep_angles = []
            # Natural turn (toward last-known ball)
            _natural_turn = np.clip(_look_diff, -_max_turn, _max_turn)
            _sweep_angles.append(_forward + _natural_turn)
            # Left extreme (full left shoulder check)
            _sweep_angles.append(_forward - _max_turn)
            # Right extreme (full right shoulder check)
            _sweep_angles.append(_forward + _max_turn)
            _found_sw = None
            for _sw in _sweep_angles:
                _sw_bearing = _bearing_diff(rx, ry, true_x, true_y, _sw)
                if abs(_sw_bearing) <= scan_fov_half:
                    _found_sw = _sw
                    break
            # The head STAYS where the sweep ended.  If nothing was found it
            # remains at the natural check toward the last-known ball; if a
            # sweep found the ball it stays on that bearing.  This is the
            # state the player carries into the next decision -- including
            # the moment he receives the ball.  It is held as PENDING until
            # the sweep completes, unless the timing gate is off.
            _head_after = (_found_sw if _found_sw is not None
                           else (_forward + _natural_turn))
            track.pending_found = _found_sw is not None
            track.pending_facing = float(_head_after)
            if not _commit_delay:
                if track.pending_found:
                    visible = True
                if _has_dna:
                    track.facing = float(_head_after)
                    _publish_facing(engine, pname, track)
    except Exception:
        visible = True  # no geometry confidence -> optimistically seen

    if visible:
        # Distance-degraded read: further = fuzzier, elite mental = sharper.
        sigma = float(cfg.ball_noise) * (1.0 - acc) * (0.4 + 0.6 * dist / max(radius, 1.0))
        # Refresh the last-known state: while the ball is in sight the
        # tracker stays current, so staleness only accrues while blind.
        track.x, track.y, track.t, track.seen = true_x, true_y, minute, True
        return true_x, true_y, True, sigma

    # ── Out of sight: "last known" + growing uncertainty ────
    if not track.seen:
        # Nothing to remember yet — trust the ball until we've lost it once.
        track.x, track.y, track.t, track.seen = true_x, true_y, minute, True
        sigma = float(cfg.ball_noise) * (1.0 - acc)
        return true_x, true_y, True, sigma

    elapsed = max(0.0, minute - track.t)
    sigma = float(cfg.ball_noise) * (1.0 - acc) + (
        float(cfg.ball_stale_growth) * elapsed)
    # Deterministic draw per (player, snapshot, staleness bucket) so the
    # same recalled situation always says the same thing.
    #
    # ``zlib.crc32`` not ``hash()``: a ``hash()`` of a str is salted by
    # PYTHONHASHSEED, so the same fixture replayed under a different hash seed
    # recalled the ball differently and produced a different match. Measured:
    # identical seed + varied PYTHONHASHSEED gave three different matches;
    # pinning =0 gave three identical ones. crc32 is stable in every process,
    # forever -- the same discipline position_engine.py:2481, world/squads.py
    # and world/proof.py already follow.
    ident = f"{pname}:{minute:.1f}:{elapsed:.1f}"
    rng = np.random.default_rng(
        (int(cfg.seed) * 2654435761
         + zlib.crc32(ident.encode("utf-8"))) & 0xFFFFFFFF)
    px = track.x + float(rng.normal(0.0, sigma))
    py = track.y + float(rng.normal(0.0, sigma))
    return px, py, False, sigma


def movement_ball(
    engine: Any,
    pname: str,
    position: str,
    attacks_right: bool,
    true_x: float,
    true_y: float,
    minute: float,
) -> Tuple[float, float]:
    """The (px, py) an off-ball player's INDIVIDUAL physics acts on.

    This is the single seam the engine's movement integrator calls every
    tick (chase trigger/resustain + involvement gate).  It is deliberately
    NARROW: only the player's own physic-y read of the ball — team SHAPE
    compaction keeps the true ball (real teams shift shape by voice).

    Disabled (PLOFA_BALL_VISION=0 or PLOFA_BALL_VISION_MOVEMENT=0, or any
    geometry error) returns the TRUE ball so the movement feed is
    byte-identical to the pre-honesty engine.
    """
    cfg = get_perception_config()
    if not (cfg.ball_vision and cfg.ball_vision_movement):
        return true_x, true_y
    try:
        from types import SimpleNamespace
        view = SimpleNamespace(name=pname, position=position)
        px, py, _seen, _sigma = perceive_ball(
            engine, pname, view, attacks_right, true_x, true_y, minute)
        return float(px), float(py)
    except Exception:
        return true_x, true_y