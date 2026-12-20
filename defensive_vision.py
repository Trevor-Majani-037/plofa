"""DEFENSIVE VISION (2026-12-18) — defenders and keepers read the game with
their own eyes and their own football brain.

Why this module exists
----------------------
The on-ball seam got honest eyes first (`ball_vision.py`, `onball_vision.py`).
The defensive side kept an omniscient shortcut: `ThreatEngine.danger_at(team)`
knows the TRUE ball x/y from the last timeline event, and `_modulate_danger_
perception` only nudged that number with a ball_vision track.  A 67-rated
centre-back and a 90-rated one read the same omniscient ball, and the threat
engine effectively chose when they panicked and hacked it away.

This module replaces that shortcut with a per-player defensive read:

1. **Own eyes.**  The acting defender/keeper's ball estimate comes from
   `ball_vision.perceive_ball` using his OWN FOV cone, scan cadence, head
   turn, peripheral glimpse and last-known memory — the same stack the
   carrier and off-ball runners already use.  He defends/attacks the goal
   his team actually defends (`position_engine.team_attacks_right`), so
   facing and threat direction mirror correctly for both ends.
2. **Own football brain (DNA).**  `read_rating(player)` blends the DNA
   defending attributes (`tackling`, `marking`, `interceptions`,
   `blocking`, `clearances`) or keeper attributes (`positioning_gk`,
   `sweeping`, `reflexes`, `handling`, `communication`, `diving`,
   `aerial_gk`) with the mental reading group (`anticipation`, `decisions`,
   `composure`, `positioning`, `concentration`, `geometric_awareness`,
   `vision`) and aerial dominance.  A 90-rated defender does not merely
   arrive at the same danger number as a 67-rated one:
   * his estimate is sharper (smaller deterministic read sigma);
   * he stays calmer under uncertainty (smaller panic multiplier);
   * he calibrates uncertain danger more conservatively.
3. **Mental clearance-zone targets.**  `clearance_target` gives a defender
   a chosen zone for the clearance (touchline / into the stands when the
   danger is near his own goal; upfield/channel when the ball is far and
   there is a counter to launch).  `DefensiveChain` consumes it for the
   landing point and metadata, and a high-danger target raises the
   touchline share so the existing throw-in restart fires like real
   football instead of almost never.

Env
---
`PLOFA_DEF_VISION=1` (default ON) enables the player's own defensive read.
Set `0` to restore the byte-identical legacy engine for A/B work.
"""
from __future__ import annotations

import math
import os
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

import ball_vision
from perception import get_perception_config
from threat_engine import assess

#: Default ON since 2026-12-18.  Set PLOFA_DEF_VISION=0 for the legacy arm.
DEF_VISION = os.environ.get("PLOFA_DEF_VISION", "1") != "0"


def enabled() -> bool:
    # Read the environment lazily as well: A/B probes flip the gate in one
    # process-per-match child, and tests use monkeypatch.setenv.
    if os.environ.get("PLOFA_DEF_VISION", "1") == "0":
        return False
    return bool(DEF_VISION) or os.environ.get("PLOFA_DEF_VISION", "1") != "0"


def material_attempt() -> bool:
    """Whether the ATTEMPT to defend is triggered by the material situation.

    The split the owner asked for (2026-12-18): an attacking team creating a
    real chance should really force a defensive response, so the probability
    that a defender attempts a clearance is keyed to the true situation.  The
    defender's BELIEF still owns which act he chooses and how well he executes
    it.  Set PLOFA_DEF_MATERIAL_ATTEMPT=0 to key the attempt to his belief
    instead (the pure own-eyes arm).
    """
    return os.environ.get("PLOFA_DEF_MATERIAL_ATTEMPT", "1") != "0"


class _PEProxy:
    """Minimal engine wrapper for callers that only have a PositionEngine.

    ``ball_vision.perceive_ball`` expects an object with ``.position_engine``
    and keys its per-match track store on it.  Set-piece / cross clearance
    call sites only receive ``position_engine``, so we keep one stable proxy
    per PositionEngine (attached to the PE) so last-known memory, scan state
    and held heading survive across calls.
    """
    # __weakref__ is load-bearing: ball_vision keys its per-player track store
    # on a WeakKeyDictionary, so a proxy that cannot be weakly referenced
    # silently loses every last-known ball position between calls.
    __slots__ = ("position_engine", "__weakref__")

    def __init__(self, pe: Any) -> None:
        self.position_engine = pe


def _perception_engine(engine: Any) -> Any:
    """Accept either a MatchEngine or a PositionEngine and return the object
    ``ball_vision`` should key its tracks on."""
    if engine is None:
        return None
    if hasattr(engine, "position_engine"):
        return engine
    if hasattr(engine, "states") and hasattr(engine, "team_rosters"):
        proxy = getattr(engine, "_def_vision_proxy", None)
        if proxy is None:
            proxy = _PEProxy(engine)
            try:
                setattr(engine, "_def_vision_proxy", proxy)
            except Exception:
                pass
        return proxy
    return engine


# ─────────────────────────────────────────────
# DNA → defensive read rating
# ─────────────────────────────────────────────

#: Weights for an outfield defender's read.  Defending attributes dominate
#: (the user's question: a 90-rated defender in *defending* must read danger
#: differently from 67 or 80), with mental anticipation/composure/decisions
#: and aerial dominance supplying the rest.
_OUTFIELD_DEF_WEIGHTS = {
    "tackling": 0.20,
    "marking": 0.18,
    "interceptions": 0.22,
    "blocking": 0.10,
    "clearances": 0.30,
}
_OUTFIELD_MENTAL_WEIGHTS = {
    "anticipation": 0.22,
    "decisions": 0.20,
    "positioning": 0.18,
    "composure": 0.14,
    "concentration": 0.10,
    "geometric_awareness": 0.10,
    "vision": 0.06,
}

#: Goalkeeper read: positioning/sweeping/command of the area plus the same
#: mental reading group.  Reflexes/handling/diving are the physical last
#: line; `positioning_gk` and `sweeping` are what let a keeper understand
#: the threat before the shot is struck.
_GK_ATTR_WEIGHTS = {
    "positioning_gk": 0.22,
    "sweeping": 0.18,
    "reflexes": 0.16,
    "handling": 0.14,
    "communication": 0.12,
    "diving": 0.10,
    "aerial_gk": 0.08,
}
_GK_MENTAL_WEIGHTS = {
    "anticipation": 0.22,
    "decisions": 0.20,
    "positioning": 0.18,
    "composure": 0.14,
    "concentration": 0.10,
    "geometric_awareness": 0.10,
    "vision": 0.06,
}


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(v)))


def _attr(obj: Any, name: str, default: float = 50.0) -> float:
    if obj is None:
        return float(default)
    val = getattr(obj, name, None)
    if val is None:
        return float(default)
    try:
        return float(val)
    except (TypeError, ValueError):
        return float(default)


def _weighted(obj: Any, weights: Dict[str, float], default: float = 50.0) -> float:
    tot = 0.0
    acc = 0.0
    for key, w in weights.items():
        acc += _attr(obj, key, default) * w
        tot += w
    return (acc / tot) if tot else float(default)


def _position_of(player: Any) -> str:
    if player is None:
        return ""
    pos = getattr(player, "position", None)
    if pos:
        return str(pos).upper()
    dna = getattr(player, "dna", None)
    pos = getattr(dna, "position", None)
    if pos:
        return str(pos).upper()
    return ""


def is_goalkeeper(player: Any) -> bool:
    return _position_of(player) == "GK"


def read_rating(player: Any) -> float:
    """Defensive threat-understanding rating (0-100) derived from DNA.

    Outfield: 65% defending attributes + 27% mental reading + 8% aerial
    dominance.  Goalkeeper: 65% keeper attributes + 35% mental reading.
    Missing DNA returns the population default 50.
    """
    dna = getattr(player, "dna", None)
    if dna is None:
        return 50.0
    mental = getattr(dna, "mental", None)
    if is_goalkeeper(player):
        gk = getattr(dna, "gk_attrs", None)
        gk_avg = _weighted(gk, _GK_ATTR_WEIGHTS)
        ment_avg = _weighted(mental, _GK_MENTAL_WEIGHTS)
        rating = 0.65 * gk_avg + 0.35 * ment_avg
    else:
        dfd = getattr(dna, "defending", None)
        dfd_avg = _weighted(dfd, _OUTFIELD_DEF_WEIGHTS)
        ment_avg = _weighted(mental, _OUTFIELD_MENTAL_WEIGHTS)
        aerial = _attr(dna, "aerial_dominance", 50.0)
        rating = 0.65 * dfd_avg + 0.27 * ment_avg + 0.08 * aerial
    return round(_clamp(rating, 0.0, 100.0), 2)


def read_quality(player: Any) -> float:
    """Normalised (0-1) read quality from :func:`read_rating`."""
    return _clamp(read_rating(player) / 100.0)


def press_readiness(player: Any) -> float:
    """0-1 willingness and ability to COMMIT to a press, from DNA.

    Pressing is a decision with a body cost, not a team coin: work rate and
    aggression supply the appetite, anticipation / decisions / concentration
    the timing (pressing at the wrong moment is worse than not pressing),
    stamina and acceleration the capacity to arrive, and the high-press
    tendency the habit.  The engine used to roll ONE probability per team and
    hand the press to a role table; this is what lets each defender decide
    for himself.
    """
    dna = getattr(player, "dna", None)
    if dna is None:
        return 0.5
    mental = getattr(dna, "mental", None)
    phys = getattr(dna, "physical", None)
    tend = getattr(dna, "tendencies", None)
    work = _attr(mental, "work_rate", 65.0)
    aggr = _attr(mental, "aggression", 55.0)
    antic = _attr(mental, "anticipation", 60.0)
    dec = _attr(mental, "decisions", 60.0)
    conc = _attr(mental, "concentration", 60.0)
    stam = _attr(phys, "stamina", 65.0)
    acc = _attr(phys, "acceleration", 60.0)
    high = float(getattr(tend, "presses_high", 0.4) or 0.0) * 100.0
    score = (work * 0.22 + aggr * 0.12 + antic * 0.18 + dec * 0.14
             + conc * 0.10 + stam * 0.12 + acc * 0.06 + high * 0.06)
    return _clamp(score / 100.0)


# ─────────────────────────────────────────────
# Per-player defensive read
# ─────────────────────────────────────────────

@dataclass
class DefensiveRead:
    """What one defender/keeper currently believes about the ball & threat."""
    name: str
    rating: float = 50.0
    quality: float = 0.5
    perceived_x: float = 0.0
    perceived_y: float = 0.0
    true_x: float = 0.0
    true_y: float = 0.0
    visible: bool = True
    sigma: float = 0.0
    certainty: float = 1.0
    danger: float = 0.0
    perception_mult: float = 1.0
    own_goal_x: float = 0.0
    attacks_right: bool = True
    distance_from_goal: float = 0.0
    seen_age_s: float = 0.0
    is_gk: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)

    def as_meta(self) -> Dict[str, Any]:
        return {
            "def_read_rating": round(self.rating, 1),
            "def_read_quality": round(self.quality, 3),
            "def_seen": bool(self.visible),
            "def_certainty": round(self.certainty, 3),
            "def_perceived_x": round(self.perceived_x, 1),
            "def_perceived_y": round(self.perceived_y, 1),
            "def_danger": round(self.danger, 1),
            "def_panic_mult": round(self.perception_mult, 3),
        }


def _near_counts(engine: Any, defending_team: str, x: float, y: float,
                 radius: float = 8.0) -> Tuple[int, int]:
    """(attackers_near, defenders_near) around a point — team-level shape,
    the same aggregate cue a defender gets from bodies around the ball."""
    pe = getattr(engine, "position_engine", None)
    if pe is None:
        return 0, 0
    r2 = radius * radius
    att = dfd = 0
    try:
        rosters = getattr(pe, "team_rosters", {}) or {}
        states = getattr(pe, "states", {}) or {}
        for team, names in rosters.items():
            n = 0
            for nm in names:
                st = states.get(nm)
                if st is None or getattr(st, "position", "") == "GK":
                    continue
                if (st.current_x - x) ** 2 + (st.current_y - y) ** 2 <= r2:
                    n += 1
            if team == defending_team:
                dfd = n
            else:
                att = max(att, n)
    except Exception:
        return 0, 0
    return att, dfd


def _read_noise(name: str, minute: float, base_x: float, base_y: float,
                sigma: float) -> Tuple[float, float]:
    """Deterministic per-player read error (metres), scaled by ``sigma``."""
    if sigma <= 0.0:
        return 0.0, 0.0
    ident = f"{name}:{minute:.1f}:{base_x:.1f}:{base_y:.1f}"
    cfg = get_perception_config()
    rng = np.random.default_rng(
        (int(cfg.seed) * 2654435761
         + zlib.crc32(ident.encode("utf-8"))) & 0xFFFFFFFF)
    return float(rng.normal(0.0, sigma)), float(rng.normal(0.0, sigma))


def perceive_defensive_threat(
    engine: Any,
    player: Any,
    defending_team: str,
    true_x: float,
    true_y: float,
    minute: float,
    *,
    pname: Optional[str] = None,
    attacks_right: Optional[bool] = None,
    own_goal_x: Optional[float] = None,
    approach: float = 1.0,
) -> DefensiveRead:
    """The player's own read of the ball and threat, from eyes + DNA.

    ``minute`` is the continuous match clock in minutes
    (``state.match_clock_s / 60.0``) so ball_vision's seconds-based scan
    cadence and staleness behave as designed.

    Gracefully degrades to the TRUE ball / neutral 1.0 multiplier whenever
    geometry or DNA is missing — defensive vision must never kill a match.
    """
    name = pname or str(getattr(player, "name", "") or "")
    rating = read_rating(player)
    quality = _clamp(rating / 100.0)
    is_gk = is_goalkeeper(player)

    # Accept either a MatchEngine or a bare PositionEngine (set-piece /
    # recovery sites only carry the latter).  The proxy keeps one stable
    # track store per PositionEngine.
    engine = _perception_engine(engine)
    pe = getattr(engine, "position_engine", None)
    if attacks_right is None:
        if pe is not None and hasattr(pe, "team_attacks_right"):
            attacks_right = bool(pe.team_attacks_right.get(defending_team, True))
        else:
            attacks_right = True
    if own_goal_x is None:
        # A team's own goal is at x=0 when it attacks right, x=105 when left.
        own_goal_x = 0.0 if attacks_right else 105.0

    if player is None or not name:
        a = assess(true_x, true_y, own_goal_x, approach=approach)
        return DefensiveRead(
            name=name, rating=rating, quality=quality,
            perceived_x=float(true_x), perceived_y=float(true_y),
            true_x=float(true_x), true_y=float(true_y),
            visible=True, danger=a.level,
            own_goal_x=float(own_goal_x),
            attacks_right=bool(attacks_right),
            distance_from_goal=a.dist_to_goal,
            is_gk=is_gk,
        )

    px, py, visible, sigma = ball_vision.perceive_ball(
        engine, name, player, bool(attacks_right),
        float(true_x), float(true_y), float(minute))

    # Contact knowledge: a defender engaging a ball within two metres knows
    # exactly where it is -- the same "ball at his feet" guard `_facing_angle`
    # uses.  Without this a man tackling/clearing a ball just behind his
    # shoulder would be modelled as blind and under-react in his own box.
    near_contact = False
    try:
        st = pe.states.get(name) if pe is not None else None
        if st is not None and math.hypot(
                float(st.current_x) - float(true_x),
                float(st.current_y) - float(true_y)) <= 2.0:
            px, py, visible, sigma = float(true_x), float(true_y), True, 0.0
            near_contact = True
    except Exception:
        pass

    # ── Staleness / certainty ─────────────────────────────────────────
    elapsed_min = 0.0
    had_track = False
    try:
        track = ball_vision._tracks_for(engine).get(name)
        if track is not None and getattr(track, "seen", False):
            had_track = True
            elapsed_min = max(0.0, float(minute) - float(track.t))
            if visible:
                elapsed_min = 0.0
    except Exception:
        pass
    seen_age_s = elapsed_min * 60.0
    if not visible and not had_track:
        # perceive_ball's "never seen" fallback returns the true ball as a
        # bootstrap; treat it as a blind first read rather than sight.
        elapsed_min = 0.0

    # ── DNA-scaled read error around the perceived ball ───────────────
    # Even with eyes on the ball, a poor reader's distance/angle read is
    # slightly fuzzier.  Out of sight the error grows with staleness and
    # with (1 - defending rating).  Deterministic per snapshot.
    dna_sigma = 0.18 + 0.55 * (1.0 - quality)
    if not visible:
        dna_sigma *= 1.6 + min(3.5, seen_age_s / 2.0)
    dx, dy = _read_noise(name, float(minute), px, py, dna_sigma)
    est_x = _clamp(px + dx, 0.0, 105.0)
    est_y = _clamp(py + dy, 0.0, 68.0)

    att_near, def_near = _near_counts(engine, defending_team, est_x, est_y)
    assessment = assess(
        est_x, est_y, own_goal_x,
        attackers_near=att_near, defenders_near=def_near,
        approach=approach,
    )

    # ── Certainty / panic / calibration ───────────────────────────────
    if visible:
        certainty = _clamp(1.0 / (1.0 + 0.10 * float(sigma)), 0.5, 1.0)
    else:
        certainty = _clamp(
            1.0 / (1.0 + 0.40 * float(sigma) + 0.12 * seen_age_s),
            0.05, 1.0)
    composure = _clamp(
        _attr(getattr(getattr(player, "dna", None), "mental", None),
              "composure", 50.0) / 100.0)
    # Better readers (defending / GK positioning / anticipation) panic less
    # and calibrate an uncertain picture more calmly than weak ones.
    panic_base = _clamp(
        (0.75 - 0.35 * composure) * (1.25 - 0.75 * quality),
        0.0, 0.50)
    perception_mult = 1.0 + panic_base * (1.0 - certainty)
    uncertainty = 1.0 - certainty
    calibration = 1.0 + (0.55 - quality) * uncertainty * 1.10
    danger = _clamp(assessment.level * perception_mult * calibration, 0.0, 100.0)

    return DefensiveRead(
        name=name, rating=rating, quality=quality,
        perceived_x=est_x, perceived_y=est_y,
        true_x=float(true_x), true_y=float(true_y),
        visible=bool(visible), sigma=float(sigma), certainty=certainty,
        danger=round(danger, 2), perception_mult=round(perception_mult, 4),
        own_goal_x=float(own_goal_x), attacks_right=bool(attacks_right),
        distance_from_goal=assessment.dist_to_goal,
        seen_age_s=seen_age_s, is_gk=is_gk,
        extra={"assessment_level": assessment.level,
               "dna_sigma": dna_sigma, "had_track": had_track,
               "near_contact": near_contact},
    )


# ─────────────────────────────────────────────
# Mental clearance-zone targets
# ─────────────────────────────────────────────

#: Danger bands at which a defender's clearance target changes intent.
CLEAR_TOUCHLINE_DANGER = 60.0
CLEAR_CALM_DANGER = 35.0


@dataclass
class ClearanceTarget:
    """A defender's chosen clearance zone for this act."""
    zone: str                 # "touchline" | "upfield"
    touchline_y: float        # nearest/selected touchline (0 or 68)
    touchline_prob: float     # probability a clean clearance goes out there
    quality: float = 0.5
    rating: float = 50.0
    danger: float = 0.0

    def as_meta(self) -> Dict[str, Any]:
        return {
            "zone_target": self.zone,
            "touchline_y": round(self.touchline_y, 1),
            "touchline_prob": round(self.touchline_prob, 3),
            "read_rating": round(self.rating, 1),
        }


def clearance_target(
    player: Any,
    own_goal_x: float,
    danger: float,
    ball_y: float,
) -> ClearanceTarget:
    """Pick a defender's mental clearance zone from perceived danger + DNA.

    * High perceived danger near our goal -> **touchline** (into the stands): a
      throw-in relieves the box and there is no second ball in Zone 14.
    * Low perceived danger (ball not near our goal) -> **upfield**: the
      defender is calm enough to clear toward the channels and launch a
      counter rather than blindly hacking it out.
    * The DNA reading quality sharpens the choice: elite clearers find the
      touchline more reliably under pressure and keep their head upfield when
      calm; weak clearers panic toward the nearest line more often.
    """
    rating = read_rating(player)
    quality = _clamp(rating / 100.0)
    d = _clamp(danger, 0.0, 100.0)
    if d >= CLEAR_TOUCHLINE_DANGER:
        base = 0.68
        p = base + 0.20 * (quality - 0.5)
        zone = "touchline"
    elif d >= CLEAR_CALM_DANGER:
        base = 0.48
        p = base + 0.16 * (quality - 0.5)
        zone = "touchline" if quality >= 0.62 else "upfield"
    else:
        base = 0.25
        p = base - 0.10 * (quality - 0.5)
        zone = "upfield"
    p = _clamp(p, 0.05, 0.78)
    touchline_y = 0.0 if float(ball_y) <= 34.0 else 68.0
    return ClearanceTarget(
        zone=zone, touchline_y=touchline_y, touchline_prob=p,
        quality=quality, rating=rating, danger=d,
    )
