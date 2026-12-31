"""Own-eyes marking system: zonal / man-to-man / mixed hybrid (2026-12-28).

The defensive block used to be purely geometric (ball-relative coordinates),
then gained a once-per-minute true-coordinate assignment
(``marking.MarkingEngine.assign`` inside ``PositionEngine.defensive_block``)
and a scripted CB striker press.  None of those is the player's own read:
the assignment solver sees every attacker's TRUE coordinates, runs once a
minute, and the per-tick shape layer then overwrites its target anyway.

This module is the true marking layer, built on the same own-eyes path as
every other player read in the tree:

    own eyes (``fullback_support.build_fb_read`` -> ``perceive_offball_scene``
              cone/range scan + actor working memory, ``ball_vision`` for the
              ball)
        -> own claim score for each attacker HE KNOWS
        -> deterministic team clearing (one attacker, one marker) with
           hysteresis / handover
        -> own goal-side target on the believed attacker.

A defender can only claim an opponent that is in his perceived read (seen in
cone/range or remembered from the last few seconds).  An opponent nobody can
see is UNMARKED; moving an unseen opponent's true position changes nothing.

Schemes (owned by the team profile / style, or forced by env for A/B):

* ``zonal``  - the shape layer owns positioning; a defender picks up a visible
  attacker only inside his own defensive third (zone depth) and close to him.
  Once the man leaves the zone/range the claim is released and the defender
  returns to his zonal shape.
* ``man``    - persistent defender<->attacker assignments once an attacker is
  within the man-marking range; the marker follows goal-side across the pitch
  (range is wider than zonal).  Handover happens when the marker is beaten
  (attacker is goal-side of him) and a better-placed team-mate can take over.
* ``hybrid`` - zonal base plus targeted marks on priority threats: inside the
  zone it behaves like zonal; outside the zone only attackers above the threat
  gate are marked, and at most ``HYBRID_MAX_OUTSIDE_MARKS`` of them.

Flag: ``PLOFA_MARKING_SYSTEM`` is ON by default (owner decision 2026-12-29),
in ``auto`` mode: the team profile/style picks the scheme.  ``=0 / false / no /
off`` (or empty) disables the layer and restores the byte-identical legacy
path.  ``=1`` (or ``auto``) is the explicit form of the default;
``=zonal`` / ``=man`` / ``=hybrid`` enables and forces that scheme for every
team.  ``PLOFA_MARKING_SCHEME`` overrides the scheme choice globally when the
layer is enabled.

Velocity-aware tracking (2026-12-29, ``PLOFA_MARKING_VELOCITY`` default ON,
``=0`` restores the static target path): the goal-side spot is computed
against the believed attacker's short-horizon predicted position from the
defender's own perceived motion cue (``FBRead.opp_vel`` <- onball_vision
``motion_cue``: sighting-change velocity with confidence that decays with
memory age).  No true engine velocity is read; unseen opponents have no cue
and no claim.  The lead horizon is bounded, speed-clamped and scaled by cue
confidence and read quality, and the projection is mirror-exact.

No global RNG is used anywhere: every tie is broken by name and every decision
is a pure function of the reads and the state clock.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

PITCH_X = 105.0
PITCH_Y = 68.0
CENTER_Y = 34.0

MARKING_FLAG = "PLOFA_MARKING_SYSTEM"
SCHEME_FLAG = "PLOFA_MARKING_SCHEME"
VELOCITY_FLAG = "PLOFA_MARKING_VELOCITY"

SCHEMES = ("zonal", "man", "hybrid")

#: Defenders who can claim a man (wingers / strikers do not mark in this layer;
#: the goalkeeper never does).
MARKING_ROLES = ("CB", "LB", "RB", "CDM", "CM")

# ---------------------------------------------------------------------------
# Geometry / scoring constants
# ---------------------------------------------------------------------------

# Claim ranges per scheme (metres, perceived defender -> perceived attacker).
ZONAL_RANGE_M = 16.0
MAN_RANGE_M = 26.0
HYBRID_ZONAL_RANGE_M = 16.0
HYBRID_PRIORITY_RANGE_M = 24.0

#: Retention gaps: an existing claim survives this much extra distance before
#: it is released (hysteresis against range-boundary flicker).
ZONAL_RETENTION_M = 4.0
MAN_RETENTION_M = 8.0
HYBRID_RETENTION_M = 5.0

#: Zonal base: the defensive third from the defended goal line.
ZONAL_ZONE_DEPTH_M = 35.0

#: Hybrid: attacker threat needed to be marked outside the zonal zone, and
#: the furthest from goal (final third plus a few metres) a hybrid side will
#: send a defender out to man-mark.
HYBRID_THREAT_GATE = 0.42
HYBRID_PRIORITY_DEPTH_M = 48.0
#: Hybrid: at most this many distinct outside-zone attackers are marked.
HYBRID_MAX_OUTSIDE_MARKS = 2

#: Assignment re-resolution cadence in off-ball ticks (10 Hz): claims stay
#: sticky between resolutions; 0.2 s is a reaction step, not a flicker.
RESOLVE_EVERY_TICKS = 2
#: A marking state is reset after this many ticks without defending (a
#: completed possession phase ends the previous claims' hysteresis).
STATE_RESET_TICKS = 30

#: An opponent within this distance of the believed ball is the ball carrier /
#: engaged by the press, not an off-ball marking job.
ON_BALL_EXCLUDE_M = 3.0

# Target geometry.
BASE_STANDOFF_M = 1.5         # goal-side of the man on the line to goal centre
SAG_EXTRA_M = 1.6             # poor reader sits further off (extra standoff)
ZONAL_STANDOFF_EXTRA_M = 1.0  # zonal defenders hold a little more space
BEATEN_RECOVER_M = 4.0        # beaten: drop into the goal-side pocket, not heels
GOAL_TARGET_MARGIN_X = 1.0
GOAL_TARGET_MARGIN_Y = 0.5

# Velocity-aware tracking (perceived motion cue only, never true velocity).
# The marker's goal-side spot is computed against the believed attacker's
# short-horizon predicted position: lead_s = MAX_S * confidence * (floor +
# (1-floor) * read_quality), speed clamped to a human sprint, projected point
# clamped inside the pitch.  Default ON; =0 restores the static target path.
VELOCITY_LEAD_MAX_S = 0.50
VELOCITY_CAP_MPS = 7.0
VELOCITY_CONF_MIN = 0.10
VELOCITY_RQ_FLOOR = 0.55

# Claim state thresholds (perceived defender -> perceived attacker).
TIGHT_MARK_M = 2.5
BEATEN_GAP_M = 1.5            # attacker this far goal-side of marker = beaten
TIGHT_GOALSIDE_TOL_M = 0.3

# Score weights.
ROLE_WEIGHT = 0.35
PROX_WEIGHT = 0.35
GOALSIDE_WEIGHT = 0.30
THREAT_WEIGHT = 0.35

# Hysteresis / handover.
STICKY_BONUS = 0.22           # keep an existing claim against small shifts
BEATEN_PENALTY = 0.30         # a beaten marker loses his grip on the claim

#: Style -> default scheme when the layer is enabled with ``=1``.
STYLE_SCHEME = {
    "ultra_attacking": "man",
    "attacking": "man",
    "gegenpressing": "man",
    "defensive": "zonal",
    "ultra_defensive": "zonal",
    "park_the_bus": "zonal",
    "tiki_taka": "zonal",
    "structured_possession": "zonal",
    "balanced": "hybrid",
    "wing_play": "hybrid",
    "route_one": "hybrid",
    "vertical_tiki_taka": "hybrid",
    "fluid_counter": "hybrid",
}

# Diagnostic counters (no behaviour change; touched only when the layer runs).
_MARK_PROBE = {
    "reads": 0,
    "read_none": 0,
    "errors": 0,
    "resolves": 0,
    "claims": 0,
    "no_claims": 0,
    "handovers": 0,
    "refreshes": 0,
    "refresh_missed": 0,
    "velocity_claims": 0,
    "schemes": {},
    "states": {},
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _bump(bucket: str) -> None:
    _MARK_PROBE[bucket] = _MARK_PROBE.get(bucket, 0) + 1


def _count_map(key: str, name: str) -> None:
    m = _MARK_PROBE.setdefault(key, {})
    m[name] = m.get(name, 0) + 1


# ---------------------------------------------------------------------------
# Flag / scheme selection
# ---------------------------------------------------------------------------

def _normalise_scheme(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s in ("zonal", "zone"):
        return "zonal"
    if s in ("man", "man_to_man", "man-to-man", "m2m", "man_marking"):
        return "man"
    if s in ("hybrid", "mixed", "mixed_hybrid", "mixed-hybrid"):
        return "hybrid"
    return None


def marking_mode() -> Optional[str]:
    """Return the enabled scheme request, or None when the layer is OFF.

    Unset defaults to ``"auto"`` (ON by owner decision 2026-12-29).
    ``"" / 0 / false / no / off`` -> None (legacy, byte-identical).
    ``1 / on / true / yes / auto`` -> ``"auto"`` (the team's explicit
    ``profile.marking_scheme`` then style-derived default pick the scheme).
    ``zonal`` -> ``"zonal"``; ``man`` / ``man_to_man`` -> ``"man"``;
    ``hybrid`` / ``mixed`` -> ``"hybrid"`` (forced for every team).
    """
    raw = os.environ.get(MARKING_FLAG, "1").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return None
    if raw in ("zonal", "zone"):
        return "zonal"
    if raw in ("man", "man_to_man", "man-to-man", "m2m", "man_marking"):
        return "man"
    if raw in ("hybrid", "mixed", "mixed_hybrid", "mixed-hybrid"):
        return "hybrid"
    return "auto"


def marking_enabled() -> bool:
    return marking_mode() is not None


def velocity_tracking_enabled() -> bool:
    """Perceived-velocity lead on marking targets (default ON)."""
    raw = os.environ.get(VELOCITY_FLAG, "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def env_scheme_override() -> Optional[str]:
    return _normalise_scheme(os.environ.get(SCHEME_FLAG, ""))


def scheme_for_profile(profile: Any, mode: Optional[str] = None) -> str:
    """Resolve the scheme a team defends with under the enabled layer.

    Priority: ``PLOFA_MARKING_SCHEME`` env override -> explicit flag value
    (``=zonal`` / ``=man`` / ``=hybrid``) -> ``profile.marking_scheme`` ->
    style-derived default.  With ``PLOFA_MARKING_SYSTEM=1`` (auto) the
    profile or the style decides.
    """
    if mode is None:
        mode = marking_mode()
    if mode is None:
        mode = "hybrid"
    ov = env_scheme_override()
    if ov is not None:
        return ov
    if mode in ("zonal", "man", "hybrid"):
        return mode
    explicit = _normalise_scheme(getattr(profile, "marking_scheme", None))
    if explicit is not None:
        return explicit
    style = getattr(profile, "style", None)
    raw = getattr(style, "value", style)
    if raw is not None:
        key = str(raw).strip().lower()
        if key in STYLE_SCHEME:
            return STYLE_SCHEME[key]
    return "hybrid"


# ---------------------------------------------------------------------------
# Own-eyes read (one defender)
# ---------------------------------------------------------------------------

def build_mark_read(
    engine: Any,
    team: str,
    opp_team: Optional[str],
    pname: str,
    pos: str,
    ball_x: float,
    ball_y: float,
    attacks_right: bool,
    now_s: float,
    minute: float,
    players_by_name: Optional[Dict[str, Any]] = None,
    opp_players: Optional[list] = None,
):
    """Own-eyes read for one defender (FBRead via fullback_support)."""
    _bump("reads")
    try:
        from fullback_support import build_player_read
        read = build_player_read(
            engine, team, opp_team, pname, pos, ball_x, ball_y,
            attacks_right, now_s, minute,
            players_by_name=players_by_name, opp_players=opp_players)
    except Exception:
        _bump("errors")
        read = None
    if read is None:
        _bump("read_none")
    return read


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class DefenderRead:
    """One defender's own-eyes input to the team clearing."""

    name: str
    position: str
    read: Any
    rq: float = 0.6


@dataclass
class MarkClaim:
    """One defender's resolved marking claim (perceived coordinates only)."""

    defender: str
    defender_pos: str
    attacker: str
    attacker_pos: str
    attacker_x: float
    attacker_y: float
    attacker_vx: float = 0.0
    attacker_vy: float = 0.0
    motion_conf: float = 0.0
    lead_s: float = 0.0
    score: float = 0.0
    threat: float = 0.0
    state: str = "free"          # "tight" | "free" | "beaten"
    scheme: str = "hybrid"
    sticky: bool = False
    handover_from: Optional[str] = None
    goal_side_dist: float = 0.0
    rq: float = 0.6
    target_x: float = 52.5
    target_y: float = 34.0


@dataclass
class MarkingState:
    """Per-team marking memory across ticks (claims + claim start times)."""

    claims: Dict[str, str] = field(default_factory=dict)
    since: Dict[str, float] = field(default_factory=dict)

    def clear(self) -> None:
        self.claims.clear()
        self.since.clear()


# ---------------------------------------------------------------------------
# Threat / target geometry
# ---------------------------------------------------------------------------

def attacker_threat(
    apos: str, ax: float, ay: float, own_goal_x: float,
    ball_x: Optional[float] = None, ball_y: Optional[float] = None,
) -> float:
    """How dangerous this attacker is independent of who is marking him."""
    dist = abs(ax - own_goal_x)
    prox = _clamp((55.0 - dist) / 55.0, 0.0, 1.0)
    centrality = 1.0 - min(1.0, abs(ay - CENTER_Y) / CENTER_Y)
    role = {
        "ST": 0.24, "CF": 0.24, "SS": 0.22, "CAM": 0.18,
        "LW": 0.12, "RW": 0.12, "CM": 0.08, "CDM": 0.04,
    }.get(str(apos or "").upper(), 0.0)
    ball_part = 0.0
    if ball_x is not None and ball_y is not None:
        bd = math.hypot(ax - float(ball_x), ay - float(ball_y))
        ball_part = 0.18 * _clamp(1.0 - bd / 14.0, 0.0, 1.0)
    return prox * 0.62 + centrality * 0.20 + role + ball_part


def _lead_seconds(conf: float, rq: float) -> float:
    """Bounded anticipation horizon from perceived cue confidence + reader."""
    if not velocity_tracking_enabled():
        return 0.0
    try:
        conf = _clamp(float(conf or 0.0), 0.0, 1.0)
    except Exception:
        return 0.0
    if conf <= VELOCITY_CONF_MIN:
        return 0.0
    try:
        rq = _clamp(float(rq or 0.0), 0.0, 1.0)
    except Exception:
        rq = 0.0
    return VELOCITY_LEAD_MAX_S * conf * (
        VELOCITY_RQ_FLOOR + (1.0 - VELOCITY_RQ_FLOOR) * rq)


def _effective_lead_s(vx: float, vy: float, conf: float, rq: float) -> float:
    try:
        if math.hypot(float(vx), float(vy)) <= 1e-9:
            return 0.0
    except Exception:
        return 0.0
    return _lead_seconds(conf, rq)


def predicted_attacker_point(
    ax: float, ay: float, vx: float, vy: float,
    conf: float, rq: float,
) -> Tuple[float, float]:
    """Believed attacker position after a bounded perceived-velocity lead.

    Mirror-exact: reflecting x -> 105 - x flips vx and reflects the result;
    y and vy are unchanged.  Zero/unknown cue or flag OFF is identity.
    """
    try:
        vx = float(vx)
        vy = float(vy)
    except Exception:
        return float(ax), float(ay)
    speed = math.hypot(vx, vy)
    if speed <= 1e-9:
        return float(ax), float(ay)
    lead_s = _lead_seconds(conf, rq)
    if lead_s <= 0.0:
        return float(ax), float(ay)
    if speed > VELOCITY_CAP_MPS:
        sc = VELOCITY_CAP_MPS / speed
        vx *= sc
        vy *= sc
    px = float(ax) + vx * lead_s
    py = float(ay) + vy * lead_s
    px = _clamp(px, 0.0, PITCH_X)
    py = _clamp(py, 0.0, PITCH_Y)
    return px, py


def goal_side_target(
    ax: float, ay: float, own_goal_x: float, standoff: float,
) -> Tuple[float, float]:
    """Point ``standoff`` metres from the attacker on the line to goal centre.

    Mirror-exact: reflecting the pitch (x -> 105 - x, own goal 105 <-> 0)
    reflects the target and leaves y unchanged.  Clamped inside the pitch.
    """
    vx = float(own_goal_x) - float(ax)
    vy = CENTER_Y - float(ay)
    n = math.hypot(vx, vy)
    if n < 1e-6:
        vx = 1.0 if float(own_goal_x) >= PITCH_X * 0.5 else -1.0
        vy = 0.0
        n = 1.0
    ux, uy = vx / n, vy / n
    tx = float(ax) + ux * float(standoff)
    ty = float(ay) + uy * float(standoff)
    tx = _clamp(tx, GOAL_TARGET_MARGIN_X, PITCH_X - GOAL_TARGET_MARGIN_X)
    ty = _clamp(ty, GOAL_TARGET_MARGIN_Y, PITCH_Y - GOAL_TARGET_MARGIN_Y)
    return tx, ty


# ---------------------------------------------------------------------------
# Claim scoring / eligibility
# ---------------------------------------------------------------------------

def _pair_range(scheme: str, depth: float) -> float:
    if scheme == "zonal":
        return ZONAL_RANGE_M
    if scheme == "man":
        return MAN_RANGE_M
    # hybrid
    if depth <= ZONAL_ZONE_DEPTH_M:
        return HYBRID_ZONAL_RANGE_M
    return HYBRID_PRIORITY_RANGE_M


def _retention_range(scheme: str, depth: float, range_m: float) -> float:
    if scheme == "zonal":
        return range_m + ZONAL_RETENTION_M
    if scheme == "man":
        return range_m + MAN_RETENTION_M
    return range_m + HYBRID_RETENTION_M


def _standoff_m(state_str: str, scheme: str, rq: float) -> float:
    standoff = BASE_STANDOFF_M + (1.0 - _clamp(float(rq), 0.0, 1.0)) * SAG_EXTRA_M
    if scheme == "zonal":
        standoff += ZONAL_STANDOFF_EXTRA_M
    if state_str == "beaten":
        standoff += BEATEN_RECOVER_M
    return standoff


def claim_target_for_belief(
    claim: MarkClaim,
    attacker_x: float,
    attacker_y: float,
    own_goal_x: float,
    *,
    my_x: Optional[float] = None,
    my_y: Optional[float] = None,
    attacker_vx: Optional[float] = None,
    attacker_vy: Optional[float] = None,
    motion_conf: Optional[float] = None,
) -> Tuple[float, float]:
    """Recompute the marker's goal-side target from a fresher sighting.

    The assignment (WHO marks WHOM) is decided at the resolution cadence;
    this lets the marker's own 10 Hz read refresh WHERE the man is, and
    therefore where the goal-side spot is, without handing the decision to
    true coordinates.  A perceived velocity cue (if supplied, otherwise the
    claim's stored one) shifts the target to the predicted believed point.
    """
    state_str = claim.state
    if my_x is not None and my_y is not None:
        state_str, _dist, _gs = _classify_state(
            my_x, my_y, attacker_x, attacker_y, own_goal_x)
    vx = claim.attacker_vx if attacker_vx is None else attacker_vx
    vy = claim.attacker_vy if attacker_vy is None else attacker_vy
    conf = claim.motion_conf if motion_conf is None else motion_conf
    px, py = predicted_attacker_point(
        attacker_x, attacker_y, vx, vy, conf, claim.rq)
    standoff = _standoff_m(state_str, claim.scheme, claim.rq)
    return goal_side_target(px, py, own_goal_x, standoff)


def refresh_claim(
    claim: MarkClaim,
    attacker_x: float,
    attacker_y: float,
    own_goal_x: float,
    *,
    my_x: Optional[float] = None,
    my_y: Optional[float] = None,
    attacker_vx: Optional[float] = None,
    attacker_vy: Optional[float] = None,
    motion_conf: Optional[float] = None,
) -> MarkClaim:
    """Return a copy of ``claim`` with the target refreshed from a new sighting.

    Only the WHERE changes (believed attacker position, perceived motion cue,
    marker state relative to him, standoff, goal-side target).  WHO marks WHOM
    is untouched, so an intermediate-tick refresh can never hand the
    assignment to another man or steal a claim.
    """
    state_str = claim.state
    gs = claim.goal_side_dist
    if my_x is not None and my_y is not None:
        state_str, _dist, gs = _classify_state(
            my_x, my_y, attacker_x, attacker_y, own_goal_x)
    vx = claim.attacker_vx if attacker_vx is None else float(attacker_vx)
    vy = claim.attacker_vy if attacker_vy is None else float(attacker_vy)
    conf = claim.motion_conf if motion_conf is None else float(motion_conf)
    lead_s = _effective_lead_s(vx, vy, conf, claim.rq)
    px, py = predicted_attacker_point(
        attacker_x, attacker_y, vx, vy, conf, claim.rq)
    standoff = _standoff_m(state_str, claim.scheme, claim.rq)
    tx, ty = goal_side_target(px, py, own_goal_x, standoff)
    if lead_s > 0.0:
        _bump("velocity_claims")
    return replace(
        claim,
        attacker_x=float(attacker_x),
        attacker_y=float(attacker_y),
        attacker_vx=vx,
        attacker_vy=vy,
        motion_conf=conf,
        lead_s=lead_s,
        state=state_str,
        goal_side_dist=gs,
        target_x=tx,
        target_y=ty,
    )


def valid_scheme(name: Any) -> Optional[str]:
    return _normalise_scheme(name)


def defender_relevance(position: str, attacker_position: str) -> float:
    """Role fit normalised 0..1 (CB on ST, LB on LW, RB on RW, ...)."""
    try:
        from marking import MarkingEngine
        rel = float(MarkingEngine.defender_relevance(position, attacker_position))
    except Exception:
        rel = 1.0
    return _clamp(rel / 2.0, 0.0, 1.0)


def claim_score(
    defender_pos: str,
    dx: float, dy: float,
    attacker_pos: str,
    ax: float, ay: float,
    own_goal_x: float,
    threat: float,
    range_m: float,
    *,
    sticky: bool = False,
    beaten: bool = False,
) -> float:
    """One defender's score for one perceived attacker (deterministic)."""
    dist = math.hypot(float(dx) - float(ax), float(dy) - float(ay))
    prox = _clamp(1.0 - dist / max(1.0, float(range_m)), 0.0, 1.0)
    rel = defender_relevance(defender_pos, attacker_pos)
    dir_own = 1.0 if own_goal_x > ax else -1.0
    gs = (float(dx) - float(ax)) * dir_own
    gs_norm = _clamp(gs / 4.0, -1.0, 1.0)
    score = (
        ROLE_WEIGHT * rel
        + PROX_WEIGHT * prox
        + GOALSIDE_WEIGHT * gs_norm
        + THREAT_WEIGHT * _clamp(float(threat), 0.0, 1.0)
    )
    if sticky and not beaten:
        score += STICKY_BONUS
    if beaten:
        score -= BEATEN_PENALTY
    return score


def _classify_state(
    dx: float, dy: float, ax: float, ay: float, own_goal_x: float,
) -> Tuple[str, float, float]:
    """(state, dist, goal_side_dist) from believed defender/attacker coords."""
    dist = math.hypot(float(dx) - float(ax), float(dy) - float(ay))
    dir_own = 1.0 if own_goal_x > ax else -1.0
    gs = (float(dx) - float(ax)) * dir_own
    if gs < -BEATEN_GAP_M:
        return "beaten", dist, gs
    if dist <= TIGHT_MARK_M and gs >= -TIGHT_GOALSIDE_TOL_M:
        return "tight", dist, gs
    return "free", dist, gs


# ---------------------------------------------------------------------------
# Team clearing
# ---------------------------------------------------------------------------

def resolve_marking(
    scheme: str,
    def_reads: List[DefenderRead],
    own_goal_x: float,
    *,
    ball_x: Optional[float] = None,
    ball_y: Optional[float] = None,
    state: Optional[MarkingState] = None,
    now_s: float = 0.0,
) -> Dict[str, MarkClaim]:
    """Resolve who marks whom from each defender's own read.

    Only attackers present in a defender's ``read.opps`` can be claimed by
    him.  One attacker is marked by at most one defender; one defender marks
    at most one attacker.  Greedy in attacker-threat order, then claim score,
    with deterministic name tie-breaks.  Existing claims carry a sticky bonus
    unless the marker has been beaten, in which case a better-placed
    team-mate can take over (handover).
    """
    scheme = _normalise_scheme(scheme) or "hybrid"
    _bump("resolves")
    _count_map("schemes", scheme)
    if state is None:
        state = MarkingState()
    prev_claims = dict(state.claims)
    prev_since = dict(state.since)

    # Candidate pairs: (defender, attacker, defender_pos, attacker_pos,
    #                   ax, ay, dx, dy, score, threat, sticky, beaten, rq)
    pairs: List[Tuple[Any, ...]] = []
    for d in (def_reads or []):
        read = getattr(d, "read", None)
        if read is None:
            continue
        dpos = str(getattr(d, "position", "") or "").upper()
        if dpos not in MARKING_ROLES:
            continue
        dname = str(getattr(d, "name", "") or "")
        if not dname:
            continue
        dx = float(getattr(read, "my_x", 0.0))
        dy = float(getattr(read, "my_y", 0.0))
        rbx = float(getattr(read, "ball_x", ball_x if ball_x is not None else dx))
        rby = float(getattr(read, "ball_y", ball_y if ball_y is not None else dy))
        rq = _clamp(float(getattr(d, "rq", 0.6) or 0.6), 0.0, 1.0)
        opps = getattr(read, "opps", None) or {}
        opp_motion = getattr(read, "opp_vel", None) or {}
        prev_atk = prev_claims.get(dname)
        for aname, entry in opps.items():
            try:
                apos, ax, ay = entry[0], float(entry[1]), float(entry[2])
            except Exception:
                continue
            if str(apos or "").upper() == "GK":
                continue
            aname = str(aname)
            _mv = opp_motion.get(aname)
            try:
                avx = float(_mv[0])
                avy = float(_mv[1])
                aconf = float(_mv[2])
            except Exception:
                avx = avy = aconf = 0.0
            depth = abs(ax - float(own_goal_x))
            # On-ball opponent: engaged by the press, not an off-ball mark.
            if math.hypot(ax - rbx, ay - rby) <= ON_BALL_EXCLUDE_M:
                continue
            sticky = bool(prev_atk == aname)
            range_m = _pair_range(scheme, depth)
            max_range = (_retention_range(scheme, depth, range_m)
                         if sticky else range_m)
            dist = math.hypot(dx - ax, dy - ay)
            if dist > max_range:
                continue
            threat = attacker_threat(apos, ax, ay, own_goal_x, rbx, rby)
            if scheme == "zonal":
                if depth > ZONAL_ZONE_DEPTH_M:
                    continue
            elif scheme == "hybrid":
                if depth > ZONAL_ZONE_DEPTH_M:
                    if depth > HYBRID_PRIORITY_DEPTH_M:
                        continue
                    if threat < HYBRID_THREAT_GATE:
                        continue
            dir_own = 1.0 if own_goal_x > ax else -1.0
            beaten = ((dx - ax) * dir_own) < -BEATEN_GAP_M
            score = claim_score(
                dpos, dx, dy, apos, ax, ay, own_goal_x, threat, range_m,
                sticky=sticky, beaten=beaten,
            )
            try:
                from bench_watchers import carryover_marking_bias as _cmb
                _minute = int(float(now_s or 0.0) / 60.0)
                score += _cmb(dpos, _minute, target_y=float(ay))
            except Exception:
                pass
            pairs.append((
                dname, aname, dpos, apos, ax, ay, dx, dy,
                score, threat, sticky, beaten, rq, depth,
                avx, avy, aconf,
            ))

    # Rank: most dangerous attacker first; then the strongest pair.
    pairs.sort(key=lambda p: (-p[9], -p[8], p[0], p[1]))

    taken_def: Dict[str, MarkClaim] = {}
    taken_atk: Dict[str, str] = {}
    outside_marked = 0
    for (dname, aname, dpos, apos, ax, ay, dx, dy,
         score, threat, sticky, beaten, rq, depth,
         avx, avy, aconf) in pairs:
        if dname in taken_def or aname in taken_atk:
            continue
        if scheme == "hybrid" and depth > ZONAL_ZONE_DEPTH_M:
            already_out = sum(1 for a in taken_atk
                              if abs(taken_def[taken_atk[a]].attacker_x
                                     - own_goal_x) > ZONAL_ZONE_DEPTH_M)
            if already_out >= HYBRID_MAX_OUTSIDE_MARKS:
                continue
        state_str, dist, gs = _classify_state(dx, dy, ax, ay, own_goal_x)
        standoff = _standoff_m(state_str, scheme, rq)
        lead_s = _effective_lead_s(avx, avy, aconf, rq)
        pred_x, pred_y = predicted_attacker_point(
            ax, ay, avx, avy, aconf, rq)
        tx, ty = goal_side_target(pred_x, pred_y, own_goal_x, standoff)
        if lead_s > 0.0:
            _bump("velocity_claims")
        handover_from = None
        if aname in prev_claims.values():
            old = next((dn for dn, an in prev_claims.items()
                        if an == aname and dn != dname), None)
            if old is not None and old in prev_claims:
                handover_from = old
                _bump("handovers")
        taken_def[dname] = MarkClaim(
            defender=dname, defender_pos=dpos,
            attacker=aname, attacker_pos=apos,
            attacker_x=ax, attacker_y=ay,
            attacker_vx=avx, attacker_vy=avy,
            motion_conf=aconf, lead_s=lead_s,
            score=score, threat=threat,
            state=state_str, scheme=scheme,
            sticky=sticky, handover_from=handover_from,
            goal_side_dist=gs, rq=rq,
            target_x=tx, target_y=ty,
        )
        taken_atk[aname] = dname

    # Commit memory: keep the claim start time while the pair persists.
    state.claims.clear()
    state.since.clear()
    for dname, claim in taken_def.items():
        state.claims[dname] = claim.attacker
        if prev_claims.get(dname) == claim.attacker:
            state.since[dname] = prev_since.get(dname, float(now_s))
        else:
            state.since[dname] = float(now_s)

    if taken_def:
        _MARK_PROBE["claims"] = _MARK_PROBE.get("claims", 0) + len(taken_def)
        for claim in taken_def.values():
            _count_map("states", claim.state)
    else:
        _bump("no_claims")
    return taken_def


def recovery_effort(claim: MarkClaim, my_x: float, my_y: float) -> float:
    """0..1 how hard the marker must run toward his goal-side target.

    A marker already on his target just jogs with shape; a beaten marker or
    one who is far from the spot has to sprint back.
    """
    if claim is None:
        return 0.0
    gap = math.hypot(float(claim.target_x) - float(my_x),
                     float(claim.target_y) - float(my_y))
    if gap <= 2.0:
        return 0.0
    eff = _clamp((gap - 2.0) / 10.0, 0.0, 1.0)
    if getattr(claim, "state", "") == "beaten":
        eff = max(eff, 0.65)
    return eff
