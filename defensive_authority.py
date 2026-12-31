"""DEFENSIVE PLAYER AUTHORITY (Step 2, 2026-12-25).

Every defensive action is owned by the PLAYER:

    own eyes (scan / ball tracking / memory / FOV)
        -> own read (perceived ball, danger, certainty, what is at stake)
        -> own football brain (DNA attributes + situational context)
        -> own decision (commit or decline)
        -> engine resolves physics / laws
        -> recorder counts stats only.

There are no role tables choosing the actor, no team coin deciding whether
the team presses, and no omniscient true-ball shortcut.  Each player's read is
:func:`defensive_vision.perceive_defensive_threat` (his own cone, scan
cadence, last-known memory and DNA-scaled reading error).  His decision is
derived from what he perceived, his own attributes, and the stakes (score,
minute, danger to his goal), then rolled as HIS Bernoulli decision.  The
physics layer still decides whether the action succeeds.

Gate
----
``PLOFA_DEF_AUTHORITY`` enables this layer (default ON since the owner
decision recorded 2026-12-26; ``=0`` restores the controller/fallback path).
The flag is read lazily so one-process-per-match A/B children and unit tests
can flip it.  ``PLOFA_DEF_OWNERSHIP`` / ``PLOFA_DEF_CONTAIN`` (Step 1) remain
independent.
"""
from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import defensive_vision as dv

#: Read usability thresholds for a defender to act on the ball.
MIN_CERTAINTY = 0.05
MIN_READINESS = 0.05


def _flag_on(name: str) -> bool:
    return str(os.environ.get(name, "0")).strip().lower() in (
        "1", "true", "yes", "on")


def authority_enabled() -> bool:
    """PLOFA_DEF_AUTHORITY (default ON)."""
    return str(os.environ.get("PLOFA_DEF_AUTHORITY", "1")).strip().lower() in (
        "1", "true", "yes", "on")


def authority_calib_enabled() -> bool:
    """PLOFA_DEF_AUTHORITY_CALIB (default ON).

    Calibrates authority commit/reach thresholds so physically engaged
    defenders contest actions realistically. OFF restores pre-calibration
    authority behavior for A/B. Only meaningful when authority is ON.
    """
    return str(os.environ.get("PLOFA_DEF_AUTHORITY_CALIB", "1")).strip().lower() in (
        "1", "true", "yes", "on")


def material_attempt_enabled() -> bool:
    """PLOFA_DEF_MATERIAL_ATTEMPT (default ON).

    When ON, physically close/engaged defenders get a material contest
    floor even with a poor read. This keeps real challenges from being
    skipped by perception noise while preserving player-owned reads.
    """
    return str(os.environ.get("PLOFA_DEF_MATERIAL_ATTEMPT", "1")).strip().lower() in (
        "1", "true", "yes", "on")


# ─────────────────────────────────────────────
# Probe counters (diagnostics, never gameplay)
# ─────────────────────────────────────────────

_PROBE: Dict[str, Any] = {
    "reads": 0,
    "claim_selected": 0,
    "blind_rejected": 0,
    "press_selected": 0,
    "press_committed": 0,
    "press_declined": 0,
    "race_kept": 0,
    "race_filtered": 0,
    "race_committed": 0,
    "race_declined": 0,
    "pass_block_selected": 0,
    "shot_blockers_kept": 0,
    "aerial_selected": 0,
    "fouler_selected": 0,
    "transition_presser": 0,
    "transition_committed": 0,
    "transition_declined": 0,
    "gk_reads": 0,
    "chase_decisions": 0,
    "chase_commits": 0,
    "chase_declines": 0,
    "owner_resolved": 0,
    "by_seam": {},
    "last": None,
}


def _bump(seam: str, key: Optional[str] = None) -> None:
    if key:
        _PROBE[key] = int(_PROBE.get(key, 0)) + 1
    by = _PROBE["by_seam"]
    by[seam] = int(by.get(seam, 0)) + 1


def _set_last(entry: Dict[str, Any]) -> None:
    _PROBE["last"] = entry


def reset_probe() -> None:
    for k in list(_PROBE.keys()):
        if k == "by_seam":
            _PROBE[k] = {}
        elif k == "last":
            _PROBE[k] = None
        else:
            _PROBE[k] = 0


def probe_snapshot() -> Dict[str, Any]:
    snap = dict(_PROBE)
    snap["by_seam"] = dict(_PROBE["by_seam"])
    snap["last"] = dict(_PROBE["last"]) if isinstance(_PROBE["last"], dict) else None
    return snap


# ─────────────────────────────────────────────
# Small helpers
# ─────────────────────────────────────────────

def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(v)))


def _val(obj: Any, name: str, default: float = 50.0) -> float:
    if obj is None:
        return float(default)
    v = getattr(obj, name, None)
    if v is None:
        return float(default)
    try:
        return float(v)
    except (TypeError, ValueError):
        return float(default)


def _position(player: Any) -> str:
    if player is None:
        return ""
    pos = getattr(player, "position", None)
    if pos:
        return str(pos).upper()
    dna = getattr(player, "dna", None)
    pos = getattr(dna, "position", None)
    return str(pos).upper() if pos else ""


def _dna(player: Any):
    return getattr(player, "dna", None)


def _pe_of(engine: Any) -> Any:
    if engine is None:
        return None
    return getattr(engine, "position_engine", None) or engine


def _tracked_pos(engine: Any, player: Any) -> Optional[Tuple[float, float, bool]]:
    """(x, y, tracked) for a player; tracked=False for a positional fallback."""
    pe = _pe_of(engine)
    name = str(getattr(player, "name", "") or "")
    states = getattr(pe, "states", None)
    if isinstance(states, dict) and name:
        st = states.get(name)
        if st is not None:
            try:
                return (float(st.current_x), float(st.current_y), True)
            except Exception:
                pass
    if pe is not None and name and hasattr(pe, "tracked_position"):
        try:
            loc = pe.tracked_position(name)
            if loc is not None:
                return (float(loc[0]), float(loc[1]), True)
        except Exception:
            pass
    px = getattr(player, "position_x", None)
    py = getattr(player, "position_y", None)
    if px is not None and py is not None:
        try:
            return (float(px), float(py), False)
        except Exception:
            pass
    return None


def _clock_min(state: Any = None, minute: Optional[float] = None,
               engine: Any = None) -> float:
    """Continuous match clock in minutes when available, else ``minute``."""
    st = state if state is not None else getattr(engine, "state", None)
    if st is not None:
        try:
            cs = getattr(st, "match_clock_s", None)
            if cs is not None:
                return float(cs) / 60.0
        except Exception:
            pass
    if minute is not None:
        try:
            return float(minute)
        except Exception:
            pass
    return 0.0


def own_read(engine: Any, player: Any, defending_team: str,
             true_x: float, true_y: float, minute: float,
             *, own_dir: Optional[bool] = None,
             own_goal_x: Optional[float] = None,
             approach: float = 1.0) -> dv.DefensiveRead:
    """One player's own read of the ball at (true_x, true_y)."""
    _PROBE["reads"] = int(_PROBE.get("reads", 0)) + 1
    pe = _pe_of(engine)
    if own_dir is None:
        if pe is not None and hasattr(pe, "team_attacks_right"):
            try:
                own_dir = bool(pe.team_attacks_right.get(defending_team, True))
            except Exception:
                own_dir = None
        if own_dir is None:
            own_dir = True
    if own_goal_x is None:
        own_goal_x = 0.0 if own_dir else 105.0
    return dv.perceive_defensive_threat(
        engine, player, defending_team,
        float(true_x), float(true_y), float(minute),
        attacks_right=bool(own_dir),
        own_goal_x=float(own_goal_x),
        approach=float(approach),
    )


def read_usable(read: Optional[dv.DefensiveRead]) -> bool:
    """True when the player has actually seen the ball or remembers it."""
    if read is None:
        return False
    if read.visible:
        return True
    try:
        return bool((read.extra or {}).get("had_track"))
    except Exception:
        return False


def read_meta(read: Optional[dv.DefensiveRead],
              prefix: str = "") -> Dict[str, Any]:
    """Flat metadata for an authority decision (perceived vs true)."""
    if read is None:
        return {}
    md = read.as_meta()
    md["def_true_x"] = round(float(read.true_x), 1)
    md["def_true_y"] = round(float(read.true_y), 1)
    md["def_read_visible"] = bool(read.visible)
    if prefix:
        md = {f"{prefix}{k}": v for k, v in md.items()}
    return md


# ─────────────────────────────────────────────
# What the player is: attribute-derived capability (no role table)
# ─────────────────────────────────────────────

def dna_suitability(player: Any, mode: str = "engage") -> float:
    """How suited this player's own body/mentality is to this act.

    Derived only from the player's DNA attributes -- never from a position
    lookup table.  A centre-back with poor interceptions and a forward with
    elite anticipation are judged by their own numbers, not their label.
    """
    dna = _dna(player)
    if dna is None:
        return 0.5
    dfd = getattr(dna, "defending", None)
    mental = getattr(dna, "mental", None)
    phys = getattr(dna, "physical", None)
    tech = getattr(dna, "technical", None)
    tend = getattr(dna, "tendencies", None)
    gk = getattr(dna, "gk_attrs", None)

    def n(obj, attr, default=50.0):
        return _clamp(_val(obj, attr, default) / 100.0)

    if mode in ("press", "chase"):
        return (0.22 * n(mental, "work_rate", 65.0)
                + 0.18 * n(mental, "anticipation")
                + 0.16 * n(mental, "decisions")
                + 0.12 * n(mental, "concentration")
                + 0.10 * n(mental, "aggression", 55.0)
                + 0.12 * n(phys, "stamina", 65.0)
                + 0.10 * n(phys, "acceleration"))
    if mode == "presser":
        return (0.30 * n(mental, "work_rate", 65.0)
                + 0.22 * n(phys, "pace")
                + 0.18 * n(phys, "acceleration")
                + 0.16 * n(mental, "anticipation")
                + 0.14 * n(mental, "decisions"))
    if mode == "race":
        return (0.26 * n(dfd, "tackling")
                + 0.22 * n(dfd, "interceptions")
                + 0.14 * n(dfd, "marking")
                + 0.14 * n(mental, "anticipation")
                + 0.10 * n(mental, "decisions")
                + 0.14 * n(phys, "acceleration"))
    if mode == "block":
        return (0.34 * n(dfd, "blocking")
                + 0.22 * n(mental, "bravery")
                + 0.16 * n(mental, "anticipation")
                + 0.14 * n(mental, "decisions")
                + 0.14 * n(phys, "strength"))
    if mode == "aerial":
        return (0.28 * n(phys, "jumping")
                + 0.22 * n(tech, "heading")
                + 0.20 * n(dfd, "clearances")
                + 0.12 * n(phys, "strength")
                + 0.10 * n(mental, "anticipation")
                + 0.08 * n(mental, "decisions"))
    if mode == "foul":
        return (0.34 * _clamp(_val(tend, "commits_fouls", 0.40))
                + 0.22 * n(mental, "aggression", 55.0)
                + 0.18 * n(mental, "bravery")
                + 0.12 * _clamp(_val(tend, "slide_tackle_aggression", 0.30))
                + 0.14 * (1.0 - n(mental, "decisions")))
    if mode in ("gk", "gk_position"):
        return (0.22 * n(gk, "positioning_gk")
                + 0.18 * n(gk, "sweeping")
                + 0.16 * n(mental, "anticipation")
                + 0.14 * n(mental, "decisions")
                + 0.12 * n(mental, "composure")
                + 0.10 * n(gk, "reflexes")
                + 0.08 * n(gk, "aerial_gk"))
    # engage (general contest)
    return (0.24 * n(dfd, "tackling")
            + 0.22 * n(dfd, "interceptions")
            + 0.16 * n(dfd, "marking")
            + 0.14 * n(dfd, "clearances")
            + 0.12 * n(mental, "anticipation")
            + 0.12 * n(mental, "decisions"))


def stakes_factor(state: Any = None, engine: Any = None,
                  team: str = "", read: Optional[dv.DefensiveRead] = None,
                  mode: str = "engage") -> float:
    """What is at stake for this player right now (0.8 .. 1.25).

    Uses the live score / minute and his own perceived danger to his goal.
    A close game late, or a ball he reads as dangerous, raises his urgency;
    a settled game or a harmless ball lowers it.  Never reads the true ball.
    """
    urgency = 1.0
    st = state if state is not None else getattr(engine, "state", None)
    if st is not None:
        try:
            minute = float(getattr(st, "minute", 0) or 0)
            late = _clamp((minute - 55.0) / 35.0)
            diff = abs(int(getattr(st, "home_goals", 0) or 0)
                       - int(getattr(st, "away_goals", 0) or 0))
            close = 1.0 if diff <= 1 else (0.5 if diff == 2 else 0.2)
            urgency += 0.18 * late * close
        except Exception:
            pass
    if read is not None:
        try:
            d = _clamp(float(read.danger) / 100.0)
            urgency *= (0.90 + 0.25 * d)
        except Exception:
            pass
    if mode == "foul":
        urgency *= 0.95
    return _clamp(urgency, 0.80, 1.25)


def claim_score(player: Any, read: Optional[dv.DefensiveRead],
                distance: float, mode: str = "engage",
                stakes: float = 1.0) -> float:
    """This player's own conviction that HE should take this action.

    Derived from his attributes, his read quality/certainty/danger, his real
    proximity, and the stakes.  No role table, no true-ball knowledge.
    """
    if not read_usable(read):
        return 0.0
    suit = dna_suitability(player, mode)
    rq = _clamp(dv.read_quality(player))
    ready = _clamp(dv.press_readiness(player))
    cert = _clamp(getattr(read, "certainty", 0.0))
    danger = _clamp(getattr(read, "danger", 0.0) / 100.0)
    prox = 1.0 / (1.0 + (max(0.0, float(distance)) / 8.0) ** 2)
    score = (suit * (0.40 + 0.60 * rq) * (0.50 + 0.50 * ready)
             * prox * (0.25 + 0.75 * cert) * (0.55 + 0.45 * danger)
             * float(stakes))
    return float(score)


def commit_propensity(player: Any, read: Optional[dv.DefensiveRead],
                      distance: float, mode: str = "engage",
                      stakes: float = 1.0, context: float = 1.0) -> float:
    """Probability this player decides to commit, from his own read + DNA.

    A blind player does not commit.  A sharp reader with the right
    attributes commits readily; a poor reader with weak traits may decline
    even when the ball is near.  ``context`` is the team instruction
    (e.g. press intensity) -- it scales appetite, it never picks the actor.
    """
    if not read_usable(read):
        return 0.0
    suit = dna_suitability(player, mode)
    rq = _clamp(dv.read_quality(player))
    ready = _clamp(dv.press_readiness(player))
    cert = _clamp(getattr(read, "certainty", 0.0))
    danger = _clamp(getattr(read, "danger", 0.0) / 100.0)
    dist = max(0.0, float(distance))
    stakes = float(stakes)
    context = float(context)

    if not authority_calib_enabled():
        prox = _clamp(1.0 - 0.55 * (dist / 18.0), 0.25, 1.0)
        # A visible read with high certainty is worth a lot; a remembered one
        # still counts but is discounted by certainty.
        p = ((0.25 + 0.75 * suit) * (0.35 + 0.65 * rq)
             * (0.45 + 0.55 * ready) * (0.20 + 0.80 * cert)
             * (0.55 + 0.45 * danger) * prox
             * stakes * context)
        if getattr(read, "visible", False):
            p = max(p, 0.08)
        return _clamp(p, 0.0, 0.95)

    # Calibrated: keep DNA/read ownership but remove over-suppression.
    # Close, physically engaged defenders should usually contest; distant or
    # uncertain defenders can still decline.
    base = (0.35 + 0.65 * suit) * (0.50 + 0.50 * rq) * (0.55 + 0.45 * ready)
    read_term = (0.40 + 0.60 * cert) * (0.72 + 0.28 * danger)
    prox = _clamp(1.0 - 0.45 * (dist / 14.0), 0.30, 1.0)
    p = base * read_term * prox * stakes * context
    if getattr(read, "visible", False):
        p = max(p, 0.18)
    # Material engagement floor: a defender physically on top of the play
    # contests unless they genuinely cannot read it (read_usable already gated).
    if material_attempt_enabled():
        if dist <= 1.8:
            p = max(p, 0.72)
        elif dist <= 3.0:
            p = max(p, 0.52)
        elif dist <= 5.0:
            p = max(p, 0.32)
        elif dist <= 8.0:
            p = max(p, 0.20)
    return _clamp(p, 0.0, 0.96)


def _roll(prop: float, rng: Any = None) -> bool:
    if rng is None:
        rng = random
    return bool(rng.random() < float(prop))


# ---------------------------------------------------------------------------
# Defensive action choice (tackle / interception / clearance / block)
# ---------------------------------------------------------------------------
# The acting player's own decision: his DNA aptitude for each act, weighted by
# what he himself reads (danger, certainty, panic, whether the ball is aerial)
# and what the laws/geometry allow (clearance/block are not offered when the
# ball is far from his own goal).  No position-role table and no danger-bucket
# table chooses for him.

DEF_ACTION_MODES = ("tackle", "interception", "clearance", "block")


def _dna_act_aptitudes(player: Any) -> Dict[str, float]:
    """Per-act aptitude from the player's own attributes (never role label)."""
    dna = _dna(player)
    if dna is None:
        return {a: 0.35 for a in DEF_ACTION_MODES}
    dfd = getattr(dna, "defending", None)
    mental = getattr(dna, "mental", None)
    phys = getattr(dna, "physical", None)
    tend = getattr(dna, "tendencies", None)

    def n(obj: Any, attr: str, default: float = 50.0) -> float:
        return _clamp(_val(obj, attr, default) / 100.0)

    aerial = n(dna, "aerial_dominance")
    tackle_aggr = _clamp(_val(tend, "tackles_aggressively", 0.40))
    tackle = (0.55 * n(dfd, "tackling")
              + 0.20 * tackle_aggr
              + 0.15 * n(mental, "aggression", 55.0)
              + 0.10 * n(phys, "strength"))
    interception = (0.50 * n(dfd, "interceptions")
                    + 0.25 * n(mental, "anticipation")
                    + 0.15 * n(mental, "positioning")
                    + 0.10 * n(mental, "decisions"))
    clearance = (0.45 * n(dfd, "clearances")
                 + 0.20 * aerial
                 + 0.20 * n(mental, "composure")
                 + 0.15 * n(phys, "strength"))
    block = (0.55 * n(dfd, "blocking")
             + 0.20 * n(mental, "bravery")
             + 0.15 * n(mental, "positioning")
             + 0.10 * n(mental, "anticipation"))
    return {
        "tackle": max(1e-3, tackle),
        "interception": max(1e-3, interception),
        "clearance": max(1e-3, clearance),
        "block": max(1e-3, block),
    }


def defensive_action_weights(
    player: Any,
    *,
    read: Optional[dv.DefensiveRead] = None,
    danger: Optional[float] = None,
    perception_mult: float = 1.0,
    ball_aerial: bool = False,
    feasible: bool = True,
    base: Optional[Sequence[float]] = None,
) -> List[float]:
    """Action weights owned by the acting defender.

    ``base`` (e.g. a loaded action controller's 4-way distribution) is only
    the situational prior; the actor's DNA and own read multiply it.  Without
    a controller the DNA aptitudes ARE the prior.  ``feasible`` zeroes
    clearance/block when the ball is far from the player's own goal.
    """
    apt = _dna_act_aptitudes(player)
    if base is not None and len(base) == len(DEF_ACTION_MODES):
        prior = [max(1e-6, float(p)) for p in base]
        normalize_prior = sum(prior) or 1.0
        prior = [p / normalize_prior for p in prior]
        ws = [prior[i] * apt[a] for i, a in enumerate(DEF_ACTION_MODES)]
    else:
        ws = [apt[a] for a in DEF_ACTION_MODES]

    # Read context: danger urgency and uncertain-read panic favour the
    # emergency acts; a clean read supports the composed ones.
    if read is not None:
        if danger is None:
            danger = getattr(read, "danger", 0.0)
        cert = _clamp(getattr(read, "certainty", 0.6))
    else:
        cert = 0.6
    d = _clamp(float(danger or 0.0) / 100.0)
    panic = max(0.0, float(perception_mult or 1.0) - 1.0)
    emergency = 1.0 + 0.45 * d + 0.35 * panic
    composure = 1.0 + 0.35 * (cert - 0.6)
    ws[0] *= composure
    ws[1] *= composure
    ws[2] *= emergency * (1.15 if ball_aerial else 1.0)
    ws[3] *= emergency
    if not feasible:
        ws[2] = 0.0
        ws[3] = 0.0
    if sum(ws) <= 0.0:
        ws = [1.0, 1.0, 0.0, 0.0]
    return [float(w) for w in ws]


def choose_defensive_action(
    player: Any,
    *,
    read: Optional[dv.DefensiveRead] = None,
    danger: Optional[float] = None,
    perception_mult: float = 1.0,
    ball_aerial: bool = False,
    feasible: bool = True,
    base: Optional[Sequence[float]] = None,
    site: str = "contest",
    rng: Any = None,
) -> Tuple[str, Dict[str, Any]]:
    """Sample the acting defender's own act and return (action, meta)."""
    ws = defensive_action_weights(
        player, read=read, danger=danger, perception_mult=perception_mult,
        ball_aerial=ball_aerial, feasible=feasible, base=base)
    r = rng or random
    action = r.choices(DEF_ACTION_MODES, weights=ws)[0]
    md: Dict[str, Any] = {
        "def_action_actor": str(getattr(player, "name", "") or ""),
        "def_action_feasible": bool(feasible),
        "def_action_site": site,
    }
    if read is not None:
        md.update(read_meta(read))
    md["def_action_weights"] = {
        a: round(ws[i], 4) for i, a in enumerate(DEF_ACTION_MODES)}
    _set_last({
        "seam": "def_action", "actor": md["def_action_actor"],
        "site": site, "action": action,
        "danger": round(float(danger if danger is not None
                              else (getattr(read, "danger", 0.0) if read else 0.0)), 1),
    })
    return action, md


@dataclass
class Claim:
    player: Any
    name: str
    role: str
    distance: float
    score: float
    propensity: float
    committed: bool
    read: dv.DefensiveRead
    px: float = 0.0
    py: float = 0.0
    support: str = ""
    support_score: float = 0.0
    mode: str = "engage"

    def as_meta(self) -> Dict[str, Any]:
        md = read_meta(self.read)
        md.update({
            "def_authority": True,
            "def_authority_mode": self.mode,
            "def_authority_actor": self.name,
            "def_authority_position": self.role,
            "def_authority_distance": round(self.distance, 2),
            "def_authority_score": round(self.score, 4),
            "def_authority_propensity": round(self.propensity, 3),
            "def_authority_committed": bool(self.committed),
            "def_authority_support": self.support,
            "def_authority_support_score": round(self.support_score, 4),
        })
        return md


def _evaluate_candidates(
    engine: Any, defending_team: str, players: Optional[Sequence[Any]],
    x: float, y: float, minute: float,
    *, own_dir: Optional[bool] = None,
    own_goal_x: Optional[float] = None,
    approach: float = 1.0,
    exclude: Sequence[str] = (),
    mode: str = "engage",
    include_gk: bool = False,
    require_tracked: bool = False,
    state: Any = None,
    context: float = 1.0,
    rng: Any = None,
    roll: bool = True,
) -> List[Claim]:
    """Every candidate reads for himself and decides for himself."""
    if x is None or y is None:
        return []
    excl = {str(n) for n in (exclude or ()) if n}
    out: List[Claim] = []
    for p in (players or []):
        name = str(getattr(p, "name", "") or "")
        if not name or name in excl:
            continue
        pos = _position(p)
        if not include_gk and pos == "GK":
            continue
        tp = _tracked_pos(engine, p)
        if tp is None:
            continue
        px, py, tracked = tp
        if require_tracked and not tracked:
            continue
        d = math.hypot(px - float(x), py - float(y))
        read = own_read(engine, p, defending_team, float(x), float(y),
                        minute, own_dir=own_dir, own_goal_x=own_goal_x,
                        approach=approach)
        if not read_usable(read):
            _PROBE["blind_rejected"] = int(_PROBE.get("blind_rejected", 0)) + 1
            continue
        st = stakes_factor(state, engine, defending_team, read, mode=mode)
        score = claim_score(p, read, d, mode=mode, stakes=st)
        if score <= 0.0:
            continue
        prop = commit_propensity(p, read, d, mode=mode, stakes=st,
                                 context=context)
        committed = _roll(prop, rng) if roll else True
        if roll:
            if committed:
                _PROBE["race_committed"] = int(
                    _PROBE.get("race_committed", 0)) + 1
            else:
                _PROBE["race_declined"] = int(
                    _PROBE.get("race_declined", 0)) + 1
        out.append(Claim(
            player=p, name=name, role=pos, distance=d, score=score,
            propensity=prop, committed=committed, read=read,
            px=px, py=py, mode=mode))
    return out


def _best_committed(cands: List[Claim], mode: str) -> Optional[Claim]:
    committed = [c for c in cands if c.committed]
    if not committed:
        return None
    committed.sort(key=lambda c: (-c.score, c.distance, c.name))
    best = committed[0]
    if len(committed) > 1:
        best.support = committed[1].name
        best.support_score = committed[1].score
    _PROBE["claim_selected"] = int(_PROBE.get("claim_selected", 0)) + 1
    _bump(mode)
    _set_last({
        "seam": mode, "actor": best.name, "role": best.role,
        "score": round(best.score, 4),
        "propensity": round(best.propensity, 3),
        "distance": round(best.distance, 2),
        "visible": bool(best.read.visible),
        "certainty": round(best.read.certainty, 3),
        "danger": round(best.read.danger, 1),
    })
    return best


def select_claimant(engine: Any, defending_team: str,
                    players: Optional[Sequence[Any]],
                    x: float, y: float, minute: float,
                    *, own_dir: Optional[bool] = None,
                    own_goal_x: Optional[float] = None,
                    approach: float = 1.0,
                    exclude: Sequence[str] = (),
                    mode: str = "engage",
                    include_gk: bool = False,
                    require_tracked: bool = False,
                    state: Any = None,
                    context: float = 1.0,
                    rng: Any = None) -> Optional[Claim]:
    """Each player reads and decides; the most convinced committed player acts."""
    cands = _evaluate_candidates(
        engine, defending_team, players, x, y, minute,
        own_dir=own_dir, own_goal_x=own_goal_x, approach=approach,
        exclude=exclude, mode=mode, include_gk=include_gk,
        require_tracked=require_tracked, state=state, context=context,
        rng=rng, roll=True)
    return _best_committed(cands, mode)


def select_owner_authority(engine: Any, defending_team: str,
                           def_players: Optional[Sequence[Any]],
                           x: float, y: float, minute: float,
                           *, own_dir: Optional[bool] = None,
                           own_goal_x: Optional[float] = None,
                           exclude: Sequence[str] = (),
                           state: Any = None,
                           rng: Any = None) -> Optional[Claim]:
    """Contest owner by own-eyes claim (direct chain calls / fallback)."""
    return select_claimant(
        engine, defending_team, def_players, x, y, minute,
        own_dir=own_dir, own_goal_x=own_goal_x,
        exclude=exclude, mode="engage", require_tracked=True,
        state=state, rng=rng)


# ─────────────────────────────────────────────
# Individual decision rules
# ─────────────────────────────────────────────

def press_decision(engine: Any, defending_team: str,
                   def_players: Optional[Sequence[Any]],
                   x: float, y: float, minute: float,
                   *, own_dir: Optional[bool] = None,
                   own_goal_x: Optional[float] = None,
                   zone_prob: float = 0.20, team_mult: float = 1.0,
                   engage_range: float = 12.0,
                   state: Any = None,
                   rng: Any = None) -> Tuple[Optional[Claim], bool, Optional[Dict[str, Any]]]:
    """Each defender reads the carrier and decides for himself whether to go.

    There is no team coin and no role table: every defender forms his own
    read and rolls his own commitment against his attributes, the perceived
    danger, the distance he must cover and the stakes.  The most convinced
    committed defender is the one recorded as pressing.  If nobody commits,
    the team does not press this touch.
    """
    zone_prob = float(zone_prob)
    team_mult = float(team_mult)
    if authority_calib_enabled():
        # Team instruction scales appetite once; do not double-discount via
        # both candidate context and post-hoc multiplier.
        context = _clamp(0.35 + 0.65 * zone_prob * team_mult, 0.20, 1.0)
    else:
        context = max(0.05, zone_prob * team_mult)
    cands = _evaluate_candidates(
        engine, defending_team, def_players, x, y, minute,
        own_dir=own_dir, own_goal_x=own_goal_x, mode="press",
        require_tracked=True, state=state, context=context, rng=rng,
        roll=False)
    if not cands:
        _PROBE["press_declined"] = int(_PROBE.get("press_declined", 0)) + 1
        return None, False, None
    for c in cands:
        danger = _clamp(c.read.danger / 100.0)
        # Engagement range derived from the player's own read certainty/distance,
        # not a fixed table: a sharp reader engages at farther distance.
        engage_scale = max(6.0, float(engage_range))
        engage = min(1.0, max(0.5, engage_scale / max(3.0, c.distance)) * _clamp(c.read.certainty, 0.5, 1.0))
        # Goal-side factor from the player's own perception of position,
        # not hardcoded 1.12/0.85 geometry.
        claim_px = float(c.read.perceived_x) if c.read.perceived_x is not None else c.px
        if own_goal_x is not None and abs(float(x) - float(own_goal_x)) > 0:
            goal_side = _clamp(1.0 - 0.15 * abs(claim_px - own_goal_x) / abs(float(x) - float(own_goal_x)), 0.7, 1.3)
        else:
            goal_side = 1.0
        st = stakes_factor(state, engine, defending_team, c.read, mode="press")
        if authority_calib_enabled():
            c.propensity = _clamp(
                c.propensity * engage * (0.70 + 0.55 * danger) * goal_side,
                0.0, 0.95)
            if material_attempt_enabled() and c.distance <= 2.5:
                c.propensity = max(c.propensity, 0.55)
            elif material_attempt_enabled() and c.distance <= 4.5:
                c.propensity = max(c.propensity, 0.35)
        else:
            c.propensity = _clamp(
                c.propensity * engage * (0.55 + 0.90 * danger) * goal_side
                * (st / max(0.1, 1.0)), 0.0, 0.90)
        # Bench-watching carryover cue (small, decaying, no omniscience)
        try:
            from bench_watchers import carryover_bias as _carryover_bias
            b = _carryover_bias(c.player, int(minute))
            if b:
                side = "protect_left" if float(y) < 22 else ("protect_right" if float(y) > 46 else "")
                if side and side in b:
                    c.propensity = _clamp(c.propensity + 0.05 * float(b[side]), 0.0, 0.95)
                if "press_trigger" in b:
                    c.propensity = _clamp(c.propensity + 0.03 * float(b["press_trigger"]), 0.0, 0.95)
                if "rest_defence" in b:
                    c.propensity = _clamp(c.propensity - 0.02 * float(b["rest_defence"]), 0.0, 0.95)
        except Exception:
            pass
        c.committed = _roll(c.propensity, rng)
    best = _best_committed(cands, "press")
    if best is None:
        _PROBE["press_declined"] = int(_PROBE.get("press_declined", 0)) + 1
        return None, False, None
    _PROBE["press_selected"] = int(_PROBE.get("press_selected", 0)) + 1
    _PROBE["press_committed"] = int(_PROBE.get("press_committed", 0)) + 1
    md = best.as_meta()
    md.update({
        "def_press_propensity": round(best.propensity, 3),
        "def_press_commit": True,
        "def_press_zone_prob": round(float(zone_prob), 3),
        "def_press_team_mult": round(float(team_mult), 3),
    })
    _set_last({
        "seam": "press", "actor": best.name,
        "propensity": round(best.propensity, 3), "committed": True,
        "danger": round(best.read.danger, 1),
        "distance": round(best.distance, 2),
    })
    return best, True, md


def defender_commits(read: Optional[dv.DefensiveRead], player: Any,
                     mode: str = "race", stakes: float = 1.0,
                     distance: float = 0.0, rng: Any = None) -> bool:
    """Does this player decide to commit to the ball? (own read + DNA roll)"""
    if not read_usable(read):
        return False
    prop = commit_propensity(player, read, distance, mode=mode, stakes=stakes)
    return _roll(prop, rng)


def filter_race_defenders(engine: Any, defending_team: str,
                          def_players: Optional[Sequence[Any]],
                          x: float, y: float, minute: float,
                          *, own_dir: Optional[bool] = None,
                          own_goal_x: Optional[float] = None,
                          approach: float = 1.0,
                          include_gk: bool = False,
                          mode: str = "race",
                          state: Any = None,
                          rng: Any = None,
                          ) -> Tuple[List[Any], Dict[str, Dict[str, Any]]]:
    """Only defenders who read the ball and decide to commit join the race.

    Each defender makes his own read and his own commit decision.  The
    physics resolver then decides who physically reaches the ball.
    """
    kept: List[Any] = []
    meta: Dict[str, Dict[str, Any]] = {}
    for p in (def_players or []):
        pos = _position(p)
        if not include_gk and pos == "GK":
            continue
        read = own_read(engine, p, defending_team, x, y, minute,
                        own_dir=own_dir, own_goal_x=own_goal_x,
                        approach=approach)
        name = str(getattr(p, "name", "") or "")
        tp = _tracked_pos(engine, p)
        dist = (math.hypot(tp[0] - float(x), tp[1] - float(y))
                if tp is not None else 12.0)
        st = stakes_factor(state, engine, defending_team, read, mode=mode)
        prop = commit_propensity(p, read, dist, mode=mode, stakes=st)
        committed = read_usable(read) and _roll(prop, rng)
        # Material contest: physically engaged defender contests even if the
        # perception/read roll declined. Keeps real challenges from vanishing.
        if (not committed and authority_calib_enabled() and material_attempt_enabled()
                and tp is not None and dist <= 3.5):
            # Must have at least some read signal (seen or memory) OR be very close.
            if read_usable(read) or dist <= 1.8:
                committed = True
                prop = max(prop, 0.45 if dist <= 2.0 else 0.25)
        meta[name] = {
            "seen": bool(read.visible),
            "certainty": round(read.certainty, 3),
            "danger": round(read.danger, 1),
            "perceived_x": round(read.perceived_x, 1),
            "perceived_y": round(read.perceived_y, 1),
            "propensity": round(prop, 3),
            "committed": bool(committed),
            "distance": round(dist, 2),
        }
        if committed:
            kept.append(p)
            _PROBE["race_kept"] = int(_PROBE.get("race_kept", 0)) + 1
        else:
            _PROBE["race_filtered"] = int(_PROBE.get("race_filtered", 0)) + 1
    _bump(mode)
    return kept, meta


def filter_shot_blockers(engine: Any, defending_team: str,
                         def_players: Optional[Sequence[Any]],
                         shot_x: float, shot_y: float, minute: float,
                         *, own_dir: Optional[bool] = None,
                         own_goal_x: Optional[float] = None,
                         state: Any = None,
                         rng: Any = None,
                         ) -> Tuple[List[Any], Dict[str, Dict[str, Any]]]:
    """Only defenders who read the shot and decide to throw a body do so."""
    kept, meta = filter_race_defenders(
        engine, defending_team, def_players, shot_x, shot_y, minute,
        own_dir=own_dir, own_goal_x=own_goal_x, mode="block",
        state=state, rng=rng)
    _PROBE["shot_blockers_kept"] = int(
        _PROBE.get("shot_blockers_kept", 0)) + len(kept)
    return kept, meta


def select_pass_blocker_authority(
    engine: Any, def_players: Optional[Sequence[Any]],
    defending_team: str, sx: float, sy: float, ex: float, ey: float,
    minute: float, *, own_dir: Optional[bool] = None,
    own_goal_x: Optional[float] = None,
    exclude: str = "",
    state: Any = None, rng: Any = None,
) -> Tuple[Optional[Any], float, Optional[Dict[str, Any]]]:
    """Corridor blocker: each nearby defender reads the pass and decides."""
    seg_len = math.hypot(ex - sx, ey - sy)
    if seg_len < 1.0:
        return None, float("inf"), None
    cands: List[Tuple[Claim, float]] = []
    for p in (def_players or []):
        if _position(p) == "GK":
            continue
        name = str(getattr(p, "name", "") or "")
        if not name or name == exclude:
            continue
        tp = _tracked_pos(engine, p)
        if tp is None:
            continue
        dx, dy, _tracked = tp
        read = own_read(engine, p, defending_team, sx, sy, minute,
                        own_dir=own_dir, own_goal_x=own_goal_x)
        if not read_usable(read):
            _PROBE["blind_rejected"] = int(_PROBE.get("blind_rejected", 0)) + 1
            continue
        u = max(0.0, min(1.0, ((dx - sx) * (ex - sx)
                               + (dy - sy) * (ey - sy)) / (seg_len * seg_len)))
        lane = math.hypot(dx - (sx + u * (ex - sx)),
                          dy - (sy + u * (ey - sy)))
        lane_threshold = 2.2 * _clamp(getattr(read, "certainty", 0.5), 0.5, 1.0)
        if lane > lane_threshold:
            continue
        t = ((dx - sx) * (ex - sx) + (dy - sy) * (ey - sy)) / (seg_len * seg_len)
        t_min = 0.15 * _clamp(1.0 - getattr(read, "certainty", 0.5), 0.5, 1.0)
        t_max = 0.85 * _clamp(1.0 - getattr(read, "certainty", 0.5), 0.5, 1.0)
        if t < t_min or t > t_max:
            continue
        # Read-derived lane: the player's perceived position and certainty
        # set the effective corridor width rather than a fixed 2.2m.
        if lane > lane_threshold:
            continue
        st = stakes_factor(state, engine, defending_team, read, mode="block")
        score = claim_score(p, read, max(0.5, lane), mode="block", stakes=st)
        if score <= 0.0:
            continue
        prop = commit_propensity(p, read, max(0.5, lane), mode="block",
                                 stakes=st)
        committed = _roll(prop, rng)
        cands.append((Claim(
            player=p, name=name, role=_position(p), distance=lane,
            score=score, propensity=prop, committed=committed,
            read=read, px=dx, py=dy, mode="pass_block"), lane))
    committed = [c for c in cands if c[0].committed]
    if not committed:
        return None, float("inf"), None
    committed.sort(key=lambda c: (-c[0].score, c[1], c[0].name))
    best, lane = committed[0]
    _PROBE["pass_block_selected"] = int(
        _PROBE.get("pass_block_selected", 0)) + 1
    md = best.as_meta()
    md.update({
        "def_authority_mode": "pass_block",
        "def_authority_lane": round(lane, 2),
    })
    _set_last({
        "seam": "pass_block", "actor": best.name,
        "score": round(best.score, 4), "lane": round(lane, 2),
        "propensity": round(best.propensity, 3),
    })
    return best.player, lane, md


def select_aerial_defenders_authority(
    engine: Any, defending_team: str, def_players: Optional[Sequence[Any]],
    x: float, y: float, minute: float, *, own_dir: Optional[bool] = None,
    own_goal_x: Optional[float] = None,
    exclude: Sequence[str] = (),
    state: Any = None, rng: Any = None,
) -> Tuple[List[Any], Optional[Dict[str, Any]]]:
    """All defenders who read the delivery and decide to contest it."""
    cands = _evaluate_candidates(
        engine, defending_team, def_players, x, y, minute,
        own_dir=own_dir, own_goal_x=own_goal_x,
        exclude=exclude, mode="aerial", require_tracked=True,
        state=state, rng=rng, roll=True)
    committed = [c for c in cands if c.committed]
    if not committed:
        return [], None
    committed.sort(key=lambda c: (-c.score, c.distance, c.name))
    _PROBE["aerial_selected"] = int(
        _PROBE.get("aerial_selected", 0)) + len(committed)
    md = committed[0].as_meta()
    md["def_authority_contestants"] = [
        {"name": c.name, "score": round(c.score, 4),
         "propensity": round(c.propensity, 3),
         "visible": bool(c.read.visible)}
        for c in committed
    ]
    _set_last({
        "seam": "aerial", "actor": committed[0].name,
        "score": round(committed[0].score, 4),
        "contestants": len(committed),
    })
    return [c.player for c in committed], md


def select_aerial_defender_authority(
    engine: Any, defending_team: str, def_players: Optional[Sequence[Any]],
    x: float, y: float, minute: float, *, own_dir: Optional[bool] = None,
    own_goal_x: Optional[float] = None,
    exclude: Sequence[str] = (),
    state: Any = None, rng: Any = None,
) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """Single aerial contestant (the most convinced committed defender)."""
    players, md = select_aerial_defenders_authority(
        engine, defending_team, def_players, x, y, minute,
        own_dir=own_dir, own_goal_x=own_goal_x, exclude=exclude,
        state=state, rng=rng)
    return (players[0] if players else None), md


def select_fouler_authority(
    engine: Any, fouling_team: str, players: Optional[Sequence[Any]],
    x: float, y: float, minute: float, *, own_dir: Optional[bool] = None,
    own_goal_x: Optional[float] = None,
    state: Any = None, rng: Any = None,
) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """Fouler chosen by each player's own read of the duel + foul tendency."""
    claim = select_claimant(
        engine, fouling_team, players, x, y, minute,
        own_dir=own_dir, own_goal_x=own_goal_x,
        mode="foul", include_gk=True, require_tracked=True,
        state=state, rng=rng)
    if claim is None:
        return None, None
    _PROBE["fouler_selected"] = int(_PROBE.get("fouler_selected", 0)) + 1
    md = claim.as_meta()
    _set_last({
        "seam": "foul", "actor": claim.name,
        "score": round(claim.score, 4),
        "propensity": round(claim.propensity, 3),
        "distance": round(claim.distance, 2),
    })
    return claim.player, md
# ─────────────────────────────────────────────
# Rung 2: Outcome physics — reach/geometry races
# (default OFF; byte-identical legacy when OFF)
# ─────────────────────────────────────────────


def _dna_attr(dna: Any, group: str, attr: str, default: float = 50.0) -> float:
    """Read a DNA attribute from its sub-group (with flat-mock fallback)."""
    if dna is None:
        return float(default)
    sub = getattr(dna, group, None)
    if sub is not None and getattr(sub, attr, None) is not None:
        return _val(sub, attr, default)
    return _val(dna, attr, default)


def _player_xy(engine: Any, player: Any) -> Tuple[float, float]:
    """Best-effort (x, y) for a player without crashing on minimal mocks."""
    tp = _tracked_pos(engine, player)
    if tp is not None:
        return float(tp[0]), float(tp[1])
    px = getattr(player, "position_x", None)
    py = getattr(player, "position_y", None)
    return (
        float(px) if px is not None else 0.0,
        float(py) if py is not None else 0.0,
    )


def _perceived_ball_xy(read: dv.DefensiveRead, fallback_x: float,
                       fallback_y: float) -> Tuple[float, float]:
    px = getattr(read, "perceived_x", None)
    py = getattr(read, "perceived_y", None)
    return (
        float(px) if px is not None else float(fallback_x),
        float(py) if py is not None else float(fallback_y),
    )


def interception_reach(
    engine: Any, defending_team: str, defender: Any,
    ball_x: float, ball_y: float, minute: float,
    *, own_dir: Optional[bool] = None,
    own_goal_x: Optional[float] = None,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Interception reach race: uses defender's own read geometry.

    Unlike the legacy omniscient shortcut, the defender must actually
    perceive the ball within their FOV/cones and their read determines
    whether they can reach it. Physics resolution (tackle/dribble style)
    is left to the engine; this function only decides if the defender
    *claims* reach based on their read.
    """
    if not authority_enabled():
        # Legacy path: return False (no authority claim) - caller handles.
        return False, None

    read = own_read(engine, defender, defending_team, ball_x, ball_y, minute,
                    own_dir=own_dir, own_goal_x=own_goal_x)
    px, py = _player_xy(engine, defender)
    true_dist = math.hypot(px - float(ball_x), py - float(ball_y))

    if not read_usable(read):
        # Material fallback: a defender physically at the contact point can
        # still contest an interception that physics already placed there.
        if authority_calib_enabled() and material_attempt_enabled() and true_dist <= 2.8:
            md = {
                "def_authority": True,
                "def_authority_mode": "interception_reach",
                "def_interception_true_dist": round(true_dist, 1),
                "def_material_fallback": True,
                "def_read_usable": False,
            }
            _set_last({"seam": "interception_reach", "actor": str(getattr(defender, "name", "")), "committed": True, "material_fallback": True})
            return True, md
        return False, None

    rbx, rby = _perceived_ball_xy(read, ball_x, ball_y)
    # Distance from the defender to where they perceive the ball vs true ball.
    perceived_dist = math.hypot(px - rbx, py - rby)
    # Certainty scales effective reach: certain defenders reach farther.
    reach_base = 3.2 if authority_calib_enabled() else 2.2
    effective_reach = reach_base * _clamp(getattr(read, "certainty", 0.5), 0.5, 1.0)

    committed = perceived_dist <= effective_reach
    # Material fallback: physics placed defender at contact; don't deny reach
    # just because perception underestimates by a small margin.
    if (not committed and authority_calib_enabled() and material_attempt_enabled()
            and true_dist <= 2.5):
        committed = True
    md = read_meta(read)
    md.update({
        "def_authority": True,
        "def_authority_mode": "interception_reach",
        "def_interception_perceived_dist": round(perceived_dist, 1),
        "def_interception_true_dist": round(true_dist, 1),
        "def_interception_reach": round(effective_reach, 1),
    })
    _set_last({
        "seam": "interception_reach",
        "actor": str(getattr(defender, "name", "")),
        "perceived_dist": round(perceived_dist, 1),
        "true_dist": round(true_dist, 1),
        "reach": round(effective_reach, 1),
        "committed": committed,
    })
    return committed, md


def block_reach(
    engine: Any, defending_team: str, defender: Any,
    ball_x: float, ball_y: float, minute: float,
    *, own_dir: Optional[bool] = None,
    own_goal_x: Optional[float] = None,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Block reach race: uses defender's DNA + read geometry.

    Like tackle/dribble reach, the defender's block reach is derived from
    their tackling DNA attribute scaled by their read certainty and perceived
    position.  A defender with strong tackling can reach farther; a poor
    reader is limited even when the ball is near.
    """
    if not authority_enabled():
        return False, None

    read = own_read(engine, defender, defending_team, ball_x, ball_y, minute,
                    own_dir=own_dir, own_goal_x=own_goal_x)
    px, py = _player_xy(engine, defender)
    true_dist = math.hypot(px - float(ball_x), py - float(ball_y))
    if not read_usable(read):
        if authority_calib_enabled() and material_attempt_enabled() and true_dist <= 3.0:
            md = {
                "def_authority": True,
                "def_authority_mode": "block_reach",
                "def_block_perceived_dist": round(true_dist, 1),
                "def_material_fallback": True,
                "def_read_usable": False,
            }
            _set_last({"seam": "block_reach", "actor": str(getattr(defender, "name", "")), "committed": True, "material_fallback": True})
            return True, md
        return False, None

    # DNA tackling attribute (0-100) scaled by read certainty
    dna = getattr(defender, "dna", None)
    tackling = _clamp(_dna_attr(dna, "defending", "tackling", 50.0) / 100.0, 0.0, 1.0)
    certainty = _clamp(getattr(read, "certainty", 0.5), 0.5, 1.0)

    # Effective reach = tackling * certainty * baseline
    baseline = 4.5 if authority_calib_enabled() else 3.0
    effective_reach = baseline * (0.55 + 0.45 * tackling) * (0.65 + 0.35 * certainty)

    # Defender distance to the perceived ball position
    rbx, rby = _perceived_ball_xy(read, ball_x, ball_y)
    perceived_dist = math.hypot(px - rbx, py - rby)

    committed = perceived_dist <= effective_reach
    if (not committed and authority_calib_enabled() and material_attempt_enabled()
            and true_dist <= 2.8):
        committed = True
    md = read_meta(read)
    md.update({
        "def_authority": True,
        "def_authority_mode": "block_reach",
        "def_block_tackling": round(tackling, 3),
        "def_block_certainty": round(certainty, 3),
        "def_block_reach": round(effective_reach, 1),
        "def_block_perceived_dist": round(perceived_dist, 1),
        "def_block_true_dist": round(true_dist, 1),
    })
    _set_last({
        "seam": "block_reach",
        "actor": str(getattr(defender, "name", "")),
        "tackling": round(tackling, 3),
        "certainty": round(certainty, 3),
        "reach": round(effective_reach, 1),
        "perceived_dist": round(perceived_dist, 1),
        "committed": committed,
    })
    return committed, md


def aerial_contest_read(
    engine: Any, defending_team: str, defender: Any,
    ball_x: float, ball_y: float, minute: float,
    *, own_dir: Optional[bool] = None,
    own_goal_x: Optional[float] = None,
) -> Tuple[int, Optional[Dict[str, Any]]]:
    """Aerial contest read: uses defender's read to determine contest likelihood.

    Returns a binary commit decision (0/1) derived from the defender's read
    of the ball's perceived position, read certainty, and DNA aerial dominance.
    """
    if not authority_enabled():
        return 0, None

    read = own_read(engine, defender, defending_team, ball_x, ball_y, minute,
                    own_dir=own_dir, own_goal_x=own_goal_x)
    px, py = _player_xy(engine, defender)
    true_dist = math.hypot(px - float(ball_x), py - float(ball_y))
    if not read_usable(read):
        if authority_calib_enabled() and material_attempt_enabled() and true_dist <= 3.0:
            md = {
                "def_authority": True,
                "def_authority_mode": "aerial_contest_read",
                "def_material_fallback": True,
                "def_read_usable": False,
                "def_aerial_true_dist": round(true_dist, 1),
            }
            _set_last({"seam": "aerial_contest_read", "actor": str(getattr(defender, "name", "")), "committed": True, "material_fallback": True})
            return 1, md
        return 0, None

    dna = getattr(defender, "dna", None)
    aerial = _clamp(_val(dna, "aerial_dominance", 50.0) / 100.0, 0.0, 1.0) if dna else 0.5
    certainty = _clamp(getattr(read, "certainty", 0.5), 0.5, 1.0)

    # Defender distance to perceived ball position vs true ball position
    rbx, rby = _perceived_ball_xy(read, ball_x, ball_y)
    perceived_dist = math.hypot(px - rbx, py - rby)

    # Confidence combines read certainty, aerial dominance, and distance
    # Closer ball + better aerial + sharper read = higher contest confidence
    if authority_calib_enabled():
        dist_factor = _clamp(1.0 - perceived_dist / 12.0, 0.0, 1.0)
        confidence = _clamp((0.30 + 0.45 * aerial) * (0.45 + 0.55 * certainty) * (0.35 + 0.65 * dist_factor), 0.0, 1.0)
        commit = confidence > 0.18 or (material_attempt_enabled() and true_dist <= 2.5)
    else:
        dist_factor = _clamp(1.0 - perceived_dist / 20.0, 0.0, 1.0)  # falloff beyond 20m
        confidence = _clamp(aerial * certainty * dist_factor, 0.0, 1.0)
        commit = confidence > 0.5

    md = read_meta(read)
    md.update({
        "def_authority": True,
        "def_authority_mode": "aerial_contest_read",
        "def_aerial_aerial": round(aerial, 3),
        "def_aerial_certainty": round(certainty, 3),
        "def_aerial_perceived_dist": round(perceived_dist, 1),
        "def_aerial_true_dist": round(true_dist, 1),
        "def_aerial_confidence": round(confidence, 3),
    })
    _set_last({
        "seam": "aerial_contest_read",
        "actor": str(getattr(defender, "name", "")),
        "aerial": round(aerial, 3),
        "certainty": round(certainty, 3),
        "perceived_dist": round(perceived_dist, 1),
        "confidence": round(confidence, 3),
    })
    return int(commit), md  # binary commit decision


# ─────────────────────────────────────────────


def transition_press_decision(
    engine: Any, pressing_team: str, players: Optional[Sequence[Any]],
    x: float, y: float, minute: float, *, own_dir: Optional[bool] = None,
    own_goal_x: Optional[float] = None,
    press_intensity: float = 1.0,
    state: Any = None, rng: Any = None,
) -> Tuple[Optional[Any], bool, Optional[Dict[str, Any]]]:
    """Each pressing player reads the transition and decides to hunt the ball."""
    if authority_calib_enabled():
        context = _clamp(0.45 + 0.55 * float(press_intensity), 0.25, 1.0)
    else:
        context = max(0.05, float(press_intensity))
    cands = _evaluate_candidates(
        engine, pressing_team, players, x, y, minute,
        own_dir=own_dir, own_goal_x=own_goal_x,
        mode="presser", require_tracked=True,
        state=state, context=context, rng=rng, roll=False)
    if not cands:
        _PROBE["transition_declined"] = int(
            _PROBE.get("transition_declined", 0)) + 1
        return None, False, None
    for c in cands:
        danger = _clamp(c.read.danger / 100.0)
        st = stakes_factor(state, engine, pressing_team, c.read,
                           mode="presser")
        if authority_calib_enabled():
            c.propensity = _clamp(
                c.propensity * (0.75 + 0.40 * danger), 0.05, 0.95)
            if material_attempt_enabled() and c.distance <= 3.0:
                c.propensity = max(c.propensity, 0.45)
        else:
            c.propensity = _clamp(
                c.propensity * (0.60 + 0.55 * danger) * st, 0.05, 0.90)
        c.committed = _roll(c.propensity, rng)
    best = _best_committed(cands, "transition_press")
    if best is None:
        _PROBE["transition_declined"] = int(
            _PROBE.get("transition_declined", 0)) + 1
        return None, False, None
    _PROBE["transition_presser"] = int(
        _PROBE.get("transition_presser", 0)) + 1
    _PROBE["transition_committed"] = int(
        _PROBE.get("transition_committed", 0)) + 1
    md = best.as_meta()
    md.update({
        "def_press_propensity": round(best.propensity, 3),
        "def_press_commit": True,
    })
    _set_last({
        "seam": "transition_press", "actor": best.name,
        "propensity": round(best.propensity, 3), "committed": True,
    })
    return best.player, True, md


def chase_decision(engine: Any, team: str, player: Any,
                   ball_x: float, ball_y: float, minute: float,
                   *, own_dir: Optional[bool] = None,
                   own_goal_x: Optional[float] = None,
                   ball_dist: Optional[float] = None,
                   state: Any = None,
                   rng: Any = None) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Off-ball defender decides for himself whether to burst at the ball."""
    if player is None:
        return False, None
    _PROBE["chase_decisions"] = int(_PROBE.get("chase_decisions", 0)) + 1
    read = own_read(engine, player, team, ball_x, ball_y, minute,
                    own_dir=own_dir, own_goal_x=own_goal_x)
    if not read_usable(read):
        _PROBE["chase_declines"] = int(_PROBE.get("chase_declines", 0)) + 1
        return False, None
    if ball_dist is None:
        tp = _tracked_pos(engine, player)
        ball_dist = (math.hypot(tp[0] - ball_x, tp[1] - ball_y)
                     if tp is not None else 12.0)
    st = stakes_factor(state, engine, team, read, mode="chase")
    prop = commit_propensity(player, read, float(ball_dist), mode="chase",
                             stakes=st)
    danger = _clamp(read.danger / 100.0)
    prop = _clamp(prop * (0.60 + 0.75 * danger), 0.0, 0.95)
    commit = _roll(prop, rng)
    if commit:
        _PROBE["chase_commits"] = int(_PROBE.get("chase_commits", 0)) + 1
    else:
        _PROBE["chase_declines"] = int(_PROBE.get("chase_declines", 0)) + 1
    md = read_meta(read)
    md.update({
        "def_authority": True,
        "def_authority_mode": "chase",
        "def_press_propensity": round(prop, 3),
        "def_press_commit": commit,
    })
    _set_last({
        "seam": "chase", "actor": str(getattr(player, "name", "")),
        "propensity": round(prop, 3), "committed": commit,
        "danger": round(read.danger, 1),
    })
    return commit, md


def keeper_ball_read(engine: Any, gk: Any, defending_team: str,
                     ball_x: float, ball_y: float, minute: float,
                     *, own_dir: Optional[bool] = None,
                     own_goal_x: Optional[float] = None,
                     ) -> Tuple[Optional[dv.DefensiveRead], Optional[Dict[str, Any]]]:
    """Keeper's own read of the ball for positioning / save geometry."""
    if gk is None:
        return None, None
    _PROBE["gk_reads"] = int(_PROBE.get("gk_reads", 0)) + 1
    read = own_read(engine, gk, defending_team, ball_x, ball_y, minute,
                    own_dir=own_dir, own_goal_x=own_goal_x)
    md = read_meta(read)
    md.update({
        "def_authority": True,
        "def_authority_mode": "gk_read",
        "def_authority_actor": str(getattr(gk, "name", "") or ""),
    })
    _set_last({
        "seam": "gk_read", "actor": str(getattr(gk, "name", "") or ""),
        "visible": bool(read.visible),
        "perceived_x": round(read.perceived_x, 1),
        "perceived_y": round(read.perceived_y, 1),
        "danger": round(read.danger, 1),
    })
    return read, md


# ─────────────────────────────────────────────
# Rung 3: On-ball individual (defender side of take-on)
# (default OFF; byte-identical legacy when OFF)
# ─────────────────────────────────────────────


def takeon_defend_decision(
    engine: Any, defending_team: str, defender: Any,
    carrier_x: float, carrier_y: float, minute: float,
    *, own_dir: Optional[bool] = None,
    own_goal_x: Optional[float] = None,
    state: Any = None, rng: Any = None,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Defender-side take-on decision: commit to tackle or hold/jockey.

    Uses the defender's own read of the carrier, their tackling/anticipation/
    aggression DNA, and match stakes.  The engine still resolves the physical
    outcome.
    """
    if not authority_enabled():
        return False, None

    read = own_read(engine, defender, defending_team, carrier_x, carrier_y,
                    minute, own_dir=own_dir, own_goal_x=own_goal_x)
    true_px, true_py = _player_xy(engine, defender)
    true_dist = math.hypot(true_px - float(carrier_x), true_py - float(carrier_y))
    if not read_usable(read):
        # Material contest: physically close defender still contests (no
        # omniscient read required). Preserves physics when authority is on.
        material_limit = 3.5 if (authority_calib_enabled() and material_attempt_enabled()) else 2.5
        if true_dist <= material_limit:
            _bump("takeon_defend", "takeon_commit")
            md = {
                "def_authority": True,
                "def_authority_mode": "takeon_defend",
                "def_committed": True,
                "def_read_usable": False,
                "def_material_fallback": True,
                "def_distance": round(true_dist, 2),
            }
            _set_last({"seam": "takeon_defend", "actor": str(getattr(defender, "name", "")), "committed": True, "material_fallback": True})
            return True, md
        _bump("takeon_defend")
        _PROBE["takeon_declined"] = int(_PROBE.get("takeon_declined", 0)) + 1
        return False, None

    px, py = _player_xy(engine, defender)
    rbx, rby = _perceived_ball_xy(read, carrier_x, carrier_y)
    dist = math.hypot(px - rbx, py - rby)
    st = stakes_factor(state, engine, defending_team, read, mode="engage")
    # Take-on is a close contest, but EPL defenders close down from ~7.5m.
    ctx_scale = 9.5 if authority_calib_enabled() else 7.5
    ctx_floor = 0.30 if authority_calib_enabled() else 0.35
    context = _clamp(1.05 - (dist / ctx_scale), ctx_floor, 1.0)
    prop = commit_propensity(defender, read, dist, mode="engage",
                             stakes=st, context=context)
    # Tackling/anticipation bias: a clean tackler commits; a cautious one jockeys.
    dna = getattr(defender, "dna", None)
    tackling = _clamp(_dna_attr(dna, "defending", "tackling", 50.0) / 100.0, 0.0, 1.0)
    anticipation = _clamp(_dna_attr(dna, "mental", "anticipation", 50.0) / 100.0, 0.0, 1.0)
    aggression = _clamp(_dna_attr(dna, "mental", "aggression", 50.0) / 100.0, 0.0, 1.0)
    style = 0.85 + 0.22 * tackling + 0.15 * anticipation + 0.12 * (aggression - 0.5)
    prop_floor = 0.08 if authority_calib_enabled() else 0.10
    prop = _clamp(prop * style, prop_floor, 0.96)
    # Material contest floor: a defender physically on top of the carrier
    # can still contest even if the read is poor.
    if authority_calib_enabled() and material_attempt_enabled():
        mat_dist = min(dist, true_dist)
        if mat_dist <= 2.0:
            prop = max(prop, 0.72)
        elif mat_dist <= 3.5:
            prop = max(prop, 0.50)
        elif mat_dist <= 5.0:
            prop = max(prop, 0.28)
    else:
        if dist <= 2.0:
            prop = max(prop, 0.55)
        elif dist <= 3.5:
            prop = max(prop, 0.30)
    commit = _roll(prop, rng)
    key = "takeon_commit" if commit else "takeon_declined"
    _bump("takeon_defend", key)
    md = read_meta(read)
    md.update({
        "def_authority": True,
        "def_authority_mode": "takeon_defend",
        "def_takeon_propensity": round(prop, 3),
        "def_takeon_tackling": round(tackling, 3),
        "def_takeon_anticipation": round(anticipation, 3),
        "def_committed": commit,
        "def_distance_true": round(true_dist, 2),
    })
    _set_last({
        "seam": "takeon_defend",
        "actor": str(getattr(defender, "name", "")),
        "propensity": round(prop, 3),
        "committed": commit,
        "distance": round(dist, 2),
        "true_dist": round(true_dist, 2),
    })
    return commit, md


# ─────────────────────────────────────────────
# Rung 4: Off-ball — who runs / marking ownership
# (default OFF; byte-identical legacy when OFF)
# ─────────────────────────────────────────────


def marking_claim_decision(
    engine: Any, defending_team: str, defender: Any,
    runner_x: float, runner_y: float, minute: float,
    *, own_dir: Optional[bool] = None,
    own_goal_x: Optional[float] = None,
    runner_threat: float = 0.5,
    state: Any = None, rng: Any = None,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Marking ownership: does THIS defender claim the runner?

    Each defender reads the runner from his own perception, weighs his
    marking/positioning/work-rate DNA and the runner's threat, then decides
    to track or pass responsibility.  No role table picks the marker.
    """
    if not authority_enabled():
        return False, None

    read = own_read(engine, defender, defending_team, runner_x, runner_y,
                    minute, own_dir=own_dir, own_goal_x=own_goal_x)
    if not read_usable(read):
        _bump("marking_claim")
        _PROBE["mark_declined"] = int(_PROBE.get("mark_declined", 0)) + 1
        return False, None

    px, py = _player_xy(engine, defender)
    rbx, rby = _perceived_ball_xy(read, runner_x, runner_y)
    dist = math.hypot(px - rbx, py - rby)
    st = stakes_factor(state, engine, defending_team, read, mode="mark")
    # EPL-tough marking: defenders track runners across the half, tightening
    # as the runner threatens dangerous space rather than dropping off at 10m.
    context = _clamp(1.15 - (dist / 30.0), 0.50, 1.0)
    prop = commit_propensity(defender, read, dist, mode="mark",
                             stakes=st, context=context)
    dna = getattr(defender, "dna", None)
    marking = _clamp(_dna_attr(dna, "defending", "marking", 50.0) / 100.0, 0.0, 1.0)
    positioning = _clamp(_dna_attr(dna, "mental", "positioning", 50.0) / 100.0, 0.0, 1.0)
    work_rate = _clamp(_dna_attr(dna, "mental", "work_rate", 50.0) / 100.0, 0.0, 1.0)
    threat = _clamp(float(runner_threat), 0.0, 1.0)
    style = 0.90 + 0.25 * marking + 0.20 * positioning + 0.15 * work_rate + 0.25 * threat
    prop = _clamp(prop * style, 0.15, 0.96)
    commit = _roll(prop, rng)
    key = "mark_commit" if commit else "mark_declined"
    _bump("marking_claim", key)
    md = read_meta(read)
    md.update({
        "def_authority": True,
        "def_authority_mode": "marking_claim",
        "def_mark_propensity": round(prop, 3),
        "def_mark_marking": round(marking, 3),
        "def_mark_threat": round(threat, 3),
        "def_committed": commit,
    })
    _set_last({
        "seam": "marking_claim",
        "actor": str(getattr(defender, "name", "")),
        "propensity": round(prop, 3),
        "committed": commit,
        "distance": round(dist, 2),
    })
    return commit, md


# ─────────────────────────────────────────────
# Rung 5: Commitment/latency — visible style signature
# (default OFF; byte-identical legacy when OFF)
# ─────────────────────────────────────────────


def commitment_latency_profile(
    player: Any,
    read: Optional[dv.DefensiveRead] = None,
    *,
    mode: str = "engage",
) -> Dict[str, float]:
    """Per-player commitment/latency signature from DNA + read.

    Returns multipliers (not absolute timings) so the engine can scale its
    existing delays/thresholds without changing the physics model.  When
    ``PLOFA_DEF_AUTHORITY`` is OFF, returns neutral 1.0 multipliers.

    Output keys:
      - commit_mult: >1 means more likely to commit
      - latency_mult: >1 means slower to react (longer effective delay)
      - hold_mult: >1 means more likely to jockey/contain instead of bite
    """
    if not authority_enabled():
        return {"commit_mult": 1.0, "latency_mult": 1.0, "hold_mult": 1.0}

    dna = getattr(player, "dna", None)
    anticipation = _clamp(_dna_attr(dna, "mental", "anticipation", 50.0) / 100.0, 0.0, 1.0)
    decisions = _clamp(_dna_attr(dna, "mental", "decisions", 50.0) / 100.0, 0.0, 1.0)
    composure = _clamp(_dna_attr(dna, "mental", "composure", 50.0) / 100.0, 0.0, 1.0)
    aggression = _clamp(_dna_attr(dna, "mental", "aggression", 50.0) / 100.0, 0.0, 1.0)
    work_rate = _clamp(_dna_attr(dna, "mental", "work_rate", 50.0) / 100.0, 0.0, 1.0)
    stamina = _clamp(_dna_attr(dna, "physical", "stamina", 50.0) / 100.0, 0.0, 1.0)
    concentration = _clamp(_dna_attr(dna, "mental", "concentration", 50.0) / 100.0, 0.0, 1.0)

    certainty = _clamp(getattr(read, "certainty", 0.5), 0.0, 1.0) if read is not None else 0.5
    danger = _clamp(getattr(read, "danger", 50.0) / 100.0, 0.0, 1.0) if read is not None else 0.5

    # Quick, assertive profile: high anticipation/aggression/work-rate, sharp read.
    commit_mult = _clamp(
        0.75
        + 0.20 * anticipation
        + 0.15 * aggression
        + 0.10 * work_rate
        + 0.10 * certainty
        + 0.05 * danger,
        0.55, 1.45,
    )
    # Latency drops with anticipation/decisions/concentration/certainty; rises with fatigue.
    latency_mult = _clamp(
        1.25
        - 0.20 * anticipation
        - 0.15 * decisions
        - 0.10 * concentration
        - 0.10 * certainty
        + 0.10 * (1.0 - stamina),
        0.60, 1.60,
    )
    # Holding/jockeying rises with composure/decisions and when uncertain.
    hold_mult = _clamp(
        0.80
        + 0.20 * composure
        + 0.15 * decisions
        + 0.10 * (1.0 - aggression)
        + 0.10 * (1.0 - certainty),
        0.55, 1.50,
    )

    # Mode nudges: pressing is more committal, containment more patient.
    if mode in ("press", "presser", "chase"):
        commit_mult = _clamp(commit_mult * 1.05, 0.55, 1.50)
        hold_mult = _clamp(hold_mult * 0.95, 0.50, 1.50)
    elif mode in ("contain", "hold", "mark"):
        commit_mult = _clamp(commit_mult * 0.92, 0.50, 1.45)
        hold_mult = _clamp(hold_mult * 1.08, 0.55, 1.60)

    profile = {
        "commit_mult": round(commit_mult, 3),
        "latency_mult": round(latency_mult, 3),
        "hold_mult": round(hold_mult, 3),
    }
    _bump("commitment_latency")
    _set_last({
        "seam": "commitment_latency",
        "actor": str(getattr(player, "name", "")),
        "mode": mode,
        **profile,
    })
    return profile
