"""DEFENSIVE CONTEST OWNERSHIP + CONTAIN (Step 1, 2026-12-24).

Why this module exists
----------------------
The defensive contest had two laws that never agreed on WHO was acting:

* the own-eyes read (``match_engine._def_vision_read``) always picked the
  nearest outfield defender to the contest point;
* the action chain (``DefensiveChain._pick_defender``) independently rolled a
  weighted pick from the full defensive pool, and ``_def_action_choice`` used a
  team-level danger table / shared action brain with no actor identity.

So a defender could read one picture while a different defender executed the
tackle, and no individual's DNA drove the engage-or-jockey decision.

This layer makes ownership explicit and deterministic:

1. **Ownership claim** (:func:`select_owner`).  Every tracked outfield defender
   has a claim score from role responsibility (CB > CDM > FB > others), his
   own read rating, his press readiness and his real distance to the contest
   point.  The argmax claims the contest; the runner-up is the support/cover
   man.  No RNG is consumed, and the geometry is mirror-invariant.
2. **One actor end-to-end.**  The selected owner is the man whose own eyes
   produce the read, whose per-actor DNA weights choose the act, and whom
   ``DefensiveChain.generate(owner_name=...)`` executes.  Match facing and
   contest tightness are read from the same actor.
3. **Per-actor action weights** (:func:`actor_action_weights`).  The shared
   danger prior / brain probabilities are multiplied by the actor's own
   defending DNA (tackling, interceptions, clearances + aerial, blocking), so
   two defenders in the same shape do not choose identically.
4. **Contain / jockey** (:func:`contain_propensity`).  A real decision NOT to
   dive in: calm, well-positioned defenders in low danger jockey rather than
   commit; aggressive, panicked, last-ditch defenders engage.  Contain is
   allowed only at open-play contest and direct-clearance sites; the deep
   recovery and second-ball sites are forced material get-it-away acts and
   never contain.  On contain the chain emits NO event (no phantom tackle or
   duel), possession simply continues, and a module probe records the census
   instead of a fake PRESS event (which would inflate ``pressures``).

Gates (both default OFF for baseline-identical A/B work)
--------------------------------------------------------
``PLOFA_DEF_OWNERSHIP=1`` — enables actor-owned contests/reads and per-actor
DNA action weights.  Off -> every existing path is byte-identical.

``PLOFA_DEF_CONTAIN=1`` — enables the contain decision; only live together
with ownership (a jockey decision belongs to a named actor).  Off ->
ownership arm has no contain action.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import defensive_vision as dv

#: Where a defender may choose to contain instead of committing.  Recovery
#: and second-ball sites are excluded: those are forced material acts.
CONTAIN_SITES = ("contest", "direct_clearance")


#: Distance scale (m) over which claim decays: 1 / (1 + (d/8)^2).
CLAIM_DISTANCE_M = 8.0
CLAIM_DISTANCE_M = 8.0

ACTION_NAMES = ("tackle", "interception", "clearance", "block")

_PROBE: Dict[str, Any] = {
    "owner_selected": 0,
    "owner_fallback": 0,
    "contain": 0,
    "contain_by_site": {},
    "contain_by_actor": {},
    "contain_last": None,
}


def _flag_on(name: str) -> bool:
    return str(os.environ.get(name, "0")).strip().lower() in (
        "1", "true", "yes", "on")


def ownership_enabled() -> bool:
    """PLOFA_DEF_OWNERSHIP (default OFF)."""
    return _flag_on("PLOFA_DEF_OWNERSHIP")


def contain_enabled() -> bool:
    """PLOFA_DEF_CONTAIN (default OFF), live only with ownership."""
    return ownership_enabled() and _flag_on("PLOFA_DEF_CONTAIN")


def can_contain_at(site: str) -> bool:
    return site in CONTAIN_SITES


def reset_probe() -> None:
    _PROBE["owner_selected"] = 0
    _PROBE["owner_fallback"] = 0
    _PROBE["contain"] = 0
    _PROBE["contain_by_site"] = {}
    _PROBE["contain_by_actor"] = {}
    _PROBE["contain_last"] = None


def probe_snapshot() -> Dict[str, Any]:
    return {
        "owner_selected": _PROBE["owner_selected"],
        "owner_fallback": _PROBE["owner_fallback"],
        "contain": _PROBE["contain"],
        "contain_by_site": dict(_PROBE["contain_by_site"]),
        "contain_by_actor": dict(_PROBE["contain_by_actor"]),
        "contain_last": (dict(_PROBE["contain_last"])
                         if isinstance(_PROBE["contain_last"], dict) else None),
    }


def _record_contain(actor: str, site: str, danger: float,
                    propensity: float, replaced_action: str) -> None:
    _PROBE["contain"] = int(_PROBE["contain"]) + 1
    sites = _PROBE["contain_by_site"]
    sites[site] = int(sites.get(site, 0)) + 1
    actors = _PROBE["contain_by_actor"]
    actors[actor] = int(actors.get(actor, 0)) + 1
    _PROBE["contain_last"] = {
        "actor": actor,
        "site": site,
        "danger": round(float(danger), 1),
        "propensity": round(float(propensity), 3),
        "replaced_action": replaced_action,
    }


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


def _player_map(engine: Any, defending_team: str,
                def_players: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for p in (def_players or []):
        n = getattr(p, "name", "") or ""
        if n and n not in out:
            out[n] = p
    ap = getattr(engine, "active_players", None)
    if isinstance(ap, dict):
        for p in (ap.get(defending_team, []) or []):
            n = getattr(p, "name", "") or ""
            if n and n not in out:
                out[n] = p
    return out


def _roster_order(engine: Any, defending_team: str,
                  def_players: Optional[Sequence[Any]] = None,
                  lookup: Optional[Dict[str, Any]] = None) -> List[str]:
    pe = getattr(engine, "position_engine", None) or engine
    order: List[str] = []
    seen = set()
    try:
        for n in (getattr(pe, "team_rosters", {}) or {}).get(defending_team, []) or []:
            if n not in seen:
                order.append(n)
                seen.add(n)
    except Exception:
        pass
    for n in (lookup or {}):
        if n not in seen:
            order.append(n)
            seen.add(n)
    for p in (def_players or []):
        n = getattr(p, "name", "") or ""
        if n and n not in seen:
            order.append(n)
            seen.add(n)
    return order


@dataclass
class Ownership:
    """Who owns a defensive contest and who covers behind him."""
    owner: str
    owner_role: str = ""
    distance: float = 0.0
    score: float = 0.0
    rating: float = 50.0
    quality: float = 0.5
    readiness: float = 0.5
    support: str = ""
    support_role: str = ""
    support_distance: float = 0.0
    support_rating: float = 50.0
    support_score: float = 0.0
    tracked: int = 0
    reason: str = "role_readiness_distance"

    def as_meta(self) -> Dict[str, Any]:
        return {
            "def_owner": self.owner,
            "def_owner_role": self.owner_role,
            "def_owner_reason": self.reason,
            "def_owner_distance": round(self.distance, 2),
            "def_owner_rating": round(self.rating, 1),
            "def_owner_quality": round(self.quality, 3),
            "def_owner_readiness": round(self.readiness, 3),
            "def_owner_score": round(self.score, 4),
            "def_support": self.support,
            "def_support_role": self.support_role,
            "def_support_distance": round(self.support_distance, 2),
            "def_support_rating": round(self.support_rating, 1),
            "def_support_score": round(self.support_score, 4),
            "def_ownership_tracked": self.tracked,
        }


def role_claim(position: str) -> float:
    """Role claim: all positions equal, differentiation from read/readiness."""
    return 1.0


def owner_claim_score(player: Any, distance: float) -> float:
    """Deterministic contest claim: role x own read x readiness x proximity."""
    role = 1.0
    rq = _clamp(dv.read_rating(player) / 100.0)
    ready = _clamp(dv.press_readiness(player))
    prox = 1.0 / (1.0 + (max(0.0, float(distance)) / CLAIM_DISTANCE_M) ** 2)
    return role * (0.35 + 0.65 * rq) * (0.55 + 0.45 * ready) * prox


def select_owner(engine: Any, defending_team: str, ctx_x: float, ctx_y: float,
                 def_players: Optional[Sequence[Any]] = None) -> Optional[Ownership]:
    """Pick the contest owner (argmax claim) and his support/cover man.

    Reads only tracked geometric positions and DNA; consumes no RNG.  Returns
    None when the position engine / context is missing or nobody is tracked,
    so callers degrade to the legacy nearest/weighted path.
    """
    if ctx_x is None or ctx_y is None:
        return None
    pe = getattr(engine, "position_engine", None) or engine
    states = getattr(pe, "states", None)
    if not isinstance(states, dict):
        return None
    lookup = _player_map(engine, defending_team, def_players)
    x, y = float(ctx_x), float(ctx_y)
    cands = []
    for name in _roster_order(engine, defending_team, def_players, lookup):
        # Restrict to players actually on the pitch when we know the squad;
        # a stale roster entry (sent off / substituted) must never claim a
        # contest the chain cannot execute.
        if lookup and name not in lookup:
            continue
        st = states.get(name)
        if st is None:
            continue
        if str(getattr(st, "position", "") or "").upper() == "GK":
            continue
        p = lookup.get(name)
        if p is not None and _position(p) == "GK":
            continue
        if p is None:
            # Roster without a player object cannot supply DNA; keep the
            # tracked body with the population-default DNA policy, but keep
            # its role from the tracked state so role claim still works.
            p = type("UnknownDefender", (), {
                "name": name,
                "position": str(getattr(st, "position", "") or ""),
            })()
        try:
            d = math.hypot(float(st.current_x) - x, float(st.current_y) - y)
        except Exception:
            continue
        score = owner_claim_score(p, d)
        cands.append((score, d, name, p))
    if not cands:
        _PROBE["owner_fallback"] = int(_PROBE["owner_fallback"]) + 1
        return None
    cands.sort(key=lambda c: (-c[0], c[1], c[2]))
    best = cands[0]
    sup = cands[1] if len(cands) > 1 else None
    _PROBE["owner_selected"] = int(_PROBE["owner_selected"]) + 1
    return Ownership(
        owner=best[2],
        owner_role=_position(best[3]),
        distance=round(best[1], 3),
        score=round(best[0], 4),
        rating=dv.read_rating(best[3]),
        quality=_clamp(dv.read_rating(best[3]) / 100.0),
        readiness=_clamp(dv.press_readiness(best[3])),
        support=(sup[2] if sup else ""),
        support_role=(_position(sup[3]) if sup else ""),
        support_distance=(round(sup[1], 3) if sup else 0.0),
        support_rating=(dv.read_rating(sup[3]) if sup else 50.0),
        support_score=(round(sup[0], 4) if sup else 0.0),
        tracked=len(cands),
    )


def resolve_actor(engine: Any, defending_team: str, ctx_x: float, ctx_y: float,
                  owner_name: Optional[str] = None,
                  def_players: Optional[Sequence[Any]] = None) -> Optional[Any]:
    """Player object for the named owner, else the deterministic owner."""
    lookup = _player_map(engine, defending_team, def_players)
    if owner_name:
        p = lookup.get(owner_name)
        if p is not None:
            return p
    own = select_owner(engine, defending_team, ctx_x, ctx_y, def_players)
    if own is None:
        return None
    return lookup.get(own.owner)


def actor_action_modifiers(player: Any) -> Dict[str, float]:
    """Per-actor multipliers over the four defensive acts, from DNA."""
    dna = getattr(player, "dna", None)
    if dna is None:
        return {a: 1.0 for a in ACTION_NAMES}
    dfd = getattr(dna, "defending", None)
    mental = getattr(dna, "mental", None)
    tend = getattr(dna, "tendencies", None)
    aerial = _val(dna, "aerial_dominance", 50.0)
    tackling = _val(dfd, "tackling", 50.0)
    interceptions = _val(dfd, "interceptions", 50.0)
    clearances = _val(dfd, "clearances", 50.0)
    blocking = _val(dfd, "blocking", 50.0)
    anticipation = _val(mental, "anticipation", 60.0)
    bravery = _val(mental, "bravery", 60.0)
    tackles_aggr = _clamp(_val(tend, "tackles_aggressively", 0.40), 0.0, 1.0)
    return {
        "tackle": 0.60 + 0.90 * (tackling / 100.0) + 0.18 * tackles_aggr,
        "interception": (0.55 + 0.95 * (interceptions / 100.0)
                         + 0.12 * (anticipation / 100.0)),
        "clearance": (0.50 + 0.75 * (clearances / 100.0)
                      + 0.35 * (aerial / 100.0)),
        "block": 0.50 + 0.85 * (blocking / 100.0) + 0.15 * (bravery / 100.0),
    }


def actor_action_weights(player: Any, base_weights: Sequence[float],
                         feasible: bool = True) -> List[float]:
    """Multiply the shared 4-action prior by the actor's own DNA.

    ``feasible`` keeps the physics grip: clearance/block far from our goal are
    not offered at all (weights zeroed before the draw rather than rolled and
    then clamped).  The returned weights are unnormalised; sampling
    normalises them.
    """
    base = list(base_weights or [])
    if len(base) != len(ACTION_NAMES):
        base = [1.0] * len(ACTION_NAMES)
    mods = actor_action_modifiers(player)
    ws = [max(1e-6, float(base[i])) * mods[a]
          for i, a in enumerate(ACTION_NAMES)]
    if not feasible:
        ws[2] = 0.0
        ws[3] = 0.0
    if sum(ws) <= 0.0:
        ws = [1.0, 1.0, 0.0, 0.0] if not feasible else [1.0] * len(ACTION_NAMES)
    return ws


def contain_propensity(player: Any, danger: float,
                       perception_mult: float = 1.0,
                       site: str = "contest") -> float:
    """Probability the actor chooses to jockey/contain instead of diving in.

    DNA: calm, decisive, well-positioned, concentrated defenders can hold
    their ground; aggressive, tackle-happy, foul-prone defenders commit.
    Situation: danger near our goal pulls him into the challenge (you cannot
    jockey a man in the six-yard box); an uncertain/panicked read also makes
    him dive in rather than contain.  Disallowed sites return 0.
    """
    if not can_contain_at(site):
        return 0.0
    dna = getattr(player, "dna", None)
    if dna is None:
        contain = 0.25
    else:
        mental = getattr(dna, "mental", None)
        tend = getattr(dna, "tendencies", None)
        comp = _val(mental, "composure", 60.0) / 100.0
        dec = _val(mental, "decisions", 60.0) / 100.0
        pos = _val(mental, "positioning", 60.0) / 100.0
        conc = _val(mental, "concentration", 60.0) / 100.0
        aggr = _val(mental, "aggression", 55.0) / 100.0
        tack_aggr = _clamp(_val(tend, "tackles_aggressively", 0.40), 0.0, 1.0)
        fouls = _clamp(_val(tend, "commits_fouls", 0.40), 0.0, 1.0)
        base = 0.18 + 0.44 * (0.32 * comp + 0.28 * dec
                              + 0.22 * pos + 0.18 * conc)
        contain = (base - 0.12 * aggr - 0.16 * tack_aggr - 0.10 * fouls)
    d = _clamp(float(danger or 0.0) / 100.0)
    contain *= (1.0 - 0.68 * d)
    if float(danger or 0.0) >= 80.0:
        contain *= 0.60
    panic = max(0.0, float(perception_mult or 1.0) - 1.0)
    contain *= max(0.30, 1.0 - 0.50 * panic)
    return _clamp(contain, 0.0, 0.75)


def choose_actor_action(engine: Any, defending_team: str, player: Any,
                        danger: float, feasible: bool,
                        base_weights: Sequence[float],
                        perception_mult: float = 1.0,
                        site: str = "contest",
                        rng=None) -> str:
    """Lazily import random to sample the actor's DNA-weighted action.

    Kept separate so tests can verify contain propensity without touching the
    RNG stream, and so the caller owns the legacy branch untouched.
    """
    import random as _random
    rng = rng or _random
    weights = actor_action_weights(player, base_weights, feasible=feasible)
    action = rng.choices(list(ACTION_NAMES), weights=weights)[0]
    if (action in ("tackle", "interception")
            and contain_enabled() and can_contain_at(site)):
        actor_name = str(getattr(player, "name", "") or "")
        prop = contain_propensity(player, danger, perception_mult, site=site)
        if rng.random() < prop:
            _record_contain(actor_name, site, danger, prop, action)
            return "contain"
    return action
