"""Perception layer — imperfect, attribute-dependent, role-specific world sensing.

Inserts BETWEEN ``extract_sensors`` (the exact world) and the brain, per
PLOFA V2 audit Step 1 (imperfect perception) and Step 5 (role-specific
blocks).  Produces a *perceived* 24-d vector from the exact one: range
limits, a forward-facing field of view, positional accuracy noise, and a
relevance top-k filter — all scaled by the player's DNA and role.

CRITICAL PROPERTIES
-------------------
- ``PerceptionConfig(enabled=False)`` returns the IDENTITY: ``perceive(...)``
  delegates straight to ``extract_sensors(...)`` and the array is
  byte-identical for v1 brains.  No behaviour change when off.
- DEFAULT (2026-09-13, user decision "real footballer"): the module default
  is now ``enabled=True, role_blocks=True`` — any runner inherits imperfect
  real-football perception unless a caller pins it.  Identity remains
  explicitly selectable via ``set_perception(PerceptionConfig(enabled=False))``
  or ``PLOFA_PERCEPTION=0``/``PLOFA_PERCEPTION_ROLES=0``.
- Degradation touches ONLY the other-actor geometry features (indices 4-9
  in the 24-d layout — the "omniscient" reads the audit flags).  Self
  (0-3), zone/match-state/DNA features (10-23) stay exact: those are the
  player's own knowledge, not perception of others.
- Role blocks (``role_blocks=True``): each position selects its own
  perception profile (range/FOV/noise scaling, relevance cap), so the
  same physical situation reads differently per role + DNA.  This is a
  *perceptual prior*, not an action rule — the brain chooses intent
  freely, nothing is hard-coded by role.
- Relevance top-k: after range/FOV gating, only the top-k most proximate
  actors (by distance) are kept.  k scales with role (strikers scan a
  smaller window; defenders/gk scan wide).  This implements audit H.2.1.
- Per-snapshot noise draw: positional offsets are drawn deterministically
  from a seed derived from (config.seed, snapshot identity).  Same
  snapshot + same seed → identical perceived vector; different situations
  → different noise (no fixed-bias degeneracy).
- No futurity: every value is derived from the CURRENT frame's geometry
  only.  An actor that is unseen sounds/reads exactly like an empty world
  (counts 0, nearest 1.0, best-forward 0) — perception never invents.
- Deterministic under a fixed seed: two perceive() calls with the same
  snapshot and same seed yield the same perceived vector, so gates and
  tests are reproducible.

Threaded through ``NeuralDecisionBrain.decide``; global switch via
``set_perception(...)`` / ``PLOFA_PERCEPTION`` env var.
"""

from __future__ import annotations

import math
import os
import weakref
import zlib
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np

from brain_sensors import extract_sensors, _get_attr


# ─────────────────────────────────────────────────────────────
# ROLE PROFILES (audit §H.2.8 / §I Step 5)
# ─────────────────────────────────────────────────────────────

# Each canonical position maps to a perception profile:
#   range_scale  — multiplier on the DNA-scaled perception radius
#   fov_deg      — horizontal field of view (degrees), centred forward
#   noise_scale  — multiplier on sigma (composure/anticipation shrinks
#                  sigma; role adjusts: wider-scan roles are more noise-
#                  tolerant, tight-scanning roles less so)
#   max_actors   — relevance top-k: after range/FOV filtering, keep at
#                  most this many combined defenders + teammates.  A
#                  striker sees fewer actors (sharper, narrower reads);
#                  a goalkeeper scans wide and deep.
#
# Positions not in this table get a neutral profile (1.0 / cfg.fov_deg /
# 1.0 / None = unlimited).  Canonicalization strips trailing digits:
# "CB1" → "CB", "CM2" → "CM".
ROLE_PROFILES = {
    "GK":  {"range_scale": 1.15, "fov_deg": 200.0, "noise_scale": 0.85, "max_actors": 12},
    "CB":  {"range_scale": 1.10, "fov_deg": 165.0, "noise_scale": 0.95, "max_actors": 10},
    "LB":  {"range_scale": 1.05, "fov_deg": 160.0, "noise_scale": 0.95, "max_actors": 9},
    "RB":  {"range_scale": 1.05, "fov_deg": 160.0, "noise_scale": 0.95, "max_actors": 9},
    "CDM": {"range_scale": 1.00, "fov_deg": 155.0, "noise_scale": 1.00, "max_actors": 9},
    "CM":  {"range_scale": 1.00, "fov_deg": 150.0, "noise_scale": 1.00, "max_actors": 8},
    "CAM": {"range_scale": 0.95, "fov_deg": 135.0, "noise_scale": 1.05, "max_actors": 7},
    "LW":  {"range_scale": 0.95, "fov_deg": 140.0, "noise_scale": 1.05, "max_actors": 7},
    "RW":  {"range_scale": 0.95, "fov_deg": 140.0, "noise_scale": 1.05, "max_actors": 7},
    "ST":  {"range_scale": 0.90, "fov_deg": 130.0, "noise_scale": 1.10, "max_actors": 6},
    "CF":  {"range_scale": 0.90, "fov_deg": 130.0, "noise_scale": 1.10, "max_actors": 6},
}


def _normalize_position(position: str) -> str:
    """Strip trailing digits from a player position: 'CB1' → 'CB'."""
    return position.strip().rstrip("0123456789")


# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────

@dataclass
class PerceptionConfig:
    """Tunables for the perception model.

    When ``enabled`` is False (default) :func:`perceive` returns the exact
    v1 ``extract_sensors`` array — byte-identical, no behaviour change.
    """
    enabled: bool = True
    # Range (metres) of reliable perception at the extremes of DNA vision.
    range_min: float = 8.0      # a very low-vision player barely perceives nearby actors
    range_max: float = 45.0     # elite vision stretches to midfield distances
    # Horizontal field of view (deg), centred on the forward direction
    # (toward the opponent goal).  Actor behind the player -> unseen.
    # Used as the default when role_blocks=False or position is unknown.
    fov_deg: float = 150.0
    # Accuracy: max positional sigma (metres) for a low mental-attribute
    # player; shrinks toward ~0 for elite vision+anticipation.
    noise_base: float = 3.0
    # Per-position role blocks: when True, each role selects its own
    # range/FOV/noise/top-k profile.  When False, the flat params above
    # apply (Step-1 behaviour).
    role_blocks: bool = True
    # Global top-k cap on total seen actors (defenders + teammates) after
    # range/FOV filtering.  Only used when role_blocks=False.  None means
    # unlimited (Step-1 behaviour).
    max_actors: Optional[int] = None
    # BALL-VISION (2026-09-20): off-ball players no longer get the TRUE
    # ball.  ``ball_vision=True`` gives them a PERCEIVED ball — exact when
    # inside their view cone / range (with distance noise), else a stale
    # "last known" estimate whose uncertainty grows with time out of sight.
    # The on-ball path is untouched (the ball is at the carrier's feet).
    ball_vision: bool = True
    # Maximum range (m) at which the ball is "seen" per snapshot (scaled by
    # the player's DNA vision/anticipation like actors).
    ball_radius: float = 60.0
    # Horizontal FOV (deg) centred on the forward direction — a ball behind
    # the player is NOT seen (same cone the actor gate uses).
    ball_fov_deg: float = 150.0
    # Per-snapshot positional sigma (m) at midfield distance for low mental
    # DNA; shrinks toward ~0 for elite vision/anticipation/composure.
    ball_noise: float = 2.5
    # Uncertainty growth while the ball is out of sight, in METRES PER MINUTE
    # of match clock (`elapsed` passed to `perceive_ball` is minutes).  Was
    # documented as "per simulated second", which the code never did: the
    # caller supplied whole minutes, so 8.0 was 8 m per minute = 0.13 m/s.
    # Since 2026-11-05 the caller supplies a continuous clock, so this is a
    # smooth 8 m/min instead of a step every 60 s.
    ball_stale_growth: float = 8.0
    # OFF-BALL ACTOR HONESTY (2026-09-20): the off-ball press brains used to
    # see all 21 other players at TRUE positions AND the true ball.  With
    # ``offball_actor_perception=True`` the actor lists fed to the off-ball
    # sensor vector are gated/degraded by the SAME cone/range/top-k/noise
    # rules the on-ball path uses (measured from the runner, facing the
    # opponent goal).  Disabled -> byte-identical to the pre-honesty feed.
    offball_actor_perception: bool = True
    # OFF-BALL MOVEMENT HONESTY (2026-09-20): the player's INDIVIDUAL
    # physic-y read of the ball (chase trigger/resustain + involvement
    # gate) runs off his PERSONAL perceived ball — a wrong belief means a
    # wasted sprint or a missed close-down.  The team's SHAPE compaction
    # stays on the true ball (real teams shift shape via communication).
    # Disabled -> byte-identical to the pre-honesty movement feed.
    ball_vision_movement: bool = True
    seed: int = 0

    @classmethod
    def from_env(cls) -> "PerceptionConfig":
        # 2026-09-13: production default is TRUE FOOTBALL — imperfect
        # role-specific perception like a real player sees.  Explicit env
        # values still work: PLOFA_PERCEPTION=0 / PLOFA_PERCEPTION_ROLES=0
        # restore the identity regime for harnesses that need it.
        def _flag(name: str, default: bool) -> bool:
            raw = os.environ.get(name)
            if raw is None or raw == "":
                return default
            return raw.lower() in ("1", "true", "yes", "on")
        enabled = _flag("PLOFA_PERCEPTION", True)
        role_blocks = _flag("PLOFA_PERCEPTION_ROLES", True)
        ball_vision = _flag("PLOFA_BALL_VISION", True)
        offball_actor_perception = _flag("PLOFA_OFFBALL_PERCEPTION", True)
        ball_vision_movement = _flag("PLOFA_BALL_VISION_MOVEMENT", True)
        return cls(enabled=enabled, role_blocks=role_blocks,
                   ball_vision=ball_vision,
                   offball_actor_perception=offball_actor_perception,
                   ball_vision_movement=ball_vision_movement)


_DEFAULT_CONFIG = PerceptionConfig.from_env()


def set_perception(config: PerceptionConfig) -> None:
    """Set the process-wide perception config (global brain switch)."""
    global _DEFAULT_CONFIG
    _DEFAULT_CONFIG = config


def get_perception_config() -> PerceptionConfig:
    return _DEFAULT_CONFIG


def derive_match_seed(home: str, away: str, match_date, competition: str = "") -> int:
    """A stable per-match seed, derived from the match's identity.

    Why this exists
    ---------------
    ``PerceptionConfig.seed`` defaults to ``0`` and nothing ever changed it, so
    the noise a player gets when misreading the ball was byte-identical in every
    match of every season. The same striker, at the same minute, with the same
    staleness, produced the same misread against every opponent. That is not
    realistic, and it is not what the surrounding code intended — the draws are
    derived from a hash of the *situation*, so the design clearly expected the
    match to contribute a term.

    Seeding it from the fixture gives both properties at once:

    * the same fixture replayed produces the same noise (reproducible), and
    * different fixtures produce different noise (realistic variety).

    Why ``zlib.crc32`` and not ``hash()``
    -------------------------------------
    ``hash()`` of a ``str`` depends on ``PYTHONHASHSEED``. Set it to anything
    but 0 and the same match yields different noise — a silent reproducibility
    trap that only shows up on someone else's machine. ``crc32`` is stable
    everywhere, in every process, forever.

    The two per-snapshot noise draws below used ``hash()`` too, and that was
    measured to be the *entire* cross-process cause of this module making
    different matches on different machines (2026-10-04: identical seed with
    PYTHONHASHSEED 0 / 1 / 12345 gave three different matches; pinned to 0 it
    gave three identical ones). They are crc32 now. The 26/27 calibration
    numbers taken before this move were taken under an unpinned hash seed and
    are therefore not reproducible — that was the trade being made knowingly.
    """
    ident = f"{competition}|{home}|{away}|{match_date}"
    return zlib.crc32(ident.encode("utf-8")) & 0xFFFFFFFF


def _resolve_profile(position: str, cfg: PerceptionConfig) -> dict:
    """Resolve per-role perception parameters.

    Returns a dict with keys: range_scale, fov_deg, noise_scale, max_actors.
    When role_blocks is False, returns the flat config defaults (no role
    override).  When role_blocks is True but the position is unknown, falls
    back to neutral (1.0 / cfg.fov_deg / 1.0 / cfg.max_actors).
    """
    if not cfg.role_blocks:
        return {
            "range_scale": 1.0,
            "fov_deg": cfg.fov_deg,
            "noise_scale": 1.0,
            "max_actors": cfg.max_actors,
        }
    canon = _normalize_position(position)
    profile = ROLE_PROFILES.get(canon, {})
    return {
        "range_scale": profile.get("range_scale", 1.0),
        "fov_deg": profile.get("fov_deg", cfg.fov_deg),
        "noise_scale": profile.get("noise_scale", 1.0),
        "max_actors": profile.get("max_actors", cfg.max_actors),
    }


# ─────────────────────────────────────────────────────────────
# PERCEIVED POSITION ENGINE (wraps the real engine)
# ─────────────────────────────────────────────────────────────

class _PerceivedEngine:
    """Delegates to the real position engine but returns noisy positions
    for known actors and (importantly) is PASSED through the SAME helper
    code paths brain_sensors uses, so the degradation is applied where
    distances/counts/openness are computed — feature-for-feature."""

    def __init__(self, engine: Any, offsets: dict[str, float],
                 seed: int, overrides: Optional[Dict[str, tuple]] = None,
                 motions: Optional[Dict[str, tuple]] = None):
        self._engine = engine
        self._offsets = offsets
        self._seed = seed
        self._overrides = overrides or {}
        self._motions = motions or {}

    @property
    def neural_states(self):
        """Cognitive state is NOT perceived through a cone.

        This proxy exists to degrade one thing: ``get_position``. The v8
        situational brain also reads its PLAN block (and the store that
        carries GRU hidden state) from ``neural_states`` — a team's tactical
        plan is knowledge, not something a player sees with his eyes.

        Since the 2026-11-16 "one vision gate" change,
        ``situational_decision.decide`` builds the four blocks from the scene
        engine. Until now that proxy exposed only ``get_position``, so
        ``situational_context.plan_tail`` raised AttributeError, swallowed it
        and returned six zeros for EVERY decision (measured: 100% of CB
        decisions in the 2026-11-23 attribution probe), while the real store
        kept the plan and the recurrence. Deliberately narrow: only the
        cognitive store crosses this boundary. Every geometric method still
        sees the noisy positions below, so perception is unchanged.

        ``PLOFA_LEGACY_PLAN_FEED=1`` restores the dead-block behaviour for A/B.
        """
        import os
        if os.environ.get("PLOFA_LEGACY_PLAN_FEED"):
            raise AttributeError("legacy: perceived engine has no neural_states")
        return self._engine.neural_states

    @property
    def states(self):
        """The actors' spatial states - ON by owner decision (2026-12-21).

        ``role_features._wing_block`` reads ``pe.states`` for the
        defender-prediction slots (marker approach speed / commitment) and
        the velocity-based WING features.  This proxy never exposed it, so
        8 of the 19 WING slots are ZERO both in the collected corpus and in
        live play: the shipped WING brains were trained with those inputs
        constant, and their weights never received a gradient from them.
        Feeding real values now changes behaviour with untrained weights -
        the owner has decided realism comes first:

            PLOFA_PERCEIVED_STATES=0   restores the zero-slot behaviour

        ``_wing_block``'s try/except keeps the slots at zero if this raises.
        """
        import os
        if os.environ.get("PLOFA_PERCEIVED_STATES", "1") == "0":
            raise AttributeError("perceived engine has no states")
        return getattr(self._engine, "states", {})

    def knows(self, name: str) -> bool:
        return name in self._overrides or name in self._offsets

    def get_position(self, name: str, *, allow_unknown: bool = True):
        if name in self._overrides:
            return self._overrides[name]
        if (not allow_unknown) and (not self.knows(name)):
            return None
        px, py = self._engine.get_position(name)
        off = self._offsets.get(name)
        if off is not None:
            px += off[0]
            py += off[1]
        return px, py

    def motion_cue(self, name: str):
        """Perceived motion cue (vx,vy,confidence). Not true velocity."""
        m = self._motions.get(name)
        if m is not None:
            return m
        return (0.0, 0.0, 0.0)

    def get_velocity(self, name: str):
        vx, vy, conf = self.motion_cue(name)
        if conf <= 0.0:
            return (0.0, 0.0)
        return (vx * conf, vy * conf)


# ─────────────────────────────────────────────────────────────
# ACTOR MEMORY (step 2, OFF by default)
# ─────────────────────────────────────────────────────────────
# Ball vision remembers the ball; actors used to leave no trace at all —
# every value was derived from the CURRENT frame, so a runner seen two
# seconds ago was indistinguishable from one who had never existed.  This
# store keeps each player's last sighting of each other player and lets a
# recently-seen man survive briefly in the scene (with a growing position
# error) after he leaves the cone.

@dataclass
class _ActorRecall:
    x: float
    y: float
    t: float        # match SECOND of the sighting (match_clock_s)
    sigma: float    # sighting noise (m)
    vx: float = 0.0  # velocity at the sighting (m/s), if it was known
    vy: float = 0.0
    vel_known: bool = False


# position_engine -> {observer name -> {target name -> recall}}
_ACTOR_MEM: Any = weakref.WeakKeyDictionary()
# Diagnostics only (no decision reads this): sightings recorded, men recalled
# into the scene, and recalls refused because the trace was too old, so a
# match can answer "is the memory actually live" without an outcome diff.
ACTOR_MEMORY_PROBE: Dict[str, int] = {"recorded": 0, "recalled": 0,
                                     "expired": 0}
# How long a sighting stays usable.  With a seconds clock this is a real
# working-memory horizon.  The horizon scales with the observer's vision and
# anticipation (`_recall_window`): a good reader keeps the map longer.  A
# recalled man is restored as last-seen position + expected motion, and the
# error grows far slower when that motion was known.
_ACTOR_MEMORY_WINDOW_S = 5.0
_ACTOR_MEMORY_WINDOW_DNA_S = 6.0
#: Position-error growth per second of age.  With a known velocity the
#: prediction absorbs the motion and only acceleration/turning is left; with
#: no velocity it is the old random walk.
_ACTOR_MEMORY_GROW_PRED_MPS = 0.30
_ACTOR_MEMORY_GROW_MPS = 0.75
#: How long a constant-velocity extrapolation is trusted before it decays
#: (a footballer changes direction; a 5 s straight-line guess is fiction).
_ACTOR_MEMORY_PREDICT_TAU_S = 1.5


def _recall_window(player: Any) -> float:
    """Memory horizon in seconds, scaled by vision and anticipation."""
    mental = getattr(getattr(player, "dna", None), "mental", None)
    vision = max(0.0, min(100.0, float(getattr(mental, "vision", 60.0) or 0.0)))
    antic = max(0.0, min(100.0, float(getattr(mental, "anticipation", 60.0) or 0.0)))
    engagement = (vision + antic) / 200.0
    return _ACTOR_MEMORY_WINDOW_S + _ACTOR_MEMORY_WINDOW_DNA_S * engagement


def actor_memory_armed() -> bool:
    """PLOFA_ACTOR_MEMORY: actors leave a decaying trace (ON by default).

    Owner decision 2026-12-21: the vision pipeline should remember what it
    saw, not just the ball.  ``PLOFA_ACTOR_MEMORY=0`` restores the no-trace
    scene.  The trace only ever re-serves a man at his LAST-SEEN position with
    an error that grows with age -- never the true one.
    """
    return os.environ.get("PLOFA_ACTOR_MEMORY", "1") != "0"


def clear_actor_memory() -> None:
    _ACTOR_MEM.clear()


def _memory_key(pe: Any) -> Any:
    """The stable object actor memory is stored under.

    ``perceive`` is often handed a PERCEIVED wrapper (``_PerceivedEngine`` from
    this module, ``_OnballPerceivedPitch`` from onball_vision), and those are
    rebuilt on every touch.  Keying memory on the wrapper therefore drops it
    between decisions -- measured: zero recalls in a match even with the whole
    squad passed in.  Unwrap to the real PositionEngine.
    """
    seen = set()
    cur = pe
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        inner = getattr(cur, "_engine", None)
        if inner is None:
            break
        cur = inner
    return cur


def _recall_for(pe: Any, observer: str) -> Dict[str, _ActorRecall]:
    try:
        return _ACTOR_MEM.setdefault(
            _memory_key(pe), {}).setdefault(observer, {})
    except (TypeError, AttributeError):
        return {}


def _served_from_memory(engine: Any, name: str) -> bool:
    """Was this actor's position served by a memory override, not by sight?

    Recording such a sighting would refresh the timestamp of a memory from
    the memory itself -- the trace would never age.  One level unwrap is
    enough for both perceived wrappers.
    """
    inner = getattr(engine, "_engine", None)
    overrides = getattr(inner, "_overrides", None)
    return bool(overrides) and name in overrides


def _actor_velocity(pe: Any, name: str):
    """(vx, vy, known) of an actor at a sighting, from the real engine."""
    try:
        st = getattr(_memory_key(pe), "states", {}).get(name)
        if st is None:
            return 0.0, 0.0, False
        return (float(getattr(st, "velocity_x", 0.0)),
                float(getattr(st, "velocity_y", 0.0)), True)
    except Exception:
        return 0.0, 0.0, False


def _actor_memory_update_and_inject(
    pe: Any, observer: str, now_s: float,
    input_lists: tuple, seen_lists: tuple, engine: Any,
    seed: int, sigma: float, window_s: float = _ACTOR_MEMORY_WINDOW_S,
):
    """Record what was seen; briefly restore what was seen moments ago.

    Returns ``(teammates, defenders, overrides)`` — the scene lists with
    any still-fresh recalls added, and the remembered positions for the
    perceived engine to serve.
    """
    mates_in, defs_in = input_lists
    mates_seen, defs_seen = seen_lists
    seen_names = {getattr(a, "name", "") for a in mates_seen + defs_seen}
    mem = _recall_for(pe, observer)

    # Record fresh sightings at their PERCEIVED (noisy) positions.
    for actor in mates_seen + defs_seen:
        name = getattr(actor, "name", "")
        if _served_from_memory(engine, name):
            continue
        try:
            px, py = engine.get_position(name)
        except Exception:
            continue
        vx, vy, vel_known = _actor_velocity(pe, name)
        mem[name] = _ActorRecall(float(px), float(py), float(now_s),
                                 float(sigma), vx, vy, vel_known)
        ACTOR_MEMORY_PROBE["recorded"] += 1

    # Restore actors that just left the cone.
    overrides: Dict[str, tuple] = {}
    tms, defs = list(mates_seen), list(defs_seen)
    for source, target in ((mates_in, tms), (defs_in, defs)):
        for actor in source or []:
            name = getattr(actor, "name", "")
            if not name or name in seen_names or name == observer:
                continue
            rec = mem.get(name)
            if rec is None:
                continue
            age_s = float(now_s) - rec.t
            if age_s <= 0.0 or age_s > window_s:
                ACTOR_MEMORY_PROBE["expired"] += 1
                continue
            # Belief, not truth: last-seen position carried forward by the
            # motion he had when last seen.  The extrapolation decays (a
            # player turns), and the residual error grows with age.
            if rec.vel_known:
                grow = rec.sigma + _ACTOR_MEMORY_GROW_PRED_MPS * age_s
                eff = _ACTOR_MEMORY_PREDICT_TAU_S * (
                    1.0 - math.exp(-age_s / _ACTOR_MEMORY_PREDICT_TAU_S))
                base_x = rec.x + rec.vx * eff
                base_y = rec.y + rec.vy * eff
            else:
                grow = rec.sigma + _ACTOR_MEMORY_GROW_MPS * age_s
                base_x, base_y = rec.x, rec.y
            ident = f"{observer}:{name}:recall:{now_s:.2f}:{int(cfg_seed(seed))}"
            rng = np.random.default_rng(
                zlib.crc32(ident.encode("utf-8")) & 0xFFFFFFFF)
            mx = base_x + float(rng.normal(0.0, grow))
            my = base_y + float(rng.normal(0.0, grow))
            overrides[name] = (mx, my)
            ACTOR_MEMORY_PROBE["recalled"] += 1
            # Restore the ORIGINAL actor, never a proxy: scene lists flow
            # downstream into _build_decision and the engine's movement code,
            # which read player.dna.  A SimpleNamespace proxy crashes a match.
            target.append(actor)
            seen_names.add(name)
    return tms, defs, overrides


def cfg_seed(seed: int) -> int:
    """Stable int seed for the recall draw (crc32, never hash())."""
    try:
        return int(seed)
    except (TypeError, ValueError):
        return 0


# ─────────────────────────────────────────────────────────────
# VISIBILITY GEOMETRY
# ─────────────────────────────────────────────────────────────

# Maximum realistic head turn (radians) — a player at full rotation
# (head + upper body twist) can check their shoulder by about 80°.
# Elite scan rates mean this happens constantly; poor readers barely
# glance back.
_MAX_HEAD_TURN_RAD: float = np.deg2rad(80.0)


def _forward_angle(attacks_right: bool) -> float:
    """Bearing (radians) of the direction the player faces.

    Legacy wrapper returning only the body-forward direction (toward
    the opponent goal).  Used for ACTOR visibility, which is fine as a
    constant — the fix for ball-invisibility (ball behind a defender who
    never checks) lives in :func:`_facing_angle`.
    """
    return 0.0 if attacks_right else np.pi


def _facing_angle(player: Any, from_x: float, from_y: float,
                  ball_x: float, ball_y: float,
                  attacks_right: bool,
                  fov_half: float = np.pi / 2.0) -> float:
    """Per-player facing angle (radians).

    On-ball players face the opponent goal (attacking direction), same as
    the legacy constant.  Off-ball players turn their HEAD toward the ball
    when it sits outside their forward-facing cone — a realistic shoulder
    check.  The turn magnitude is modulated by vision + anticipation,
    so an elite reader of the game checks more often and sees more.

    THE TURN IS "JUST ENOUGH", NOT A FIXED FRACTION OF 80 DEGREES
    -------------------------------------------------------------
    This used to be::

        turn = MAX_HEAD_TURN * engagement * behind_frac

    where ``behind_frac`` ramped from 0 at 90° to 1 at 180°.  That is
    inverted at the edge, and it left a dead band: a ball 95° off the front
    is outside a 150° FOV (edge at 75°) and got a 0.6° head turn, so it
    stayed invisible while the code claimed the player had turned to look at
    it.  Everything between the FOV edge and ~110° was permanently unseen —
    the exact region a shoulder check exists for.

    Now the head turns only as far as it has to (``need``), capped by how
    much lateral range this player actually uses (``reach``, scaled by
    vision+anticipation):

        need  = how far outside the cone the ball is
        reach = MAX_HEAD_TURN * (0.4 + 0.6 * engagement)
        turn  = sign(diff) * min(need, reach)

    So a ball just past the FOV edge is brought IN by a 20° glance, a ball
    at 150° needs 75°, and a ball directly behind at 180° needs 105° —
    more than the neck has, which is why it takes a full scan sweep
    (``ball_vision``) or a body turn to find.  That is the distinction the
    scan model is supposed to be about.

    ``fov_half`` lets each caller pass the cone it will actually test with
    (role FOV on the actor path, ``ball_fov_deg`` on the ball path), so the
    turn and the visibility test agree by construction.

    The ball-at-feet guard matters: on the carrier's own call the ball is
    at (from_x, from_y), and `arctan2(0, 0)` would otherwise spin the head
    to a random direction and change what he can see.
    """
    forward = 0.0 if attacks_right else np.pi
    if math.hypot(ball_x - from_x, ball_y - from_y) < 2.0:
        return forward          # ball at his feet: no look target
    # Angle from the player to the ball
    ball_angle = np.arctan2(ball_y - from_y, ball_x - from_x)
    diff = (ball_angle - forward + np.pi) % (2 * np.pi) - np.pi
    # Ball is inside the cone -> face forward (it is already in view).
    if abs(diff) <= fov_half:
        return forward
    # Outside the cone: turn just far enough to bring it in, up to this
    # player's lateral range.
    mental = getattr(getattr(player, "dna", None), "mental", None)
    vision = _clamp(_get_attr(mental, "vision", 60.0) / 100.0)
    anticipation = _clamp(_get_attr(mental, "anticipation", 60.0) / 100.0)
    engagement = 0.5 * vision + 0.5 * anticipation
    need = abs(diff) - fov_half
    reach = _MAX_HEAD_TURN_RAD * (0.4 + 0.6 * engagement)
    turn = min(need, reach)
    return forward + float(np.sign(diff)) * turn


def _bearing_diff(from_x: float, from_y: float, to_x: float, to_y: float,
                  forward: float) -> float:
    """Signed angle between the player's forward direction and the vector
    from the player to ``(to_x, to_y)`` — used for the FOV cone."""
    ang = np.arctan2(to_y - from_y, to_x - from_x)
    diff = (ang - forward + np.pi) % (2 * np.pi) - np.pi
    return float(diff)


def _is_visible_bearing(from_x: float, from_y: float,
                        to_x: float, to_y: float,
                        facing: float, radius: float, fov_rad: float) -> bool:
    """The single cone test.  ``facing`` is an ABSOLUTE world bearing.

    Every visibility caller now goes through this one function, so the
    carrier's held heading and the legacy constant forward are tested by
    exactly the same geometry — no second cone, no second rule.
    """
    dist = np.hypot(to_x - from_x, to_y - from_y)
    if dist > radius:
        return False
    if abs(_bearing_diff(from_x, from_y, to_x, to_y, facing)) > fov_rad / 2.0:
        return False
    return True


def _is_visible(from_x: float, from_y: float, to_x: float, to_y: float,
                attacks_right: bool, radius: float, fov_rad: float) -> bool:
    return _is_visible_bearing(
        from_x, from_y, to_x, to_y,
        _forward_angle(attacks_right), radius, fov_rad)


def _is_visible_facing(player: Any, from_x: float, from_y: float,
                       to_x: float, to_y: float,
                       ball_x: float, ball_y: float,
                       attacks_right: bool, radius: float,
                       fov_rad: float) -> bool:
    """Like :func:`_is_visible` but uses the per-player dynamic facing
    angle (head-turn toward the ball) instead of the constant forward.
    This is the variant used by ball-vision, where a defender checking his
    shoulder genuinely sees the ball come back into view."""
    return _is_visible_bearing(
        from_x, from_y, to_x, to_y,
        _facing_angle(player, from_x, from_y, ball_x, ball_y, attacks_right),
        radius, fov_rad)


def _mental_scale(player: Any, fatigue: float = 0.0) -> tuple[float, float]:
    """Return (perception_power, accuracy_factor) from the player's DNA.

    ``perception_power`` in [0,1] scales the perception radius (vision +
    anticipation); ``accuracy_factor`` in [0,1] scales noise down (1 =
    elite accuracy ~ 0 noise).

    FATIGUE DEGRADATION (2026-10-27): a player at 80 % stamina perceives at
    ~90 % effectiveness.  At 40 % stamina he is at ~70 %.  Fatigue eats
    BOTH power and accuracy — a tired player literally sees less and reads
    worse, which is what makes game management a real skill.
    """
    mental = getattr(getattr(player, "dna", None), "mental", None)
    vision = _clamp(_get_attr(mental, "vision", 60.0) / 100.0)
    anticipation = _clamp(_get_attr(mental, "anticipation", 60.0) / 100.0)
    composure = _clamp(_get_attr(mental, "composure", 60.0) / 100.0)
    power = 0.5 * vision + 0.5 * anticipation
    acc = 0.4 * vision + 0.3 * anticipation + 0.3 * composure
    # Fatigue multiplier: a linear ramp from 1.0 at fatigue=0 to ~0.55 at
    # fatigue=1.0 — a completely gassed player perceives half as well.
    fatigue_mult = 1.0 - 0.45 * _clamp(fatigue)
    return power * fatigue_mult, acc * fatigue_mult


def _tunnel_vision_fov(base_fov_deg: float, speed_mps: float,
                       under_pressure: bool = False) -> float:
    """Effective horizontal FOV (deg) after accounting for:

    1. SPRINT NARROWING: at full sprint (> 7 m/s, roughly 25 km/h) the
       effective FOV narrows to ~90° (tunnel vision).  At jog (~2 m/s) it
       is essentially the full base FOV.  Linear ramp between.
    2. PRESSURE NARROWING: under high pressure, attention narrows by an
       additional ~15°.  This models the real "gaze anchoring" effect
       where anxious players stare at the ball and miss the periphery.

    Both effects are additive — a player sprinting under pressure sees
    barely 75° of the pitch, which is exactly when he is most likely to
    miss a blind-side run.
    """
    speed = max(0.0, speed_mps)
    # Thresholds below jog (2 m/s) -> full FOV; at sprint (7+ m/s) -> 90 deg.
    sprint_shrink = max(0.0, (speed - 2.0) / 5.0) * (base_fov_deg - 90.0)
    # Pressure costs a fixed ~15° additional narrowing.
    pressure_shrink = 15.0 if under_pressure else 0.0
    return max(60.0, base_fov_deg - sprint_shrink - pressure_shrink)


def _peripheral_glimpse(bearing: float, fov_rad: float,
                        vision_power: float,
                        rng: Optional[np.random.Generator] = None) -> bool:
    """Can the player glimpse something in their peripheral vision?

    Even when an object is outside the central FOV (narrow cone for crisp
    vision), the human periphery detects motion and large shapes up to
    ~170° horizontal.  This function returns True if a random glance
    based on the player's vision power catches the ball in the periphery.

    The probability is highest just outside the FOV edge and decays
    linearly to zero at 170° total (85° off each side).

    ``rng`` is an optional numpy Generator for deterministic draws (the
    same discipline ``perceive()`` uses for positional noise).  When None,
    fresh randomness is used (non-deterministic fallback).
    """
    # How far outside the central FOV is it?  (0 = at the edge)
    abs_bearing = abs(bearing)
    peripheral_start = fov_rad / 2.0
    peripheral_max = np.deg2rad(85.0)  # ~170° total peripheral range
    if abs_bearing <= peripheral_start:
        return False  # already in central vision, not a "glimpse"
    if abs_bearing >= peripheral_max:
        return False  # completely out of sight
    # Decaying probability from the edge outward
    edge_distance = (abs_bearing - peripheral_start) / (peripheral_max - peripheral_start)
    glimpse_prob = 0.35 * vision_power * (1.0 - edge_distance)
    if rng is not None:
        return float(rng.random()) < glimpse_prob
    return np.random.random() < glimpse_prob


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


# ─────────────────────────────────────────────────────────────
# PERCEIVE
# ─────────────────────────────────────────────────────────────

def perceive(
    player: Any,
    x: float,
    y: float,
    teammates: List[Any],
    defenders: List[Any],
    position_engine: Any,
    under_pressure: bool,
    attacks_right: bool,
    game_state: Any,
    minute: float = 45.0,
    team_possession: bool = True,
    score_diff: int = 0,
    config: Optional[PerceptionConfig] = None,
    return_scene: bool = False,
    facing: Optional[float] = None,
    clamp_facing: bool = False,
    now_s: Optional[float] = None,
):
    """24-d PERCEIVED sensor vector.  Disabled -> exact v1 identity.

    Same signature as ``brain_sensors.extract_sensors`` (plus ``config``)
    so it is a drop-in replacement at the decide() call site.

    When ``return_scene`` is True, returns ``(vector, scene)`` where
    ``scene`` = {"teammates", "defenders", "position_engine"} — the SAME
    perceived lists/engine the shared block was read through.  The role
    block (role_features.role_block) is then derived from that identical
    perceived world, so a v2 brain's shared 24-d and its role tail always
    agree about what the player can actually see.

    ``facing`` (optional, absolute world bearing) is the player's HELD head
    heading from his last scan.  When supplied it replaces the constant
    attacking-direction cone for actor visibility — this is how the on-ball
    carrier inherits the check he made before the ball arrived.  ``None``
    keeps the legacy forward cone, byte-identical to every existing caller.

    ``clamp_facing`` limits a supplied heading to the role's forward cone
    (minus a 10 deg margin), so the check survives but the carrier cannot
    turn his back on the pitch.  The raw head bearing is still available to
    the failed A/B arm by leaving this False.
    """
    cfg = config if config is not None else _DEFAULT_CONFIG
    if (not cfg.enabled) or position_engine is None:
        # IDENTITY MODE: byte-identical to v1 for backwards compatibility.
        # (Without a position engine there is no geometry to degrade and v1
        # already falls back to canned positions, so stay byte-identical.)
        vec = extract_sensors(
            player, x, y, teammates, defenders, position_engine,
            under_pressure, attacks_right, game_state, minute,
            team_possession=team_possession, score_diff=score_diff,
        )
        scene = {
            "teammates": teammates or [],
            "defenders": defenders or [],
            "position_engine": position_engine,
        }
        return (vec, scene) if return_scene else vec

    # ── Resolve role profile ─────────────────────────────────
    pos = getattr(player, "position", "")
    prof = _resolve_profile(pos, cfg)

    power, acc = _mental_scale(player)

    radius = (cfg.range_min + (cfg.range_max - cfg.range_min) * power) * prof["range_scale"]
    fov_rad = np.deg2rad(prof["fov_deg"])
    sigma = cfg.noise_base * (1.0 - acc) * prof["noise_scale"]

    # Clamp the inherited check to the FORWARD cone.  The failed raw arm
    # (2026-12-01) gave the carrier a backward-looking cone whenever the
    # ball arrived from behind, which erased his forward receivers and cut
    # xG/chances by ~40 %.  A check is allowed to survive; a 180° turn at
    # reception is not.  The 10 deg margin keeps dead ahead comfortably
    # inside the cone for every role (ST 130° -> +/-55°, GK 200° -> +/-90°).
    if facing is not None and clamp_facing:
        _forward = _forward_angle(attacks_right)
        _half = max(0.0, fov_rad / 2.0 - np.deg2rad(10.0))
        _diff = (float(facing) - _forward + np.pi) % (2.0 * np.pi) - np.pi
        facing = _forward + float(np.clip(_diff, -_half, _half))

    def _truth(name):
        if position_engine is None:
            return None
        try:
            return position_engine.get_position(name)
        except Exception:
            return None

    def _visible_actor(a: Any, kind: str) -> bool:
        pos = _truth(a.name)
        if pos is None:
            return True  # no geometry available -> optimistically seen
        if facing is not None:
            return _is_visible_bearing(x, y, pos[0], pos[1],
                                       float(facing), radius, fov_rad)
        return _is_visible(x, y, pos[0], pos[1], attacks_right, radius, fov_rad)

    # Keep only actors the player can actually see right now.
    seen_defs = [d for d in (defenders or []) if _visible_actor(d, "def")]
    seen_tms = [t for t in (teammates or []) if _visible_actor(t, "tm")]

    # ── Relevance top-k (audit H.2.1) ──────────────────────
    k = prof["max_actors"]
    if k is not None and len(seen_defs) + len(seen_tms) > k:
        def _actor_dist(a):
            p = _truth(a.name)
            if p is None:
                return 9999.0
            return float(np.hypot(p[0] - x, p[1] - y))

        ranked = sorted(
            [(d, "def") for d in seen_defs] + [(t, "tm") for t in seen_tms],
            key=lambda pair: _actor_dist(pair[0]),
        )[:k]
        seen_defs = [a for a, kind in ranked if kind == "def"]
        seen_tms = [a for a, kind in ranked if kind == "tm"]

    # ── Per-snapshot noise draw ──────────────────────────────
    # Deterministic: same (seed, player, snapshot) → same offsets; different
    # situations → different draws.  Avoids the fixed-bias degeneracy of
    # using the same rng for every call.
    _ident = f"{getattr(player, 'name', '')}:{x:.3f}:{y:.3f}:{minute:.1f}:{len(seen_defs)}:{len(seen_tms)}"
    # crc32 not hash(): see _fixture_seed's docstring -- hash() of a str is
    # PYTHONHASHSEED-salted, which made the same fixture replay into three
    # different matches on three different machines. Fixed 2026-10-04.
    draw_seed = (cfg.seed * 2654435761
                 + zlib.crc32(_ident.encode("utf-8"))) & 0xFFFFFFFF
    rng = np.random.default_rng(draw_seed)

    offsets: dict[str, float] = {}
    for a in seen_defs + seen_tms:
        if sigma > 1e-9:
            offsets[a.name] = (float(rng.normal(0.0, sigma)),
                               float(rng.normal(0.0, sigma)))
        else:
            offsets[a.name] = (0.0, 0.0)
    noisy_engine = _PerceivedEngine(position_engine, offsets, cfg.seed)

    # STEP 2 (OFF by default): a man seen a moment ago survives briefly in
    # the scene with a position error that grows with staleness.  With the
    # switch off this function is not called and the scene is unchanged.
    if actor_memory_armed():
        # The honest time base is the match clock in SECONDS.  `minute` is
        # quantised to whole minutes on the live path (GameState is an enum,
        # not a clock), which makes every age either 0 s or 60 s -- useless
        # for a working-memory horizon.  Callers that have the continuous
        # clock pass it as ``now_s``; without it the minute fallback keeps
        # the old (coarse) behaviour rather than inventing precision.
        _now_s = now_s
        if _now_s is None:
            try:
                _now_s = float(getattr(game_state, "match_clock_s", 0.0))
            except (TypeError, ValueError):
                _now_s = 0.0
            if _now_s <= 0.0:
                _now_s = float(minute) * 60.0
        seen_tms, seen_defs, overrides = _actor_memory_update_and_inject(
            position_engine, getattr(player, "name", ""), float(_now_s),
            (teammates, defenders), (seen_tms, seen_defs), noisy_engine,
            cfg.seed, sigma, window_s=_recall_window(player))
        if overrides:
            noisy_engine = _PerceivedEngine(
                position_engine, offsets, cfg.seed, overrides=overrides)

    vec = extract_sensors(
        player, x, y, seen_tms, seen_defs, noisy_engine,
        under_pressure, attacks_right, game_state, minute,
        team_possession=team_possession, score_diff=score_diff,
    )
    scene = {
        "teammates": seen_tms,
        "defenders": seen_defs,
        "position_engine": noisy_engine,
    }
    return (vec, scene) if return_scene else vec


# ─────────────────────────────────────────────────────────────
# OFF-BALL ACTOR GATE (2026-09-20)
# ─────────────────────────────────────────────────────────────
# The off-ball press brains used to see all 21 other players' true
# positions.  This is the off-side counterpart of perceive(): the SAME
# cone/range/top-k/noise rules, measured from the runner (the player not on
# the ball) facing the opponent goal.  Disabled -> identity.

def perceive_offball_actors(
    player: Any,
    x: float,
    y: float,
    teammates: List[Any],
    defenders: List[Any],
    position_engine: Any,
    attacks_right: bool,
    config: Optional[PerceptionConfig] = None,
    return_meta: bool = False,
    ball_x: Optional[float] = None,
    ball_y: Optional[float] = None,
    match_minute: Optional[float] = None,
):
    """Gate + degrade the off-ball vision lists like the on-ball gate.

    Returns ``(seen_tms, seen_defs, engine_for_sensors)``.  When disabled
    (or no geometry) returns the ORIGINAL lists and engine — byte-identical
    to the pre-actor-honesty feed.  ``return_meta`` adds ``{"seen", "sigma",
    "radius"}`` for the diagnostic.

    SCANNING (2026-11-05)
    ---------------------
    When ``ball_x/ball_y`` are supplied the cone is centred on the player's
    HEAD-TURN facing (``_facing_angle``) instead of the constant attacking
    direction.  This is what makes a shoulder check worth anything: a glance
    toward the ball rotates the world he can see, so the press he is checking
    for becomes visible.  Without them the old constant-forward cone is used,
    so every existing caller and test is unchanged.

    ``match_minute`` likewise brings this path onto the same fatigue curve
    ``ball_vision`` already uses (a gassed player perceives worse); omitted,
    fatigue is zero and the numbers are the pre-2026-11-05 ones.
    """
    cfg = config if config is not None else _DEFAULT_CONFIG
    if (not cfg.enabled) or (not cfg.offball_actor_perception) \
            or position_engine is None:
        out = (teammates or [], defenders or [], position_engine)
        return (*out, {"seen": len(out[0]) + len(out[1]), "sigma": 0.0,
                       "radius": 0.0}) if return_meta else out

    pos = getattr(player, "position", "")
    prof = _resolve_profile(pos, cfg)
    fatigue = 0.0
    if match_minute is not None:
        mental_for_fatigue = getattr(getattr(player, "dna", None), "physical", None)
        stamina = _clamp(_get_attr(mental_for_fatigue, "stamina", 65.0) / 100.0)
        match_frac = max(0.0, min(1.15, float(match_minute) / 90.0))
        fatigue = max(0.0, min(1.0, match_frac * (1.35 - stamina)))
    power, acc = _mental_scale(player, fatigue=fatigue)
    radius = (cfg.range_min + (cfg.range_max - cfg.range_min) * power) * \
        prof["range_scale"]
    fov_rad = np.deg2rad(prof["fov_deg"])
    sigma = cfg.noise_base * (1.0 - acc) * prof["noise_scale"]

    def _truth(name):
        try:
            return position_engine.get_position(name)
        except Exception:
            return None

    facing: Optional[float] = None
    if ball_x is not None and ball_y is not None:
        facing = _facing_angle(player, x, y, ball_x, ball_y, attacks_right,
                               fov_half=fov_rad / 2.0)

    def _visible(a):
        p = _truth(getattr(a, "name", ""))
        if p is None:
            return True  # no geometry -> optimistically seen
        if math.hypot(p[0] - x, p[1] - y) > radius:
            return False
        if facing is None:
            half = _bearing_diff(x, y, p[0], p[1], _forward_angle(attacks_right))
        else:
            half = _bearing_diff(x, y, p[0], p[1], facing)
        return abs(half) <= fov_rad / 2.0

    seen_defs = [d for d in (defenders or []) if _visible(d)]
    seen_tms = [t for t in (teammates or []) if _visible(t)]

    k = prof["max_actors"]
    if k is not None and len(seen_defs) + len(seen_tms) > k:
        def _actor_dist(a):
            p = _truth(getattr(a, "name", ""))
            if p is None:
                return 9999.0
            return float(np.hypot(p[0] - x, p[1] - y))

        ranked = sorted(
            [(d, "def") for d in seen_defs] + [(t, "tm") for t in seen_tms],
            key=lambda pair: _actor_dist(pair[0]),
        )[:k]
        seen_defs = [a for a, kind in ranked if kind == "def"]
        seen_tms = [a for a, kind in ranked if kind == "tm"]

    ident = f"{getattr(player, 'name', '')}:{x:.3f}:{y:.3f}:{len(seen_defs)}:{len(seen_tms)}"
    # crc32 not hash(): see _fixture_seed's docstring -- hash() of a str is
    # PYTHONHASHSEED-salted. Fixed 2026-10-04.
    draw_seed = (cfg.seed * 2654435761
                 + zlib.crc32(ident.encode("utf-8"))) & 0xFFFFFFFF
    rng = np.random.default_rng(draw_seed)

    offsets: dict[str, float] = {}
    for a in seen_defs + seen_tms:
        if sigma > 1e-9:
            offsets[a.name] = (float(rng.normal(0.0, sigma)),
                               float(rng.normal(0.0, sigma)))
        else:
            offsets[a.name] = (0.0, 0.0)
    noisy_engine = _PerceivedEngine(position_engine, offsets, cfg.seed) \
        if offsets else position_engine

    out = (seen_tms, seen_defs, noisy_engine)
    return (*out, {"seen": len(seen_tms) + len(seen_defs), "sigma": sigma,
                   "radius": radius}) if return_meta else out


def perceive_offball_scene(
    player: Any,
    x: float,
    y: float,
    teammates: List[Any],
    defenders: List[Any],
    position_engine: Any,
    attacks_right: bool,
    config: Optional[PerceptionConfig] = None,
    return_meta: bool = False,
    ball_x: Optional[float] = None,
    ball_y: Optional[float] = None,
    match_minute: Optional[float] = None,
    facing: Optional[float] = None,
    now_s: Optional[float] = None,
):
    """Off-ball SEEING for a player decision (same eyes+memory path as carrier).

    Unified path: uses onball_vision.view_for_scene which runs the carrier-style
    shoulder-check/head routine (cadence, side choice, gaze publish), role FOV/
    range, near-field awareness, and working memory for teammates+opponents.
    The returned perceived engine serves remembered/seen coordinates (never
    true hidden positions). Caller must iterate returned lists and read
    positions through the returned engine.

    Returns ``(seen_teammates, seen_defs, perceived_engine)``; with
    ``return_meta=True`` appends a meta dict.  When perception is disabled
    this is the identity gate.
    """
    cfg_local = config or get_perception_config()
    pos = getattr(player, "position", "") or ""
    minute = float(match_minute) if match_minute is not None else float(getattr(getattr(position_engine, 'match_state', None), 'current_minute', 0.0) or 0.0)
    clock_s = float(now_s) if now_s is not None else (float(minute) * 60.0)
    if not cfg_local.enabled and not actor_memory_armed():
        return (list(teammates), list(defenders), position_engine,
                {"enabled": False, "fallback": "identity"}) if return_meta else (
            list(teammates), list(defenders), position_engine)

    # Primary unified path: full carrier-style shoulder-check + memory.
    try:
        import onball_vision as _ov
        if _ov.enabled() and position_engine is not None:
            seen_tms, meta, perceived = _ov.view_for_scene(
                player, list(teammates or []), float(x), float(y),
                bool(attacks_right), float(clock_s), float(minute),
                facing=facing, under_pressure=False, flight_s=None,
                position_engine=position_engine, cfg=cfg_local,
                opponents=list(defenders or []),
            )
            known_opps = list(meta.get("known_opponents", list(defenders or [])))
            meta = dict(meta)
            meta.setdefault("enabled", True)
            meta.setdefault("memory", int(meta.get("memory_seen", 0) or 0))
            return (seen_tms, known_opps, perceived, meta) if return_meta else (
                seen_tms, known_opps, perceived)
    except Exception:
        pass

    # Fallback: legacy cone+perception-memory gate.
    try:
        prof = _resolve_profile(pos, cfg_local)
        fov_rad = math.radians(float(prof["fov_deg"]))
        radius = _effective_radius(prof, player)
        k, k_fb = int(prof["k_max"]), int(prof["k_max_def_fb"])
        if facing is None:
            if ball_x is not None and ball_y is not None:
                facing = _facing_angle(player, x, y, ball_x, ball_y, attacks_right,
                                       fov_half=fov_rad / 2.0)
            else:
                facing = _forward_angle(attacks_right)
        facing = float(facing)
        pool_tm = list(teammates or [])
        pool_df = list(defenders or [])
        scored_tm = []
        scored_df = []
        for tm in pool_tm:
            ok, d, rel, _bear = _assess(x, y, tm, position_engine, facing, fov_rad, radius)
            if ok:
                scored_tm.append((d + 5.0 * (1.0 - rel), tm))
        for df in pool_df:
            ok, d, rel, _bear = _assess(x, y, df, position_engine, facing, fov_rad, radius)
            if ok:
                scored_df.append((d + 5.0 * (1.0 - rel), df))
        scored_tm.sort(key=lambda t: t[0])
        scored_df.sort(key=lambda t: t[0])
        raw_tm = [tm for _, tm in scored_tm][:k]
        raw_df = [df for _, df in scored_df][:k_fb]
        acc_base = _perception_accuracy(player)
        rng = _stable_rng(int(cfg_local.seed), x, y, pos, attacks_right, minute,
                          salt=getattr(player, "name", ""))
        seen_tms = _degraded(pool_tm, raw_tm, position_engine, rng, acc_base)
        seen_defs = _degraded(pool_df, raw_df, position_engine, rng, acc_base)
        overrides = {}
        served = 0
        perceived = (_PerceivedEngine(position_engine, {}, int(cfg_local.seed), overrides=overrides)
                     if overrides else position_engine)
        meta = {
            "enabled": True,
            "kept_tms": len(seen_tms), "kept_defs": len(seen_defs),
            "pool_tms": len(pool_tm), "pool_defs": len(pool_df),
            "memory": served, "horizon_s": _recall_window(player),
        }
        return (seen_tms, seen_defs, perceived, meta) if return_meta else (
            seen_tms, seen_defs, perceived)
    except Exception:
        me_name = str(getattr(player, "name", "") or "")
        seen_tms = seen_defs = []
        try:
            ranked_t = []
            for tm in (teammates or []):
                try:
                    tx, ty = position_engine.get_position(getattr(tm, "name", ""))
                except Exception:
                    continue
                ranked_t.append((math.hypot(tx - x, ty - y), tm))
            seen_tms = [tm for d, tm in sorted(ranked_t, key=lambda z: z[0])[:3]
                        if d <= 15.0 and getattr(tm, "name", "") != me_name]
            ranked_d = []
            for df in (defenders or []):
                try:
                    dx, dy = position_engine.get_position(getattr(df, "name", ""))
                except Exception:
                    continue
                ranked_d.append((math.hypot(dx - x, dy - y), df))
            seen_defs = [df for d, df in sorted(ranked_d, key=lambda z: z[0])[:2]
                         if d <= 15.0]
        except Exception:
            seen_tms, seen_defs = list((teammates or [])[:1]), []
        meta = {"enabled": True, "fallback": "error"}
        return (seen_tms, seen_defs, position_engine, meta) if return_meta else (
            seen_tms, seen_defs, position_engine)
