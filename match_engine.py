"""
PLOFA 26/27 SEASON ENGINE
=========================
Match Simulation Engine -- Core Module

Philosophy:
    The match PLAYS ITSELF. The score is a RESULT, not an input.
    Every stat is a CONSEQUENCE of simulated events, not a random draw.

Architecture:
    MatchEngine         -- The simulation timeline (this file)
    player_dna.py       -- Player archetypes & attribute system
    event_chain.py      -- Causal event chains (dribble->carry->shot)
    stat_accumulator.py -- Converts events into stats
    exporter.py         -- Excel/CSV/JSON/SQLite output
"""

from __future__ import annotations
# squad_manager imported lazily inside methods to avoid circular imports
import math
import os
import random
import sys
import numpy as np
from dataclasses import dataclass, field
from typing import Any, Optional, List, Dict, Tuple
from types import SimpleNamespace
from enum import Enum, auto
from datetime import date

from position_engine import PositionEngine
import position_engine as _position_engine
from threat_engine import ThreatEngine
import match_timeline
from block_awareness import BlockShape, BlockDetector
from virtual_gps import VirtualGPS
from weather_physics import WeatherCondition, WeatherPhysics
from tactical_shapes import FormationStance
from attack_patterns import AttackPattern
from set_piece_routines import SetPieceRoutine
from ball_vision import movement_ball, _tracks_for as _bv_tracks
from run_tracking import IntendedRunRecorder, RunTracker

# Phase 2 -- Manager trigger events (duplicated here to avoid circular import)
MANAGER_TRIGGER_EVENTS = frozenset({
    "GOAL", "OWN_GOAL", "PENALTY_SCORED", "PENALTY_MISSED",
    "RED_CARD", "INJURY", "SUBSTITUTION",
    "HALF_TIME", "HOUR_MARK",
})

# The match narrative prints emoji/unicode; on legacy consoles (cp1252 etc.)
# that raises UnicodeEncodeError mid-simulation. Reconfigure the streams to
# fall back to '?' rather than crash.
for _stream in (sys.stdout, sys.stderr):
    try:
        if _stream is not None and hasattr(_stream, "reconfigure"):
            _stream.reconfigure(errors="replace")  # type: ignore
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────
# MANAGER BRAINS -- MASTER SWITCH (Phase 6 -> default since Phase 10)
# ─────────────────────────────────────────────────────────────
# Since 2026-09-20 the live brain-manager (manager_profile.Manager with
# .decide) is the DEFAULT: when a real Manager is injected via set_managers
# its decision drives the tactical dials, coach instructions, possession
# target, formation stance and sub urgency.  Every engine hook guards on
# isinstance(., Manager), so runners that inject NO manager (custom gates,
# probes, validate harnesses) are byte-identical to the pre-Phase-6 static
# logic -- this flag only changes behaviour for managers that are wired.
USE_MANAGER_BRAIN = True

# Phase 10 -- position off-ball press-gate brains (brains_offball/*.json).
# True by default; a per-player Bernoulli uses the LW/RW/CM evolved brains
# when present and falls back to the static role rate otherwise.
_OFFBALL_POS_BRAIN_WIRED = True

# ── TRANSITION RUN (2026-12-08, OFF by default) ──────────────────────
# Measured (`_diag_penetration_census.py`, seed 123): the attacking team's
# wingers average attack-frame x 49 at the moment a pass is chosen, against a
# home post of 82 -- 33 m behind the play. `_offball_move_player` already
# TARGETS `home_x` in possession, but the movement ladder runs that target
# down to a role JOG (~1.8 m/s, and 0.54 m/s once the far-side involvement
# gate fires), so a 33 m recovery takes 18-60 s while a possession lasts
# ~10-15 s. He never arrives. The census then reads "wingers are deep", and
# 73.4% of on-ball touches happen with the carrier in the middle third.
#
# The fix is the same shape as the box run, which is a sprint for the same
# reason: a run-speed floor while the team HAS the ball, the player is still
# short of the attacking third, and the ball has moved ahead of him. Pure
# predicate so the rule is pinned by a unit test, not only by a match.
#   PLOFA_TRANSITION_RUN=1        enable (default 0 = byte-identical)
#   PLOFA_TRANSITION_RUN_FLOOR    fraction of top speed (default 0.60)
PLOFA_TRANSITION_RUN = os.environ.get("PLOFA_TRANSITION_RUN", "0") in ("1", "true", "True")
TRANSITION_RUN_FLOOR = float(os.environ.get("PLOFA_TRANSITION_RUN_FLOOR", "0.60") or 0.0)

# Smart CB support: in possession build-up, CBs offer a recycle angle inside
# the carrier's view. Default OFF (byte-identical when off).
PLOFA_CB_SUPPORT_SHOW = os.environ.get("PLOFA_CB_SUPPORT_SHOW", "0") in ("1", "true", "True")
CB_SUPPORT_MAX_NUDGE_W = float(os.environ.get("PLOFA_CB_SUPPORT_MAX_NUDGE_W", "0.35") or 0.0)
# Coordinated CB support: one CB shows, other covers. Default OFF.
PLOFA_CB_SUPPORT_COORD = os.environ.get("PLOFA_CB_SUPPORT_COORD", "0") in ("1", "true", "True")
# V2: lane openness + perceived partner memory cue. Default OFF.
PLOFA_CB_SUPPORT_V2 = os.environ.get("PLOFA_CB_SUPPORT_V2", "0") in ("1", "true", "True")

# Fullback autonomous support/overlap/underlap decisions. Default OFF.
PLOFA_FB_SUPPORT_DECIDE = os.environ.get("PLOFA_FB_SUPPORT_DECIDE", "1") not in ("0", "false", "False", "no")
TRANSITION_RUN_MAX_X = 65.0        # only while still short of the final third
TRANSITION_RUN_BALL_AHEAD_M = 5.0  # and only when the ball is ahead of him

# Funnel counters (never affect behaviour). `fires` is how many player-ticks the
# rule actually engaged; `metres` is the distance-to-target at the moment it
# engaged, so "is this lever live at all" is one number, not an inference from
# a 2-seed goal count.
_TRANSITION_PROBE = {"fires": 0, "metres": 0.0}


# ── POSSESSION LADDER (2026-12-17, OFF by default) ───────────────────
# The band table, the chain assignment and the clamps live in position_engine
# (pure, unit-tested).  This side only applies the steer and the run-speed
# floor, and counts the funnel: `fires` is how many player-ticks the ladder
# engaged, `metres` the distance-to-band at that moment, so "is this lever
# live at all" is one number rather than an inference from a goal count.
_LADDER_PROBE = {"fires": 0, "metres": 0.0}


def needs_transition_run(has_ball: bool, position: str,
                         me_attack_x: float, ball_attack_x: float) -> bool:
    """Is this a transition RECOVERY run rather than ordinary shape jogging?

    All arguments are in the team's ATTACK FRAME (x grows toward the goal
    being attacked), so the rule is direction-agnostic and mirrored teams
    behave identically. A winger behind the play and still short of the final
    third must SPRINT back into the attack, not trot.
    """
    return bool(
        has_ball
        and position in ("LW", "RW")
        and me_attack_x < TRANSITION_RUN_MAX_X
        and ball_attack_x > me_attack_x + TRANSITION_RUN_BALL_AHEAD_M
    )



def _brain_possession_profiles(home_prof, away_prof, home_mgr, away_mgr):
    """Phase 8 -- coach's say on ball share (opt-in, flag-gated).

    When the brain path is on and a live Manager is wired, wrap each raw
    profile in a proxy carrying the coach's CURRENT possession target
    (stored posture/pressing -- no decide() poll). ``style`` and
    ``has_identity`` pass through untouched so the philosophy feedback
    (Lever A) and style premiums behave exactly as before. Flag OFF (or
    static managers) returns the raw profiles unchanged.
    """
    if not USE_MANAGER_BRAIN:
        return home_prof, away_prof
    from tactical_ai import brain_stored_possession_target as _brain_poss
    out_h, out_a = home_prof, away_prof
    _ht = _brain_poss(home_prof, home_mgr)
    if _ht is not None:
        out_h = SimpleNamespace(
            possession_target=_ht, style=home_prof.style,
            has_identity=getattr(home_prof, "has_identity", False))
    _at = _brain_poss(away_prof, away_mgr)
    if _at is not None:
        out_a = SimpleNamespace(
            possession_target=_at, style=away_prof.style,
            has_identity=getattr(away_prof, "has_identity", False))
    return out_h, out_a


# ─────────────────────────────────────────────────────────────
# MANAGER COLLECTION CHECKPOINT HOOK (Phase 7, opt-in)
# ─────────────────────────────────────────────────────────────
# Set by manager_collection.collect_manager_samples() to sample the
# static manager's sensor view every 5 minutes EVEN when no tactical
# decision fired that minute. None (default) = zero engine impact.
# Callable(engine, minute).
_collection_checkpoint_hook = None


# ─────────────────────────────────────────────────────────────
# SHARED XI PRESS-ENGAGEMENT CONTROLLER (TeamPressBrain)
# ─────────────────────────────────────────────────────────────
# ONE 24->32->32->1 brain drives the WHOLE unit's off-ball press Bernoulli:
#     prob = _PRESS_PROB[pos] * g     at _offball_move_player.
# g in [0,1] is the controller's engagement scalar for the current team-state
# (ball zone vs our goal, danger, unit density, shape compactness).  Default
# disabled (g = 1.0 -> pure role-rate Bernoulli, the heuristic baseline);
# call set_team_press_brain(brain) / load_team_press_brain(path) to engage.
_TEAM_PRESS_BRAIN = None          # shared TeamPressBrain or None
_TEAM_PRESS_AUTO = True           # auto-load BRAINS_TEAM_DIR/XI.json on first tick
_TEAM_PRESS_SENSOR_IMPORT = None  # cached extract_team_sensors callable
_TEAM_PRESS_DIR = "brains_team"   # per-project controller directory
_TEAM_PRESS_LOADED = False


def set_team_press_dir(path: str) -> None:
    """Override the controller directory (default "brains_team")."""
    global _TEAM_PRESS_DIR, _TEAM_PRESS_LOADED
    _TEAM_PRESS_DIR = path
    _TEAM_PRESS_LOADED = False


def set_team_press_auto(auto_load: bool) -> None:
    """Enable/disable auto-loading of BRAINS_TEAM_DIR/XI.json (default True)."""
    global _TEAM_PRESS_AUTO
    _TEAM_PRESS_AUTO = bool(auto_load)


def set_team_press_brain(brain) -> None:
    """Engage the shared XI press controller (None disables -> g = 1.0)."""
    global _TEAM_PRESS_BRAIN
    _TEAM_PRESS_BRAIN = brain


def load_team_press_brain(path: str):
    """Load a TeamPressBrain JSON and engage it for every match."""
    from football_brain import TeamPressBrain
    brain = TeamPressBrain.load(path)
    set_team_press_brain(brain)
    return brain


def _ensure_team_press_loaded() -> None:
    global _TEAM_PRESS_BRAIN, _TEAM_PRESS_LOADED
    if _TEAM_PRESS_LOADED:
        return
    _TEAM_PRESS_LOADED = True
    if _TEAM_PRESS_AUTO and _TEAM_PRESS_BRAIN is None:
        import os as _os
        _path = _os.path.join(_TEAM_PRESS_DIR, "XI.json")
        if _os.path.exists(_path):
            try:
                load_team_press_brain(_path)
            except Exception:
                pass


#: The seed value that was in force before this process applied any per-match
#: seed, or ``None`` if we never have. Tracking the *value* rather than a
#: snapshot of the config object matters: perception is a process-wide global
#: that callers (and the Streamlit UI) may legitimately reconfigure at runtime,
#: and restoring a stale object would silently clobber their change.
_PRE_SEED_VALUE: Optional[int] = None


def _apply_perception_seed(seed: Optional[int]) -> None:
    """Point the process-wide perception config at this match's noise seed.

    Perception is a process-wide global (``get_perception_config``), so a naive
    "set it and move on" would leak one match's seed into every later match in
    the same process -- exactly the kind of cross-match contamination this whole
    investigation is about.

    Only this function's own change is ever undone. ``seed=None`` restores the
    value that was in force before the first seeded match; if no seeded match
    has run, it does nothing at all, so the legacy path is genuinely untouched.
    Every other perception field is preserved, because the restore replaces only
    the ``seed`` attribute of whatever config is current.
    """
    global _PRE_SEED_VALUE
    try:
        from dataclasses import replace as _replace
        from perception import get_perception_config, set_perception
        current = get_perception_config()

        if seed is None:
            if _PRE_SEED_VALUE is None:
                return                      # we never touched it
            set_perception(_replace(current, seed=_PRE_SEED_VALUE))
            _PRE_SEED_VALUE = None
            return

        if _PRE_SEED_VALUE is None:
            _PRE_SEED_VALUE = int(current.seed)
        set_perception(_replace(current, seed=int(seed)))
    except Exception:
        # Perception seeding is an enhancement, never a hard dependency: if it
        # cannot be applied the match still plays.
        pass


def _reset_perception_seed_tracking() -> None:
    """Forget any remembered pre-seed value (tests, and long-lived processes)."""
    global _PRE_SEED_VALUE
    _PRE_SEED_VALUE = None


def _team_press_sensors(engine: Any, team: str, ball_x: float,
                        ball_y: float, danger_t: float) -> np.ndarray:
    global _TEAM_PRESS_SENSOR_IMPORT
    if _TEAM_PRESS_SENSOR_IMPORT is None:
        from football_brain import extract_team_sensors
        _TEAM_PRESS_SENSOR_IMPORT = extract_team_sensors
    return _TEAM_PRESS_SENSOR_IMPORT(engine, team, ball_x, ball_y, danger_t)


def _team_press_g(engine: Any, team: str, ball_x: float, ball_y: float,
                  danger_t: float) -> float:
    """Engagement scalar for this team-tick: brain(g) or 1.0 (heuristic)."""
    _ensure_team_press_loaded()
    brain = _TEAM_PRESS_BRAIN
    if brain is None:
        return 1.0
    try:
        return float(brain.forward(_team_press_sensors(
            engine, team, ball_x, ball_y, danger_t)))
    except Exception:
        return 1.0


def _press_read_on() -> bool:
    """PLOFA_PRESS_READ: each defender decides to press from his own DNA.

    The team's press commitment is still the coach's instruction, but the
    decision to commit a body is the individual's, not one coin for eleven.
    """
    return os.environ.get("PLOFA_PRESS_READ", "1") != "0"

# GAME STATE MIND WIRING
_GAME_STATE_MIND = None
_GAME_STATE_MIND_AUTO = True
_GAME_STATE_MIND_DIR = 'brains'
_GAME_STATE_MIND_LOADED = False

def set_game_state_mind_dir(path):
    global _GAME_STATE_MIND_DIR, _GAME_STATE_MIND_LOADED
    _GAME_STATE_MIND_DIR = path
    _GAME_STATE_MIND_LOADED = False

def set_game_state_mind_auto(auto_load):
    global _GAME_STATE_MIND_AUTO
    _GAME_STATE_MIND_AUTO = bool(auto_load)

def set_game_state_mind(mind):
    global _GAME_STATE_MIND
    _GAME_STATE_MIND = mind

def load_game_state_mind(path):
    from gamestate_mind import GameStateMind
    mind = GameStateMind.load(path)
    set_game_state_mind(mind)
    global _GAME_STATE_MIND_LOADED
    _GAME_STATE_MIND_LOADED = True
    return mind

def _ensure_game_state_mind_loaded():
    global _GAME_STATE_MIND, _GAME_STATE_MIND_LOADED
    if _GAME_STATE_MIND_LOADED:
        return
    _GAME_STATE_MIND_LOADED = True
    if _GAME_STATE_MIND_AUTO and _GAME_STATE_MIND is None:
        import os
        _path = os.path.join(_GAME_STATE_MIND_DIR, 'gamestate_mind.json')
        if os.path.exists(_path):
            try:
                load_game_state_mind(_path)
            except Exception:
                pass

def _game_state_mods(engine, team, minute, scorediff, possession_pct, xg_diff):
    _ensure_game_state_mind_loaded()
    mind = _GAME_STATE_MIND
    if mind is None:
        return {'press_mult': 1.0, 'risk_tol': 1.0, 'def_urgency': 1.0, 'att_direct': 1.0}
    try:
        from gamestate_mind import GameStateMind
        feat = GameStateMind.extract_features(minute, scorediff, possession_pct, xg_diff, 0, 0, team == engine.state.home_team)
        return mind.modulate(feat)
    except Exception:
        return {'press_mult': 1.0, 'risk_tol': 1.0, 'def_urgency': 1.0, 'att_direct': 1.0}
# ─────────────────────────────────────────────────────────────
# COGNITION OBSERVER (episodic-memory feed)
# ─────────────────────────────────────────────────────────────
# The TOLAND merge's memory tap.  When engaged, every absorbed match event
# is handed to the PlayerMinds of the players involved (cognition_brain
# installs its dispatcher here) so episodic memory fills from real match
# facts with no parallel simulation.  Disabled by default -- zero cost and
# zero behaviour change until engaged.
_COGNITION_OBSERVER = None

#: The memory tap is the DEFAULT observer (2026-10-22).
#:
#: It used to be installed ONLY by ``cognition_brain.engage_mind_observer()``,
#: which only ``auto_run_match.py`` and ``season_manager.py`` call -- so the
#: scratch runner and every real-roster harness had NO memory at all.  A
#: memory that exists only in production is not a memory.
#:
#: The tap is a no-op for any player without a mind, so a match that
#: provisions no minds costs one dict lookup per absorbed event.  Setting
#: ``_COGNITION_OBSERVER`` explicitly still wins; setting it to ``None``
#: with ``set_cognition_observer(None)`` now DISABLES the default too, so
#: the old "observer is off" behaviour is still reachable.
_COGNITION_OBSERVER_DEFAULT = True
_DEFAULT_MEMORY_OBSERVER = None


def set_cognition_observer(fn) -> None:
    """Engage a per-event cognition observer (None disables).

    ``None`` disables the DEFAULT memory tap as well -- that is the old
    behaviour and it is still reachable.
    """
    global _COGNITION_OBSERVER, _COGNITION_OBSERVER_DEFAULT
    _COGNITION_OBSERVER = fn
    _COGNITION_OBSERVER_DEFAULT = fn is not None


def _default_memory_observer():
    """The memory tap, imported lazily once (no import cycle at module load)."""
    global _DEFAULT_MEMORY_OBSERVER
    if _DEFAULT_MEMORY_OBSERVER is None:
        from cognition.mind import observe_event

        _DEFAULT_MEMORY_OBSERVER = observe_event
    return _DEFAULT_MEMORY_OBSERVER


def _cognition_observe(event) -> None:
    obs = _COGNITION_OBSERVER
    if obs is None:
        if not _COGNITION_OBSERVER_DEFAULT:
            return
        try:
            obs = _default_memory_observer()
        except Exception:
            return
    try:
        obs(event)
    except Exception:
        return


# ─────────────────────────────────────────────────────────────
# HABIT-LAYER TAP (per-player continuous learning, 2026-12-15)
# ─────────────────────────────────────────────────────────────
# The plasticity layer (``player_learning``) stages a decision at the
# decision seam and learns when the action event it caused is absorbed.
# The tap is a no-op unless the layer is armed (ON by default since
# 2026-12-19; PLOFA_PLAYER_LEARNING=0 disarms)
# and a decision is pending, so the default path is untouched.
_PLAYER_LEARNING_OBSERVE = None


def _player_learning_tap(event) -> None:
    global _PLAYER_LEARNING_OBSERVE
    if _PLAYER_LEARNING_OBSERVE is None:
        try:
            from player_learning import observe_event as _observe
            _PLAYER_LEARNING_OBSERVE = _observe
        except Exception:
            _PLAYER_LEARNING_OBSERVE = False
    if _PLAYER_LEARNING_OBSERVE:
        try:
            _PLAYER_LEARNING_OBSERVE(event)
        except Exception:
            return


# ─────────────────────────────────────────────
# DEFENSIVE-ACTION CONTROLLER (DefensiveActionBrain)
# ─────────────────────────────────────────────
# ONE 24->32->32->4 brain supplies the situational prior over defensive acts
# on a contest moment: tackle / interception / clearance / block.  The acting
# defender's own DNA and read personalise that prior (see
# defensive_authority.choose_defensive_action), and without a controller his
# DNA aptitudes are the prior.  It replaces the removed hand-tuned
# _danger_scaled_action_weights table at the three defensive re/action sites:
#   * open-play contest      (DefensiveChain dispatch, _simulate_minute)
#   * direct clearance       (ball dead inside our defensive third)
#   * defensive recovery     (deep block after a turnover)
# Default: auto-load brains_def/ACTION.json on first use.  A PHYSICS safety
# grip stays: clearance/block far from our goal is refused (a "clearance"
# 60 m from your own line is just a turnover) -- feasibility is also a sensor
# (s[19]) so the net learns to stay out of that zone on its own.
_DEF_ACTION_BRAIN = None           # shared DefensiveActionBrain or None
_DEF_ACTION_AUTO = True            # auto-load BRAINS_DEF_DIR/ACTION.json
_DEF_ACTION_DIR = "brains_def"     # per-project controller directory
_DEF_ACTION_LOADED = False
_DEF_ACTION_SENSOR_IMPORT = None   # cached extract_defensive_sensors callable
_DEF_ACTION_FEASIBLE = {           # physics gate zones (ball near OUR goal)
    True: lambda cx: cx > 35.0,    # attacking team attacks right: our goal x=105
    False: lambda cx: cx < 70.0,   # attacking team attacks left : our goal x=0
}


def set_defensive_action_dir(path: str) -> None:
    global _DEF_ACTION_DIR, _DEF_ACTION_LOADED
    _DEF_ACTION_DIR = path
    _DEF_ACTION_LOADED = False


def set_defensive_action_auto(auto_load: bool) -> None:
    """Enable/disable auto-loading of BRAINS_DEF_DIR/ACTION.json (default True)."""
    global _DEF_ACTION_AUTO
    _DEF_ACTION_AUTO = bool(auto_load)


def set_defensive_action_brain(brain) -> None:
    """Engage the shared defensive-action controller (None disables -> heuristic)."""
    global _DEF_ACTION_BRAIN
    _DEF_ACTION_BRAIN = brain


def load_defensive_action_brain(path: str):
    """Load a DefensiveActionBrain JSON and engage it for every match."""
    from football_brain import DefensiveActionBrain
    brain = DefensiveActionBrain.load(path)
    set_defensive_action_brain(brain)
    return brain


def _ensure_def_action_loaded() -> None:
    global _DEF_ACTION_BRAIN, _DEF_ACTION_LOADED
    if _DEF_ACTION_LOADED:
        return
    _DEF_ACTION_LOADED = True
    if _DEF_ACTION_AUTO and _DEF_ACTION_BRAIN is None:
        import os as _os
        _path = _os.path.join(_DEF_ACTION_DIR, "ACTION.json")
        if _os.path.exists(_path):
            try:
                load_defensive_action_brain(_path)
            except Exception:
                pass


def _def_action_sensors(engine: Any, defending_team: str, attacking_team: str,
                        ball_x: float, ball_y: float, danger_level: float,
                        ball_aerial: bool, ctx_x: float, ctx_y: float,
                        opponent_distance: float, press_occurred: bool) -> np.ndarray:
    global _DEF_ACTION_SENSOR_IMPORT
    if _DEF_ACTION_SENSOR_IMPORT is None:
        from football_brain import extract_defensive_sensors
        _DEF_ACTION_SENSOR_IMPORT = extract_defensive_sensors
    return _DEF_ACTION_SENSOR_IMPORT(
        engine, defending_team, attacking_team, ball_x, ball_y,
        danger_level=danger_level, ball_aerial=ball_aerial,
        contest_x=ctx_x, contest_y=ctx_y,
        opponent_distance=opponent_distance,
        press_occurred=press_occurred,
    )


def _def_ownership_on() -> bool:
    """PLOFA_DEF_OWNERSHIP gate, read lazily so A/B children/tests flip it."""
    try:
        import defensive_ownership as _do
        return _do.ownership_enabled()
    except Exception:
        return False


def _def_authority_on() -> bool:
    """PLOFA_DEF_AUTHORITY gate (default ON), read lazily."""
    try:
        import defensive_authority as _da
        return _da.authority_enabled()
    except Exception:
        return True


def _def_action_choice(engine: Any, defending_team: str, attacking_team: str,
                       danger_level: float, ctx_x: float, ctx_y: float,
                       ball_aerial: bool, opponent_distance: Optional[float],
                       attacks_right: bool, ball_x: float, ball_y: float,
                       press_occurred: bool = False,
                       fallback: Optional[str] = None,
                       site: str = "contest",
                       owner_name: Optional[str] = None,
                       perception_mult: float = 1.0,
                       read: Any = None) -> str:
    """Pick the defensive action type for a contest moment.

    The ACTING DEFENDER owns the choice: his own DNA aptitude for tackle /
    interception / clearance / block, weighted by what he himself reads
    (perceived danger, certainty, panic, aerial ball) and by the physical
    feasibility gate (clearance/block are not offered far from our goal).
    When a learned DefensiveActionBrain is loaded its 4-way distribution is
    the situational prior which his DNA and read personalise; without one
    the DNA aptitudes are the prior.  ``site`` labels the call origin for
    probes -- not a decision input.

    With PLOFA_DEF_OWNERSHIP=1 the named deterministic OWNER is the actor and
    PLOFA_DEF_CONTAIN=1 lets him choose to contain/jockey on a tackle or
    interception decision at an allowed site.  PLOFA_DEF_AUTHORITY=0 restores
    the controller-only / fallback path.
    """
    _ensure_def_action_loaded()
    feasible_fn = _DEF_ACTION_FEASIBLE.get(bool(attacks_right))
    feasible = True
    if ctx_x is not None and feasible_fn is not None:
        feasible = feasible_fn(ctx_x)

    _auth_on = _def_authority_on()
    _own_on = _def_ownership_on()

    # Resolve the man who is making this choice (named owner, else the
    # defender whose own read produced the perceived danger).
    actor = None
    if _auth_on or _own_on:
        try:
            import defensive_ownership as _do
            actor_name = owner_name
            if not actor_name and read is not None:
                actor_name = getattr(read, "name", None)
            actor = _do.resolve_actor(
                engine, defending_team, ctx_x, ctx_y, owner_name=actor_name)
        except Exception:
            actor = None

    sens = None
    base = None
    brain = _DEF_ACTION_BRAIN
    if brain is not None:
        try:
            sens = _def_action_sensors(
                engine, defending_team, attacking_team,
                ball_x, ball_y, danger_level, ball_aerial,
                ctx_x, ctx_y, opponent_distance or 0.0, press_occurred)
            try:
                probs = brain.forward(sens)
                if len(probs) == 4:
                    base = [float(p) for p in probs]
            except Exception:
                base = None
        except Exception:
            sens = None
            base = None

    if _own_on:
        try:
            import defensive_ownership as _do
            if actor is not None:
                if base is None:
                    if fallback in _do.ACTION_NAMES:
                        base = [0.0, 0.0, 0.0, 0.0]
                        base[_do.ACTION_NAMES.index(fallback)] = 1.0
                    else:
                        base = [0.25] * 4
                return _do.choose_actor_action(
                    engine, defending_team, actor, danger_level, feasible,
                    base, perception_mult=perception_mult, site=site)
        except Exception:
            pass

    if _auth_on:
        try:
            import defensive_authority as _da
            action, _md = _da.choose_defensive_action(
                actor, read=read, danger=danger_level,
                perception_mult=perception_mult, ball_aerial=ball_aerial,
                feasible=feasible, base=base, site=site)
            return action
        except Exception:
            pass

    # Authority explicitly disabled: keep the pre-authority controller path
    # (deterministic brain argmax) and the site's material fallback.  With
    # neither, draw uniformly (the hand-tuned danger table is gone).
    action = None
    if brain is not None and sens is not None:
        try:
            action = brain.predict(sens)
        except Exception:
            action = None
    if action is None:
        if fallback is not None:
            action = fallback
        else:
            action = random.choice(
                ["tackle", "interception", "clearance", "block"])
    if action in ("clearance", "block") and not feasible:
        action = "tackle" if random.random() < 0.6 else "interception"
    return action


# Dedicated RNG for cosmetic, non-football randomness (e.g. how long a
# goal celebration lasts). Kept separate from the global random stream on
# purpose: seeded match reproductions must draw the same football sequence
# with or without the presentation layer switched on.
#
# Checkpoint 37: this must be SEEDED. An unseeded instance drew from
# OS entropy, so the celebration length added into state.match_clock_s
# diverged run-to-run even under a fixed match seed -- the clock shift then
# cascaded into minute/phase/added-time logic and broke seeded match
# reproduction. A fixed seed keeps celebration lengths deterministic (and
# still decoupled from the global football stream).
_COSMETIC_RNG = random.Random(0x5EEDC05)


# ─────────────────────────────────────────────
# ENUMS -- The language of the simulation
# ─────────────────────────────────────────────

class MatchPhase(Enum):
    """A match has psychological phases, not just minutes."""
    OPENING        = "opening"        # 1-15:  Feeling out, cautious
    FIRST_SPELL    = "first_spell"    # 16-30: First real pressure
    FIRST_HALF_END = "first_half_end" # 31-45: Late first-half push
    SECOND_OPEN    = "second_open"    # 46-60: Second half reset
    PEAK_INTENSITY = "peak_intensity" # 61-75: Match decided here most often
    FINAL_PUSH     = "final_push"     # 76-90: Desperation or control
    ADDED_TIME     = "added_time"     # 90+:   Chaos or calm

class GameState(Enum):
    """Who is in control right now?"""
    LEVEL       = auto()   # 0-0 or tied
    HOME_AHEAD  = auto()   # Home team leading
    AWAY_AHEAD  = auto()   # Away team leading
    HOME_CRUISE = auto()   # Home 2+ goals ahead, managing
    AWAY_CRUISE = auto()   # Away 2+ goals ahead, managing
    HOME_CHASE  = auto()   # Home chasing 2+ goals deficit
    AWAY_CHASE  = auto()   # Away chasing 2+ goals deficit

class EventType(Enum):
    """Every discrete thing that can happen in a match."""
    # Possession events
    POSSESSION_SEQUENCE  = auto()
    PASS                 = auto()
    CARRY                = auto()
    DRIBBLE_ATTEMPT      = auto()
    DRIBBLE_SUCCESS      = auto()
    DRIBBLE_FAIL         = auto()
    CROSS_ATTEMPT        = auto()
    CROSS_SUCCESS        = auto()
    THROUGH_BALL         = auto()
    PROGRESSIVE_PASS     = auto()
    SWITCH_OF_PLAY       = auto()

    # Transition events
    TURNOVER             = auto()
    INTERCEPTION         = auto()
    TACKLE_WON           = auto()
    TACKLE_LOST          = auto()
    CLEARANCE            = auto()
    BLOCK                = auto()
    RECOVERY             = auto()
    PRESS                = auto()
    PRESS_SUCCESS        = auto()

    # Chance events (the core chain)
    CHANCE_CREATED       = auto()
    BIG_CHANCE_CREATED   = auto()
    SHOT_ATTEMPT         = auto()
    SHOT_ON_TARGET       = auto()
    SHOT_OFF_TARGET      = auto()
    SHOT_BLOCKED         = auto()
    HIT_WOODWORK         = auto()   # Checkpoint 6: post/bar strike, previously absent entirely
    SAVE                 = auto()
    GOAL                 = auto()
    OWN_GOAL             = auto()
    PENALTY_WON          = auto()
    PENALTY_SCORED       = auto()
    PENALTY_MISSED       = auto()

    # Set piece events
    CORNER_WON           = auto()
    CORNER_TAKEN         = auto()
    FREEKICK_WON         = auto()
    FREEKICK_DIRECT      = auto()
    FREEKICK_CROSS       = auto()
    THROW_IN             = auto()
    GOAL_KICK            = auto()
    OFFSIDE              = auto()
    VAR_DISALLOWED_GOAL  = auto()
    GOAL_CELEBRATION     = auto()   # Post-goal pause; adds 10-30s to the match clock
    KICKOFF              = auto()

    # Discipline events
    FOUL_COMMITTED       = auto()
    FOUL_WON             = auto()
    YELLOW_CARD          = auto()
    RED_CARD             = auto()

    # Physical events
    AERIAL_DUEL          = auto()
    GROUND_DUEL          = auto()
    SPRINT               = auto()

    # StatsBomb-standard atomic events
    BALL_RECEIPT         = auto()   # Logged for every completed pass receiver
    MISCONTROL           = auto()   # Failed first touch / bad control
    DISPOSSESSED         = auto()   # Player loses ball under pressure
    BALL_RECOVERY        = auto()   # Defensive recovery of loose ball
    FIFTY_FIFTY          = auto()   # Contested loose ball duel
    PRESSURE             = auto()   # Single pressure event (StatsBomb standard)

    # Match control events
    SUBSTITUTION         = auto()
    INJURY               = auto()
    ADDED_TIME_SIGNAL    = auto()


class SituationType(Enum):
    """How did a chance/goal originate?"""
    OPEN_PLAY       = "open_play"
    FAST_BREAK      = "fast_break"
    CORNER          = "corner"
    DIRECT_FREEKICK = "direct_freekick"
    CROSSED_FREEKICK = "crossed_freekick"
    PENALTY         = "penalty"
    THROW_IN        = "throw_in"
    OWN_GOAL        = "own_goal"


class TeamStyle(Enum):
    ULTRA_ATTACKING      = "ultra_attacking"
    ATTACKING            = "attacking"
    BALANCED             = "balanced"
    DEFENSIVE            = "defensive"
    ULTRA_DEFENSIVE      = "ultra_defensive"
    GEGENPRESSING        = "gegenpressing"
    TIKI_TAKA            = "tiki_taka"
    PARK_THE_BUS         = "park_the_bus"
    ROUTE_ONE            = "route_one"
    WING_PLAY            = "wing_play"
    VERTICAL_TIKI_TAKA   = "vertical_tiki_taka"
    FLUID_COUNTER        = "fluid_counter"
    STRUCTURED_POSSESSION = "structured_possession"


class PlayingStyle(Enum):
    POSSESSION          = "possession"
    COUNTER             = "counter"
    MIXED               = "mixed"
    DIRECT              = "direct"
    PATIENT_BUILD_UP    = "patient_build_up"
    HIGH_PRESS          = "high_press"
    LOW_BLOCK           = "low_block"
    TRANSITION_FOCUSED  = "transition_focused"


class Intensity(Enum):
    LOW       = "low"
    MEDIUM    = "medium"
    HIGH      = "high"
    VERY_HIGH = "very_high"


# ─────────────────────────────────────────────
# CORE DATA STRUCTURES
# ─────────────────────────────────────────────

@dataclass
class MatchEvent:
    """
    A single atomic event in the match timeline.
    Everything that happens is an event. Stats are derived FROM events.
    """
    minute: int
    second: int
    event_type: EventType
    team: str
    player: str                          # Primary actor
    secondary_player: Optional[str] = None  # Receiver, fouled player, etc.
    situation: SituationType = SituationType.OPEN_PLAY
    location_x: float = 50.0            # 0-105 (meters from home goal line)
    location_y: float = 34.0            # 0-68 (meters from left touchline)
    end_x: Optional[float] = None       # Where event ended (passes, carries)
    end_y: Optional[float] = None
    xg: float = 0.0                     # xG value if shot/chance
    xa: float = 0.0                     # xA value if assist action
    outcome: bool = True                # Did the action succeed?
    body_part: str = "right_foot"       # foot/head/other
    phase: MatchPhase = MatchPhase.OPENING
    game_state: GameState = GameState.LEVEL
    match_clock_s: Optional[float] = None   # TRUE seconds from kickoff
    metadata: Dict[str, Any] = field(default_factory=dict)  # Extra context
    # ── ABOUT `second` AND `match_clock_s` (2026-10-20) ──────────────────
    # `second` is a PLACEHOLDER: `event_chain.make_event` stamps
    # `second=kwargs.pop("second", random.randint(0, 59))`, so an event's
    # second is a random draw and the exported timeline does not flow (the
    # user found this by eye: the first ten seconds "jump").
    #
    # `match_clock_s` is the TRUTH: seconds from kickoff on the engine's one
    # continuous clock.  It is stamped by `MatchEngine.chronograph()` (for
    # every chain event, spread across the window the chain actually
    # occupied) and by `_emit_event` (for the events the engine emits
    # directly).  Consumers should prefer it and fall back to
    # `(minute * 60) + second` only when it is absent.
    #
    # It was already wanted: `plofa_export.convert_event` reads
    # `getattr(e, "match_clock_s", None)` and fell back to the placeholder
    # every time, because the field did not exist.

    def __post_init__(self):
        # The event chains stamp the foot/head used for passes, through balls
        # and crosses inside metadata["body_part"]. Promote it to the field so
        # every consumer (exporter "Footed Passes"/"Footed Events" sheets,
        # threat engine, header detection) sees the REAL body part instead of
        # the "right_foot" dataclass default. Shots already pass body_part as
        # a top-level kwarg, so this is a no-op for them (same value).
        md_body = (self.metadata or {}).get("body_part")
        if md_body:
            self.body_part = md_body

    @property
    def is_shot(self) -> bool:
        return self.event_type in (
            EventType.SHOT_ON_TARGET,
            EventType.SHOT_OFF_TARGET,
            EventType.SHOT_BLOCKED,
            EventType.GOAL,
            EventType.PENALTY_SCORED,
            EventType.PENALTY_MISSED,
        )

    @property
    def is_defensive(self) -> bool:
        return self.event_type in (
            EventType.TACKLE_WON, EventType.TACKLE_LOST,
            EventType.INTERCEPTION, EventType.CLEARANCE,
            EventType.BLOCK, EventType.RECOVERY,
        )

    @property
    def distance_from_goal(self) -> float:
        """Euclidean distance from the attacking goal (x=105, y=34)."""
        return ((self.location_x - 105) ** 2 + (self.location_y - 34) ** 2) ** 0.5


# CHRONOGRAPHY ─────────────────────────────────────────
# The engine runs on one continuous global clock (state.match_clock_s). This
# additive layer records the exact clock span each possession chain occupied,
# then stamps the timeline events with their TRUE match-second (the "minute" is
# only a bucket; most chain events carry a placeholder random second). Reading
# only -- it changes no outcome and mutates nothing.

@dataclass
class ChainClockMark:
    """Clock span a single absorbed possession chain occupied on the global clock."""
    minute: int
    start_clock: float
    end_clock: float
    motion_folded: bool   # False = goal chain early-returned before _absorb_motion
    events: "list[MatchEvent]"


@dataclass
class TimedEvent:
    """A timeline event stamped with its real match-second from the global clock."""
    minute: int
    second: float                   # 0-59.9 within the minute bucket
    match_clock_s: float            # seconds from kickoff (true global clock)
    duration: float                 # measured spacing to the next chain event (0 for last)
    event_type: str
    team: str
    player: str
    secondary_player: Optional[str] = None
    location_x: float = 0.0
    location_y: float = 0.0
    end_x: Optional[float] = None
    end_y: Optional[float] = None
    goal: bool = False
    source_event_index: int = -1    # index into MatchResult.timeline

    @property
    def stamp(self) -> str:
        return f"{self.minute}:{self.second:04.1f}"

    @property
    def is_goal(self) -> bool:
        return self.event_type in ("GOAL", "OWN_GOAL", "PENALTY_SCORED")


@dataclass
class MatchChronology:
    events: "list[TimedEvent]"
    match_duration_s: float
    measured_play_s: float     # sum of folded chain spans (real ball-in-play time)
    dead_time_s: float         # restarts, dead minutes, goal celebrations, etc.
    n_chains: int
    n_unmarked_events: int     # timeline events outside any chain mark (kickoffs, stoppage)

    @property
    def play_share(self) -> float:
        if self.match_duration_s <= 0.0:
            return 0.0
        return round(100.0 * self.measured_play_s / self.match_duration_s, 1)


@dataclass
class TeamProfile:
    """A team identity for this match.
    DNA that shapes HOW they play, not just what numbers they produce.
    """
    name: str
    style: TeamStyle
    playing_style: PlayingStyle
    intensity: Intensity

    uses_false_nine: bool = False

    # Tactical DNA (0.0-1.0 scales)
    press_intensity: float = 0.5        # How aggressively they press
    defensive_line: float = 0.5         # 0=deep, 1=high line
    width: float = 0.5                  # 0=narrow, 1=wide
    tempo: float = 0.5                  # 0=slow, 1=fast
    directness: float = 0.5             # 0=patient, 1=direct
    compactness: float = 0.5            # 0=spread, 1=narrow/packed block

    # Derived probabilities (set during __post_init__)
    possession_target: float = 50.0     # Natural possession tendency
    shots_per_sequence: float = 0.15    # Chance a possession sequence ends in shot
    big_chance_ratio: float = 0.35      # % of chances that are "big"
    press_success_rate: float = 0.25    # % of presses that win ball

    # ── Club Philosophy layer (Checkpoint 30) ───────────────────────
    # When a ClubPhilosophy is attached, _apply_philosophy() pulls the
    # style DNA knobs toward the philosophy's targets (weighted by
    # identity_strength = magnitude x adherence).  None-safe: when
    # philosophy is None every new field stays neutral and no existing
    # behaviour changes.
    philosophy: Optional[Any] = None     # ClubPhilosophy or None
    hunger: float     = 0.0             # Cruyff dial (0..1)
    patience: float   = 0.0             # circulate-don't-force (0..1)
    starve: float     = 0.0             # opponent-squeeze intensity (0..1)
    has_identity: bool = False           # True when a philosophy was applied
    # Defensive marking scheme policy for the own-eyes marking layer
    # (PLOFA_MARKING_SYSTEM): "zonal" | "man" | "hybrid" | None (style).
    marking_scheme: Optional[str] = None

    def __post_init__(self):
        self._apply_style_dna()
        self._apply_philosophy()
        # CALIBRATION (2026-09-17): funnel shot volume calibrated AFTER the
        # punchy per-style profiles: the style DNA + philosophy mix already
        # scale shotgun intent by style, and the AttackChain range-settle +
        # geometry selector now land the REAL mix mix. A x0.82 trim brings
        # the volume (14.7 shots/team measured) down to the real band
        # (12.1) without touching per-style differentiation. Distance
        # discipline lives in the chain, so the trim sheds mostly
        # box-perimeter volume.
        self.shots_per_sequence = round(max(0.04, self.shots_per_sequence), 4)

    def _apply_style_dna(self):
        """Map style enum to tactical DNA values."""
        style_profiles = {
            TeamStyle.ULTRA_ATTACKING: {
                'press_intensity': 0.8, 'defensive_line': 0.8,
                'width': 0.7, 'tempo': 0.9, 'directness': 0.7,
                'compactness': 0.35,
                'possession_target': 55.0, 'shots_per_sequence': 0.15,
                'big_chance_ratio': 0.40, 'press_success_rate': 0.30,
            },
            TeamStyle.ATTACKING: {
                'press_intensity': 0.65, 'defensive_line': 0.65,
                'width': 0.6, 'tempo': 0.7, 'directness': 0.6,
                'compactness': 0.40,
                'possession_target': 52.0, 'shots_per_sequence': 0.13,
                'big_chance_ratio': 0.37, 'press_success_rate': 0.27,
            },
            TeamStyle.GEGENPRESSING: {
                'press_intensity': 0.95, 'defensive_line': 0.75,
                'width': 0.6, 'tempo': 0.95, 'directness': 0.65,
                'compactness': 0.45,
                'possession_target': 50.0, 'shots_per_sequence': 0.14,
                'big_chance_ratio': 0.38, 'press_success_rate': 0.40,
            },
            TeamStyle.TIKI_TAKA: {
                'press_intensity': 0.72, 'defensive_line': 0.70,
                'width': 0.5, 'tempo': 0.55, 'directness': 0.25,
                'compactness': 0.55,
                'possession_target': 70.0, 'shots_per_sequence': 0.07,
                'big_chance_ratio': 0.30, 'press_success_rate': 0.38,
            },
            TeamStyle.BALANCED: {
                'press_intensity': 0.50, 'defensive_line': 0.50,
                'width': 0.5, 'tempo': 0.55, 'directness': 0.50,
                'compactness': 0.50,
                'possession_target': 50.0, 'shots_per_sequence': 0.11,
                'big_chance_ratio': 0.33, 'press_success_rate': 0.25,
            },
            TeamStyle.DEFENSIVE: {
                'press_intensity': 0.30, 'defensive_line': 0.30,
                'width': 0.4, 'tempo': 0.40, 'directness': 0.55,
                'compactness': 0.65,
                'possession_target': 42.0, 'shots_per_sequence': 0.07,
                'big_chance_ratio': 0.28, 'press_success_rate': 0.18,
            },
            TeamStyle.ULTRA_DEFENSIVE: {
                'press_intensity': 0.15, 'defensive_line': 0.15,
                'width': 0.35, 'tempo': 0.30, 'directness': 0.60,
                'compactness': 0.75,
                'possession_target': 35.0, 'shots_per_sequence': 0.07,
                'big_chance_ratio': 0.25, 'press_success_rate': 0.12,
            },
            TeamStyle.PARK_THE_BUS: {
                'press_intensity': 0.10, 'defensive_line': 0.10,
                'width': 0.30, 'tempo': 0.25, 'directness': 0.65,
                'compactness': 0.90,
                'possession_target': 32.0, 'shots_per_sequence': 0.04,
                'big_chance_ratio': 0.22, 'press_success_rate': 0.10,
            },
            TeamStyle.WING_PLAY: {
                'press_intensity': 0.55, 'defensive_line': 0.55,
                'width': 0.90, 'tempo': 0.65, 'directness': 0.60,
                'compactness': 0.35,
                'possession_target': 48.0, 'shots_per_sequence': 0.12,
                'big_chance_ratio': 0.35, 'press_success_rate': 0.22,
            },
            TeamStyle.ROUTE_ONE: {
                'press_intensity': 0.40, 'defensive_line': 0.40,
                'width': 0.55, 'tempo': 0.80, 'directness': 0.90,
                'compactness': 0.70,
                'possession_target': 38.0, 'shots_per_sequence': 0.09,
                'big_chance_ratio': 0.30, 'press_success_rate': 0.20,
            },
            TeamStyle.VERTICAL_TIKI_TAKA: {
                'press_intensity': 0.65, 'defensive_line': 0.65,
                'width': 0.55, 'tempo': 0.70, 'directness': 0.55,
                'compactness': 0.50,
                'possession_target': 60.0, 'shots_per_sequence': 0.12,
                'big_chance_ratio': 0.36, 'press_success_rate': 0.30,
            },
            TeamStyle.STRUCTURED_POSSESSION: {
                'press_intensity': 0.55, 'defensive_line': 0.55,
                'width': 0.5, 'tempo': 0.50, 'directness': 0.35,
                'compactness': 0.50,
                'possession_target': 62.0, 'shots_per_sequence': 0.09,
                'big_chance_ratio': 0.31, 'press_success_rate': 0.30,
            },
            TeamStyle.FLUID_COUNTER: {
                'press_intensity': 0.45, 'defensive_line': 0.40,
                'width': 0.65, 'tempo': 0.75, 'directness': 0.72,
                'compactness': 0.45,
                'possession_target': 43.0, 'shots_per_sequence': 0.12,
                'big_chance_ratio': 0.38, 'press_success_rate': 0.22,
            },
        }
        profile = style_profiles.get(self.style, style_profiles[TeamStyle.BALANCED])
        for attr, val in profile.items():
            setattr(self, attr, val)

        # Intensity modifier
        intensity_mult = {
            Intensity.LOW: 0.80,
            Intensity.MEDIUM: 1.00,
            Intensity.HIGH: 1.15,
            Intensity.VERY_HIGH: 1.30,
        }[self.intensity]

        self.press_intensity = min(1.0, self.press_intensity * intensity_mult)
        self.tempo = min(1.0, self.tempo * intensity_mult)
        self.press_success_rate = min(0.55, self.press_success_rate * intensity_mult)

    def _apply_philosophy(self):
        """Blend the attached ClubPhilosophy into the style DNA (Checkpoint 30).

        Pulls every tactical knob toward the philosophy target by a weight
        of ``identity_strength = magnitude x adherence``.  Completely inert
        when ``philosophy`` is None -- the profile is byte-for-byte the
        style-default it would have been before this layer existed.

        The mapped knobs (README of what a philosophy "owns"):
          * hunger      -> possession_target (Cruyff: we must have the ball)
          * patience    -> shots_per_sequence, recovery willingness
          * starve      -> opponent sequence-length squeeze (Lever B)
        """
        phi = self.philosophy
        if phi is None:
            self.hunger = 0.0
            self.patience = 0.0
            self.starve = 0.0
            self.has_identity = False
            return

        w = max(0.0, min(1.0, getattr(phi, "identity_strength", 0.0)))
        if w <= 0.0:
            self.hunger = 0.0
            self.patience = 0.0
            self.starve = 0.0
            self.has_identity = False
            return

        def _mix(base: float, target: float) -> float:
            return base * (1.0 - w) + target * w

        self.hunger = round(min(1.0, max(0.0, getattr(phi, "hunger", 0.0))), 4)
        self.patience = round(min(1.0, max(0.0, getattr(phi, "patience", 0.0))), 4)
        self.starve = round(min(1.0, max(0.0, getattr(phi, "starve", 0.0))), 4)

        self.press_intensity = round(min(1.0, max(0.05, _mix(
            self.press_intensity, getattr(phi, "press_target", 0.5)))), 4)
        self.defensive_line = round(min(1.0, max(0.05, _mix(
            self.defensive_line, getattr(phi, "line_target", 0.5)))), 4)
        self.width = round(min(1.0, max(0.05, _mix(
            self.width, getattr(phi, "width_target", 0.5)))), 4)
        self.tempo = round(min(1.0, max(0.05, _mix(
            self.tempo, getattr(phi, "tempo_target", 0.5)))), 4)
        self.directness = round(min(1.0, max(0.05, _mix(
            self.directness, getattr(phi, "directness_target", 0.5)))), 4)

        # Cruyff conversion: hunger -> possession_target (18 at 0 -> ~75 at 1)
        hunger_target = min(76.0, 18.0 + self.hunger * 58.0)
        self.possession_target = round(_mix(self.possession_target, hunger_target), 1)
        self.shots_per_sequence = round(max(0.03, _mix(
            self.shots_per_sequence, getattr(phi, "shots_target", 0.12))), 4)

        self.has_identity = True


@dataclass
class MatchConfig:
    """All the metadata about this match."""
    home_team: str
    away_team: str
    match_date: date = field(default_factory=date.today)
    matchday: int = 1
    season: str = "26/27"
    competition: str = "PLOFA"
    venue: str = "Unknown Stadium"
    stadium_capacity: int = 35000
    referee: str = "Unknown Referee"
    referee_strictness: float = 0.5    # 0=lenient, 1=strict
    is_derby: bool = False
    home_advantage: float = 0.08       # % boost to home team probabilities
    weather: Union[WeatherCondition, str] = "clear"  # clear, rain, wind, fog or WeatherCondition
    start_time: Optional[str] = None   # Kickoff time (e.g. "12:30", "15:00", "20:00")
    weather_enabled: bool = False      # Toggle physics effects (default False for zero regression)

    # ── Competition context (Phase 2-3 world layer additions) ──────────
    # Everything below is additive metadata: defaults reproduce today's
    # 26/27 behaviour exactly, and no engine logic reads these fields yet.
    competition_id: Optional[str] = None      # world-level competition identity
    competition_type: Optional[str] = None    # "league" | "cup" | "continental"
    stage_name: Optional[str] = None          # e.g. "Knockout", "Group Stage"
    round_name: Optional[str] = None          # e.g. "Quarter-final", "MD 12"
    leg: Optional[str] = None                 # "first" | "second" | None
    extra_time: bool = False
    penalties: bool = False
    aggregate: Optional[Tuple[int, int]] = None   # running aggregate (home, away)
    away_goals_rule: bool = False
    importance: float = 1.0                   # 0..inf; 1 = ordinary league game
    substitution_rules: Optional[dict] = None

    # ── Perception seeding (opt-in; None = exactly today's behaviour) ──────
    # ``PerceptionConfig.seed`` is 0 by default and nothing changed it, so the
    # noise a player gets from misreading the ball is byte-identical in every
    # match of every season -- the same striker at the same minute produced the
    # same misread against every opponent. Setting this seeds perception from
    # the fixture instead: the same fixture replays identically, different
    # fixtures differ. ``None`` leaves the legacy behaviour untouched, which is
    # what keeps 26/27 output byte-identical.
    perception_seed: Optional[int] = None

    # ── Continuous physics (opt-in; False = exactly today's behaviour) ────
    # The physics layer lives in ``physics/`` and is purely additive: it answers
    # "how long does this physically take?" and never decides what should
    # happen. Defaulting to False is what keeps 26/27 output byte-identical --
    # with this off the engine never constructs a PhysicsWorld and never calls
    # the adapter, so there is nothing to change the existing code path.
    physics_enabled: bool = False
    #: record impossible-movement violations instead of silently tolerating
    #: them. Off by default: a season must not abort on one bad frame.
    physics_strict: bool = False


# ─────────────────────────────────────────────
# MATCH STATE -- Live state during simulation
# ─────────────────────────────────────────────

@dataclass
class MatchState:
    """
    The live state of the match at any given minute.
    This is what drives ALL probability calculations.
    """
    minute: int = 0
    second: int = 0
    home_goals: int = 0
    away_goals: int = 0
    home_xg: float = 0.0
    away_xg: float = 0.0

    # Momentum (-100 to +100: negative=away dominant, positive=home dominant)
    momentum: float = 0.0

    # Manager Brains (Phase 6): the team credited with the MOST RECENT goal
    # (goal_team, NOT the own-goal-scoring defender's side). Stamped by
    # _absorb_chain when a goal chain lands, read by Manager.on_event to tell
    # on_goal_scored from on_goal_conceded. None when no goal has happened
    # (or a VAR-disallowed one was just cancelled).
    last_goal_team: Optional[str] = None

    # Who has the ball right now
    possession_team: str = ""

    # Feature #1/#2 -- the live per-team formation stance (chasing shape, see-
    # it-out block ...) and attack pattern (overload side, box midfield ...)
    # for THIS minute. Set once per minute by _run_minute()/_simulate_minute(),
    # consumed by the possession/off-ball layers and read in exports/analytics.
    team_stances: Dict[str, FormationStance] = field(default_factory=dict)
    team_patterns: Dict[str, AttackPattern] = field(default_factory=dict)

    # Phase
    phase: MatchPhase = MatchPhase.OPENING

    # Red cards (affects team strength)
    home_red_cards: int = 0
    away_red_cards: int = 0

    # Substitutions made
    home_subs_made: int = 0
    away_subs_made: int = 0

    # Consecutive actions by same team (builds/breaks momentum)
    consecutive_home_possessions: int = 0
    consecutive_away_possessions: int = 0

    # Weather physics state
    weather: Optional[WeatherCondition] = None
    weather_enabled: bool = False

    # Possession-time tracking (Checkpoint -- measured seconds held, vs the
    # probabilistic possession split used to award sequences). Drives real
    # possession % and per-player possession minutes.
    home_possession_s: float = 0.0
    away_possession_s: float = 0.0
    possession_time_by_player: Dict[str, float] = field(default_factory=dict)

    # Causal possession rights (Checkpoint -- possession is not a memoryless
    # coin flip). When a team WINS the ball in open play it is OWED the next
    # open-play sequence; only a restart (kickoff / corner / penalty / goal
    # kick / throw-in / offside free kick) redirects the ball away from them.
    # Single-shot: consumed-and-cleared at the sequence team decision, so the
    # carry never stacks across turnovers.
    possession_winner: str = ""

    # Global continuous match timeline (Checkpoint -- the macro loop is still
    # event/sequence-driven, but every chain's per-tick ball_path is offset
    # onto ONE monotonic 90' clock here, so the whole match reads as one
    # continuous, time-ordered ball trajectory instead of disconnected episodes.
    match_clock_s: float = 0.0
    match_ball_path: List[Dict[str, Any]] = field(default_factory=list)

    # Passive 5 Hz player-position recorder (reads position_engine.states only;
    # never mutates, never consumes RNG, changes no outcome).  keyed by player
    # name -> [(t, x, y)...] on the global clock; player_team maps name->team.
    player_path: Dict[str, List[Tuple[float, float, float]]] = field(default_factory=dict)
    player_team: Dict[str, str] = field(default_factory=dict)

    # Added time (decided at ~88th minute)
    added_time: int = 0

    # ── Extra time + penalty shootout (audit §16 phase 5) ──────────────
    # ALL of the following default to "this match had neither". The engine only
    # reads or writes them when config.extra_time / config.penalties are set, so
    # a 26/27 league match takes exactly the same code path it always did and
    # produces byte-identical output (plan §19 / audit §17).
    in_extra_time: bool = False
    went_to_extra_time: bool = False
    extra_time_minutes: int = 0
    shootout_played: bool = False
    home_pens: int = 0
    away_pens: int = 0
    shootout_winner: str = ""      # "" until decided; then a team NAME
    shootout_rounds: List[Dict[str, Any]] = field(default_factory=list)

    # Checkpoint 6 -- corner consistency: how many corners each team has won
    # and is owed the next set-piece sequence. Incremented by _absorb_chain()
    # when a ChainResult reports corner_won=True, decremented-and-consumed by
    # _simulate_minute() before the normal situation roll -- this is what
    # makes corners an actual CONSEQUENCE of a blocked shot / clearance
    # rather than an independent random draw that happened to coincide.
    #
    # These are PER-TEAM COUNTERS rather than a single latch slot: a corner
    # won mid-sequence used to overwrite any earlier-pending corner from the
    # same sequence, silently dropping ~60% of legitimately-won corners (so
    # averages landed at ~3 instead of the 8-11 real-football range). Counting
    # queues let every won corner survive to be taken.
    pending_corners_home: int = 0
    pending_corners_away: int = 0

    # Checkpoint X -- penalty causality: a foul the defending team commits
    # inside its OWN box is a spot-kick offence. When a DisciplineChain
    # reports penalty_won=True, the fouled team is owed the turn penalty
    # sequence and it is consumed (queued -> PenaltyChain) exactly like a
    # won corner. Per-TEAM counters so several won penalties in a minute
    # (rare but possible under a siege) all survive to be taken instead of
    # overwriting one another.
    pending_penalty_home: int = 0
    pending_penalty_away: int = 0

    # Per-defending-team tally of spot-kicks actually taken this match. Keeps
    # the box-penalty physics realistic: a siege can produce one, occasionally
    # two, but never a deluge (otherwise a single match turns into a spot-kick
    # carnival). MatchEngine refuses the box-foul->penalty conversion once a
    # team has already conceded this many.
    penalties_taken: Dict[str, int] = field(default_factory=dict)
    PENALTY_CAP_PER_TEAM: int = 2

    # Checkpoint 7 -- persistent ball-state: the last REAL location the ball
    # was seen at (from an actual event's end_x/end_y, or location_x/y if no
    # end coords exist). Every new possession sequence anchors its starting
    # position off THIS instead of drawing an independent random zone --
    # this is what stops the ball "teleporting" between sequences. Defaults
    # to the center circle, which is also what it resets to after a goal
    # (kickoff) and at kickoff itself.
    last_ball_x: float = 52.5
    last_ball_y: float = 34.0
    
    pending_kickoff_for: str = ""
    first_half_kickoff_team: str = ""
    pending_second_half_kickoff: bool = False

    # Checkpoint 8 -- restart causality: goal kicks and throw-ins
    pending_goal_kick_for: str = ""
    pending_throw_in_for: str = ""
    pending_restart_x: float = 0.0
    pending_restart_y: float = 0.0

    # Checkpoint 19 -- offside free kicks: placed at the offside location
    pending_offside_fk_for: str = ""
    pending_offside_fk_x: float = 0.0
    pending_offside_fk_y: float = 0.0

    # Foul-awarded free kicks. Before this, `pending_offside_fk_for` was the
    # ONLY queue feeding `_freekick_chain`, so every free kick in a match was
    # an offside restart and ordinary fouls (~22/match) awarded cards and
    # penalties but never a kick. Measured (_diag_fk_site.py): 13 of 13 free
    # kicks came from the offside queue, 0 from open play, 0 reached the
    # direct branch. That left the whole direct-free-kick path -- and any wall
    # built on it -- unreachable. A counter rather than a single slot, so two
    # fouls in one minute cannot overwrite each other (the same reasoning as
    # pending_corners_*).
    pending_foul_fk_home: int = 0
    pending_foul_fk_away: int = 0
    pending_foul_fk_x: float = 0.0
    pending_foul_fk_y: float = 0.0

    # Disciplinary tracking
    booked_players: Dict[str, int] = field(default_factory=lambda: {})
    sent_off_players: List[str] = field(default_factory=lambda: [])

    # Checkpoint 11 -- cross situations: when a delivery is detected (a
    # CROSS_ATTEMPT/CROSS_SUCCESS/corner, OR any pass stamped `cross: true`
    # by the geometric CrossDetector), the attacking team's off-ball players
    # crash the box (PositionEngine.attacking_crash) and the defending
    # team's danger is forced HIGH/CRITICAL by the threat engine. Reset each
    # minute so a cross only shapes the block for the minute it happens in.
    cross_active: bool = False
    cross_team: str = ""
    cross_player: str = ""
    cross_x: float = 52.5
    cross_y: float = 34.0
    cross_attacks_right: bool = True
    # Realistic corner causality (not a random draw): whether a live cross
    # this minute has ALREADY been turned into a corner by the defender /
    # keeper putting the delivery behind. Guards so one uncontested cross
    # can only ever concede at most one corner -- no double-counting.
    cross_corner_done: bool = False

    # ── Counterpress burst (P2) ────────────────────────────────────────
    # When a team loses possession, it briefly presses the recovery zone
    # (where the ball was lost) at elevated intensity for
    # COUNTERPRESS_WINDOW_S seconds of match clock, overriding the normal
    # static engagement line within COUNTERPRESS_RANGE_M of that zone.
    # Models the real-football pattern where the team that lost the ball
    # immediately hunts to win it back before the opponent can settle.
    COUNTERPRESS_WINDOW_S: float = 8.0
    COUNTERPRESS_RANGE_M: float = 18.0
    COUNTERPRESS_INTENSITY_MULT: float = 2.5
    counterpress_team: str = ""
    counterpress_until_s: float = -1.0
    counterpress_x: float = 0.0
    counterpress_y: float = 0.0

    def counterpress_active(self, team: str) -> bool:
        """True if *team* should be counterpressing right now."""
        return (
            self.counterpress_team == team
            and self.match_clock_s <= self.counterpress_until_s
            and self.counterpress_team != ""
        )

    def set_counterpress(self, team: str, x: float, y: float) -> None:
        """Arm the counterpress burst for *team* anchored at (x, y)."""
        self.counterpress_team = team
        self.counterpress_until_s = self.match_clock_s + self.COUNTERPRESS_WINDOW_S
        self.counterpress_x = x
        self.counterpress_y = y

    home_block: Optional[BlockShape] = None
    away_block: Optional[BlockShape] = None

    @property
    def goal_difference(self) -> int:
        return self.home_goals - self.away_goals

    @property
    def game_state(self) -> GameState:
        gd = self.goal_difference
        if gd == 0:
            return GameState.LEVEL
        elif gd == 1:
            return GameState.HOME_AHEAD
        elif gd == -1:
            return GameState.AWAY_AHEAD
        elif gd >= 2:
            return GameState.HOME_CRUISE
        elif gd <= -2:
            return GameState.AWAY_CRUISE
        return GameState.LEVEL

    @property
    def score_str(self) -> str:
        return f"{self.home_goals}-{self.away_goals}"


# ─────────────────────────────────────────────
# PHASE ENGINE -- Defines the psychological arc
# ─────────────────────────────────────────────

class PhaseEngine:
    """
    Manages match phases and their probability multipliers.

    Real football has rhythms. This models them.
    Goals are more likely in certain phases.
    Pressing is more intense in certain phases.
    Cards spike in certain phases.
    """

    PHASE_MINUTES = {
        MatchPhase.OPENING:        (1,  15),
        MatchPhase.FIRST_SPELL:    (16, 30),
        MatchPhase.FIRST_HALF_END: (31, 45),
        MatchPhase.SECOND_OPEN:    (46, 60),
        MatchPhase.PEAK_INTENSITY: (61, 75),
        MatchPhase.FINAL_PUSH:     (76, 90),
        MatchPhase.ADDED_TIME:     (91, 99),
    }

    # How likely a goal is in each phase relative to baseline
    # Real data: most goals 75-90, fewest 1-15
    GOAL_PROBABILITY_MULTIPLIERS = {
        MatchPhase.OPENING:        0.70,
        MatchPhase.FIRST_SPELL:    0.90,
        MatchPhase.FIRST_HALF_END: 1.10,   # Late first-half goals
        MatchPhase.SECOND_OPEN:    1.00,
        MatchPhase.PEAK_INTENSITY: 1.20,   # Most goals here
        MatchPhase.FINAL_PUSH:     1.35,   # Desperation/control
        MatchPhase.ADDED_TIME:     1.50,   # Chaos minutes
    }

    # How likely a card is in each phase
    CARD_PROBABILITY_MULTIPLIERS = {
        MatchPhase.OPENING:        0.60,
        MatchPhase.FIRST_SPELL:    0.80,
        MatchPhase.FIRST_HALF_END: 1.10,
        MatchPhase.SECOND_OPEN:    0.90,
        MatchPhase.PEAK_INTENSITY: 1.30,   # Frustration peak
        MatchPhase.FINAL_PUSH:     1.50,   # Desperation
        MatchPhase.ADDED_TIME:     1.80,   # Maximum tension
    }

    # Press intensity per phase
    PRESS_INTENSITY_MULTIPLIERS = {
        MatchPhase.OPENING:        0.80,
        MatchPhase.FIRST_SPELL:    1.00,
        MatchPhase.FIRST_HALF_END: 1.10,
        MatchPhase.SECOND_OPEN:    1.00,
        MatchPhase.PEAK_INTENSITY: 1.20,
        MatchPhase.FINAL_PUSH:     1.30,
        MatchPhase.ADDED_TIME:     1.40,
    }

    @classmethod
    def get_phase(cls, minute: int) -> MatchPhase:
        for phase, (start, end) in cls.PHASE_MINUTES.items():
            if start <= minute <= end:
                return phase
        return MatchPhase.FINAL_PUSH

    @classmethod
    def goal_mult(cls, phase: MatchPhase) -> float:
        return cls.GOAL_PROBABILITY_MULTIPLIERS.get(phase, 1.0)

    @classmethod
    def card_mult(cls, phase: MatchPhase) -> float:
        return cls.CARD_PROBABILITY_MULTIPLIERS.get(phase, 1.0)

    @classmethod
    def press_mult(cls, phase: MatchPhase) -> float:
        return cls.PRESS_INTENSITY_MULTIPLIERS.get(phase, 1.0)


# ─────────────────────────────────────────────
# MOMENTUM ENGINE -- The heart of realism
# ─────────────────────────────────────────────

class MomentumEngine:
    """
    Momentum is the invisible force that makes football feel real.

    A goal shifts momentum. A red card shifts it harder.
    A near-miss builds it. A poor pass bleeds it.
    Crowd noise (home advantage) sustains it.

    Range: -100 (away dominance) to +100 (home dominance)
    Neutral: 0
    """

    @staticmethod
    def after_goal(state: MatchState, scoring_team: str, home_team: str) -> float:
        """Goal dramatically shifts momentum -- with diminishing returns when already dominant.

        The first goal in a level match causes a full swing. But a 4th consecutive goal
        when momentum is already pinned near +/-80 adds little extra -- the dominance is
        already fully priced in. This prevents the momentum snowball from permanently
        locking out the losing team's attacking numbers.
        """
        shift = 24.0   # Deterministic goal swing (no random magnitude)
        if scoring_team == home_team:
            current = state.momentum
            # Diminishing returns when already dominating
            if current >= 60:
                shift *= 0.50
            elif current >= 40:
                shift *= 0.75
            return min(100, current + shift)
        else:
            current = state.momentum
            # Diminishing returns when already dominating (away)
            if current <= -60:
                shift *= 0.50
            elif current <= -40:
                shift *= 0.75
            return max(-100, current - shift)

    @staticmethod
    def after_red_card(state: MatchState, carded_team: str, home_team: str) -> float:
        """Red card is a massive momentum shift."""
        shift = 32.5
        if carded_team == home_team:
            return max(-100, state.momentum - shift)
        else:
            return min(100, state.momentum + shift)

    @staticmethod
    def after_save(state: MatchState, saving_team: str, home_team: str) -> float:
        """Big saves shift momentum toward the saving team."""
        shift = 8.5
        if saving_team == home_team:
            return min(100, state.momentum + shift)
        else:
            return max(-100, state.momentum - shift)

    @staticmethod
    def natural_decay(state: MatchState, home_team: str, home_profile: TeamProfile) -> float:
        """
        Momentum naturally decays toward 0 (equilibrium).

        NOTE: the decay baseline is kept at 0 so the two teams are treated
        symmetrically. A previous version hard-seeded the baseline at +3.0
        (a permanent home pull), which -- combined with the goal-driven
        momentum snowball -- made home teams win almost every match and left
        away teams (and draws) statistically unable to happen. Any genuine
        home advantage should come from `config.home_advantage`, not from a
        one-sided momentum seed.
        """
        decay_rate = 0.08  # 8% decay per event toward baseline
        baseline = 0.0

        new_momentum = state.momentum * (1 - decay_rate) + baseline * decay_rate
        return round(new_momentum, 2)

    @staticmethod
    def get_attacking_probability_modifier(state: MatchState, team: str, home_team: str) -> float:
        """
        Convert current momentum to an attack probability modifier.
        Home team benefits from positive momentum, away from negative.
        """
        if team == home_team:
            raw = state.momentum / 100.0
        else:
            raw = -state.momentum / 100.0

        # Scale: momentum gives max +/-25% probability boost
        return 1.0 + (raw * 0.25)

    @staticmethod
    def get_game_state_modifier(state: MatchState, team: str, home_team: str,
                                composure: float = 1.0) -> float:
        """
        Teams react differently based on scoreline.
        Losing teams push forward (↑ attack chance), winning teams hold (↓ attack chance).

        Collapse penalty: a team losing 3+ goals doesn't get an ever-growing desperate
        boost -- in real football their shape breaks down, morale collapses, and they
        create FEWER chances despite opening up. Each extra goal beyond -2 chips away
        at the desperation boost.

        `composure` (default 1.0): a manager's man-management fingerprint. A
        strong man-manager (>1.0) lifts a side that's behind so they don't
        collapse as fast; a weak one (<1.0) lets heads drop sooner. Applied
        only when the team is losing -- a manager's steadiness matters most
        exactly when a team is on the ropes.
        """
        gd = state.goal_difference if team == home_team else -state.goal_difference
        minute = state.minute
        late_game = minute >= 70

        # Base modifiers by goal difference
        if gd >= 2:
            # Cruising -- conservative
            base = 0.75 if not late_game else 0.65
        elif gd == 1:
            # Protecting lead
            base = 0.88 if not late_game else 0.80
        elif gd == 0:
            # Level -- normal
            base = 1.00
        elif gd == -1:
            # Chasing -- push forward
            base = 1.12 if late_game else 1.05
            base *= composure   # man-management steadies a chasing side
        else:
            # Desperate -- but cap the boost based on how badly they're losing.
            # A team down 3+ has a broken shape and collapsing morale; they are
            # NOT generating 35% more creative chances -- they're scrambling.
            deficit = abs(gd)
            boost = 1.35 if late_game else 1.15
            # Each extra goal beyond -2 reduces the desperate boost
            # -2: full boost (1.35), -3: x0.88, -4: x0.76, -5: x0.64, -6: x0.65 floor
            collapse_penalty = max(0.65, 1.0 - (deficit - 2) * 0.12)
            base = boost * collapse_penalty
            # A great man-manager holds the structure together and softens the
            # collapse penalty even at 3+ down (never lets it floor below ~0.72).
            base *= composure

        return base


# ─────────────────────────────────────────────
# XG ENGINE -- Shot quality calculation
# ─────────────────────────────────────────────

class XGEngine:
    """
    Realistic xG calculation based on shot characteristics.
    Every shot has an xG value. Goals emerge from xG probabilities.
    """

    # Base xG by shot origin zone
    ZONE_XG = {
        "six_yard_box":    0.48,
        "penalty_spot":    0.65,
        "inside_box":      0.13,
        "edge_of_box":     0.04,
        "outside_box":     0.02,
        "long_range":      0.008,
    }

    # Body part multipliers
    BODY_PART_MULT = {
        "right_foot":  1.00,
        "left_foot":   0.95,
        "head":        0.70,   # Headers convert less despite good positions
        "other":       0.45,
    }

    # Situation multipliers
    SITUATION_MULT = {
        SituationType.OPEN_PLAY:        1.00,
        SituationType.FAST_BREAK:       1.18,   # Clear run on goal
        SituationType.CORNER:           0.75,
        SituationType.DIRECT_FREEKICK:  0.85,
        SituationType.CROSSED_FREEKICK: 0.80,
        SituationType.PENALTY:          0.79,   # Fixed, overrides zone
        SituationType.THROW_IN:         0.60,
    }

    # Pressure multiplier (defender breathing down neck)
    UNDER_PRESSURE_MULT = 0.65

    @classmethod
    def calculate_geometric(
        cls,
        x: float,
        y: float,
        body_part: str,
        situation: SituationType,
        under_pressure: bool = False,
        attacks_right: bool = True,
    ) -> float:
        """
        Continuous geometric xG model based on exact (x, y) coordinates.
        Used by tests and as an alternative API to the zone-based calculate().
        
        Model:
            - Base xG from distance-to-goal (exponential decay)
            - Angle multiplier (central shots worth more)
            - Body part modifier
            - Situation modifier
            - Pressure penalty
        """
        if situation == SituationType.PENALTY:
            return 0.79

        # Distance from attacking goal
        goal_x = 105.0 if attacks_right else 0.0
        dx = goal_x - x
        dy = 34.0 - y
        dist = (dx ** 2 + dy ** 2) ** 0.5

        # Base xG decays exponentially with distance
        # At 1m: ~0.70, at 10m: ~0.35, at 30m: ~0.05, at 60m: ~0.005
        base = 0.75 * (0.87 ** dist)

        # Angle factor: central (y≈34) is best, wider angles reduce xG
        angle_factor = max(0.15, 1.0 - (abs(dy) / 68.0) * 0.7)

        base *= angle_factor
        base *= cls.BODY_PART_MULT.get(body_part, 0.80)
        base *= cls.SITUATION_MULT.get(situation, 1.00)

        if under_pressure:
            base *= cls.UNDER_PRESSURE_MULT

        return round(min(0.99, base), 4)

    @classmethod
    def calculate(
        cls,
        zone: str,
        body_part: str,
        situation: SituationType,
        under_pressure: bool = False,
        is_big_chance: bool = False,
        first_time_shot: bool = False,
        shot_x: float | None = None,
        shot_y: float | None = None,
        attacks_right: bool = True,
    ) -> float:
        """
        Calculate xG for a shot.
        
        The zone xG values (e.g. 0.59 for six_yard_box) are the AVERAGE
        conversion rate for ALL shots from that zone -- they already include
        fast breaks, big chances, first-time shots, etc. Multiplying by
        situation, big_chance, or first_time again would be double-counting
        the quality of the position.
        
        Only body_part and pressure are applied as modifiers because they
        genuinely change the physics of the shot (a header IS harder than
        a foot from the same spot; a shot under pressure IS harder).
        
        If shot_x and shot_y are provided, applies a geometric angle penalty:
        shots from extreme angles (very wide relative to distance from goal)
        have reduced xG because the goal opening is barely visible.
        The goal is 7.32m wide (y=30.34 to y=37.66).
        """

        if situation == SituationType.PENALTY:
            return 0.79

        base = cls.ZONE_XG.get(zone, 0.05)
        base *= cls.BODY_PART_MULT.get(body_part, 0.80)

        if under_pressure:
            base *= cls.UNDER_PRESSURE_MULT

        # ── GOAL POST GEOMETRIC AWARENESS ──────────────────────────
        # The goal is 7.32m wide (y=30.34 to y=37.66).
        # A shot from wide y-values at close range has a very narrow
        # angle to the goal -- the posts block most of the opening.
        goal_x = 105.0 if attacks_right else 0.0
        if shot_x is not None and shot_y is not None:
            dx = max(1.0, abs(goal_x - shot_x))
            dy = abs(shot_y - 34.0)
            
            if dy > 0 and dx > 0:
                # Angle from center: how far off-center is the shot?
                angle_from_center = np.arctan2(dy, dx)
                # The effective goal width visible = 7.32 * cos(angle_from_center)
                # At 0° (dead center): full 7.32m visible
                # At 45°: only ~5.2m visible
                # At 60°: only ~3.7m visible
                # At 75°: only ~1.9m visible
                angle_penalty = max(0.15, np.cos(angle_from_center))
                base *= angle_penalty

        # ── DISTANCE SHARPENING (CALIBRATION 2026-09-17) ──────────────
        # PLOFA's zone bands are coarse -- "inside_box" spans 6-22m and
        # "edge_of_box" 22-35m -- so the SAME zone price is applied to a
        # 9m tap-in and a 21m pile-driver. Real conversion decays steadily
        # with distance, so once the exact anchor is known we re-sharpen:
        #   >27m  -> x0.22    22-27m -> x0.41
        #   17-22m-> x0.57     <=17m   -> unchanged
        if shot_x is not None and shot_y is not None:
            sx = abs(goal_x - shot_x)
            sy = abs(shot_y - 34.0)
            sdist = (sx * sx + sy * sy) ** 0.5
            if sdist >= 27.0:
                base *= 0.22
            elif sdist >= 22.0:
                base *= 0.41
            elif sdist >= 17.0:
                base *= 0.57

        return round(min(base, 0.99), 4)

    @classmethod
    def does_goal_happen(cls, xg: float, shooter_quality: float = 1.0) -> bool:
        """
        Roll against xG to determine if goal is scored.
        shooter_quality: 1.0 = average, 1.2 = elite finisher, 0.8 = poor finisher
        """
        effective_xg = min(0.99, xg * shooter_quality)
        return random.random() < effective_xg


# ─────────────────────────────────────────────
# POSSESSION ENGINE -- Who has the ball and for how long
# ─────────────────────────────────────────────

class PossessionEngine:
    """
    Models possession sequences realistically.

    A possession sequence is a chain of events from winning
    the ball to either losing it or creating a chance/shot.
    """

    @staticmethod
    def calculate_possession_split(
        home_profile: TeamProfile,
        away_profile: TeamProfile,
        state: MatchState,
        home_team: str,
    ) -> Tuple[float, float]:
        """
        Calculate current possession probability for each team.
        This is DYNAMIC -- it changes with game state and momentum.
        """
        home_base = home_profile.possession_target / 100.0
        away_base = away_profile.possession_target / 100.0

        # Possession sides get a small style premium so elite tiki-taka
        # truly feels dominant against other possession-oriented teams.
        if getattr(home_profile, 'style', None) == TeamStyle.TIKI_TAKA:
            home_base *= 1.08
        elif getattr(home_profile, 'style', None) in (
                TeamStyle.STRUCTURED_POSSESSION, TeamStyle.VERTICAL_TIKI_TAKA):
            home_base *= 1.03
        if getattr(away_profile, 'style', None) == TeamStyle.TIKI_TAKA:
            away_base *= 1.08
        elif getattr(away_profile, 'style', None) in (
                TeamStyle.STRUCTURED_POSSESSION, TeamStyle.VERTICAL_TIKI_TAKA):
            away_base *= 1.03

        # Normalize (they don't sum to 1.0 since both want >50%)
        total = home_base + away_base
        home_base /= total
        away_base /= total

        # ── LEVER A -- CLOSED-LOOP OWNERSHIP (Checkpoint 30) ─────────
        # When at least one side carries a club philosophy, the split is no
        # longer an open-loop starter prior: it feeds the ACTUAL measured
        # possession time back in, so a team that genuinely holds the ball
        # longer gets reinforced -- real possession is a feedback loop
        # ("we have it -> we keep it").  trust ramps up as the match wears
        # on (more measured samples), so the early game leans on the prior
        # and the identity converges the measured outcome onto its target.
        # Fully inert when no philosophy is present (byte-compatible).
        if (getattr(home_profile, "has_identity", False)
                or getattr(away_profile, "has_identity", False)):
            meas_total = state.home_possession_s + state.away_possession_s
            if meas_total >= 30.0:
                meas_home = state.home_possession_s / meas_total
                _trust = max(0.30, 0.55 - 0.00014 * meas_total)
                home_base = (1.0 - _trust) * home_base + _trust * meas_home
                away_base = 1.0 - home_base

        # Game state modifier
        gd = state.goal_difference
        late_game = state.minute >= 70

        if gd >= 2 and late_game:
            # Home team killing time = more home possession
            home_base = min(0.75, home_base * 1.15)
        elif gd <= -2 and late_game:
            # Away team chasing = more home possession (home defending)
            home_base = min(0.80, home_base * 1.20)
        elif gd == -1 and late_game:
            # Away trailing late = they push, get more ball
            home_base = max(0.30, home_base * 0.90)

        # Momentum modifier (max +/-8% swing)
        momentum_effect = state.momentum / 100.0 * 0.08
        home_base = max(0.20, min(0.80, home_base + momentum_effect))
        away_base = 1.0 - home_base

        # Red card penalty (10-man team gets less possession)
        if state.home_red_cards > 0:
            reduction = 0.07 * state.home_red_cards
            home_base = max(0.20, home_base - reduction)
            away_base = 1.0 - home_base
        if state.away_red_cards > 0:
            reduction = 0.07 * state.away_red_cards
            away_base = max(0.20, away_base - reduction)
            home_base = 1.0 - away_base

        return round(home_base, 4), round(away_base, 4)

    @staticmethod
    def sequence_length(team_profile: TeamProfile | EffectiveTactics,
                        state: MatchState,
                        oppressor_starve: float = 0.0) -> int:
        """
        How many passes in a typical possession sequence for this team.
        Tiki-taka teams have long sequences, route one teams have short ones.
        Accepts both TeamProfile and EffectiveTactics (which has a .style attr).

        Checkpoint 30 -- two philosophy levers ride on top of the style roll:
          * Lever C (patience): a patient identity keeps the ball longer,
            stretching its own sequences (up to ~+45%).
          * Lever B (starve): the OPPONENT's hunger squeezes our retention
            (up to -35% from a maximal-starve defender, e.g. Gegenpressing).
        Both are inert when the profiles carry no philosophy (0.0 knobs).
        """
        # Resolve style from profile -- TeamProfile has .style, EffectiveTactics
        # stores it as an attribute if created from adjust().
        style = getattr(team_profile, "style", None)
        # Owner-side patience + opponent-side starve (None-safe)
        patience = max(0.0, min(1.0, getattr(team_profile, "patience", 0.0) or 0.0))
        starve = max(0.0, min(1.0, oppressor_starve or 0.0))
        scale = (1.0 + 0.45 * patience) * (1.0 - 0.35 * starve)

        if style is None:
            # Fallback for EffectiveTactics: use possession_target as proxy
            return max(1, int(round(random.randint(3, 8) * scale)))
        # Checkpoint 23: ranges for possession-capable styles sit slightly
        # higher than they historically did. That is only realistic NOW --
        # the tempo-circulation directive lets a long sequence hover in the
        # middle third instead of marching box-to-box, so a 14-pass spell
        # looks like City circulating rather than a conveyor belt to a shot.
        # Direct/defensive styles are untouched: their short sequences ARE
        # their identity.
        #
        # CALIBRATION (2026-09-17): build-up ranges raised ~40% for the
        # possession-capable styles so per-team pass volume climbs toward
        # the real La Liga band (~530-550). Real teams cycle the ball far
        # more than PLOFA did (398 vs 538 passes/team). Tempo-circulation
        # keeps the extra touches in build-up rather than turning them into
        # shots.
        base_length = {
            TeamStyle.TIKI_TAKA:           random.randint(13, 28),
            TeamStyle.STRUCTURED_POSSESSION: random.randint(11, 22),
            TeamStyle.VERTICAL_TIKI_TAKA:  random.randint(9, 18),
            TeamStyle.ATTACKING:           random.randint(9, 18),
            TeamStyle.BALANCED:            random.randint(8, 16),
            TeamStyle.GEGENPRESSING:       random.randint(6, 12),
            TeamStyle.FLUID_COUNTER:       random.randint(5, 11),
            TeamStyle.DEFENSIVE:           random.randint(4, 9),
            TeamStyle.WING_PLAY:           random.randint(8, 16),
            TeamStyle.ULTRA_ATTACKING:     random.randint(8, 16),
            TeamStyle.ROUTE_ONE:           random.randint(1, 4),
            TeamStyle.PARK_THE_BUS:        random.randint(1, 4),
            TeamStyle.ULTRA_DEFENSIVE:     random.randint(1, 3),
        }.get(team_profile.style, random.randint(4, 10))

        return max(1, int(round(base_length * scale)))


# ─────────────────────────────────────────────
# THE MATCH ENGINE -- The simulation core
# ─────────────────────────────────────────────

class MatchEngine:
    """
    The heart of PLOFA 26/27.

    Simulates a football match minute-by-minute, event-by-event.
    Everything emerges from probabilities that react to game state.

    Usage:
        engine = MatchEngine(config, home_profile, away_profile)
        engine.set_squad("Home FC", starters, subs)
        engine.set_squad("Away FC", starters, subs)
        result = engine.simulate()
        result.export_to_excel("matchday_1.xlsx")
    """

    # ── Continuous physics: class-level defaults ───────────────────────
    # Declared here rather than only in _init_physics because
    # _initialize_simulation() runs from simulate(), not __init__. Without a
    # class-level default, `engine.physics` would raise AttributeError on a
    # freshly constructed engine -- and "physics is off" must be a value you can
    # ask about, not an absence you have to guard.
    physics = None
    physics_unavailable = False


    # Causal possession carry (Checkpoint): how often a team that just WON
    # the ball gets the next open-play sequence. Probabilistic (not absolute)
    # so the engine still exercises its possession-target weighting and the
    # calibrated split (test_calibration 20-80%) stays enforceable -- the carry
    # hands the ball back to the recovering side in real life, but a loose
    # challenge / second ball can still flip it straight back.
    POSSESSION_CARRY_PROB: float = 0.90

    def __init__(
        self,
        config: MatchConfig,
        home_profile: TeamProfile,
        away_profile: TeamProfile,
    ):
        self.config = config
        self.home_profile = home_profile
        self.away_profile = away_profile

        # ── Which block does each team hold? ──────────────────────
        # EVERY team gets a defensive block; only the AREA differs. The
        # discipline is one rule -- "if you do not have the ball, do not leave a
        # space you can be put into" -- expressed as three lines with explicit
        # depths, so the gaps between them are named numbers rather than
        # whatever the shape engine happens to produce.
        #
        # Derived from the team's own authored style via the same test
        # `pressing_profiles.profile_for_style` already uses, so there is one
        # source of truth for "how deep does this team sit". An earlier
        # version of this work gated the shape on a boolean that was true only
        # for LOW_BLOCK_CONTAIN, which meant a mid-block or high-block team
        # defended with the generic 7%-lateral shape -- i.e. with no shape at
        # all, and with both half-spaces open.
        self._defensive_block: Dict[str, str] = {}
        try:
            from pressing_profiles import (PressingProfile,
                                           profile_for_style)
            _HEIGHT = {
                PressingProfile.LOW_BLOCK_CONTAIN: "low",
                PressingProfile.MID_BLOCK_TRAP: "mid",
                PressingProfile.ULTRA_HIGH_GEGENPRESS: "high",
            }
        except Exception:
            _HEIGHT = {}
        for _team, _profile in ((self.config.home_team, home_profile),
                                (self.config.away_team, away_profile)):
            if _profile is None:
                continue
            try:
                self._defensive_block[_team] = _HEIGHT.get(
                    profile_for_style(_profile.style.value),
                    PositionEngine.BLOCK_DEFAULT)
            except Exception:
                # No press profile available: fall back to the middle block.
                # Absent enhancement, never a failed match.
                self._defensive_block[_team] = "mid"
        #: Kept for callers and tests that ask "is this team parking the bus?",
        #: which is now a narrower question than "does it hold a block".
        self._low_block_teams: Dict[str, bool] = {
            t: (p == "low") for t, p in self._defensive_block.items()}

        # Reseed the cosmetic RNG per match. _COSMETIC_RNG is a module-level
        # singleton seeded only at import, and celebration_s (line ~4382) is
        # ADDED to match_clock_s -- so without a per-match reseed, celebration
        # lengths drawn during match N leak into match N+1's clock inside the
        # same process and break deterministic replay for any harness that
        # runs several matches in one process (gate_xl, validate_neural_xl,
        # compare_striker, brain_self_trainer, ...). Reseeding to the same
        # fixed constant means every match starts from the same imported
        # state: byte-identical to a fresh process, and byte-identical across
        # in-process repeats.
        _COSMETIC_RNG.seed(0x5EEDC05)

        # Phase 2 -- manager trigger events
        self.manager_last_trigger: str = ""

        self.state = MatchState(
            possession_team=config.home_team  # Home team kicks off
        )

        # Resolve weather condition & toggle
        if isinstance(config.weather, str):
            self.weather_condition = WeatherCondition.from_string(config.weather)
        elif isinstance(config.weather, WeatherCondition):
            self.weather_condition = config.weather
        else:
            self.weather_condition = WeatherCondition.clear()

        self.state.weather = self.weather_condition
        self.state.weather_enabled = getattr(config, "weather_enabled", False)

        # Set active weather in WeatherPhysics engine
        WeatherPhysics.set_active_weather(
            self.weather_condition,
            enabled=self.state.weather_enabled,
        )

        self.timeline: List[MatchEvent] = []   # The complete match history
        # Chronography substrate: the exact global-clock span of every absorbed
        # possession chain. Read by MatchEngine.chronograph() after the whistle.
        self._chain_clock_marks: List[ChainClockMark] = []
        # Feature #1/#2 -- match-clock instant each team's shape (stance or
        # pattern) last changed, so the off-ball integrator can animate the
        # actual RESHAPE instead of teleporting bodies at a minute boundary.
        self._shape_apply_clock: Dict[str, float] = {}
        self.squads: Dict[str, List] = {}      # {team_name: [Player objects]}
        self.active_players: Dict[str, List] = {}  # Currently on pitch

        # Accumulators (filled during simulation, read during export)
        self.event_counts: Dict[str, Dict] = {}
        # Checkpoint 39 -- off-ball run tracking (six Gradient-style types:
        # advance/overlap/underlap/far_side/forward/support), sampled at the
        # 10 Hz integrator from both live and dead possession windows.
        self.run_tracker = RunTracker()
        # Intended runs: what the behaviour engines DECIDED, as distinct from
        # what RunTracker observes from the movement afterwards. The mode used
        # to be discarded at the position-layer boundary, which left the
        # exporter guessing from geometry.
        self.intended_runs = IntendedRunRecorder()
        self.goals: List[MatchEvent] = []
        self.cards: List[MatchEvent] = []
        self.subs: List[MatchEvent] = []

        # Squad manager -- wired in via set_stamina_controller()
        self.sub_controller = None   # SubstitutionController or None

        # Managers (optional bias layer) -- wired in via set_managers().
        self.home_manager = None
        self.away_manager = None

        # Set to True to silence per-match narrative prints (goal / card /
        # sub lines). Keeps seeded multi-sim verification logs parseable.
        self.quiet = False

        # Checkpoint 5 -- Position Engine: persistent per-player spatial state,
        # causal drift, zone-grounded selection. One instance per match.
        self.position_engine = PositionEngine()
        # Fix 11: let a synchronous multi-second move (`advance_to_slots`, a
        # corner run-in) write its own trajectory, instead of the broadcast
        # seeing every body arrive at once.
        self.position_engine.tick_recorder = self._record_setpiece_tick

        # Checkpoint 9 -- Threat Engine: live per-team danger level driven by
        # ball↔defended-goal geometry. Wired into _absorb_chain (live danger),
        # _simulate_minute (danger-scaled defensive contests) and _run_minute
        # (defensive_block coordination). Home defends x=0, away defends x=105.
        from threat_engine import ThreatEngine
        self.threat = ThreatEngine(config.home_team, config.away_team)

        # Opta telemetry -- per-minute spatial + momentum logs filled during
        # _run_minute and consumed by the post-match analytics module.
        self.position_log: List[Dict] = []
        self.momentum_log: List[Dict] = []

        # Unified-timeline carry state: the last ball position folded onto the
        # global ball path, so each successive action's synthesized segment
        # starts exactly where the previous one ended (continuity across
        # actions). Seeded at the centre circle (kickoff / post-goal reset).
        self._last_path_x: float = 52.5
        self._last_path_y: float = 34.0
        self._last_path_t: float = 0.0

        # Single-clock continuity support: every off-ball player is integrated
        # at 10 Hz for the whole match (not once per minute), and real
        # path-distance + sprint segments are accumulated into PositionEngine.
        self._on_ball_this_minute: set = set()
        # Sprint bout state lives on PositionEngine (`advance_sprint_bout`), not
        # here: one definition shared by off-ball movement, on-ball traces and
        # set-piece travel, persisting across episodes.
        self._patrol: Dict[str, float] = {}
        self._chase_state: Dict[str, Dict[str, float]] = {}
        # Player-read shape layer (PLOFA_SHAPE_READ, default ON): per-player
        # press-cycle memory (the gap he left). Created lazily on first use.
        self._shape_read_state = None
        # Own-eyes marking system (PLOFA_MARKING_SYSTEM, default ON auto): per-team
        # claim memory + per-tick target cache. Created lazily on first use.
        self._marking_state: Dict[str, Any] = {}
        self._marking_claims_cache: Dict[str, Dict[str, Any]] = {}
        self._marking_resolve_seq: Dict[str, int] = {}
        self._marking_tick_cache: Dict[str, Dict[str, Tuple[float, float, Any]]] = {}
        self._marking_last_defend_seq: Dict[str, int] = {}
        self._marking_seq: int = -1
        self._minute_start_snapshot: Dict[str, Tuple[float, float]] = {}
        self._top_speed_cache: Dict[str, float] = {}
        self._minute_start_clock: float = 0.0
        # Ball velocity tracking for anticipation lead-time (2026-10-27):
        # updated per tick in the off-ball loops, consumed by
        # ``_offball_move_player`` to predict where the ball WILL be.
        self._prev_ball_x: float = 52.5
        self._prev_ball_y: float = 34.0
        self._ball_vx: float = 0.0
        self._ball_vy: float = 0.0
        # Team-press engagement cache: {(team, tick_key) -> g} so the shared
        # controller's forward pass runs once per team per off-ball tick.
        self._team_press_g_cache: Dict[Tuple[str, float], float] = {}
        self._offball_press_cache: Dict[Tuple[str, float, float, float],
                                        Optional[float]] = {}
        # Team-wide per-TICK decisions taken once per team and then read by
        # every player in that team, because they are judgements about the
        # team and resolving them per player would give different answers
        # inside one tick (positions move as the tick integrates).
        self._offball_tick_seq: int = 0
        # Logical-parallel offball cognition layer (flagged): per-player seen/
        # remembered read + simple support intent, updated on offball ticks.
        self._offball_intents: Dict[str, Dict[str, Any]] = {}
        self._offball_cognition_seq: int = -1
        self._rest_defence_seq: int = -1
        self._rest_defence_cache: Dict[str, Optional[str]] = {}
        # The striker-press assignment is also per-TICK per-team: the two CBs
        # must read the same marker/cover split, and a per-player recompute
        # (positions move inside a tick) can hand both of them the marker's
        # socket and leave the cover unstaffed.
        self._striker_press_seq: int = -1
        self._striker_press_cache: Dict[str, Dict[str, Tuple[float, float]]] = {}
        # Striker runs are cached per (minute, ball zone), not per tick: at
        # 10 Hz the run mode would flicker, and once per minute the striker
        # could not answer a change of situation. The key carries no RNG.
        self._striker_run_cache: Dict[Tuple[str, int, int],
                                      Dict[str, Tuple[float, float, float]]] = {}
        # Possession-ladder targets are resolved once per tick per team (the
        # assignment has hysteresis state, so it must not run per player).
        self._ladder_cache: Dict[Tuple[str, int], Dict[str, Tuple[float, float, float]]] = {}
        # Possession line depths (BACK/MID/FRONT mean attack-frame x) are also
        # per-TICK per-team: they are a judgement about the team's shape, and
        # positions move inside a tick as the roster loop integrates.
        self._line_seq: int = -1
        self._line_cache: Dict[str, Dict[str, float]] = {}

        # Virtual GPS recorder -- a 10 Hz per-tick position log that the
        # off-ball integrator feeds for verification/visualisation. Disabled
        # by default (zero overhead); turn on via enable_virtual_gps().
        self.gps: Optional[VirtualGPS] = None

    def enable_virtual_gps(self, tick_s: float = 0.1) -> VirtualGPS:
        """Enable the per-tick GPS recorder and return it. If already enabled
        returns the existing recorder. Must be called before simulate()."""
        if self.gps is None:
            self.gps = VirtualGPS(tick_s=tick_s)
        return self.gps

    def _update_block_shapes(self, minute: int):
        """
        Checkpoint 29 -- refresh both teams' defensive BlockShapes from their
        live spatial states. Called every minute before sequences run so pass
        selection can navigate around or through the opponent block.
        Home defends x=0 (deep = low x -> attacks_right=False),
        away defends x=105 (deep = high x -> attacks_right=True).
        """
        for team, attacks_right, attr in (
            (self.config.home_team, False, "home_block"),
            (self.config.away_team, True, "away_block"),
        ):
            names = [n for n in self.position_engine.team_rosters.get(team, [])
                     if n in self.position_engine.states]
            positions = {n: self.position_engine.get_position(n) for n in names}
            pos_map = {n: self.position_engine.states[n].position for n in names}
            shape = BlockDetector.detect(
                positions, pos_map, attacks_right=attacks_right, minute=minute
            )
            setattr(self.state, attr, shape)

    def _avg_stamina(self, team_name: str) -> float:
        """Mean current stamina of a team's active XI (100.0 when no sub
        controller is wired). Drives the fatigue factor in the tactical
        shape layer, identical to the per-sequence closure used in
        _simulate_minute()."""
        if not self.sub_controller:
            return 100.0
        players = self.active_players.get(team_name, [])
        staminas = [
            self.sub_controller.stamina[p.name].current_stamina
            for p in players
            if getattr(p, "name", "") in self.sub_controller.stamina
        ]
        return sum(staminas) / len(staminas) if staminas else 100.0

    def _rest_defence_violator(
        self, team: str, ball_x: Optional[float], has_ball: bool,
    ) -> Optional[str]:
        """Positional-play rest defence, resolved ONCE PER TICK per team.

        Returns the name of the one outfield player to hold behind the ball, or
        None when the invariant already holds. None is the common case: in any
        ordinary shape the centre-backs and pivot are behind the ball, so this
        is a backstop against the whole team being beyond it, not a force that
        reshapes play every tick.

        Suppressed inside a low block, where the anchor substitution upstream
        already puts the entire unit behind the ball and the invariant cannot
        be violated. The block is a shape, and the block wins -- the same
        precedence CK35's pitch-stretch rule gives it.
        """
        if not has_ball:
            return None
        if self._low_block_teams.get(team, False):
            return None
        seq = self._offball_tick_seq
        if seq != self._rest_defence_seq:
            self._rest_defence_seq = seq
            self._rest_defence_cache = {}
        if team not in self._rest_defence_cache:
            self._rest_defence_cache[team] = \
                self.position_engine.rest_defence_violator(
                    team, ball_x, has_ball,
                    self.position_engine.team_attacks_right.get(team, True),
                )
        return self._rest_defence_cache[team]

    def _striker_press_targets(
        self, team: str, ball_x: Optional[float], ball_y: Optional[float],
        has_ball: bool,
    ) -> Dict[str, Tuple[float, float]]:
        """The CB pair's striker assignment, resolved ONCE PER TICK per team.

        Cached rather than recomputed per player for the same reason the rest
        defence violator is: it is a judgement about a PAIR. Positions move
        inside a tick, so a per-player recompute can give the two centre-backs
        different answers and hand the marker's socket to both of them.
        """
        # The own-eyes marking layer (PLOFA_MARKING_SYSTEM) owns per-defender
        # marking when enabled; the scripted CB striker press yields to it.
        try:
            import marking_system as _mk
            if _mk.marking_enabled():
                return {}
        except Exception:
            pass
        seq = self._offball_tick_seq
        if seq != self._striker_press_seq:
            self._striker_press_seq = seq
            self._striker_press_cache = {}
        if team not in self._striker_press_cache:
            perceived_pe = None
            try:
                pe = self.position_engine
                attacks_right = pe.team_attacks_right.get(team, True)
                # Build a perceived scene from one CB's eyes for marking read.
                cbs = [n for n in pe.team_rosters.get(team, []) if getattr(pe.states.get(n), 'position', '') == 'CB']
                obs_name = cbs[0] if cbs else None
                obs_player = next((p for p in self.active_players.get(team, []) if getattr(p, 'name', '') == obs_name), None)
                opp_team = self.config.away_team if team == self.config.home_team else self.config.home_team
                if obs_player is not None and obs_name is not None:
                    from fullback_support import build_player_read as _bpr
                    _r = _bpr(self, team, opp_team, obs_name, 'CB', float(ball_x or 0.0), float(ball_y or 0.0), attacks_right,
                              float(getattr(self.state, 'match_clock_s', 0.0) or 0.0), float(getattr(self.state, 'current_minute', 0.0) or 0.0),
                              players_by_name=None, opp_players=None)
                    if _r is not None:
                        perceived_pe = _r
            except Exception:
                perceived_pe = None
            self._striker_press_cache[team] = \
                self.position_engine.striker_press_target(
                    team, ball_x, ball_y, has_ball,
                    self.position_engine.team_attacks_right.get(team, True),
                    perceived_pe=perceived_pe,
                )
        return self._striker_press_cache[team]

    def _marking_targets(
        self, team: str, cross_team: str, ball_x: float, ball_y: float,
        has_ball: bool,
    ) -> Dict[str, Tuple[float, float, Any]]:
        """Own-eyes marking targets for one team, resolved once per tick.

        Each defender in ``MARKING_ROLES`` reads only what he perceives
        (``marking_system.build_mark_read`` -> own cone + actor memory).  The
        team clearing (``marking_system.resolve_marking``) only ever sees
        attackers present in a defender's own read, so an unseen attacker is
        unmarked.  Claims stay sticky between resolutions; the per-tick
        integrator chases the cached goal-side target.  Returns
        ``{defender_name: (target_x, target_y, MarkClaim)}``.
        """
        try:
            import marking_system as _ms
            if not _ms.marking_enabled():
                return {}
        except Exception:
            return {}
        seq = self._offball_tick_seq
        if seq != self._marking_seq:
            self._marking_seq = seq
            self._marking_tick_cache = {}
        if team in self._marking_tick_cache:
            return self._marking_tick_cache[team]
        result: Dict[str, Tuple[float, float, Any]] = {}
        try:
            state = self._marking_state.get(team)
            if state is None:
                state = _ms.MarkingState()
                self._marking_state[team] = state
            if has_ball:
                # Our team has the ball: no defensive claim survives.
                state.clear()
                self._marking_claims_cache.pop(team, None)
                self._marking_resolve_seq.pop(team, None)
                self._marking_last_defend_seq.pop(team, None)
                self._marking_tick_cache[team] = {}
                return {}
            last_def = self._marking_last_defend_seq.get(team)
            if (last_def is not None
                    and (seq - last_def) > _ms.STATE_RESET_TICKS):
                # A long gap without defending ends the previous phase's
                # hysteresis (e.g. the team was neither on the ball nor
                # evaluated as defending for a while).
                state.clear()
                self._marking_claims_cache.pop(team, None)
                self._marking_resolve_seq.pop(team, None)
            self._marking_last_defend_seq[team] = seq
            claims = self._marking_claims_cache.get(team)
            last_seq = self._marking_resolve_seq.get(team, -10 ** 9)
            _fresh = (claims is None
                      or (seq - last_seq) >= _ms.RESOLVE_EVERY_TICKS)
            pe = self.position_engine
            attacks_right = pe.team_attacks_right.get(team, True)
            own_goal_x = 0.0 if attacks_right else _ms.PITCH_X
            now_s = float(getattr(self.state, "match_clock_s", 0.0) or 0.0)
            players: Dict[str, Any] = {}
            for _ap in self.active_players.get(team, ()):
                _an = getattr(_ap, "name", "")
                if _an:
                    players[_an] = _ap
            opp_players = list(self.active_players.get(cross_team, ()))
            if _fresh:
                try:
                    from shape_read import read_quality as _rq_fn
                except Exception:
                    _rq_fn = None
                def_reads = []
                for _dn in pe.team_rosters.get(team, ()):
                    _ds = pe.states.get(_dn)
                    if _ds is None:
                        continue
                    _dpos = getattr(_ds, "position", "") or ""
                    if _dpos not in _ms.MARKING_ROLES:
                        continue
                    _dr = _ms.build_mark_read(
                        self, team, cross_team, _dn, _dpos,
                        ball_x, ball_y, attacks_right, now_s, now_s / 60.0,
                        players_by_name=players, opp_players=opp_players,
                    )
                    if _dr is None:
                        continue
                    _dp = players.get(_dn) or self._player_named(team, _dn)
                    _rq = 0.6
                    if _rq_fn is not None:
                        try:
                            _rq = float(_rq_fn(_dp, _ds))
                        except Exception:
                            _rq = 0.6
                    def_reads.append(_ms.DefenderRead(
                        name=_dn, position=_dpos, read=_dr, rq=_rq))
                profile = (self.away_profile
                           if team == getattr(self.config, "away_team", None)
                           else self.home_profile)
                scheme = _ms.scheme_for_profile(profile, _ms.marking_mode())
                claims = _ms.resolve_marking(
                    scheme, def_reads, own_goal_x, state=state, now_s=now_s)
                self._marking_claims_cache[team] = claims
                self._marking_resolve_seq[team] = seq
            elif claims:
                # Intermediate tick: WHO marks WHOM is fixed until the next
                # resolution, but WHERE the goal-side spot is gets refreshed
                # from each marker's own fresh read of HIS man (never true
                # coordinates).  If the man has left that read, the previous
                # believed target stands until the next resolution.
                _out_claims: Dict[str, Any] = {}
                for _dn, _cl in claims.items():
                    _cl2 = _cl
                    try:
                        _ds = pe.states.get(_dn)
                        if _ds is not None:
                            _dpos = (getattr(_ds, "position", "")
                                     or getattr(_cl, "defender_pos", ""))
                            _dr = _ms.build_mark_read(
                                self, team, cross_team, _dn, _dpos,
                                ball_x, ball_y, attacks_right, now_s,
                                now_s / 60.0, players_by_name=players,
                                opp_players=opp_players)
                            _entry = None
                            if _dr is not None:
                                _entry = (getattr(_dr, "opps", None)
                                          or {}).get(_cl.attacker)
                            if _entry is not None:
                                _mv = ((getattr(_dr, "opp_vel", None) or {})
                                       .get(_cl.attacker))
                                if _mv is not None:
                                    _mvx, _mvy, _mconf = (
                                        float(_mv[0]), float(_mv[1]),
                                        float(_mv[2]))
                                else:
                                    _mvx = _mvy = _mconf = 0.0
                                _cl2 = _ms.refresh_claim(
                                    _cl, float(_entry[1]), float(_entry[2]),
                                    own_goal_x,
                                    my_x=getattr(_dr, "my_x", None),
                                    my_y=getattr(_dr, "my_y", None),
                                    attacker_vx=_mvx,
                                    attacker_vy=_mvy,
                                    motion_conf=_mconf,
                                )
                                _ms._bump("refreshes")
                            else:
                                _ms._bump("refresh_missed")
                    except Exception:
                        _cl2 = _cl
                    _out_claims[_dn] = _cl2
                claims = _out_claims
            for _dn, _cl in (claims or {}).items():
                result[_dn] = (_cl.target_x, _cl.target_y, _cl)
        except Exception as _mk_exc:
            try:
                import marking_system as _ms2
                _ms2._MARK_PROBE["errors"] = \
                    _ms2._MARK_PROBE.get("errors", 0) + 1
                _ms2._MARK_PROBE["last_error"] = repr(_mk_exc)
            except Exception:
                pass
            result = {}
        self._marking_tick_cache[team] = result
        return result

    def _striker_runs(
        self, team: str, ball_x: Optional[float], ball_y: Optional[float],
        has_ball: bool,
    ) -> Dict[str, Tuple[float, float, float]]:
        """Striker run targets, decided per (minute, ball zone) per team.

        The cadence is the load-bearing part, and it is a trade-off between two
        failures. Per tick, the run mode flickers ten times a second and the
        decision is noise. Once per minute, the striker commits for a whole
        minute and cannot answer a change of situation - he would still be
        running in behind after the ball turned over at his feet.

        Keying on the ball's zone as well as the minute splits the difference:
        the decision re-rolls when the ball has moved a quarter of the pitch,
        which is a coarse proxy for "the situation materially changed", and is
        free because the run layer draws no global RNG (see
        ``PositionEngine._deterministic_rng``).

        In-possession only: out of possession decide_run declines anyway, but
        the guard is here so a stale cache can never steer a striker while his
        team is defending.
        """
        if not has_ball or ball_x is None:
            return {}
        attacks_right = self.position_engine.team_attacks_right.get(team, True)
        minute = self.state.minute
        nx = ball_x if attacks_right else 105.0 - ball_x
        zone = int(max(0.0, min(104.9, nx)) // 15.0)     # 7 buckets, own goal first
        key = (team, minute, zone)
        if key not in self._striker_run_cache:
            # The opponent's BlockShape, for the CM's orbit channels. The
            # shapes are refreshed once a minute by _update_block_shapes and
            # read here, not recomputed, so the CM orbits the block it can
            # actually see rather than one rebuilt per tick.
            opp_block = None
            if team == self.config.home_team:
                opp_block = self.state.away_block
            elif team == self.config.away_team:
                opp_block = self.state.home_block
            merged = dict(self.position_engine.striker_run_targets(
                team, ball_x, ball_y, has_ball, attacks_right,
                self._avg_stamina(team), key,
            ))
            merged.update(self.position_engine.offball_run_targets(
                team, ball_x, ball_y, has_ball, attacks_right,
                opp_block, minute,
                now_s=float(getattr(self.state, "match_clock_s", 0.0) or 0.0),
            ))
            # Record the DECISION here, on the cache miss, which is exactly
            # once per real decision rather than once per 10 Hz tick. The
            # positional effect is applied by the caller; this is the intent,
            # and the two are only comparable because they are counted apart.
            for _name, _entry in merged.items():
                if len(_entry) == 4:
                    _st = self.position_engine.states.get(_name)
                    # The target and the player's CURRENT position go in with
                    # the mode: a decision that does not ask him to go
                    # anywhere is a positioning, not a run, and the recorder
                    # needs the geometry to tell those apart (see
                    # IntendedRunRecorder.MOVE_MIN_M).
                    self.intended_runs.record(
                        _name, getattr(_st, "position", ""), _entry[3],
                        _entry[1], _entry[2],
                        getattr(_st, "current_x", None),
                        getattr(_st, "current_y", None))
            self._striker_run_cache[key] = merged
        return self._striker_run_cache[key]

    def _ladder_offside_nx(self, team: str, attacks_right: bool) -> Optional[float]:
        """The offside line in this team's ATTACKING frame, or None.

        Second-last opponent (keeper included) measured from the attacking
        team's own goal line, so the pure band logic never has to know which
        way either side plays.
        """
        other = next((t for t in self.position_engine.team_rosters
                      if t != team), None)
        if other is None:
            return None
        xs: List[float] = []
        for n in self.position_engine.team_rosters.get(other, []):
            st = self.position_engine.states.get(n)
            if st is None:
                continue
            xs.append(st.current_x if attacks_right
                      else _position_engine.PITCH_X - st.current_x)
        if len(xs) < 2:
            return None
        xs.sort(reverse=True)
        return xs[1]

    def _possession_ladder_targets(
        self, team: str, ball_x: float, ball_y: float,
    ) -> Dict[str, Tuple[float, float, float]]:
        """Per-tick cached ``{name: (blend, tx, ty)}`` from the ladder.

        Keyed on (team, ``_offball_tick_seq``): the assignment carries
        hysteresis state, so a per-player call at 10 Hz would advance it ten
        times per tick.  ``match_clock_s`` is NOT a tick identity here --
        ``_offball_run_ticks`` advances it outside its loop, so it is
        constant for the whole live window and would freeze every target at
        the window's first ball position while the carrier walks across it.
        """
        if not _position_engine.POSSESSION_LADDER:
            return {}
        tick = self._offball_tick_seq
        key = (team, tick)
        cached = self._ladder_cache.get(key)
        if cached is not None:
            return cached
        if len(self._ladder_cache) > 128:
            self._ladder_cache.clear()
        attacks_right = self.position_engine.team_attacks_right.get(team, True)
        out = self.position_engine.possession_ladder(
            team, ball_x, ball_y, attacks_right,
            offside_nx=self._ladder_offside_nx(team, attacks_right))
        self._ladder_cache[key] = out
        return out

    def _line_means(self, team: str, exclude=None) -> Dict[str, float]:
        """``{line: mean attack-frame x}`` for BACK/MID/FRONT, once per tick.

        Resolved per tick per team for the same reason rest defence is: the
        roster loop integrates players one at a time, so a per-player recompute
        would give the members of one line different answers about where their
        line is.  Returns ``{}`` when the line discipline is disarmed.

        ``exclude`` names the men with a live run target.  A runner has
        deliberately left the line (an overlapping fullback, a striker in
        behind), so he is not part of its depth - counting him would drag the
        whole line upfield toward his run.  The set must be constant for the
        tick, which it is: the run layer is resolved per team, not per player.
        """
        if not _position_engine.LINE_DISCIPLINE:
            return {}
        seq = self._offball_tick_seq
        if seq != self._line_seq:
            self._line_seq = seq
            self._line_cache = {}
        cached = self._line_cache.get(team)
        if cached is not None:
            return cached
        pe = self.position_engine
        attacks_right = pe.team_attacks_right.get(team, True)
        skip = exclude or ()
        acc: Dict[str, List[float]] = {}
        for n in pe.team_rosters.get(team, []):
            if n in skip:
                continue
            st = pe.states.get(n)
            if st is None or st.position == "GK":
                continue
            group = _position_engine.line_group_of(st.position)
            if group is None:
                continue
            ax = st.current_x if attacks_right else _position_engine.PITCH_X - st.current_x
            acc.setdefault(group, []).append(ax)
        out = {g: sum(v) / len(v) for g, v in acc.items() if v}
        self._line_cache[team] = out
        return out

    def _sp_routine(self, team_name: str, situation: SituationType,
                    minute: int, players: list, fk_context=None):
        """Feature #3 -- the committing-side's set-piece routine for a dead
        ball. Emergent from manager identity + squad aerial profile + score.
        Corner/crossed dead balls pick a corner routine; direct-range free
        kicks pick a free-kick scheme. Penalties and out-of-range kicks are
        None (engine default behaviour)."""
        from set_piece_routines import (
            aerial_presence, corner_routine_for, freekick_routine_for,
        )
        if situation == SituationType.PENALTY or not players:
            return None
        profile = self.home_profile if team_name == self.config.home_team \
            else self.away_profile
        style = getattr(profile, "style", None)
        style_name = style.value if style is not None else ""
        state = self.state
        gd = state.goal_difference if team_name == self.config.home_team \
            else -state.goal_difference
        chasing = gd <= -2 and state.minute >= 60
        protecting = gd >= 1 and state.minute >= 70
        if situation in (SituationType.CORNER, SituationType.CROSSED_FREEKICK):
            aerial = aerial_presence(players)
            return corner_routine_for(
                style_name, state, team_name, self.config.home_team, minute,
                aerial_score=aerial, chasing=chasing, protecting=protecting,
            )
        if situation == SituationType.DIRECT_FREEKICK:
            if fk_context is not None and fk_context[0] is not None:
                fk_x = max(2.0, min(103.0, fk_context[0]))
            else:
                fk_x = max(2.0, min(103.0, state.last_ball_x))
            attacks_right = (team_name == self.config.home_team)
            direct_range = fk_x > 78 if attacks_right else fk_x < 27
            taker_quality = 0.5
            from event_chain import SetPieceChain
            taker = SetPieceChain._pick_sp_taker(
                players, situation="freekick",
                freekick_type=("direct" if direct_range else "crossed"))
            if taker is not None:
                taker_quality = getattr(
                    getattr(taker.dna, "technical", None), "free_kick", 50.0) / 100.0
            return freekick_routine_for(
                style_name, state, team_name, self.config.home_team, minute,
                direct_range=direct_range, taker_free_kick=taker_quality,
                chasing=chasing, protecting=protecting,
            )
        return None

    def set_squad(self, team_name: str, starters: list, substitutes: list = None):
        """Register a squad for the match."""
        if len(starters) != 11:
            raise ValueError(
                f"Team '{team_name}' must have exactly 11 starters, "
                f"got {len(starters)}."
            )
        self.squads[team_name] = {
            'starters': starters,
            'substitutes': substitutes or [],
        }
        self.active_players[team_name] = list(starters)

        # Give every starter a home position + live spatial state,
        # anchored to this team's actual tactical profile.
        profile = self.home_profile if team_name == self.config.home_team else self.away_profile
        attacks_right = (team_name == self.config.home_team)
        self.position_engine.initialize_team(team_name, starters, profile, attacks_right=attacks_right)

        # Every player gets a MIND, so the episodic memory has somewhere to
        # live in EVERY runner (2026-10-22).  The provisioned mind is
        # UNENGAGED: it accumulates memory but it does NOT change the
        # decision path, so the shipped brains behave exactly as before.
        # The production runner registers its own ENGAGED minds before the
        # engine exists, and those are returned untouched.
        try:
            from memory_features import provision_minds

            provision_minds([p.name for p in starters if getattr(p, "name", None)])
        except Exception:
            pass

    def set_stamina_controller(self, controller):
        """
        Wire in a SubstitutionController from squad_manager.py.
        Call this after set_squad() for both teams.
        All starters are registered with their starting stamina.
        """
        self.sub_controller = controller
        if hasattr(controller, "set_weather") and getattr(self.state, "weather_enabled", False):
            controller.set_weather(self.weather_condition)
        # Register all starters
        for team, players in self.active_players.items():
            for p in players:
                starting = 100.0
                if hasattr(p, 'dna') and hasattr(p.dna, '_starting_stamina'):
                    starting = p.dna._starting_stamina
                controller.register_player(p, starting_stamina=starting)

    def set_managers(self, home_manager=None, away_manager=None):
        """Wire in a manager for the bias / brain layer.

        Phase 0-5 behaviour: ``ManagerProfile`` objects (duck-typing
        ``stubbornness()``, ``risk_tolerance``, ``chase_shift()``,
        ``protect_shift()``, ``man_management``).

        Phase 6 behaviour: real ``Manager`` objects (brain + mind +
        memory).  When ``USE_MANAGER_BRAIN`` is True the engine delegates
        to ``Manager.decide`` / ``on_event`` / ``end_of_match`` instead of
        the static TacticalAI posture thresholds.
        """
        self.home_manager = home_manager
        self.away_manager = away_manager

    def _credit_possession(
        self,
        team: str,
        seconds: float,
        player_map: Optional[Dict[str, float]] = None,
    ) -> None:
        """Accumulate measured possession time (seconds) for a team/players.

        Called after each possession sequence resolves. `seconds` is the
        episode's continuous 0.1 s clock elapsed during that team's spell on
        the ball -- a real measure, not the probabilistic split used to decide
        who gets the next sequence.
        """
        if not seconds or seconds <= 0:
            return
        if team == self.config.home_team:
            self.state.home_possession_s += seconds
        else:
            self.state.away_possession_s += seconds
        if player_map:
            by_player = self.state.possession_time_by_player
            for name, secs in player_map.items():
                by_player[name] = by_player.get(name, 0.0) + secs

    def _arm_possession_winner(self, winner: str, result) -> None:
        """Causal possession carry (Checkpoint).

        A clean open-play turnover hands the ball to the recovering team for
        the NEXT sequence. Restart-bound losses don't arm a carry -- the ball
        is dead, and the restart obligation consumed at the top of the next
        sequence (corner / penalty / goal kick / throw-in / offside free
        kick) redirects possession instead.
        """
        if getattr(result, "corner_won", False):
            return
        if getattr(result, "restart_required", False):
            return
        if getattr(result, "offside_detected", False):
            return
        self.state.possession_winner = winner

    def _resolve_sequence_attacker(
        self, home_poss: float, home_team: str, away_team: str,
    ) -> Tuple[str, str]:
        """Decide who attacks the next open-play sequence.

        Causal possession carry first: a team that just WON the ball in open
        play is OWED the sequence (~POSSESSION_CARRY_PROB), and the carry is
        single-shot -- consumed and cleared here. Otherwise fall back to the
        possession-target weighted flip (home_poss is the home share, 0-1).

        Returns (attacking_team, defending_team).
        """
        winner_carried = False
        if self.state.possession_winner:
            if random.random() < self.POSSESSION_CARRY_PROB:
                attacker = self.state.possession_winner
                winner_carried = True
            self.state.possession_winner = ""  # single-shot rights
        if not winner_carried:
            attacker = home_team if random.random() < home_poss else away_team
        defender = away_team if attacker == home_team else home_team
        return attacker, defender

    def _append_ball_point(self, t: float, x: float, y: float,
                           kind: str, team: str = "") -> None:
        """Append one global ball-path sample WITHOUT going back in time.

        Three writers used raw / re-derived clocks. The fetch bridge
        (`_absorb_ball_path`) already clamps against `_last_path_t`, but the
        dead-time `rest` samples (:4286), the loose-ball scramble (:4335) and
        the post-goal walk back to the centre spot (:7339 -- which subtracts
        celebration time on purpose) did not. Measured on calibration seeds
        1-6 with BOTH 2026-11-23 fixes disabled, so this inversion predates
        those fixes; the changed RNG stream only moved which seed showed it.

        Clamping the timestamp, not dropping the sample, keeps the replay
        continuous: a late writer is pushed just past the previous sample
        instead of being discarded.
        """
        last = getattr(self, "_last_path_t", None)
        if last is not None:
            t = max(float(t), float(last) + 0.001)
        self.state.match_ball_path.append({
            "t": round(float(t), 3),
            "x": round(float(x), 2), "y": round(float(y), 2),
            "kind": kind, "team": team or "",
        })
        self._last_path_t = float(t)

    def _synthesize_ball_path(self, events, start_x: float, start_y: float):
        """Build a continuous, time-ordered ball path for a chain that did NOT
        emit its own ``ball_path`` (every chain except PossessionChain today).

        Driven purely off the chain's REAL event coordinates (each event
        already carries the true ball location / end position from the
        simulation), interpolated at the shared 0.1 s clock used by
        PossessionEpisode. This is what makes the unified timeline continuous
        WITHIN every action and ACROSS actions: ball-moving events (passes,
        carries, shots, clearances, crosses) trace a smooth segment from the
        carried ball position to their destination, while contests (press /
        tackle / foul) anchor a marker at the live ball position instead of
        teleporting it to a default coordinate.

        Returns ``(points, duration_s)`` where ``points`` is a list of
        ``{"t","x","y","kind"}`` dicts with ``t`` local to this action (0-based).
        """
        if not events:
            return [], 0.0

        # Event families that actually move the ball.
        _MOVE = {
            "PASS", "PROGRESSIVE_PASS", "SWITCH_OF_PLAY", "THROUGH_BALL",
            "CROSS_ATTEMPT", "CROSS_SUCCESS", "FREEKICK_CROSS", "CORNER_TAKEN",
            "CARRY", "DRIBBLE_ATTEMPT", "DRIBBLE_SUCCESS", "DRIBBLE_FAIL",
            "CLEARANCE", "BLOCK",
            "SHOT_ON_TARGET", "SHOT_OFF_TARGET", "SHOT_BLOCKED", "GOAL",
            "OWN_GOAL", "PENALTY_SCORED", "PENALTY_MISSED", "HIT_WOODWORK",
            "BALL_RECEIPT",
        }
        # Restarts re-spot the ball (no connecting segment from the previous
        # action -- the ball is physically placed at the restart coordinate).
        _RESTART = {
            "KICKOFF", "GOAL_KICK", "THROW_IN", "CORNER_TAKEN",
            "CORNER_WON", "FREEKICK_WON",
        }
        _SHOT = {
            "SHOT_ON_TARGET", "SHOT_OFF_TARGET", "SHOT_BLOCKED", "GOAL",
            "OWN_GOAL", "PENALTY_SCORED", "PENALTY_MISSED", "HIT_WOODWORK",
        }

        _PASS_SPEED = 14.0
        _CROSS_SPEED = 16.0
        _CARRY_SPEED = 5.5
        _CLEAR_SPEED = 18.0
        _SHOT_SPEED = 24.0
        _TICK = 0.1

        def _speed(name: str) -> float:
            if name in _SHOT:
                return _SHOT_SPEED
            if "CROSS" in name or name == "CORNER_TAKEN":
                return _CROSS_SPEED
            if "CARRY" in name or "DRIBBLE" in name:
                return _CARRY_SPEED
            if name in ("CLEARANCE", "BLOCK"):
                return _CLEAR_SPEED
            return _PASS_SPEED

        points: List[Dict[str, Any]] = []
        t = 0.0
        cx, cy = float(start_x), float(start_y)
        first = True

        for ev in events:
            name = getattr(getattr(ev, "event_type", None), "name", "")
            ex = getattr(ev, "end_x", None)
            ey = getattr(ev, "end_y", None)
            lx = getattr(ev, "location_x", None)
            ly = getattr(ev, "location_y", None)

            if name in _MOVE:
                # Real event geometry: a ball-moving event travels FROM its
                # own location (passer/carrier/shooter) TO its end coords
                # (receiver/box). We draw origin->destination, NOT
                # carried->destination -- otherwise a pass whose origin is far
                # from the previous chain's end would draw a spurious
                # cross-pitch segment. Falls back to the carried position when
                # the event carries no usable coordinates.
                slx, sly = (float(lx), float(ly)) if (lx is not None and ly is not None) else (None, None)
                sex, sey = (float(ex), float(ey)) if (ex is not None and ey is not None) else (None, None)

                if slx is not None:
                    start = (slx, sly)
                else:
                    start = (cx, cy)
                if sex is not None:
                    target = (sex, sey)
                elif slx is not None:
                    target = (slx, sly)
                else:
                    target = (cx, cy)

                # Shots travel to the goal plane from the shooter's feet.
                if name in _SHOT:
                    goal_x = 105.0 if getattr(ev, "team", None) == self.config.home_team else 0.0
                    target = (float(goal_x), (sly if sly is not None else 34.0))

                # A restart (e.g. kickoff) re-spots the ball: begin here with
                # no connecting segment from the previous action.
                if first and name in _RESTART:
                    cx, cy = start
                    points.append({"t": round(t, 3), "x": round(cx, 2),
                                   "y": round(cy, 2), "kind": "restart"})
                    first = False
                    continue

                # Ball continuity within a chain: per-event coordinates come
                # from player positions that can drift a few metres from the
                # live ball -- bridge the drift with a short carry so the ball
                # travels to its next passer rather than jumping on the log.
                carry_gap = math.hypot(start[0] - cx, start[1] - cy)
                if carry_gap > 1.5:
                    csteps = max(1, int(math.ceil(carry_gap / (_CARRY_SPEED * _TICK))))
                    for i in range(1, csteps + 1):
                        f = i / csteps
                        t += _TICK
                        points.append({"t": round(t, 3),
                                       "x": round(cx + (start[0] - cx) * f, 2),
                                       "y": round(cy + (start[1] - cy) * f, 2),
                                       "kind": "carry"})
                    cx, cy = start

                dist = math.hypot(target[0] - start[0], target[1] - start[1])
                spd = _speed(name)
                if dist <= 1e-6:
                    points.append({"t": round(t, 3), "x": round(start[0], 2),
                                   "y": round(start[1], 2), "kind": "static"})
                else:
                    steps = max(1, int(math.ceil(dist / (spd * _TICK))))
                    for i in range(1, steps + 1):
                        t += _TICK
                        f = i / steps
                        bx = start[0] + (target[0] - start[0]) * f
                        by = start[1] + (target[1] - start[1]) * f
                        points.append({"t": round(t, 3), "x": round(bx, 2),
                                       "y": round(by, 2), "kind": "move"})
                    cx, cy = target
            else:
                # Non-ball-moving event (press / tackle / foul / card / sub):
                # anchor a marker at the live ball position; it does not move
                # the ball, so no spurious jump to a default coordinate.
                if first and name in _RESTART:
                    if lx is not None and ly is not None:
                        cx, cy = float(lx), float(ly)
                    points.append({"t": round(t, 3), "x": round(cx, 2),
                                   "y": round(cy, 2), "kind": "restart"})
                    first = False
                    continue
                points.append({"t": round(t, 3), "x": round(cx, 2),
                               "y": round(cy, 2), "kind": "event"})
                t += _TICK

            first = False

        return points, round(t, 3)

    def _absorb_motion(self, chain_result) -> None:
        """Fold a chain's per-tick ``ball_path`` onto the SINGLE global match
        clock (Checkpoint -- #1). Every possession/attack/defensive/set-piece
        chain emits its own continuously-timed ball_path; here we offset it by
        the running match clock and append to ``state.match_ball_path``, then
        advance the clock by the chain's measured (or synthesized) duration.
        The result is one monotonic, time-ordered ball trajectory for the whole
        match -- the "broadcast replay" spine -- even though the macro loop is
        still event/sequence-driven between chains.

        Chains that don't yet export a ``ball_path`` (shots, defensive actions,
        transitions, set pieces, fouls) are synthesized from their real event
        coordinates so the unified timeline stays continuous across ALL actions,
        not just possession spells.
        """
        bp = getattr(chain_result, "ball_path", None)
        dur = getattr(chain_result, "sequence_duration_s", 0.0) or 0.0

        # Fill the gap for chains that don't measure their own motion yet.
        if not bp:
            synth, synth_dur = self._synthesize_ball_path(
                getattr(chain_result, "events", []),
                self._last_path_x, self._last_path_y,
            )
            if synth:
                bp = synth
                # Only supply a duration if the chain did not measure
                # one. A set-piece chain that opened a jostling window
                # has stated its own elapsed time; overwriting it with
                # the synthesized travel time would silently shorten
                # the window and teleport the players again.
                if not dur:
                    dur = synth_dur

        team = None
        for ev in getattr(chain_result, "events", []):
            if getattr(ev, "team", None):
                team = ev.team
                break
        if team is None:
            team = self.state.possession_team

        prepend = 0.0
        track = None
        if bp:
            base = self.state.match_clock_s
            # Fix 9: remember where this chain starts writing into the unified
            # ball path, so its own absolute (t, x, y, kind) samples can be
            # handed to the off-ball integrator. Without this the integrator
            # read the ball at the chain's END coordinate for every tick of the
            # window, which is why a carry was logged as the ball travelling
            # 15 m alone while the carrier jogged to a stale target 8-10 m
            # behind it.
            _path_i0 = len(self.state.match_ball_path)
            # Continuity bridge -- applied to EVERY consecutive gap in this
            # chain's ball path (the seam from the last chain's end AND any
            # internal jumps where a discrete action re-spots the ball): if
            # the ball would teleport farther than the fetch trigger, log it
            # physically travelling at ball-roll pace as a 'fetch' transition
            # so the unified timeline is a fluid replay, never a list of
            # disjoint possessions. Clock stays monotonic (float rounding is
            # clamped against the running cursor), and the persistent ball
            # state is synced to where the path actually ends.
            cursor = max(base, self._last_path_t)
            cvx, cvy = self._last_path_x, self._last_path_y
            for p in bp:
                x = float(p.get("x", 0.0))
                y = float(p.get("y", 0.0))
                tt = base + float(p.get("t", 0.0))
                gap = math.hypot(x - cvx, y - cvy)
                if gap > self._FETCH_TRIGGER:
                    seg_dt = gap / self._FETCH_SPEED
                    steps = max(1, int(math.ceil(gap / (self._FETCH_SPEED * self._FETCH_TICK))))
                    end_t = max(cursor + seg_dt, tt)
                    for i in range(1, steps + 1):
                        f = i / steps
                        b_t = cursor + (end_t - cursor) * f
                        self.state.match_ball_path.append({
                            "t": round(b_t, 3),
                            "x": round(cvx + (x - cvx) * f, 2),
                            "y": round(cvy + (y - cvy) * f, 2),
                            "kind": "fetch",
                            "team": team,
                        })
                    cursor = end_t
                cvx, cvy = x, y
                if tt > cursor:
                    cursor = tt
                self.state.match_ball_path.append({
                    "t": round(cursor, 3),
                    "x": x,
                    "y": y,
                    "kind": p.get("kind", "move"),
                    "team": team,
                })
            # Carry the true last ball position forward for the next action so
            # its segment starts exactly where this one ended (cross-action
            # continuity), and keep the persistent ball state in agreement.
            _last = bp[-1]
            self._last_path_x = float(_last.get("x", self._last_path_x))
            self._last_path_y = float(_last.get("y", self._last_path_y))
            self._last_path_t = cursor
            self.state.last_ball_x = self._last_path_x
            self.state.last_ball_y = self._last_path_y
            # Ball velocity for anticipation lead-time (2026-10-27): computed
            # from the net displacement across this episode.  During the
            # subsequent off-ball ticks, ``_offball_move_player`` reads this
            # to predict where the ball WILL be, so a high-anticipation
            # player shifts his shape toward the future ball position.
            _ball_dx = self.state.last_ball_x - self._prev_ball_x
            _ball_dy = self.state.last_ball_y - self._prev_ball_y
            _ep_dur = max(0.01, dur)
            self._ball_vx = _ball_dx / _ep_dur
            self._ball_vy = _ball_dy / _ep_dur
            self._prev_ball_x = self.state.last_ball_x
            self._prev_ball_y = self.state.last_ball_y
            # The global clock must absorb the bridging time actually consumed
            # (fetch segments push the tail beyond the chain's own duration).
            prepend = max(0.0, cursor - (base + float(bp[-1].get("t", 0.0))))
            # Fix 9: the samples this chain just appended ARE the true ball
            # position over the live window. Hand them to the integrator so
            # every tick sees where the ball actually is (and so a dribble can
            # have its carrier put on it).
            track = [(float(e["t"]), float(e["x"]), float(e["y"]),
                      e.get("kind", "move"))
                     for e in self.state.match_ball_path[_path_i0:]]

        if dur <= 0:
            # Final fallback: chains whose events carry no usable coordinates
            # still advance the clock monotonically by event volume.
            dur = max(0.0, len(getattr(chain_result, "events", [])) * 1.1)
        # THE DECISION TIME (2026-10-21).  The window above is the BALL's
        # motion -- the flight and the carry -- and it does not contain the
        # time the ball's carrier spends between receiving the ball and
        # playing it.  Real football's possession is flight + control +
        # decision + execution, and without the decision the exported
        # timeline read as "26 actions in 7 seconds, then 50 seconds of
        # nothing" (measured: 0.449 s per event inside a chain, a 46 s gap
        # between possessions, and only 24.7% of the match live, against a
        # real Premier League's ~60%).
        #
        # THE CLOCK FIXES ITSELF: the dead-time phase is
        # `60.0 - (the clock's elapsed time in this minute)`, so the chains
        # eating football-real time leaves proportionally less dead time --
        # the match still totals 90 minutes plus the added time, and the
        # silences become 10-20 second ones.
        #
        # The off-ball contests (the press, the duel) are NOT added: they
        # happen ALONGSIDE an on-ball action, which is what real football
        # does and why they do not extend the possession.
        dur += match_timeline.chain_decision_seconds(
            getattr(chain_result, "events", []) or [])
        self.state.match_clock_s += dur + prepend
        # Keep off-ball players jogging through this episode's live window so
        # their distance/sprints are physically measured during play too (not
        # just dead time). The global clock was already advanced by `dur`.
        #
        # Fix 9: the window handed to the integrator must be the SAME time the
        # clock just advanced, or the continuity bridge (`prepend`, the ball
        # rolling to the next restart spot) spends match seconds in which NO
        # body is integrated and NO tick is recorded. That produced the
        # literal "ball keeps playing with nobody on the pitch" window: 33 m
        # of ball travel across 88:14-88:30 with the nearest body 24-31 m away
        # and not one player sample written.
        self._offball_run(dur + prepend,
                          self.state.possession_team == self.config.home_team,
                          track=track,
                          already_integrated=self.position_engine
                          .take_synchronous_moves())

    # ── CONTINUOUS OFF-BALL INTEGRATOR (single 10 Hz clock) ──────────
    # Chasing (defending, ball within _CHASE_TRIGGER): instead of a constant
    # 80%-of-top-speed run that lasts forever, the player ACCELERATES into a
    # genuine burst (real top-end effort) that must let off after a few
    # seconds. This restores realistic top speeds (30+ km/h for athletes),
    # produces real sprint segments (>=7 m/s sustained) so CBs/CMs register
    # sprints, and stops endless high-speed running inflating distance for
    # wide/pressing roles.
    _CHASE_TRIGGER = 12.5    # ball within this distance (m) while defending
    _CHASE_RAMP = 0.55       # burst build factor per second of chase
    _CHASE_LETOFF = 6.0      # burst decay factor per second once spent
    _CHASE_BURST_T = 2.7     # max seconds a burst is fully sustained
    _CHASE_RESUSTAIN = 6.0    # ball this close -> re-trigger a fresh burst
    _CHASE_EFFORT = 1.0       # burst peak: full top speed (realistic max sprint)

    # Ball-path fluidity: a chain whose ball starts farther than this from
    # where the last one ended (a restart re-spot, a set-piece placement) is
    # bridged by a 'fetch' segment -- the ball physically travels back into
    # play at a ball-boy/roll-up pace instead of teleporting on the match log.
    _FETCH_TRIGGER = 8.0
    _FETCH_SPEED = 4.0
    _FETCH_TICK = 0.1

    # Probability a NEW press actually converts into a flat-out burst. Real
    # pressing is selective: central defenders/mids recover hard at high rate,
    # but wide forwards contain and pick their moments (~half), so they don't
    # fly in at every trigger and rack up real-world-unrealistic HSR volume.
    _PRESS_PROB = {
        "CB": 0.80, "DC": 0.80, "LCB": 0.80, "RCB": 0.80, "DMC": 0.75,
        "CDM": 0.75, "FB": 0.75, "LB": 0.75, "RB": 0.75, "CM": 0.75,
        "CAM": 0.60, "LM": 0.55, "RM": 0.55, "LW": 0.45, "RW": 0.45,
        "WF": 0.45, "ST": 0.50, "CF": 0.50, "SS": 0.55,
    }

    # Base sustained jog speed (m/s) by outfield role, used so off-ball
    # players cover realistic ground instead of idling at their shape target.
    #
    # ── THE CENTRE-BACK ROW WAS AN OUTLIER, NOT A CALIBRATION (2026-10-20) ──
    # Every other outfield role sat at 1.75-2.0; the CB pair sat at 1.5, i.e.
    # inside the WALKING band (Di Salvo: walk 0.5-2.0, jog 2.0-4.2) and below
    # every other outfielder in the table. Measured on a real match
    # (`_diag_cb_pace.py`, seed 777), that produced the lowest outfield
    # distance in the engine, 8.41 km, and the deficit was almost entirely
    # pace-while-moving: the branch SHAPE is identical to a full-back's
    # (to_target / block_recover / block_shuffle / orbit, same shares), only
    # every branch slower (to_target 1.13 m/s vs LB 1.47, orbit 1.04 vs 1.32).
    #
    # THE BENCHMARK THIS WAS FITTED TO WAS WRONG. `AGENTS.md` carried
    # "real CB 10.5-11.0 km" from memory; the published figures are lower.
    # CIES Football Observatory Monthly Report n°68 (Oct 2021), 7,855 matches
    # across 31 leagues, SkillCorner tracking, 5 position modalities:
    #   centre backs    9.2 km per match  (the LEAST of any position)
    #   midfielders    10.6 km per match  (the most)
    #   wingers cover the most high-intensity (932 m) and sprinting (211 m);
    #   centre backs the least in both.
    # So the real deficit was ~0.8 km, not ~2.3 km, and correcting it is a
    # small role-table edit rather than a new mechanism. This is the same
    # lesson as *SHAPE ANCHOR*'s full-back band: check the benchmark's source
    # and its aggregation before fitting anything to it.
    #
    # 1.9 is the FULL-BACK value, deliberately: a centre-back's target moves
    # less ground per minute than a full-back's (his formation post is deeper
    # and `COMPACTION` only shifts it 14% of the ball's travel), so equal pace
    # still lands him ~0.3 km BELOW a full-back's total, which is the real
    # ordering (CB 9.2 < FB ~10.3). The role ordering is preserved: this row
    # is still the slowest defender's destination in the chain, it is simply
    # no longer a walk. Measured after the change: 8.41 -> ~9.2 km
    # (`_diag_cb_pace.py`), inside the CIES figure.
    _JOG_SPEED = {
        # `DMC` is NOT emitted anywhere in the repo (grep: these two tables in
        # this file are its only occurrences) -- the live defensive-midfield
        # label is `CDM`, two lines down, at 2.0. It sat here at 1.5, in the
        # centre-back row, so any future roster that started emitting it would
        # have inherited a walking pace for a midfielder and nothing
        # behavioural would have revealed it. Aligned to `CDM`; unreachable
        # either way, so the change is zero-risk.
        "GK": 1.0, "CB": 1.9, "DC": 1.9, "LCB": 1.9, "RCB": 1.9, "DMC": 2.0,
        "FB": 1.9, "LB": 1.9, "RB": 1.9,
        "CM": 2.0, "CDM": 2.0, "CAM": 2.0, "LM": 2.0, "RM": 2.0,
        "LW": 1.75, "RW": 1.75, "WF": 1.75,
        "ST": 2.0, "CF": 2.0, "SS": 2.0,
    }

    # ── LOW BLOCK: the defensive recovery pace ─────────────────────
    # A team that loses the ball drops into its block within a few seconds.
    # The generic jog ladder cannot express that: with the ball on the far side
    # it gives 0.54 m/s, which is fine for *holding* a shape you are already in
    # and useless for *reaching* one. Measured, the unit assembled 44 m from
    # its own goal when the block slot was 19 m -- the approach never completed,
    # and then the hold-slot rule locked in whatever distance it had reached.
    #
    # Speed is proportional to the distance still owed and capped at a
    # fraction of the player's own top speed, so he eases in and stops rather
    # than jogging past the slot. Both numbers are fractions of his own pace
    # because this is a recovery run, not a sprint -- 0.75 of top speed is a
    # strong jog back, not a burst.
    # Set-piece approach to a PENDING SLOT. Same reasoning and the same
    # shape as the low-block recovery below, because it is the same
    # problem: a destination the player is not currently in, which the
    # shape-holding trot can never reach. Not every defender makes it
    # before the cross, and that is correct.
    _SET_PIECE_APPROACH_GAIN = 1.1
    _SET_PIECE_APPROACH_TOP_FRAC = 0.75
    _LB_RECOVER_GAIN = 1.1
    _LB_RECOVER_TOP_FRAC = 0.75

    # ── DEAD-PHASE ON-BALL INTEGRATION (2026-10-19) ────────────────────
    # The sticky per-minute `_on_ball_this_minute` flag exists because the
    # LIVE window is already covered by the PossessionEpisode trace. The dead
    # window is not, so excluding an on-ball player there freezes him for the
    # rest of the minute. Measured: 27,773 of a CM's 36,561 excluded ticks
    # were dead-phase. Kill switch; False reproduces the pre-fix engine.
    _DEAD_TIME_ON_BALL = True

    # ── BLOCK HOLD: THE LINE IS HELD, NOT FROZEN ───────────────────────
    # A defender in a block shuffles along the line; he does not stand on one
    # coordinate for half an hour. The slot's DEPTH and the line's spacing are
    # untouched -- the shuffle is bounded to 1.0 m either side of the slot.
    # The achieved pace is set by R_M and RATE, not by the jog fraction:
    # a triangle of radius R over a half period pi/rate advances 2R in
    # pi/rate seconds, i.e. 4*R*rate/(2*pi) = 0.637 m/s here -- Di Salvo
    # WALKING, under the 2.0 m/s walking/jogging edge. FRAC x jog is the
    # per-tick CAP and only binds for unusually slow roles.
    # Before this, 98% of dead-phase block ticks were booked as standing
    # (234,157 of 239,409) because `moved` was hard-zeroed after the step had
    # been computed.
    _BLOCK_SHUFFLE_R_M = 1.0
    _BLOCK_SHUFFLE_RATE = 1.0      # rad/s
    _BLOCK_SHUFFLE_FRAC = 0.55     # of jog -- per-tick cap, not the pace

    # Events that put a player ON the ball (so the off-ball integrator skips
    # them). Derived from events, not episode distance stats (which trace all
    # registered players).
    _ON_BALL_EVENTS = {
        "PASS", "PROGRESSIVE_PASS", "SWITCH_OF_PLAY", "THROUGH_BALL",
        "CARRY", "DRIBBLE_ATTEMPT", "DRIBBLE_SUCCESS", "DRIBBLE_FAIL",
        "SHOT_ON_TARGET", "SHOT_OFF_TARGET", "SHOT_BLOCKED", "GOAL",
        "OWN_GOAL", "PENALTY_SCORED", "PENALTY_MISSED", "HIT_WOODWORK",
        "CLEARANCE", "BLOCK", "CROSS_ATTEMPT", "CROSS_SUCCESS",
        "FREEKICK_CROSS", "CORNER_TAKEN", "BALL_RECEIPT", "INTERCEPTION",
        "TACKLE_WON", "TACKLE_LOST",
    }

    def _record_player_tick(self, t: float, home: str, away: str) -> None:
        """Passive player-position sample (read-only, no RNG, no outcome
        effect): snapshot every registered player's live coordinates onto
        ``state.player_path`` at ~5 Hz on the global clock, paired with the
        per-minute ball path so a 2D replay can show real compacted-shape
        motion instead of once-per-minute ghost dots."""
        if self.position_engine is None:
            return
        pp = self.state.player_path
        pt = self.state.player_team
        # Fix 11c: a player whose motion for this window was integrated by the
        # set-piece run-in already HAS a recorded trajectory for these seconds.
        # Sampling him again would write a second, contradictory position for
        # the same timestamps (the run-in walks him 42 m; the clock-advance
        # sample says he is already there).
        frozen = getattr(self, "_frozen_players", None) or {}
        z_on = _position_engine.vertical_export_enabled()
        for team in (home, away):
            for name in self.position_engine.team_rosters.get(team, []):
                _fw = frozen.get(name)
                if _fw is not None and _fw[0] < t <= _fw[1] + 1e-6:
                    continue
                st = self.position_engine.states.get(name)
                if st is None:
                    continue
                if name not in pt:
                    pt[name] = team
                z = st.z if z_on else None
                self._append_player_sample(name, t,
                                           st.current_x, st.current_y, z=z)

    def _append_player_sample(self, name: str, t: float,
                              x: float, y: float,
                              src: str = "tick", z: Optional[float] = None) -> None:
        """One player sample, always in time order.

        The replay's interpolators (`np.interp`, `searchsorted`) require an
        ascending time axis. Fix 11 writes a synchronous set-piece run-in while
        the global clock still sits at the chain's start, so those samples can
        legitimately land behind ones the integrator writes a moment later --
        hence the ordered insert instead of a blind append.
        """
        import bisect
        lst = self.state.player_path.get(name)
        if lst is None:
            lst = []
            self.state.player_path[name] = lst
        row = (round(float(t), 2), round(float(x), 1), round(float(y), 1))
        if z is not None and _position_engine.vertical_export_enabled():
            row = row + (round(float(z), 3),)
        import os as _os
        if _os.environ.get("PLOFA_TRACE_JUMPS"):
            row = row + (str(src),)
        if not lst or row[0] >= lst[-1][0]:
            lst.append(row)
        else:
            bisect.insort(lst, row, key=lambda r: r[0])

    def _record_setpiece_tick(self, name: str, t: float,
                              x: float, y: float) -> None:
        """Recorder hook for a synchronous set-piece run-in (Fix 11)."""
        z = None
        if _position_engine.vertical_export_enabled() and self.position_engine is not None:
            st = self.position_engine.states.get(name)
            if st is not None:
                z = st.z
        self._append_player_sample(name, t, x, y, src="setpiece", z=z)

    def _record_offball_distance(self, name: str, moved: float,
                                 speed: float, top: float,
                                 duration_s: float) -> None:
        """Accumulate REAL per-tick off-ball movement into PositionEngine's
        physics store, counting sprint SEGMENTS with minimum duration and
        cooldown so micro-oscillations around the threshold don't inflate
        the count.

        ── `moved == 0` IS STANDING, NOT ABSENCE (2026-10-17) ──────────────
        This used to open with `if moved <= 0: return`, which meant a player
        standing AT his shape target was discarded before any measurement.
        `_offball_move_player` has an `arrive` dead band, so a settled player
        moves 0 m on the tick and his time vanished. Measured on a real match
        that dropped **306,504 of 666,476 stepped ticks -- 46% -- about 1,533 s
        per player, 26.6% of a nominal match.**

        That is not a cosmetic gap. It is *why* the published activity seconds
        had to be invented from a per-position table with a 16-83% standing
        share: the data for the largest single band did not exist, so it was
        authored. The band edges are Di Salvo's published GPS thresholds.

        The sprint-segment state machine below is deliberately NOT touched: it
        only ever ran on `moved > 0`, and it still does. Only the TIME record is
        added, so sprint counts and cooldown behaviour are byte-identical to
        before. Verified: `_diag_standing_gap.py` shows `booked` tick counts
        unchanged for the moving bands.
        """
        # One shared bout definition for every path that credits a sprint --
        # see `PositionEngine.advance_sprint_bout`. This function used to carry
        # its own state machine with a cooldown that was assigned and never
        # read, which let a player collect a fresh "sprint" every 0.3 s he
        # spent above 7.0 m/s.
        #
        # NOTE ON `speed` (2026-11-07, tried and reverted): banding the
        # ACHIEVED speed (`moved / duration_s`) instead of the ordered `speed`
        # was measured and is INERT here -- `step = min(speed*DT, dist)`, so
        # the body travels exactly `speed` whenever it is more than one step
        # from its target, and the near-target ticks take the patrol branch at
        # a consistent pace. A full match came back byte-identical: same
        # 407.0 s for Bruno Reis, same 61 bouts, same 7.78 m/s ceiling. Do not
        # re-add it believing it fixes the band; the ceiling is the pace
        # ladder, not the measurement.
        sprint_inc, hi_inc = self.position_engine.advance_sprint_bout(
            name, speed, duration_s)
        if moved <= 0:
            # A standing tick is still a tick of the bout's life: he is
            # unambiguously not sprinting, so the bout clears and the recovery
            # progresses above.
            self.position_engine.record_physics_distance(
                name, distance_m=0.0, duration_s=duration_s,
                speed_mps=speed, sprint_count=sprint_inc,
                high_speed_sprint_count=hi_inc)
            return
        self.position_engine.record_physics_distance(
            name, distance_m=moved, duration_s=duration_s, speed_mps=speed,
            sprint_count=sprint_inc,
            high_speed_sprint_count=hi_inc,
            top_speed_mps=speed if speed > 0 else 0.0,
        )

    @staticmethod
    def _block_shuffle_target(cx: float, cy: float, tx: float, ty: float,
                              phase: float, rate: float, radius: float,
                              budget: float):
        """One step of a block defender's along-the-line shuffle.

        Returns ``(nx, ny, moved)``. A defender holding a line steps along it
        and reverses at the ends; he does not stand on one coordinate. The
        shuffle is BOUNDED to ``radius`` around the slot, and it deliberately
        carries NO depth change beyond closing the remaining depth error with
        whatever step budget is left.

        Why a TRIANGLE wave and not a pursuit of a circling point: chasing a
        point that orbits at 1 m/s while the step cap is 0.825 m/s makes the
        man crawl whenever the point swings back toward him. Measured, that
        alone booked 25% of a centre-back's block time at 0.1-0.5 m/s --
        moving, but below the 0.5 m/s walking edge, i.e. published as
        STANDING. A triangle wave holds a constant along-the-line pace and
        reverses at the limits. The reversal tick is the only one that can
        book slow, and it is one tick per half period.
        """
        ph = (phase / (2.0 * math.pi)) % 1.0
        tri = 4.0 * abs(ph - 0.5) - 1.0                 # -1 .. +1
        ny_want = ty + radius * tri
        ny = cy + max(-budget, min(budget, ny_want - cy))
        # Whatever is left of the step budget closes the DEPTH error.
        rem = max(0.0, budget - abs(ny - cy))
        dxs = tx - cx
        nx = cx + (math.copysign(min(rem, abs(dxs)), dxs)
                   if abs(dxs) > 1e-9 else 0.0)
        return nx, ny, math.hypot(nx - cx, ny - cy)

    def _offball_move_player(self, pname: str, team: str, ball_x: float,
                              ball_y: float, has_ball: bool, danger_t: float,
                              cross_team: str, DT: float,
                              include_on_ball: bool = False) -> None:
        """One 10 Hz integration step for a single off-ball player.

        The player is pulled toward a live, ball-compacted shape target (home
        anchor + ball-side compression, plus defensive-block squeeze and
        attacking box-crash nudges). A sustained jog (with press-sprints when
        the ball is live and near while defending, and a small orbit once the
        shape is reached) means REAL ground is covered every tick -- genuine
        physics integration, not a once-per-minute net delta.

        ON-BALL PLAYERS are skipped during the LIVE window, because that same
        window is covered by the PossessionEpisode trace (booked by
        ``_accumulate_physics_stats``) and stepping them twice would double
        count both seconds and metres. That reason does NOT hold for the dead
        phase: no episode trace covers it, yet the sticky per-minute flag was
        excluding them there too, so a player who touched the ball at second 5
        was frozen for the remaining ~55 s (measured: 27,773 of a CM's 36,561
        excluded ticks were dead-phase). The dead phase therefore passes
        ``include_on_ball=True``; the live phase leaves it False. See
        ``_continuous_offball_phase``.
        """
        st = self.position_engine.states.get(pname)
        if st is None:
            return
        # Fix 1 (physical bodies): keepers also travel to touch targets.
        # Previously the GK early-return left a deferred touch target
        # unserved forever; now a keeper sprints to his pending socket at
        # top speed like any outfield man, then rejoins the shape loop.
        if getattr(st, "position", "") == "GK":
            _gcx, _gcy = st.current_x, st.current_y
            if getattr(st, "pending_x", None) is not None:
                _gdx, _gdy = st.pending_x - _gcx, st.pending_y - _gcy
                _gd = math.hypot(_gdx, _gdy)
                if _gd <= 2.0:
                    st.pending_x = None; st.pending_y = None
                else:
                    _gtgt = self._top_speed_cache.get(pname, 7.0)
                    _gstep = min(_gtgt * DT, _gd)
                    st.current_x = _gcx + _gdx / _gd * _gstep
                    st.current_y = _gcy + _gdy / _gd * _gstep
                    self._record_offball_distance(pname, _gstep, _gtgt, _gtgt, DT)
                    st.pending_ticks += 1
                    if st.pending_ticks > 600:
                        st.pending_x = None; st.pending_y = None
                return
            # No pending touch target: keep GK active with measured positioning.
            # Small goal-line/box adjustments follow the anchor and ball line,
            # so distance/time are physically measured (not templated).
            _gtx, _gty = float(getattr(st, "home_x", _gcx)), float(getattr(st, "home_y", _gcy))
            # modest lateral/forward adjustment toward ball line
            _gtx += max(-3.0, min(3.0, (ball_x - _gtx) * 0.05))
            _gty += max(-2.0, min(2.0, (ball_y - _gty) * 0.08))
            _gdx, _gdy = _gtx - _gcx, _gty - _gcy
            _gd = math.hypot(_gdx, _gdy)
            if _gd > 0.5:
                _gspeed = min(2.0, max(0.4, _gd * 0.6))
                _gstep = min(_gspeed * DT, _gd)
                st.current_x = _gcx + _gdx / _gd * _gstep
                st.current_y = _gcy + _gdy / _gd * _gstep
                self._record_offball_distance(pname, _gstep, _gspeed, _gspeed, DT)
            else:
                # still active/measured time, no displacement
                self._record_offball_distance(pname, 0.0, 0.0, 0.0, DT)
            return
        # Fix 8: an ON-BALL man is only skipped when he has nowhere to be.
        # The live window used to freeze him for the whole minute, and since
        # Fix 1 turned `record_touch` into a target instead of a snap, the
        # carrier's dot then stood still while his own pass flew away -- the
        # broadcast showed the ball playing with nobody on the pitch. A
        # pending touch target IS the assignment (go where the ball is), so
        # it outranks the skip.
        if ((not include_on_ball) and pname in self._on_ball_this_minute
                and getattr(st, "pending_x", None) is None):
            return
        # ── SHAPE ANCHOR: WHAT DOES `ax` MEAN? ─────────────────────────
        # This is the root cause of "the left back plays like a winger", and
        # it is one line.
        #
        # It used to read:
        #     ax, ay = self._minute_start_snapshot.get(pname, (cx, cy))
        # and `_minute_start_snapshot` is rebuilt every minute from
        # `snapshot_positions(team)` (line ~3806) -- the player's TRACKED
        # position. So the shape target was 86% "wherever you already were":
        #
        #     tx = ax + (ball_x - ax) * 0.14
        #
        # A persistence term with no restoring force. Its fixed point is the
        # BALL's x, from any starting position
        # (`tools/diag/_diag_shape_fixed_point.py`), and the decomposition in
        # `_diag_chain_attrib.py` shows that anchor arriving at the chain
        # already 30-38 m past the player's formation post for CB/LB/RB.
        # Nothing downstream can undo that, because everything downstream is a
        # correction of a few metres: compaction -1.3, danger/cross -4.6, run
        # blend +5.6, CK36/37/38 0.0. The chain starts 37 m wrong and spends
        # its whole budget arguing about 5.
        #
        # `st.home_x/home_y` is the right anchor and is already live: it is
        # `base + stance_delta + pattern_delta + coach_delta`, recomputed by
        # `_recompute_homes`, so a formation change still moves the post. The
        # compaction then reads as what it was always meant to be -- the team
        # shifting its shape toward the ball -- rather than a per-tick
        # ball-tracking recursion. The integrator pace-caps the travel, so the
        # jog to a new post takes the ~30 s a real one does.
        #
        # `_minute_start_snapshot` is NOT removed: line ~2981 still uses it for
        # the involvement gate, where "where was this player when the minute
        # began" is a legitimate question about persistence. Only the SHAPE
        # anchor changed.
        #
        # WHY NOT JUST RAISE `DEPTH_ANCHOR_FAR_W`: that is a servo fighting a
        # 37 m error with a 0.40 gain. It moved the fullbacks 67.4 -> 51.6
        # and it will oscillate rather than settle, and AGENTS.md records that
        # exact move being made and reverted on `STRETCH_TARGET_BOOST`
        # (0.30 -> 0.55 -> 0.75, reverted) because raising a gain raises the
        # MEAN without fixing the mechanism.
        #
        # The depth anchor rule STAYS: it is now a light backstop rather than
        # the thing doing all the work, which is the role CK35 has always had
        # on the y axis.
        if self.position_engine.SHAPE_ANCHOR_FORMATION:
            ax, ay = st.home_x, st.home_y
        else:
            ax, ay = self._minute_start_snapshot.get(pname, (st.current_x, st.current_y))
        pos = getattr(st, "position", "")
        # OFF-BALL MOVEMENT HONESTY (2026-09-20): this player's INDIVIDUAL
        # physic-y read -- the chase trigger + involvement gate -- acts on
        # where HE believes the ball is, not the omniscient truth.  The
        # team's SHAPE compaction below keeps the true ball (a real team
        # shifts shape by voice, but the player who THINKS the ball is
        # elsewhere genuinely wastes the sprint / misses the close-down).
        _attacks_right = self.position_engine.team_attacks_right.get(team, True)
        # CONTINUOUS MATCH CLOCK, IN MINUTES.  This used to pass
        # `float(self.state.minute)` — the whole minute index — into a model
        # whose every timer is described in seconds (`ball_stale_growth` "per
        # simulated second", `scan_duration` 0.35 s, a scan cadence of ~0.6/s).
        # Quantising the input to 60 s froze the scan cadence at one sweep per
        # ~two minutes, made staleness jump 8 m at a time, and pinned the
        # "random glance" draw to a single value for a whole minute.
        _match_minutes = self.state.match_clock_s / 60.0
        bx, by = movement_ball(
            self, pname, pos, _attacks_right, ball_x, ball_y,
            _match_minutes)
        # Feature #1/#2 -- RESHAPE WINDOW: when a formation stance or attack
        # pattern was just applied to this team, the off-ball anchor migrates
        # onto the player's NEW home post over ~90 s of match clock instead of
        # the team teleporting at a minute boundary. Weight decays to zero, so
        # ordinary ball-compacted shape takes over once the reshape is done.
        _applied = self._shape_apply_clock.get(team)
        if _applied is not None:
            _elapsed = self.state.match_clock_s - _applied
            if 0.0 <= _elapsed < 90.0:
                _rw = 1.0 - _elapsed / 90.0
                ax += (st.home_x - ax) * _rw * 0.20
                ay += (st.home_y - ay) * _rw * 0.20
        # ── DEFENSIVE BLOCK: substitute the ANCHOR, then let the chain compact it ──
        # A block is a SHAPE, and a shape is decided by the anchor, not by a
        # correction bolted on at the end. `tx = ax + (ball_x - ax) * 0.14`
        # compacts the team's home anchor toward the ball. Swapping the anchor
        # for the block position means the whole existing chain -- including the
        # compaction, the danger pull and the live-spacing guard -- then operates
        # on a block instead of fighting one.
        #
        # The first attempt steered the finished target by 0.85 at the end of
        # the chain. That is a blend against a competing value, and it lost: the
        # shape reached 47.5 m from its own goal when the block slot was 19 m.
        # Bumping the blend weight would not have fixed that; it would have
        # replaced the tuned build-up and spacing layers with a wall.
        #
        # Only while OUT of possession. In possession the team attacks with its
        # normal shape, which is what makes a block a platform rather than a
        # retreat -- and the front two of a low block exist precisely to be the
        # outlet when it wins it back.
        _block = self._defensive_block.get(team) if not has_ball else None
        _in_block = _block is not None
        if _in_block:
            _lbt = self.position_engine.defensive_block_target(
                pname, ball_x, ball_y,
                self.position_engine.team_attacks_right.get(team, True),
                _block)
            if _lbt is not None:
                _lb_a, ax, ay = _lbt
        # Live shape target: home anchor compacted toward the ball.
        #
        # ANTICIPATION LEAD-TIME (2026-10-27): a player with high
        # anticipation reads the game and shifts toward where the ball WILL
        # be, not where it IS.  The lead time is the same scale as
        # ``possession_physics.reaction_time()`` but applied as a prediction
        # horizon: ``ball + velocity * lead``.  During the dead phase
        # velocity is zero (ball stationary), so the prediction is inactive;
        # during live play after a pass/carry the velocity points in the
        # ball's travel direction and the shape target pulls ahead of the
        # current ball position.
        _lead = 0.15 + 0.27 * (getattr(st, "anticipation", 60.0) / 100.0)
        _pred_bx = ball_x + self._ball_vx * _lead
        _pred_by = ball_y + self._ball_vy * _lead
        tx = ax + (_pred_bx - ax) * 0.14
        ty = ay + (_pred_by - ay) * 0.07
        # ── FIX 1: PENDING TOUCH TARGET ───────────────────────────
        # A touch records where this man must be; he sprints there at top
        # speed. This must outrank every shape preference (the reception /
        # duel / close-down IS his assignment), but NOT set-piece slots
        # (below, rule 1) or the CB ceiling / rest-defence / cover
        # constraints (below, computed after). Arrival clears it; a
        # set-piece slot clears it; 600 unserved ticks expire it.
        _pending_active = False
        if getattr(st, "pending_x", None) is not None:
            if self.position_engine.setpiece_target(pname) is not None:
                st.pending_x = None; st.pending_y = None
            elif st.pending_ticks > 600:
                st.pending_x = None; st.pending_y = None
            elif math.hypot(st.pending_x - st.current_x,
                            st.pending_y - st.current_y) <= 2.0:
                st.pending_x = None; st.pending_y = None
            else:
                tx, ty = st.pending_x, st.pending_y
                _pending_active = True
                st.pending_ticks += 1
        # ── POSSESSION LADDER (2026-12-17, OFF by default) ─────────────
        # The ladder IS the in-possession base shape target, not a late
        # blend added to the formation anchor. Substituting it here (after
        # a pending touch, which is an assignment and outranks shape) lets
        # every downstream preference steer act on the chain, while the
        # constraints (rest defence, CB ceiling, cover, screen, striker
        # press) still hold last bit-for-bit.
        _ladder_run = False
        if (has_ball and not _pending_active
                and pname != getattr(self, "_dead_ball_owner", None)
                and pos != "GK"):
            _lad = self._possession_ladder_targets(team, ball_x, ball_y)
            _entry = _lad.get(pname)
            if _entry is not None:
                _ladder_run = True
                _p_ld, _ldx, _ldy = _entry
                tx, ty = _ldx, _ldy
                _LADDER_PROBE["fires"] += 1
                _LADDER_PROBE["metres"] += math.hypot(
                    st.current_x - _ldx, st.current_y - _ldy)
        # Defensive block: out of possession + danger -> squeeze.
        #
        # Skipped inside a low block, and that is the whole difference between
        # the two. A mid-block team *surges* toward danger because the aim is to
        # win it back. A low block's aim is the opposite: hold the line, deny
        # the middle, and make the opponent come to you. Squeezing toward the
        # ball on every dangerous touch is the engine doing its job correctly
        # for the wrong shape.
        if (not has_ball) and danger_t >= 25 and not _in_block:
            pull = min(1.0, (danger_t - 25) / 65.0)
            tx += (ball_y - ty) * 0.25 * pull
            own_gx = 105.0 if team == self.config.away_team else 0.0
            tx += (own_gx - tx) * 0.10 * pull
        # Attacking box crash: cross in flight for this team.
        if cross_team == team:
            tx += (self.state.cross_x - tx) * 0.20
            ty += (self.state.cross_y - ty) * 0.20
        # ── LIVE RUN TARGETS (live) ────────────────────────────────────
        # The committed runs that the behavior engines have always computed but
        # which no match could reach, because their only consumer sat under
        # drift_minute and MatchEngine never calls drift_minute: striker in
        # behind / drop to link / post channel, winger byline / cut / box,
        # fullback overlap / underlap / tuck, CM drop / carry / late / orbit,
        # and the #10 pocket roam. A TARGET steer in the same shape as
        # CK36/37/38, so the jog integrator below still pace-caps the travel.
        #
        # PLACED BEFORE CK35/CK36 ON PURPOSE, which is the opposite of where
        # rest defence sits. Rest defence is a CONSTRAINT and therefore goes
        # last, so nothing can outvote it. A run target is only a PREFERENCE,
        # and CK35 (wide roles hold the touchline) and CK36 (CM triangle
        # socket) are older, tuned and covered by tests. Blending a new,
        # unproven layer after them silently disabled both - the triangle suite
        # caught exactly that on the first attempt. So a preference yields and
        # a constraint does not.
        runs = self._striker_runs(team, ball_x, ball_y, has_ball)
        pname_run = runs.get(pname)
        if pname_run is not None:
            # (blend, tx, ty, mode). The mode was recorded on the cache miss in
            # _striker_runs; all that is wanted here is the geometric steer.
            p_sr, srx, sry = pname_run[0], pname_run[1], pname_run[2]
            if p_sr > 0.0:
                tx += (srx - tx) * p_sr
                ty += (sry - ty) * p_sr
        # ── POSSESSION LADDER (2026-12-17, OFF by default) ─────────────
        # While the team has the ball each outfield role is held to a slot on
        # a chain measured from the CARRIER (position_engine.LADDER_BANDS).
        # The target was substituted as the base shape above; only the run
        # speed floor remains here to keep the men moving.
        # Checkpoint 35 -- PITCH-STRETCH RULE: wide roles (LW/RW/LB/RB) are the
        # team's width providers. When the live ball sits on the central spine
        # (packed middle), steer the off-ball shape target toward the player's
        # touchline channel so width is actively re-asserted every tick
        # instead of letting central ball-compaction collapse the flanks. The
        # blend is spine-scaled and the ACTUAL movement stays pace-capped (the
        # jog integrator below travels toward the steered target); it is zero
        # when the ball is already wide. Final y is hard-clamped on the pitch.
        #
        # Suppressed inside a low block. Re-asserting the touchline channel
        # precisely when the ball is central is the direct opposite of what a
        # low block is for: the whole mechanism is that the unit NARROWS around
        # the spine to deny the middle, and this rule exists to stop it
        # narrowing. Both rules cannot hold at once, and for this shape the
        # block wins.
        # ── DEPTH HOME ANCHOR (x-axis mirror of CK35) ─────────────────
        # CK35 below re-asserts the FORMATION's width. Its x-axis twin was
        # missing, and that is not a neutral omission: the shape target's
        # anchor is `_minute_start_snapshot` (line 2757), refreshed every
        # minute from the player's TRACKED position, so `tx` was 86% "where
        # you already were" with no restoring force toward `state.home_x`.
        # The fixed point of that recursion is the ball's own x from any
        # starting position, which is how the fullbacks ended up overlapping
        # to nx 84 and never coming back, and how the CBs ended up parked ON
        # `CB_MAX_ADVANCE_NX` with the clamp permanently saturated.
        #
        # Placed immediately before CK35 so the two absolute-home rules read
        # as the pair they are (x then y), and immediately after the run
        # target so it corrects a run rather than being corrected by one.
        # It is a PREFERENCE: rest defence, downstream at line ~2963, still
        # outranks it, and a pending set-piece slot overrides both for free.
        #
        # YIELDS TO A LIVE RUN TARGET. When a run is active for this player the
        # run blend above has already told him where to go, and a run IS a
        # decision to be somewhere other than your post -- an overlap is a fullback
        # getting to the byline to cross, not drift. Blending the backstop on top
        # of a live run made the run unwinnable: measured at 0.40/0.28 gain the
        # equilibrium sat ~4 m below the home post, so the fullback never
        # arrived. The backstop's remaining job is drift with no decision behind
        # it, which is the case the ratchet actually produced.
        depth_w = 0.0 if pname_run is None else \
            self.position_engine.depth_home_anchor_blend(pname)
        if depth_w > 0.0:
            tx += (getattr(st, "home_x", tx) - tx) * depth_w
        # Yield width-stretch when a live run target owns this player (same
        # rationale as depth_home_anchor above: a run is a deliberate break).
        stretch_w = 0.0 if (_in_block or pname_run is not None) else self.position_engine.wide_stretch_blend(
            pname, ball_y)
        if stretch_w > 0.0:
            ty += (getattr(st, "home_y", ty) - ty) * stretch_w
        # ── BOX OCCUPATION (pre-cross, 2026-12-04) ──────────────────────
        # A cross needs a body where the ball is going. `attacking_crash`
        # encoded that geometry but was never called by the engine, and it
        # keys off `cross_active` — i.e. it fires only AFTER a delivery has
        # already been detected. Measured on Oxton-Natrican: 40 wide-final-
        # third touches, zero with a teammate in the true box, so the
        # receiver matrix had no box target to offer and the cross detector
        # never fired. This steer runs while the ball is wide in the final
        # third, BEFORE the next pass is chosen. Target steer only: the jog
        # integrator below still pace-caps the travel.
        #
        # Yields to a pending touch target (the reception/duel IS his
        # assignment) and to the man fetching a dead ball. It does NOT yield
        # to the generic run blend above: when the ball is on the wing in the
        # attacking half, the run the front three are asked for IS the box
        # run. Measured with the run-yield in place: 33,200 steers, mean
        # distance-to-target 32.4 m, median standing distance-from-goal 28-41 m
        # -- the run layer was answering every one of them with something
        # else, and occupancy at the moment of a wide-final-third pass
        # decision was 0 of 103.
        _box_run = False
        if (has_ball and not _pending_active
                and pname != getattr(self, "_dead_ball_owner", None)):
            _bo = self.position_engine.box_occupation(
                team, ball_x, ball_y, has_ball,
                self.position_engine.team_attacks_right.get(team, True),
            )
            _bo_t = _bo.get(pname)
            if _bo_t is not None:
                _box_run = True
                _p_bo, _box_x, _box_y = _bo_t
                tx += (_box_x - tx) * _p_bo
                ty += (_box_y - ty) * _p_bo
        # Checkpoint 36 -- TRIANGLE SUPPORT RULE: while the team holds the ball,
        # midfielders steer their shape target into a passing-triangle socket --
        # a half-space support off the wide cluster on flank play (near-side CM
        # joins winger + full-back), or split around the ball with the CDM
        # pivot behind on central play. TARGET steer only: the jog integrator
        # below stays pace-capped, and the y-socket is always inside the pitch.
        tri = self.position_engine.midfielder_triangle_support(
            team, ball_x, ball_y, has_ball,
            self.position_engine.team_attacks_right.get(team, True))
        if pname in tri:
            p_tri, trix, triy = tri[pname]
            if p_tri > 0.0:
                tx += (trix - tx) * p_tri
                ty += (triy - ty) * p_tri
        # Checkpoint 37 -- BACK-LINE BUILD-UP DROP: while the team builds from
        # the back, the ball-side CB sags toward a goal-side socket so the
        # pressed midfield has a short 8-15m reset instead of the 25-40m
        # heave to the keeper. TARGET steer only (jog integrator pace-caps).
        # Checkpoint 37/38 -- BACK-LINE BUILD-UP DROP and PRESSURE-AWARE
        # BACK-LINE SPREAD.
        #
        # CK38 is NOT suppressed inside a low block, despite appearances.
        # Suppressing it was tried and measured: the block slot of 19 m then
        # arrived at the final target as 39.4 m, against 36.5 m with CK38
        # running. So CK38 was pulling the block DEEPER, not spreading it away
        # as its name suggests in this context, and the guard does the team no
        # harm here. The anchor stays overridden; these two stay on.
        bld = self.position_engine.backline_build_up_support(
            team, ball_x, ball_y, has_ball,
            self.position_engine.team_attacks_right.get(team, True))
        if bld and pname in bld:
            p_bl, blx, bly = bld[pname]
            if p_bl > 0.0:
                tx += (blx - tx) * p_bl
                ty += (bly - ty) * p_bl
        spr = self.position_engine.backline_spread_pressure(
            team, ball_x, ball_y, has_ball,
            self.position_engine.team_attacks_right.get(team, True))
        if spr and pname in spr:
            p_sp, spx, spy = spr[pname]
            if p_sp > 0.0:
                tx += (spx - tx) * p_sp
                ty += (spy - ty) * p_sp
        # ── PASSING-LANE ANTICIPATION (2026-10-27) ───────────────────
        # While out of possession, a high-anticipation defender reads the
        # most dangerous opponent receiver and steers his shape to CUT the
        # passing lane rather than just tracking the ball.  The steer target
        # sits between the ball and that receiver, slightly goal-side — the
        # classic zonal intercept position.  This is what makes a defender
        # arrive with the pass instead of after it.
        #
        # Suppressed inside a low block (the block is the shape — the team
        # is already compact and the lane is defined by the block's front
        # line).  Also suppressed when the ball is in the defensive third
        # (too close to goal — the primary job is goal-side cover, not
        # intercepting).
        if (not has_ball) and (not _in_block):
            _pas = self.position_engine.defensive_anticipation_steer(
                pname, ball_x, ball_y, has_ball,
                self.position_engine.team_attacks_right.get(team, True))
            if _pas is not None:
                p_pas, pasx, pasy = _pas
                if p_pas > 0.0:
                    tx += (pasx - tx) * p_pas
                    ty += (pasy - ty) * p_pas
        # ── THE THREE LINES (2026-12-20, OFF by default) ──────────────
        # Hold the defence / midfield / attacking lines as lines: each man's
        # depth is pulled toward his line's depth, and the HIGHER line is
        # pushed forward when the gap to the line below is short (the striker
        # pin). A TARGET correction placed after the preference steers and
        # before the constraints, so the constraints still win.
        # A LIVE RUN TARGET yields: an overlap or a run in behind is a
        # deliberate break of the line, and the runner is excluded from the
        # line's depth so his run cannot drag the holders upfield with him.
        if (has_ball and pos != "GK" and not _pending_active
                and pname_run is None):
            _lm = self._line_means(team, exclude=runs.keys())
            if _lm:
                _ar_ln = self.position_engine.team_attacks_right.get(team, True)
                _nx_ln = tx if _ar_ln else _position_engine.PITCH_X - tx
                _nx_ln = _position_engine.line_target_nx(pos, _nx_ln, _lm)
                tx = _nx_ln if _ar_ln else _position_engine.PITCH_X - _nx_ln
        # -- SMART CB SUPPORT SHOW / COORD (2026-12-26, OFF by default) --------
        # Build-up: CBs offer a recycle angle inside carrier's likely view.
        # Coord mode (PLOFA_CB_SUPPORT_COORD=1): the two CBs read the same
        # situation + each other's position and split roles (one shows, one
        # covers). V2 (PLOFA_CB_SUPPORT_V2=1): lane openness + perceived
        # partner memory/confidence cue. No omniscience: on-pitch cues,
        # actor-memory recall (when available), deterministic hysteresis.
        if (PLOFA_CB_SUPPORT_SHOW and has_ball and pos == "CB"
                and not _pending_active
                and pname != getattr(self, "_dead_ball_owner", None)):
            _cb_carrier = None
            _cb_cdist = 999.0
            for _tn in self.position_engine.team_rosters.get(team, []):
                if _tn == pname:
                    continue
                _tst = self.position_engine.states.get(_tn)
                if _tst is None:
                    continue
                _d = math.hypot(_tst.current_x - ball_x, _tst.current_y - ball_y)
                if _d < _cb_cdist:
                    _cb_cdist = _d
                    _cb_carrier = _tn
            if _cb_carrier is not None and _cb_cdist <= 3.5:
                _cst = self.position_engine.states[_cb_carrier]
                _cxp, _cyp = _cst.current_x, _cst.current_y
                _bnx = ball_x if _attacks_right else (105.0 - ball_x)
                _cnx = _cxp if _attacks_right else (105.0 - _cxp)
                # Build-up/recycle context: not a final-third rush.
                if _bnx < 75.0 and _cnx < 80.0:
                    # Pressure proxy: nearest opponent close to carrier.
                    _press = 99.0
                    _opp_team = cross_team
                    for _on in self.position_engine.team_rosters.get(_opp_team, []):
                        _ost = self.position_engine.states.get(_on)
                        if _ost is None:
                            continue
                        _od = math.hypot(_ost.current_x - _cxp, _ost.current_y - _cyp)
                        if _od < _press:
                            _press = _od
                    _need_support = _press < 8.0 or _bnx < 55.0
                    if _need_support:
                        try:
                            from ball_vision import facing_for as _bv_facing_for
                            _facing = _bv_facing_for(self.position_engine, _cb_carrier)
                        except Exception:
                            _facing = None
                        if _facing is None:
                            _facing = 0.0 if _attacks_right else math.pi

                        def _seg_dist(_px, _py, _ax, _ay, _bx, _by):
                            _vx, _vy = _bx - _ax, _by - _ay
                            _wx, _wy = _px - _ax, _py - _ay
                            _vv = _vx * _vx + _vy * _vy
                            if _vv <= 1e-9:
                                return math.hypot(_px - _ax, _py - _ay)
                            _t = max(0.0, min(1.0, (_wx * _vx + _wy * _vy) / _vv))
                            _qx = _ax + _t * _vx
                            _qy = _ay + _t * _vy
                            return math.hypot(_px - _qx, _py - _qy)

                        def _lane_open(_sx, _sy):
                            _near_pt = 999.0
                            _near_lane = 999.0
                            for _on in self.position_engine.team_rosters.get(_opp_team, []):
                                _ost = self.position_engine.states.get(_on)
                                if _ost is None:
                                    continue
                                _ox, _oy = _ost.current_x, _ost.current_y
                                _dpt = math.hypot(_ox - _sx, _oy - _sy)
                                if _dpt < _near_pt:
                                    _near_pt = _dpt
                                _dl = _seg_dist(_ox, _oy, _cxp, _cyp, _sx, _sy)
                                if _dl < _near_lane:
                                    _near_lane = _dl
                            _pt_score = max(0.0, min(1.0, (_near_pt - 2.0) / 6.0))
                            _lane_score = max(0.0, min(1.0, (_near_lane - 1.2) / 4.0))
                            return 0.45 * _pt_score + 0.55 * _lane_score

                        def _cb_support_candidate(_cb_state, _side_sign):
                            _ang = _facing + _side_sign * math.radians(55.0)
                            _dist = 12.0
                            _sx = _cxp + math.cos(_ang) * _dist
                            _sy = _cyp + math.sin(_ang) * _dist
                            _snx = _sx if _attacks_right else (105.0 - _sx)
                            _max_nx = max(_cnx - 2.0, min(_bnx + 6.0, 68.0))
                            _min_nx = 8.0
                            _snx = max(_min_nx, min(_max_nx, _snx))
                            _sx = _snx if _attacks_right else (105.0 - _snx)
                            _sy = max(6.0, min(62.0, _sy))
                            _hx, _hy = getattr(_cb_state, "home_x", _sx), getattr(_cb_state, "home_y", _sy)
                            _home_dist = math.hypot(_sx - _hx, _sy - _hy)
                            _self_dist = math.hypot(_sx - _cb_state.current_x, _sy - _cb_state.current_y)
                            _ang_to = math.atan2(_sy - _cyp, _sx - _cxp)
                            _dang = abs((_ang_to - _facing + math.pi) % (2 * math.pi) - math.pi)
                            _view = max(0.0, 1.0 - (_dang / math.radians(90.0)))
                            _access = max(0.0, 1.0 - (_self_dist / 28.0))
                            _shape_ok = _home_dist <= 24.0
                            _open = _lane_open(_sx, _sy) if PLOFA_CB_SUPPORT_V2 else 0.5
                            return _sx, _sy, _view, _access, _home_dist, _shape_ok, _open

                        _role = "show"
                        _partner_name = None
                        _use_coord = False
                        if PLOFA_CB_SUPPORT_COORD:
                            _cbs = []
                            for _tn in self.position_engine.team_rosters.get(team, []):
                                _tst = self.position_engine.states.get(_tn)
                                if _tst is None or getattr(_tst, "position", "") != "CB":
                                    continue
                                _cbs.append((_tn, _tst))
                            _cbs.sort(key=lambda it: it[0])
                            if len(_cbs) == 2:
                                _use_coord = True
                                _me_name = pname
                                _other = [n for n, _ in _cbs if n != _me_name]
                                _partner_name = _other[0] if _other else None
                                _scores = {}
                                for _n, _stc in _cbs:
                                    _side_sign = -1.0 if (getattr(_stc, "home_y", 34.0) <= 34.0) else 1.0
                                    _sx, _sy, _view, _access, _home_dist, _shape_ok, _open = _cb_support_candidate(_stc, _side_sign)
                                    _cnx_st = _stc.current_x if _attacks_right else (105.0 - _stc.current_x)
                                    _depth_cover = max(0.0, 1.0 - (_cnx_st / 80.0))
                                    _central_cover = max(0.0, 1.0 - (abs(_stc.current_y - 34.0) / 34.0))
                                    _cover = 0.55 * _depth_cover + 0.45 * _central_cover
                                    _open_bonus = (0.20 * (_open - 0.5)) if PLOFA_CB_SUPPORT_V2 else 0.0
                                    _show_score = (0.50 * _view + 0.35 * _access + 0.15 * _open) - (0.20 * max(0.0, (_home_dist - 18.0) / 10.0)) + _open_bonus
                                    if not _shape_ok:
                                        _show_score -= 0.35
                                    _scores[_n] = {
                                        "show_score": _show_score,
                                        "cover_score": _cover,
                                        "sx": _sx, "sy": _sy,
                                        "shape_ok": _shape_ok,
                                        "open": _open,
                                    }
                                _n1, _n2 = _cbs[0][0], _cbs[1][0]
                                _s1 = _scores[_n1]["show_score"] - 0.25 * _scores[_n1]["cover_score"]
                                _s2 = _scores[_n2]["show_score"] - 0.25 * _scores[_n2]["cover_score"]
                                # V2: perceived partner memory cue (human-like, no omniscience).
                                _partner_conf = 0.40
                                if PLOFA_CB_SUPPORT_V2 and _partner_name is not None:
                                    try:
                                        import perception as _per
                                        if _per.actor_memory_armed():
                                            _mem = _per._recall_for(self.position_engine, _me_name)
                                            _rec = _mem.get(_partner_name)
                                            _now_s = float(getattr(self.state, "match_clock_s", 0.0) or 0.0)
                                            if _rec is not None:
                                                _age = max(0.0, _now_s - float(_rec.t))
                                                _partner_conf = max(0.0, min(1.0, 1.0 - (_age / 4.0)))
                                                # If partner was last seen already advanced/wide into support,
                                                # treat that as a show cue and bias self toward cover.
                                                _px, _py = float(_rec.x), float(_rec.y)
                                                _pnx = _px if _attacks_right else (105.0 - _px)
                                                _partner_advanced = _pnx > (_cnx + 1.5)
                                                _partner_wide = abs(_py - 34.0) > abs(_cyp - 34.0) + 2.0
                                                if _partner_seen := (_age <= 3.5):
                                                    if _partner_advanced or _partner_wide:
                                                        if _me_name == _n1:
                                                            _s1 -= 0.10 * _partner_conf
                                                        else:
                                                            _s2 -= 0.10 * _partner_conf
                                            else:
                                                _partner_conf = 0.20
                                    except Exception:
                                        _partner_conf = 0.35
                                # Uncertainty: when partner read is poor, prefer safer cover.
                                if PLOFA_CB_SUPPORT_V2 and _partner_conf < 0.35:
                                    # bias toward the deeper/central CB as cover (i.e. show the other)
                                    _c1 = _scores[_n1]["cover_score"]
                                    _c2 = _scores[_n2]["cover_score"]
                                    if abs(_c1 - _c2) > 0.05:
                                        _show_name = _n1 if _c1 < _c2 else _n2
                                    else:
                                        _show_name = _n1 if _n1 <= _n2 else _n2
                                else:
                                    if abs(_s1 - _s2) < 1e-6:
                                        _show_name = _n1 if _n1 <= _n2 else _n2
                                    else:
                                        _show_name = _n1 if _s1 > _s2 else _n2
                                # Hysteresis: keep previous show CB briefly to avoid jitter.
                                _cache = getattr(self, "_cb_support_cache", None)
                                if _cache is None:
                                    _cache = {}
                                    self._cb_support_cache = _cache
                                _ck = team
                                _now = float(getattr(self.state, "match_clock_s", 0.0) or 0.0)
                                _prev = _cache.get(_ck)
                                if isinstance(_prev, dict):
                                    _prev_name = _prev.get("show")
                                    _prev_t = float(_prev.get("t", -999.0) or -999.0)
                                    if (_prev_name in (_n1, _n2)
                                            and (_now - _prev_t) < 2.0
                                            and abs(_s1 - _s2) < 0.12):
                                        _show_name = _prev_name
                                _cache[_ck] = {"show": _show_name, "t": _now}
                                _role = "show" if _me_name == _show_name else "cover"

                        if not _use_coord:
                            # Simple natural-side split (v1).
                            _side = -1.0 if (getattr(st, "home_y", ty) <= 34.0) else 1.0
                            _sx, _sy, _view, _access, _home_dist, _shape_ok, _open = _cb_support_candidate(st, _side)
                            if _shape_ok and (not PLOFA_CB_SUPPORT_V2 or _open >= 0.20):
                                _w = max(0.0, min(0.60, CB_SUPPORT_MAX_NUDGE_W))
                                tx = tx + (_sx - tx) * _w
                                ty = ty + (_sy - ty) * _w
                        else:
                            _me_st = st
                            _side = -1.0 if (getattr(_me_st, "home_y", ty) <= 34.0) else 1.0
                            _sx, _sy, _view, _access, _home_dist, _shape_ok, _open = _cb_support_candidate(_me_st, _side)
                            if _role == "show" and _shape_ok and (not PLOFA_CB_SUPPORT_V2 or _open >= 0.20):
                                _w = max(0.0, min(0.60, CB_SUPPORT_MAX_NUDGE_W))
                                tx = tx + (_sx - tx) * _w
                                ty = ty + (_sy - ty) * _w
                            elif _role == "cover":
                                # Hold/cover: read partner showing, stay central+deep.
                                _hx, _hy = getattr(_me_st, "home_x", tx), getattr(_me_st, "home_y", ty)
                                _cover_x = _hx
                                _cover_y = _hy + (34.0 - _hy) * 0.20
                                _cover_nx = (_cover_x if _attacks_right else (105.0 - _cover_x))
                                _ball_nx = ball_x if _attacks_right else (105.0 - ball_x)
                                _cover_nx = min(_cover_nx, max(8.0, _ball_nx - 6.0))
                                _cover_x = _cover_nx if _attacks_right else (105.0 - _cover_nx)
                                _w = max(0.0, min(0.40, CB_SUPPORT_MAX_NUDGE_W * 0.75))
                                tx = tx + (_cover_x - tx) * _w
                                ty = ty + (_cover_y - ty) * _w

        # -- FULLBACK AUTONOMOUS SUPPORT/OVERLAP/UNDERLAP (2026-12-26, OFF) ----
        # Player reads: carrier/ball, lane openness, teammate position, cover,
        # stamina. Decides: show-to-view / hold width / overlap / underlap.
        # No RNG, no script. Engine only moves body.
        # OWN EYES (2026-12-26): every actor in the read comes from
        # fullback_support.build_fb_read -> perception.perceive_offball_scene
        # (cone/range/top-k + actor memory) and ball_vision.perceive_ball.
        # The fullback never reads true opponent/teammate states here; only
        # his own body/home/stamina and what he currently sees or remembers.
        _fb_choice = "hold"
        if (PLOFA_FB_SUPPORT_DECIDE and has_ball and pos in ("LB", "RB")
                and not _pending_active
                and pname != getattr(self, "_dead_ball_owner", None)):
            try:
                from fullback_support import (
                    build_fb_read as _fb_build_read,
                    decide_fb_support_nudge as _fb_decide_nudge,
                )
                _fb_now_s = float(getattr(self.state, "match_clock_s", 0.0) or 0.0)
                _fb_players = {}
                for _ap in self.active_players.get(team, ()):
                    _an = getattr(_ap, "name", "")
                    if _an:
                        _fb_players[_an] = _ap
                _fb_opp = list(self.active_players.get(cross_team, ()))
                _fb_read = _fb_build_read(
                    self, team, cross_team, pname, pos,
                    ball_x, ball_y, _attacks_right,
                    _fb_now_s, _fb_now_s / 60.0,
                    players_by_name=_fb_players,
                    opp_players=_fb_opp,
                )
                if _fb_read is not None:
                    _fb_hx = getattr(st, "home_x", tx)
                    _fb_hy = getattr(st, "home_y", ty)
                    _fb_stam = getattr(st, "stamina_pct", 100.0) or 100.0
                    tx, ty, _fb_choice = _fb_decide_nudge(
                        _fb_read, pos, _attacks_right, tx, ty,
                        _fb_hx, _fb_hy, _fb_stam,
                    )
            except Exception:
                try:
                    import fullback_support as _fbs_probe
                    _fbs_probe._FB_PROBE["errors"] += 1
                except Exception:
                    pass

        # ── STRIKER PIN (2026-12-20, OFF by default) ────────────────
        # In possession the striker holds the shoulder of the second-last
        # opponent (onside) instead of dropping to link: the hold-up run
        # target is ball_x - 6 m and was dragging the ST's receive x back to
        # the ball's depth.  A run in behind sits above the floor; a box
        # arrival sits on it.  Out of possession nothing changes.
        _striker_pinned = False
        if (_position_engine.STRIKER_PIN and has_ball
                and pos in _position_engine.STRIKER_PIN_ROLES
                and not _pending_active
                and pname != getattr(self, "_dead_ball_owner", None)):
            _off = self._ladder_offside_nx(team, _attacks_right)
            tx, ty = _position_engine.striker_pin_target(
                pos, tx, ty, ball_x, _attacks_right, offside_nx=_off)
            _striker_pinned = True
        # (The low block no longer steers here. It substitutes the shape ANCHOR
        # upstream, before the generic compaction, so the whole chain operates
        # on a low block instead of fighting one. See the anchor substitution
        # above and `PositionEngine.low_block_target`.)
        tx = max(0.0, min(105.0, tx))
        ty = max(0.0, min(68.0, ty))
        cx, cy = st.current_x, st.current_y
        # ── PLAYER-READ SHAPE DISCIPLINE (2026-12-28, default ON) ──────
        # Each player holds the lane/line/touchline his role gave him, from
        # his OWN EYES (perceived ball + perceived/remembered actors). This
        # replaces the team smear only for the player's own shape target; the
        # constraints below (set-piece, CB ceiling, rest defence, cover,
        # screen, striker press) stay the engine's backstops. PLOFA_SHAPE_READ=0
        # restores the byte-identical legacy chain.
        _shape_recover_effort = 0.0
        if (pos != "GK" and not _pending_active
                and pname != getattr(self, "_dead_ball_owner", None)):
            try:
                from shape_read import shape_read_enabled as _sr_enabled
                _sr_on = _sr_enabled()
            except Exception:
                _sr_on = False
            if _sr_on:
                try:
                    from shape_read import (
                        ShapeReadState as _SRState,
                        build_shape_read as _sr_build,
                        read_quality as _sr_quality,
                        observe_press_commit as _sr_observe,
                        press_recovery_target as _sr_recover,
                        out_of_possession_target as _sr_drop,
                        cb_in_possession_target as _sr_cb,
                        fb_shape_target as _sr_fb,
                        winger_shape_target as _sr_wg,
                    )
                    if (getattr(self.position_engine, "setpiece_target", None)
                            is not None
                            and self.position_engine.setpiece_target(pname)
                            is not None):
                        _sr_on = False
                except Exception:
                    _sr_on = False
                if _sr_on:
                    try:
                        _sr_state = self._shape_read_state
                        if _sr_state is None:
                            _sr_state = _SRState()
                            self._shape_read_state = _sr_state
                        _sr_players = {}
                        for _ap in self.active_players.get(team, ()):
                            _an = getattr(_ap, "name", "")
                            if _an:
                                _sr_players[_an] = _ap
                        _sr_opp = list(self.active_players.get(cross_team, ()))
                        _sr_now = float(getattr(
                            self.state, "match_clock_s", 0.0) or 0.0)
                        _sr_read = _sr_build(
                            self, team, cross_team, pname, pos,
                            ball_x, ball_y, _attacks_right,
                            _sr_now, _sr_now / 60.0,
                            players_by_name=_sr_players,
                            opp_players=_sr_opp,
                        )
                        if _sr_read is not None:
                            _sr_pl = (_sr_players.get(pname)
                                      or self._player_named(team, pname))
                            _sr_rq = _sr_quality(_sr_pl, st)
                            _sr_stam = 100.0
                            try:
                                if self.sub_controller is not None:
                                    _sst = self.sub_controller.stamina.get(pname)
                                    if _sst is not None:
                                        _sr_stam = float(getattr(
                                            _sst, "current_stamina", _sst))
                            except Exception:
                                _sr_stam = 100.0
                            _sr_home_x = float(getattr(st, "home_x", ax))
                            _sr_home_y = float(getattr(st, "home_y", ay))
                            _sr_press = ((not has_ball)
                                         and math.hypot(
                                             _sr_read.ball_x - cx,
                                             _sr_read.ball_y - cy)
                                         < self._CHASE_TRIGGER)
                            _sr_observe(
                                _sr_state, pname, cx, cy,
                                _sr_home_x, _sr_home_y, _sr_read,
                                _attacks_right, pressing=_sr_press,
                                has_ball=has_ball,
                            )
                            _sr_applied = None
                            if not has_ball:
                                _sr_rec = _sr_recover(
                                    _sr_state, pname, cx, cy, _sr_read,
                                    _attacks_right, _sr_rq,
                                    player=_sr_pl, stamina_pct=_sr_stam,
                                )
                                if _sr_rec is not None:
                                    tx, ty, _shape_recover_effort, _m = \
                                        _sr_rec
                                    _sr_applied = _m
                                else:
                                    _sr_d = _sr_drop(
                                        pos, _sr_home_x, _sr_home_y,
                                        cx, cy, _sr_read, _attacks_right,
                                        _sr_rq,
                                    )
                                    if _sr_d is not None:
                                        tx, ty, _sr_applied = _sr_d
                            elif pos == "CB":
                                tx, ty, _sr_applied = _sr_cb(
                                    _sr_home_x, _sr_home_y, cx, cy,
                                    _sr_read, _attacks_right, _sr_rq,
                                )
                            elif pos in ("LB", "RB"):
                                if _fb_choice in ("hold", "show"):
                                    tx, ty, _sr_applied = _sr_fb(
                                        _sr_home_x, _sr_home_y, cx, cy,
                                        _sr_read, _attacks_right, _sr_rq,
                                    )
                            elif pos in ("LW", "RW"):
                                _run_mode = (
                                    pname_run[3]
                                    if (pname_run is not None
                                        and len(pname_run) >= 4) else None)
                                _sr_w = _sr_wg(
                                    _sr_home_x, _sr_home_y, cx, cy,
                                    _sr_read, _attacks_right, _sr_rq,
                                    run_mode=_run_mode,
                                )
                                if _sr_w is not None:
                                    tx, ty, _sr_applied = _sr_w
                            if _sr_applied is not None:
                                tx = max(0.0, min(105.0, tx))
                                ty = max(0.0, min(68.0, ty))
                    except Exception:
                        try:
                            import shape_read as _sr_mod
                            _sr_mod._SHAPE_PROBE["errors"] += 1
                        except Exception:
                            pass
        # ── OWN-EYES MARKING SYSTEM (default ON auto, owner 2026-12-29) ──
        # Per-defender claims from each man's own read (cone + actor memory):
        # only a perceived attacker can be marked; the target is goal-side of
        # the believed man. Sits after the shape layer (so the marker's own
        # read wins over the zonal drop) and before the constraint backstops.
        # Set-piece marking stays with SetPieceMarkingEngine (skipped below).
        # PLOFA_MARKING_SYSTEM=0 restores the byte-identical legacy path; unset
        # is ON auto (owner decision 2026-12-29).
        _mark_recover_effort = 0.0
        _mark_claim = None
        try:
            import marking_system as _mk_ms
            _mk_on = _mk_ms.marking_enabled()
        except Exception:
            _mk_ms = None
            _mk_on = False
        if _mk_on and (pos in _mk_ms.MARKING_ROLES) and (not _pending_active):
            try:
                if self.position_engine.setpiece_target(pname) is None:
                    _mk_map = self._marking_targets(
                        team, cross_team, ball_x, ball_y, has_ball)
                    if (not has_ball) and pname in _mk_map:
                        _mk_tx, _mk_ty, _mk_claim = _mk_map[pname]
                        tx = max(0.0, min(105.0, float(_mk_tx)))
                        ty = max(0.0, min(68.0, float(_mk_ty)))
                        _mark_claim = _mk_claim
                        _mark_recover_effort = _mk_ms.recovery_effort(
                            _mk_claim, cx, cy)
            except Exception:
                try:
                    _mk_ms._MARK_PROBE["errors"] += 1
                except Exception:
                    pass
        # Checkpoint 38 -- LIVE-TICK SPACING GUARD: redirect this runner's
        # target away from any teammate currently inside LIVE_SEP_MIN of him,
        # so two players never stack on the same socket during a build-up
        # sequence (the per-minute graph repel is too slow at 10Hz).
        tx, ty = self.position_engine.live_spacing_redirect(
            team, cx, cy, tx, ty)
        # ── REST DEFENCE (positional play) ────────────────────────────
        # Last of the four superiority types with no representation here, and
        # the only one that is a CONSTRAINT. Every rule above is a preference
        # toward a socket, so a team whose preferences all point upfield can
        # legally end up with ten men ahead of the ball; this makes that state
        # unreachable.
        #
        # Applied LAST, after every other rule has had its say, because a
        # constraint has to be evaluated against the final target -- clamping
        # earlier would just be undone by CK37/CK38/triangle support, which all
        # steer the same depth axis. A depth clamp, not a blend: blending
        # would let a preference outvote an invariant.
        #
        # Resolved once per tick per team (see _rest_defence_violator) and
        # applied to exactly one player, so a team that has genuinely nobody
        # back is not turned inside out trying to fix it.
        # A pending set-piece slot overrides the shape target AND rest
        # defence: during an attacking corner nobody should be pulled
        # behind the ball, least of all the striker standing on the last
        # man. Placed immediately before rest defence so it wins the way
        # an invariant wins, rather than blending as a preference would.
        _sp_slot = self.position_engine.setpiece_target(pname)
        _cov = {}
        _scr = {}
        _spt: Dict[str, Tuple[float, float]] = {}
        if _sp_slot is not None:
            tx, ty = _sp_slot
        else:
            # The CB ceiling is a SHAPE invariant, not an in-possession
            # preference: gate it on possession and the off-ball anchor (which
            # is the player's own minute-start position) ratchets past it the
            # moment the ball is lost, so a CB who stepped up walks deeper and
            # never returns. Applied in every phase now, exactly like rest
            # defence. Open play only -- a pending set-piece slot took the
            # branch above and is deliberately exempt.
            # A centre-back who holds an own-eyes marking claim tracks the man
            # he has perceived: the ceiling is the unclaimed-shape backstop,
            # not a leash on a marker (the old striker press was likewise
            # applied after the ceiling).  Rest defence, cover and screen are
            # in-possession constraints, so they never collide with a claim;
            # the scripted striker press yields to the marking system entirely.
            if pos == "CB" and _mark_claim is None:
                tx = self.position_engine.cb_advance_clamp(tx, _attacks_right)
            if self._rest_defence_violator(team, ball_x, has_ball) == pname:
                tx, ty = self.position_engine.rest_defence_clamp(
                    tx, ty, ball_x, _attacks_right)
            # ── THE COVER AND THE SCREEN (first / second / third defender) ──
            # Applied AFTER every preference above, for the same reason rest
            # defence is: these are CONSTRAINTS, not preferences, and a blend
            # would let CK38's "spread the pitch under pressure" outvote them.
            # That conflict is the whole point -- when our CB is the ball
            # carrier and is pressed, CK38 sends his partner DEEPER AND WIDER
            # (a 26 m lateral split), while the football says the second
            # defender is ~6 m away, inside the presser.  The cover wins,
            # because it is the invariant and CK38 is the preference.
            # Open play only: a pending set-piece slot took the branch above
            # and is deliberately exempt, like every other shape rule here.
            cov = self.position_engine.cover_target(
                team, ball_x, ball_y, has_ball, _attacks_right)
            _cov = cov
            if cov and pname in cov:
                tx, ty = cov[pname]
            scr = self.position_engine.screen_target(
                team, ball_x, ball_y, has_ball, _attacks_right)
            _scr = scr
            if scr and pname in scr:
                tx, ty = scr[pname]
            # ── THE STRIKER PRESS: THE CENTRE-BACK DUEL ──────────────
            # The league's standing demand: the opposing centre-forward is the
            # most pressed man on the pitch, and the two CBs are the ones who
            # do it. Applied with the cover and the screen and for the same
            # reason — it is a CONSTRAINT, the final say over every preference
            # above (block anchor, compaction, CK38 spread, spacing guard).
            # Resolved once per tick per team and cached: the two CBs must read
            # the SAME assignment, or a per-player recompute can hand each of
            # them the marker's socket and leave the cover unstaffed.
            _spt = self._striker_press_targets(team, ball_x, ball_y, has_ball)
            if _spt and pname in _spt:
                tx, ty = _spt[pname]
        # Fix 7: never aim a man inside a teammate's body. Applied last, so it
        # also separates two players handed the identical pending target by
        # the same event (a duel writes actor and secondary to one metre).
        tx, ty = self.position_engine.separated_target(team, pname, tx, ty)
        # Offball cognition intent (flagged): weak support nudge, no owner override.
        # Explicit precedence: skip roles/contexts owned by active role owners.
        try:
            if (self._offball_cognition_on() and has_ball
                    and _mark_claim is None
                    and getattr(st, "pending_x", None) is None
                    and not self.position_engine.setpiece_active()):
                _owner_active = False
                if pos in ("LB", "RB"):
                    _owner_active = bool(PLOFA_FB_SUPPORT_DECIDE)
                elif pos in ("LW", "RW"):
                    _owner_active = str(os.environ.get("PLOFA_WINGER_READ", "1")).strip().lower() not in ("0", "false", "no")
                elif pos in ("ST", "CF"):
                    _owner_active = str(os.environ.get("PLOFA_STRIKER_READ", "1")).strip().lower() not in ("0", "false", "no")
                elif pos == "CM":
                    _owner_active = str(os.environ.get("PLOFA_MIDFIELD_READ", "1")).strip().lower() not in ("0", "false", "no")
                elif pos == "CAM":
                    _owner_active = True  # CAM pocket owner active
                elif pos == "GK":
                    _owner_active = True
                if not _owner_active:
                    _it = self._offball_intents.get(pname)
                    if isinstance(_it, dict) and _it.get("intent") == "show" and not _it.get("under_pressure"):
                        _bx2, _by2 = float(ball_x), float(ball_y)
                        _dx2, _dy2 = _bx2 - tx, _by2 - ty
                        _d2 = math.hypot(_dx2, _dy2)
                        if _d2 > 1e-6:
                            _step = min(2.0, _d2 * 0.12)
                            tx += _dx2 / _d2 * _step
                            ty += _dy2 / _d2 * _step
        except Exception:
            pass
        dx, dy = tx - cx, ty - cy
        dist = math.hypot(dx, dy)
        tgt = self._top_speed_cache.get(pname, 7.0)
        jog = self._JOG_SPEED.get(pos, 1.8)
        # TRANSITION RUN (OFF by default, see the module constant): a winger
        # recovering into an attack that has moved past him is running, not
        # jogging. Attack-frame coordinates make this direction-safe.
        _transition_run = False
        _winger_read = str(os.environ.get("PLOFA_WINGER_READ", "1")).strip().lower() not in ("0", "false", "no")
        if (PLOFA_TRANSITION_RUN and (not _winger_read)
                and pname != getattr(self, "_dead_ball_owner", None)
                and pos in ("LW", "RW")):
            _ar_tr = self.position_engine.team_attacks_right.get(team, True)
            _me_ax = cx if _ar_tr else (105.0 - cx)
            _ball_ax = bx if _ar_tr else (105.0 - bx)
            _transition_run = needs_transition_run(
                has_ball, pos, _me_ax, _ball_ax)
            if _transition_run:
                _TRANSITION_PROBE["fires"] += 1
                _TRANSITION_PROBE["metres"] += math.hypot(cx - tx, cy - ty)
        ball_dist = math.hypot(bx - cx, by - cy)
        # Involvement gate: when the play is on the FAR side of the pitch a
        # player holds his shape at a light trot rather than tracking the
        # ball across it (real wingers/full-backs don't chase diagonally);
        # full jog / chase bursts only engage when the ball swings into his
        # zone. This is what keeps wide roles' totals around the real
        # ~11.5-12.5 km/90 instead of 16+.
        # OFF-BALL MOVEMENT HONESTY (2026-09-20): both this gate and the
        # chase trigger/resustain act on the PHYSICAL perceived ball (bx,
        # by) -- honest effort: a player who believes the ball is far holds
        # his trot, a wrong belief wastes (or forfeits) the sprint.
        involved = abs(bx - self._minute_start_snapshot.get(pname, (cx, cy))[0]) < 30.0
        if not involved:
            jog = jog * 0.30
        _dist_to_target = math.hypot(tx - cx, ty - cy)
        if _box_run:
            # A box run is a RUN. The generic ladder trots at the role jog
            # speed (~1.8 m/s) and the far-side involvement gate cuts that to
            # 0.54 m/s, so a striker 40 m behind the ball never arrived:
            # measured 33,200 steers with a mean distance-to-target of 32.4 m
            # and a median standing x of 53.8 while the ball was wide in the
            # attacking half. Attacking the penalty area is the one off-ball
            # action that is a sprint, so it gets a run-speed floor.
            # Only force the run while far from the target; once close,
            # normal speed avoids continuous sprinting.
            if _dist_to_target > 6.0:
                jog = max(jog, tgt * 0.72)
        if _transition_run:
            # A transition recovery is also a run (see the module constant):
            # the winger is short of the final third while the attack has
            # already moved beyond him, and the jog ladder would need 18-60 s
            # to cover a recovery the possession finishes in 10-15 s.
            if _dist_to_target > 6.0:
                jog = max(jog, tgt * TRANSITION_RUN_FLOOR)
        if _ladder_run:
            # Holding a ladder band is a run, not a drift: the chain exists so
            # the near forward option is ARRIVED at when the carrier looks up.
            # Same floor as the box run, which is the pattern this copies.
            if _dist_to_target > 6.0:
                jog = max(jog, tgt * _position_engine.LADDER_SPEED_FLOOR)
        if _striker_pinned:
            # The pin target is only useful if the striker ARRIVES at it.
            # Measured with the target floor alone: it bound on 37 % of ST
            # ticks, but the median standing x stayed 54.5 m because the jog
            # ladder covers ~20 m in a 10-15 s possession.  A pin is a run to
            # the line, the same way a box run is a run to the box.
            # Only force the run while far from the pin target; once close,
            # normal speed avoids sprinting for the whole in-possession phase.
            if _dist_to_target > 6.0:
                jog = max(jog, tgt * _position_engine.STRIKER_PIN_SPEED_FLOOR)
        if _shape_recover_effort > 0.0:
            # Press-cycle recovery is a run: work rate / stamina decided the
            # commitment in the player read; the legs have to match it.
            jog = max(jog, tgt * (0.35 + 0.55 * _shape_recover_effort))
        if _mark_recover_effort > 0.0:
            # A beaten / far-from-spot marker has to sprint back to his
            # goal-side spot, not jog; the read decided how hard.
            jog = max(jog, tgt * (0.35 + 0.55 * _mark_recover_effort))
        chasing = (not has_ball) and ball_dist < self._CHASE_TRIGGER
        cst = self._chase_state.setdefault(pname, {"p": 0.0, "t": 0.0, "allow": 0.0})
        if chasing:
            if cst["p"] <= 0.0 and cst["allow"] == 0.0:
                _g_key = (team, round(self.state.match_clock_s * 10.0))
                g = self._team_press_g_cache.get(_g_key)
                if g is None:
                    g = _team_press_g(self, team, ball_x, ball_y, danger_t)
                    self._team_press_g_cache[_g_key] = g
                prob = self._PRESS_PROB.get(pos, 0.60) * g
                # Phase 10 -- position off-ball brain: a LW/RW/CM runner with
                # an evolved press-gate brain replaces the static role rate
                # with its own p(press) over the same off-ball vector it was
                # trained on, still scaled by the team commitment.  Missing
                # position brain / any error => None => keep today's formula.
                _brain_gave = False
                if _OFFBALL_POS_BRAIN_WIRED:
                    _ob = self._offball_press_prob(
                        pname, pos, team, ball_x, ball_y, danger_t)
                    if _ob is not None:
                        prob = _ob * g
                        _brain_gave = True
                if _press_read_on() and not _brain_gave:
                    # The individual's press appetite, not a shared role coin:
                    # work rate/aggression give the will, anticipation and
                    # decisions the timing, stamina/acceleration the legs.
                    _pl = self._player_named(team, pname)
                    try:
                        import defensive_vision as _dv
                        _ready = _dv.press_readiness(_pl)
                    except Exception:
                        _ready = 0.5
                    prob *= (0.55 + 0.90 * _ready)
                cst["allow"] = 1.0 if random.random() < prob else -1.0
            cst["t"] += DT
            if cst["allow"] > 0:
                if cst["t"] < self._CHASE_BURST_T or ball_dist < self._CHASE_RESUSTAIN:
                    cst["p"] = min(1.0, cst["p"] + self._CHASE_RAMP * DT)
                else:
                    cst["p"] = max(0.0, cst["p"] - self._CHASE_LETOFF * DT)
                speed = jog + (tgt * self._CHASE_EFFORT - jog) * cst["p"]
            else:
                cst["p"] = 0.0
                speed = jog
        else:
            cst["p"] = max(0.0, cst["p"] - self._CHASE_LETOFF * DT)
            cst["allow"] = 0.0
            speed = jog
        if _pending_active:
            # Fix 1: a touch assignment is a sprint, not a trot: receptions,
            # duels and close-downs are covered at 85% of top speed, then
            # the existing step = min(speed*DT, dist) still hard-caps every
            # tick at top speed — physical, never a snap.
            speed = max(speed, tgt * 0.85)
        arrive = 2.0
        _slot_dist = math.hypot(tx - cx, ty - cy)
        if _in_block and dist > arrive:
            # Dropping into the block is a DEFENSIVE RECOVERY, not a jog.
            #
            # The generic ladder above gives 0.54 m/s when the ball is on the
            # far side of the pitch, which is fine for holding a shape you are
            # already in and useless for reaching one you are not: measured, the
            # unit assembled 44 m from its own goal when the block slot was
            # 19 m, because the approach was too slow to ever complete and then
            # held position at whatever distance it had reached.
            #
            # A real team that loses the ball drops into its block within a few
            # seconds. Speed is scaled by how far the player still is from his
            # slot, so he covers the last long way and eases in -- and, because
            # it decays to zero at the slot, he still arrives and STOPS rather
            # than jogging past it.
            _recover = min(tgt * self._LB_RECOVER_TOP_FRAC,
                           _slot_dist * self._LB_RECOVER_GAIN)
            speed = max(jog, _recover)

        if _sp_slot is not None and dist > arrive:
            # A corner slot 40 m away is not a shape to hold, it is a
            # race to run. Identical in form to the block recovery
            # above and for the identical stated reason: the generic
            # ladder is a shape integrator, so it trots at 0.54-0.71 m/s
            # and never arrives. Measured at 0.71 m/s over 5.0 s, a
            # 3.5 m gain on a 41.5 m gap -- 28 of 117 assignments moved
            # more than half a metre.
            _run = min(tgt * self._SET_PIECE_APPROACH_TOP_FRAC,
                       _slot_dist * self._SET_PIECE_APPROACH_GAIN)
            speed = max(speed, _run)

        _is_cover = pname in _cov
        _is_screen = pname in _scr
        _is_striker_mark = pname in _spt
        if (_is_cover or _is_screen) and dist > arrive:
            # THE COVER AND THE SCREEN ARE EMERGENCIES, NOT SHAPES.  The
            # generic ladder trots at the role's jog speed, so a socket 22 m
            # away is never reached -- measured, the cover sat a median
            # 22.6 m from the very socket the constraint gave him, so the
            # constraint changed his TARGET and nothing else.  A real cover
            # arriving to support a pressed team-mate sprints; the same
            # reason the block recovery and the set-piece approach raise the
            # speed.  0.75 of top speed is 5.5 m/s.
            if dist > arrive:
                _run = min(tgt * self.position_engine.COVER_APPROACH_TOP_FRAC,
                           dist * self.position_engine.COVER_APPROACH_GAIN)
                speed = max(speed, _run)

        if _is_striker_mark and dist > arrive:
            # The centre-back duel is the same kind of emergency, and the same
            # failure mode applies: a CB whose jog is 1.8 m/s takes 8 s to
            # cross 14 m, so a striker who checks away is marked by a target
            # the CB never reaches. Measured pre-fix: the nearest CB to the
            # opposing striker averaged more than 10 m with the shape target
            # already correct, because the approach never completed.
            _run = min(tgt * self.position_engine.STRIKER_PRESS_TOP_FRAC,
                       dist * self.position_engine.STRIKER_PRESS_GAIN)
            speed = max(speed, _run)

        #: Where the physics should drive this tick. NOT always `(tx, ty)` —
        #: see the patrol branch below. Initialised to the shape slot so a
        #: caller that cannot reach the branches gets the obvious answer.
        _phys_target = (tx, ty)
        if dist > arrive:
            step = min(speed * DT, dist)
            nx = cx + dx / dist * step
            ny = cy + dy / dist * step
            moved = step
            _phys_target = (nx, ny)
        else:
            # Arrived at shape: patrol a small orbit so the player keeps jogging
            # (covering distance) instead of idling at his spot.
            #
            # A low block must not ORBIT ON THE WAY IN: "positions are held,
            # not players tracked, so movement does not break the shape." An
            # orbit from 40 m away means every player is permanently out of
            # position, so the block can never actually assemble -- measured,
            # the unit sat 53 m from its own goal when the block slot was 19 m,
            # not because the target was wrong but because nobody ever stopped
            # moving to reach it. That is why the block RECOVERY above runs
            # before this branch and why it decays to zero at the slot.
            #
            # ONCE ARRIVED, HOWEVER, THE LINE IS HELD, NOT FROZEN. A defender
            # shuffles along his line; he does not stand on one coordinate for
            # half an hour. Measured before this change: 98% of dead-phase
            # block ticks (234,157 of 239,409) were booked as standing because
            # `moved` was hard-zeroed after `step` had already been computed.
            # The shuffle is bounded to 1.0 m around the slot -- tighter than
            # the 2.0 m arrival band, so the line's depth and spacing are
            # untouched -- and runs at 0.55 x jog, i.e. Di Salvo WALKING.
            if _in_block:
                key = "blk:" + pname
                ang = self._patrol.get(key)
                if ang is None:
                    # Deterministic phase: no global-RNG draw (the project's
                    # reproducibility rule), and stable across processes.
                    ang = (sum(ord(c) for c in pname) % 628) / 100.0
                ang += self._BLOCK_SHUFFLE_RATE * DT
                self._patrol[key] = ang
                # PACE comes from the ROLE, not from the ball-side gate. `jog`
                # above can be 0.30 x role (= 0.25 m/s for a far-side CB),
                # which is a SHAPE-HOLDING speed and measures as standing: a
                # defender adjusting his line still takes steps when the ball
                # is on the far side, so the gate must not silence him.
                _base_jog = self._JOG_SPEED.get(pos, 1.5)
                budget = _base_jog * self._BLOCK_SHUFFLE_FRAC * DT
                nx, ny, moved = self._block_shuffle_target(
                    cx, cy, tx, ty, ang,
                    self._BLOCK_SHUFFLE_RATE, self._BLOCK_SHUFFLE_R_M, budget)
                _phys_target = (nx, ny)
            else:
                ang = self._patrol.get(pname, random.random() * 6.283)
                ang += 0.6 * DT
                self._patrol[pname] = ang
                px = ax + 4.0 * math.cos(ang)
                py = ay + 4.0 * math.sin(ang)
                pdx, pdy = px - cx, py - cy
                pd = math.hypot(pdx, pdy)
                step = (jog * 0.8 * DT) if pd <= 0 else min(jog * 0.8 * DT, pd)
                nx = cx + (pdx / pd * step if pd > 0 else 0.0)
                ny = cy + (pdy / pd * step if pd > 0 else 0.0)
                moved = step
                # THE WAYPOINT, NOT THE SLOT.
                #
                # The physics is handed `(tx, ty)` as the *target* — that is
                # what the reaction gate reads, so a genuinely new tactical
                # picture still costs him 0.2 s — but the body is driven to
                # `(nx, ny)`, the endpoint the engine itself decided for this
                # tick. That endpoint is continuous across every branch (run
                # to slot, patrol orbit, block shuffle), so it carries the
                # patrol's distance through with it.
                #
                # Handing the physics the SLOT here instead was measured
                # (2026-11-01): the player converged on the slot, was by then
                # within `reach`, coasted to a halt and stood for the rest of
                # the phase — a winger fell from 9.97 km to 8.00 km and a CB
                # from 8.64 to 6.06, because the orbit is the largest single
                # source of a settled player's distance. Handing it the orbit
                # POINT was worse again: `dist` crosses `arrive` as the orbit
                # grows, the target flips 4 m between slot and orbit, the
                # reaction gate re-arms on every flip and the player chases a
                # stale belief. The endpoint has neither problem.
                _phys_target = (nx, ny)
        spd = (moved / DT) if DT > 0 else 0.0

        # ── CONTINUOUS PHYSICS: physical movement (opt-in) ───────────
        # Everything above is the engine's own step, and it is left exactly as
        # it was. This block REPLACES the resulting position with a kinematic
        # one when -- and only when -- physics is switched on.
        #
        # Why replace rather than adjust: the step above assigns a scalar speed
        # and displaces the player along the straight line to his target, so
        # direction is recomputed from scratch every tick. A player at full
        # pace can reverse instantly, nothing limits how fast his heading
        # swings, `tgt` is DNA-only so his legs never feel fatigue, and a
        # changed target is acted on with no perception cost. None of those are
        # reachable by tweaking a coefficient, because the missing quantity is
        # *velocity state*, not a gain.
        #
        # `speed_cap=spd` IS LOAD-BEARING. `spd` is the speed the ladder above
        # decided on this tick -- jog, the 0.3x far-side gate, the chase ramp,
        # the block recovery, the set-piece approach, the cover run. The
        # physics owns the STEP, the engine owns the PACE, for the same reason
        # it owns the target: only the engine knows the tactical picture.
        #
        # Measured without this cap (2026-11-01): a winger covered 16.7 km and
        # logged 280 sprints in 90 minutes, because every off-ball player
        # accelerated to DNA `max_speed` on every tick -- 0.95 * 8.98 m/s for
        # the whole match. Real is ~11-12.5 km and 20-40 sprints. With the cap
        # the layer adds momentum, fatigue and reaction WITHOUT adding pace.
        #
        # Inert unless MatchConfig.physics_enabled is True, and a physics
        # failure leaves the engine's own step in place rather than dropping
        # the player.
        if self.physics_enabled and self.physics is not None:
            try:
                _phys_step = self.physics.offball_step(
                    pname, (tx, ty), DT, speed_cap=spd,
                    waypoint=_phys_target)
            except Exception:
                _phys_step = None
            if _phys_step is not None:
                nx, ny, moved, spd = _phys_step

        st.current_x, st.current_y = nx, ny
        # Real distance into both the physics store and the legacy drift
        # field (so distance_total stays the comprehensive real total).
        self._record_offball_distance(pname, moved, spd, tgt, DT)
        st.minute_drift_distance += moved

    def _player_named(self, team: str, pname: str):
        """The live PlayerProfile for ``pname``, or None (cheap, called at most
        once per press burst -- not per tick)."""
        for p in self.active_players.get(team, ()):
            if getattr(p, "name", "") == pname:
                return p
        return None

    def _offball_press_prob(self, pname, position, team, ball_x, ball_y,
                            danger_t) -> Optional[float]:
        """p(press) for this runner from the evolved position off-ball brain.

        Wraps offball_brain_wiring.offball_press_prob; any missing brain,
        malformed state or exception yields None (engine keeps the static
        Bernoulli).  Memoized per press window (reset when allow clears)."""
        try:
            import offball_brain_wiring as _obw
            cache = self._offball_press_cache
            key = (pname, round(ball_x), round(ball_y), round(danger_t, 1))
            hit = cache.get(key)
            if hit is None:
                hit = _obw.offball_press_prob(
                    self, pname, position, team, ball_x, ball_y, danger_t,
                    minute=self.state.minute,
                    score_diff=self.state.home_goals - self.state.away_goals,
                )
                cache[key] = hit
            return hit
        except Exception:
            return None

    def _sample_run_tracking(self, t: float, home_has_ball: bool) -> None:
        """Checkpoint 39 -- feed the run tracker one 10 Hz sample of every
        in-possession outfield player (the tracker itself resets segments
        across possession flips and sample gaps)."""
        if self.run_tracker is None or self.position_engine is None:
            return
        bx, by = self.state.last_ball_x, self.state.last_ball_y
        if bx is None or by is None:
            return
        # A set piece is a DEAD BALL. Do not sample runs while one is
        # pending: the six observed types describe movement relative
        # to the ball during LIVE play, and filing "centre-back
        # shuffled to his marker" as a support run is precisely how
        # `support` became 95% of every run before.
        #
        # Distance is deliberately NOT suppressed -- it accrues through
        # `record_physics_distance` in `_offball_move_player`, which
        # runs regardless. So a corner approach counts as distance
        # covered and NOT as a run, which is the answer.
        if getattr(self, "_dead_ball", False) or self.position_engine.setpiece_active():
            return
        home = self.config.home_team
        team = home if home_has_ball else self.config.away_team
        attacks_right = self.position_engine.team_attacks_right.get(team, True)
        for pname in self.position_engine.team_rosters.get(team, []):
            st = self.position_engine.states.get(pname)
            if st is None or getattr(st, "position", "") == "GK":
                continue
            if st.current_x is None or st.current_y is None:
                continue
            self.run_tracker.sample(
                t, pname, st.current_x, st.current_y, bx, by,
                attacks_right, team, True)

    def get_run_profile(self) -> Dict[str, Dict[str, int]]:
        """Checkpoint 39 -- per-player off-ball run counts, six types:
        advance / overlap / underlap / far_side / forward / support."""
        return self.run_tracker.profile() if self.run_tracker else {}

    @staticmethod
    def _track_at(track, t: float):
        """Linear interpolation of a chain's ball path at absolute time ``t``.

        ``track`` is a list of ``(t, x, y, kind)`` samples on the global clock,
        monotonic but not necessarily evenly spaced (a carry samples finer than
        a pass). Returns ``(x, y, kind)``.
        """
        if not track:
            return None
        if t <= track[0][0]:
            return track[0][1], track[0][2], track[0][3]
        if t >= track[-1][0]:
            return track[-1][1], track[-1][2], track[-1][3]
        lo, hi = 0, len(track) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if track[mid][0] <= t:
                lo = mid + 1
            else:
                hi = mid - 1
        a = track[hi]
        b = track[min(lo, len(track) - 1)]
        span = b[0] - a[0]
        f = 0.0 if span <= 1e-9 else (t - a[0]) / span
        f = min(1.0, max(0.0, f))
        return (a[1] + (b[1] - a[1]) * f,
                a[2] + (b[2] - a[2]) * f,
                a[3] if f < 0.5 else b[3])

    def _pull_carrier(self, ball_x: float, ball_y: float, DT: float) -> None:
        """Put the nearest on-ball man ON the ball (Fix 9).

        The chain's ball path is computed before the bodies are integrated, so
        the integrator used to read the ball at the chain's END coordinate for
        every tick of the live window. A carry therefore appeared on the
        broadcast as the ball travelling 15 m on its own while its "carrier"
        jogged to a stale target 8-10 m behind (measured on the replay: the
        worst carry window had the nearest body 9.7 m away for the whole
        dribble).

        A dribbled ball must have a man on it. This gives the closest on-ball
        player the ball itself as his pending target, so the NORMAL integrator
        walks him onto it -- at his own pace, with his metres booked once, by
        the same code path as every other off-ball step. Nothing is teleported
        and nothing is double-counted. A ball in flight is not pulled: the
        caller only invokes this on ``carry`` samples.
        """
        if not self._on_ball_this_minute:
            return
        best = None
        for name in self._on_ball_this_minute:
            st = self.position_engine.states.get(name)
            if st is None or st.current_x is None or st.current_y is None:
                continue
            d = math.hypot(st.current_x - ball_x, st.current_y - ball_y)
            if d <= 15.0 and (best is None or d < best[1]):
                best = (name, d)
        if best is None:
            return
        name, d = best
        # Inside the integrator's own 2 m arrival dead band: leave him alone so
        # he is not handed a target he would clear on the same tick.
        if d <= 1.2:
            return
        st = self.position_engine.states[name]
        st.pending_x = ball_x
        st.pending_y = ball_y
        st.pending_ticks = 0

    def _send_retriever(self, ball_x: float, ball_y: float,
                       home_has_ball: bool) -> None:
        """Send one man to collect a loose ball (Fix 9b).

        The continuity bridge rolls the ball from where the last action left it
        to where the next restart happens. That roll is real ball travel with a
        real duration, so a body has to be attached to it or the broadcast
        shows a ball wandering around an empty pitch -- the user's "the ball is
        continuing play as no one is on the pitch". The nearest outfield man of
        the side taking the restart walks over and collects it; the ball then
        arrives at his feet instead of at an anonymous spot.
        """
        home, away = self.config.home_team, self.config.away_team
        pref = home if home_has_ball else away
        other = away if pref == home else home
        for team in (pref, other):
            best = None
            for n in self.position_engine.team_rosters.get(team, []):
                st = self.position_engine.states.get(n)
                if st is None or st.current_x is None or st.current_y is None:
                    continue
                if getattr(st, "position", "") == "GK":
                    continue
                d = math.hypot(st.current_x - ball_x, st.current_y - ball_y)
                if best is None or d < best[1]:
                    best = (n, d)
            if best is not None:
                if best[1] > 1.2:
                    st = self.position_engine.states[best[0]]
                    st.pending_x = ball_x
                    st.pending_y = ball_y
                    st.pending_ticks = 0
                return

    #: How far a defensive-block adjustment may move a man in one call. The
    #: once-a-minute block pass is a geometry decision; a body covers ground at
    #: running pace, so anything beyond ~1.2 m is handed to the integrator as
    #: a pending target instead of being written in one instant.
    BLOCK_MAX_STEP_M = 1.2

    def _clamp_block_step(self, before: dict) -> None:
        """Fix 12: bound what `defensive_block` may move in a single call.

        `defensive_block` pulls each man a fraction of the way to his mark,
        which is the right final geometry but an instantaneous 15-20 m write on
        the broadcast (measured 17.4 m between two 0.1 s samples). The first
        `BLOCK_MAX_STEP_M` of the adjustment is applied now; the intended spot
        becomes a pending target that the 10 Hz integrator serves at running
        pace. A man already carrying a touch target keeps it -- the ball
        outranks the shape.
        """
        for name, (bx, by) in (before or {}).items():
            st = self.position_engine.states.get(name)
            if st is None:
                continue
            dx, dy = st.current_x - bx, st.current_y - by
            d = math.hypot(dx, dy)
            if d <= self.BLOCK_MAX_STEP_M:
                continue
            if getattr(st, "pending_x", None) is None:
                st.pending_x, st.pending_y = st.current_x, st.current_y
                st.pending_ticks = 0
            f = self.BLOCK_MAX_STEP_M / d
            st.current_x = bx + dx * f
            st.current_y = by + dy * f

    def _offball_run(self, duration_s: float, home_has_ball: bool,
                     track=None, already_integrated=None) -> None:
        """Jog every off-ball player for ``duration_s`` of LIVE play (during an
        episode), without advancing the global clock -- the episode already did.
        This is what makes off-ball distance real during possession/duels, not
        just during dead time.

        ``track`` is the chain's ball path as absolute (t, x, y) samples. When
        supplied, every tick reads the ball where it ACTUALLY is at that
        instant instead of pinning it to where the chain ended, and a
        dribble-pace ball gets its carrier put on it (Fix 9). During a pass the
        ball is in flight and nobody is pulled to it.

        ``already_integrated`` maps a player name to the (t0, t1) clock window
        whose motion a synchronous set-piece run-in has ALREADY integrated
        inside the chain. Those men are neither moved nor re-sampled inside
        that window; the rest of the window is integrated normally.
        """
        if duration_s <= 0:
            return
        DT = 0.1
        ticks = max(1, int(round(duration_s / DT)))
        home, away = self.config.home_team, self.config.away_team
        danger = {
            home: self.threat.danger_at(home),
            away: self.threat.danger_at(away),
        }
        cross_team = self.state.cross_team if self.state.cross_active else ""
        # GPS: use a local, continuously-advancing timebase through the live
        # window so the raw log stays monotonic at 10 Hz and aligned with the
        # global clock (the global clock was already advanced by `duration_s`,
        # and only advances once per chain, not per tick, so it would repeat).
        # The live window spans [clock - duration_s, clock].
        t0 = self.state.match_clock_s - duration_s
        # The pending set-piece window is consumed PER SUB-TICK inside the loop
        # below, not here. Consuming the whole budget at the top zeroed it
        # before the first `setpiece_target()` lookup, so a 5 s corner window
        # was live for exactly one 0.1 s step and then every player fell back
        # to his shape anchor -- measured 0.93 m/s against a 39 m median gap.
        # The flag is captured HERE because it describes the whole run.
        self._dead_ball = self.position_engine.setpiece_active()
        if self.gps is not None:
            self.gps.begin_minute(self.state.minute, t0)
        # On-ball players move via possession-episode traces that are ingested
        # separately; their end-of-chain position syncs are position jumps we
        # must not re-derive as distance/sprints from the position gap.
        skip = set(self._on_ball_this_minute) if self.gps is not None else None
        # Fix 11c: a set-piece run-in already integrated these men over the
        # jostle window INSIDE the chain. Advancing the clock over the same
        # seconds must not move them a second time -- doing so booked two
        # runs' distance in one window and wrote two contradictory position
        # streams for the same timestamps (measured: 42.5 m of run-in plus
        # 12 m of drift, and a 45 m disagreement between them at one instant).
        # The window is per-player: {name: (t_start, t_end)}. They are frozen
        # only for the seconds the run-in already covered; the rest of the
        # chain window integrates them normally, from where they arrived.
        frozen = dict(already_integrated or {})
        self._frozen_players = frozen
        try:
            self._offball_run_ticks(duration_s, DT, ticks, t0, home, away,
                                    home_has_ball, track, danger, cross_team,
                                    skip, frozen)
        finally:
            self._frozen_players = None

    def _offball_cognition_on(self) -> bool:
        import os
        return os.environ.get("PLOFA_OFFBALL_COGNITION", "0") == "1"

    def _update_offball_cognition_tick(self, tick_t: float, home: str, away: str,
                                       home_has_ball: bool, ball_x: float, ball_y: float) -> None:
        """Logical-parallel offball cognition layer (flagged).

        Sequential loop, independent per-player state: each outfield player gets
        an own-eyes+memory scene and a small support intent snapshot. No ball
        events emitted; data only. Deterministic order.

        Only players near the play are updated (like real footballers: you read
        the game when the play is around you). Far players keep their last
        snapshot until play comes close.
        """
        if not self._offball_cognition_on():
            return
        if self._offball_cognition_seq == self._offball_tick_seq:
            return
        self._offball_cognition_seq = self._offball_tick_seq
        try:
            from perception import perceive_offball_scene as _scene
        except Exception:
            return
        pe = self.position_engine
        minute = float(getattr(self.state, "current_minute", 0.0) or 0.0)
        intents = self._offball_intents
        # Expose to decision layers (read-only consumption) without signature churn.
        try:
            pe._offball_intents = intents
            pe._offball_intents_ts = float(tick_t)
        except Exception:
            pass
        near_play_m = float(os.environ.get("PLOFA_OFFBALL_COGNITION_NEAR_M", "28.0"))
        for team in (home, away):
            has_ball = (team == home) == home_has_ball
            opp_team = away if team == home else home
            attacks_right = bool(pe.team_attacks_right.get(team, True))
            roster = list(pe.team_rosters.get(team, []))
            players = list(self.active_players.get(team, []))
            opp_players = list(self.active_players.get(opp_team, []))
            by_name = {getattr(p, "name", ""): p for p in players}
            for pname in roster:
                st = pe.states.get(pname)
                if st is None or st.current_x is None:
                    continue
                pos = str(getattr(st, "position", "") or "")
                if pos == "GK":
                    continue
                player = by_name.get(pname)
                if player is None:
                    continue
                # Cheap proximity gate: only read when play is nearby.
                ball_dist = math.hypot(float(st.current_x) - float(ball_x), float(st.current_y) - float(ball_y))
                if ball_dist > near_play_m:
                    continue
                try:
                    seen_tms, known_defs, perceived, meta = _scene(
                        player, float(st.current_x), float(st.current_y),
                        players, opp_players, pe, attacks_right,
                        return_meta=True, ball_x=float(ball_x), ball_y=float(ball_y),
                        match_minute=minute, now_s=float(tick_t))
                except Exception:
                    continue
                under_pressure = False
                for d in (known_defs or []):
                    dname = getattr(d, 'name', '')
                    if not dname:
                        continue
                    try:
                        dx, dy = perceived.get_position(dname)
                        if math.hypot(float(dx) - float(st.current_x), float(dy) - float(st.current_y)) <= 3.0:
                            under_pressure = True
                            break
                    except Exception:
                        continue
                if not has_ball:
                    intent = "press" if ball_dist < 12.0 else "cover"
                else:
                    if under_pressure:
                        intent = "hold"
                    elif ball_dist < 25.0:
                        intent = "show"
                    else:
                        intent = "hold"
                motion = (0.0, 0.0, 0.0)
                try:
                    motion = perceived.motion_cue(pname)
                except Exception:
                    pass
                intents[pname] = {
                    "ts": float(tick_t),
                    "team": team,
                    "has_ball": bool(has_ball),
                    "intent": intent,
                    "ball_dist": round(ball_dist, 2),
                    "seen_tms": len(seen_tms or []),
                    "known_defs": len(known_defs or []),
                    "under_pressure": bool(under_pressure),
                    "motion": motion,
                    "memory": int((meta or {}).get("memory", 0) or 0),
                }

    def _offball_run_ticks(self, duration_s, DT, ticks, t0, home, away,
                           home_has_ball, track, danger, cross_team,
                           skip, frozen) -> None:
        """The per-tick body of `_offball_run` (split out so the frozen-window
        bookkeeping can be released in a `finally`)."""
        ball_x, ball_y = self.state.last_ball_x, self.state.last_ball_y
        _recover_vert = (_position_engine.player_z_enabled()
                         or _position_engine.contact_z_enabled())
        for i in range(ticks):
            _tick_t = t0 + (i + 1) * DT
            if _recover_vert:
                _position_engine.recover_vertical_states(
                    self.position_engine.states, _tick_t)
            # Spend the set-piece window as the integrated time actually
            # elapses, so `setpiece_target()` stays live for every one of the
            # `ticks` steps it was opened for and closes on the last one.
            if self.position_engine.setpiece_active():
                self.position_engine.tick_setpiece(DT)
            # Team-wide per-tick decisions (rest defence) are resolved once and
            # read by both teams below, so the tick needs an identity of its
            # own. match_clock_s does not supply one: this loop advances it
            # outside, so it is constant for every tick here.
            self._offball_tick_seq += 1
            # Ball velocity decays per tick so anticipation lead-time
            # tapers off as the ball settles (2026-10-27).
            self._ball_vx *= 0.97
            self._ball_vy *= 0.97
            # ── FIX 9: READ THE BALL WHERE IT ACTUALLY IS ───────────────
            # This used to hold the chain's END coordinate for the whole
            # window, so every body reacted to a ball that had not happened
            # yet and a carry was drawn as the ball racing away from its
            # carrier. With the chain's own samples we can interpolate the
            # true position each tick, and give a dribble-pace ball to the
            # man carrying it.
            if track:
                _bt = self._track_at(track, _tick_t)
                if _bt is not None:
                    ball_x, ball_y, _bkind = _bt
                    if _bkind == "carry":
                        self._pull_carrier(ball_x, ball_y, DT)
                    elif _bkind == "fetch":
                        self._send_retriever(ball_x, ball_y, home_has_ball)
            # Logical-parallel offball cognition layer (data only, flagged).
            # Throttled to every 3rd offball tick (real-life tick cadence
            # is 10 Hz; cognition is a low-rate layer).
            if i % 3 == 0:
                self._update_offball_cognition_tick(_tick_t, home, away, home_has_ball, ball_x, ball_y)
            for team in (home, away):
                has_ball = (team == home) == home_has_ball
                for pname in self.position_engine.team_rosters.get(team, []):
                    _fw = frozen.get(pname)
                    if (_fw is not None
                            and _fw[0] < _tick_t <= _fw[1] + 1e-6):
                        continue
                    self._offball_move_player(
                        pname, team, ball_x, ball_y, has_ball,
                        danger.get(team, 0.0), cross_team, DT)
                # Checkpoint 37 -- SWEEPER-KEEPER BUILD-OUT: while this team
                # possesses inside its own two-thirds the keeper slides to a
                # ~24m socket so the CB/CDM/FB always has a genuinely SHORT
                # back bump (the 30m gate keeps feeding healthy and short).
                if has_ball:
                    _pert = self.position_engine.team_attacks_right.get(team, True)
                    _gk_t = self.position_engine.gk_build_up_advance(
                        team, ball_x, ball_y, True, _pert)
                    if _gk_t is not None:
                        for _gn in self.position_engine.team_rosters.get(team, []):
                            _gs = self.position_engine.states.get(_gn)
                            if _gs is None or getattr(_gs, "position", "") != "GK":
                                continue
                            _fw = frozen.get(_gn)
                            if (_fw is not None
                                    and _fw[0] < _tick_t <= _fw[1] + 1e-6):
                                break
                            _gxp = self.position_engine.GK_BUILD_UP_PULL
                            _gs.current_x += (_gk_t[0] - _gs.current_x) * _gxp
                            _gs.current_y += (_gk_t[1] - _gs.current_y) * _gxp
                            break
            # Fix 7 (position level): every mover has had its say for this
            # tick, so enforce the body invariant on the COORDINATES. Without
            # this, constraints applied after `separated_target` (CB ceiling,
            # rest defence, cover, block shuffle, compaction) can hand two
            # teammates one post -- measured at 0.00 m apart.
            if not self.position_engine.setpiece_active():
                for _t in (home, away):
                    self.position_engine.separate_bodies(_t)
            # Checkpoint 39 -- OFF-BALL RUN TRACKING: sample the possessing
            # team's outfield players once per tick (classification happens
            # inside RunTracker against the previous sample).
            self._sample_run_tracking(_tick_t, home_has_ball)
            if i % 2 == 0:
                self._record_player_tick(_tick_t, home, away)
            if self.gps is not None:
                self.gps.record_tick(
                    self.state.minute, _tick_t, self.position_engine,
                    home, away, ball_x, ball_y,
                    skip_accumulate=skip)

    def _nearest_pickup_candidate(self, ball_x, ball_y, home_has_ball):
        """Nearest outfield man of the side in possession to a resting ball.

        Returns ``(name, distance)`` -- the man who goes and gets it. Falls
        back to the other side so a loose ball is never left unattended.
        Prefers a player with a usable own-eyes ball read when available.
        """
        home, away = self.config.home_team, self.config.away_team
        pref = home if home_has_ball else away
        other = away if pref == home else home
        try:
            from ball_vision import perceive_ball as _pb
        except Exception:
            _pb = None
        pe = self.position_engine
        minute = float(getattr(self.state, "current_minute", 0.0) or 0.0)
        for team in (pref, other):
            ranked = []
            for n in pe.team_rosters.get(team, []):
                st = pe.states.get(n)
                if st is None or getattr(st, "position", "") == "GK":
                    continue
                d = math.hypot(st.current_x - ball_x, st.current_y - ball_y)
                ranked.append((d, n, st))
            ranked.sort(key=lambda t: t[0])
            if not ranked:
                continue
            best = (ranked[0][1], ranked[0][0])
            if _pb is not None:
                attacks_right = bool(pe.team_attacks_right.get(team, True))
                for d, n, st in ranked[:6]:
                    player = next((p for p in self.active_players.get(team, []) if getattr(p, "name", "") == n), None)
                    if player is None:
                        continue
                    try:
                        _bx, _by, seen, _sig = _pb(self, n, player, attacks_right, float(ball_x), float(ball_y), minute)
                    except Exception:
                        seen = True
                    if seen:
                        best = (n, d)
                        break
            return best
        return None

    def _continuous_offball_phase(self, minute: int, home_has_ball: bool,
                                  gd_home_now: float,
                                  danger: Dict[str, float]) -> None:
        """Integrate every off-ball player at 10 Hz for the remainder of the
        minute so the whole match lives on one continuous clock.

        This phase covers the DEAD time between episodes; the live-play window
        is covered by ``_offball_run`` (called from ``_absorb_motion``). The
        clock advances by dt every tick and the ball is logged as 'rest', which
        fills the dead time so ``match_ball_path`` spans the full 90' with no
        gaps.
        """
        DT = 0.1
        elapsed = self.state.match_clock_s - self._minute_start_clock
        remaining = max(0.0, 60.0 - elapsed)
        ticks = max(1, int(round(remaining / DT)))

        home = self.config.home_team
        away = self.config.away_team
        cross_team = self.state.cross_team if self.state.cross_active else ""
        # GPS: on-ball players' distance is already booked by the episode
        # trace, and their end-of-chain position sync lands on the FIRST dead
        # tick, so the DELTA sampler must not re-derive that sync as movement.
        # That is a GPS-only concern: `_offball_move_player` books its own
        # STEP (not a position delta), so it is safe to integrate them here.
        # The off-ball integrator must include them: no episode trace covers
        # the dead phase, and excluding them froze a CM for ~55 s after a pass
        # (27,773 of his 36,561 excluded ticks were dead-phase).
        skip = set(self._on_ball_this_minute) if self.gps is not None else None

        # Ball velocity is zero during dead time (ball is stationary),
        # so anticipation lead-time has no effect between episodes.
        self._ball_vx = 0.0
        self._ball_vy = 0.0

        # ── FIX 6: THE BALL ALWAYS HAS A MAN ─────────────────────────────
        # The dead phase used to log the ball as a motionless 'rest' at
        # `last_ball_x/y` for the entire remainder of the minute, and sent
        # nobody to it. Measured on the broadcast fixture's replay: 227
        # dead-ball runs >= 5 s covering 58.8% of the match, the longest 51 s,
        # with the nearest body 3-5 m away and doing something else. On screen
        # that is a ball abandoned on the grass that suddenly comes to life
        # when the next chain starts.
        #
        # A real dead ball always has a man on it: he walks over, picks it up
        # and carries it to the restart. So the nearest man of the side in
        # possession is sent for it, and once he has it the ball travels at
        # his feet while he walks himself back into shape. Nothing is invented:
        # the ball only ever moves as fast as the man carrying it, and the
        # distance he covers is booked by the same integrator as everyone
        # else's.
        ball_x = self.state.last_ball_x
        ball_y = self.state.last_ball_y
        self._dead_ball_owner = None
        self._dead_ball_carried = False
        if not self.position_engine.setpiece_active():
            _ob = self._nearest_pickup_candidate(ball_x, ball_y, home_has_ball)
            if _ob is not None:
                self._dead_ball_owner = _ob[0]
                if _ob[1] > 2.5:
                    _ost = self.position_engine.states.get(_ob[0])
                    if _ost is not None:
                        _ost.pending_x = ball_x
                        _ost.pending_y = ball_y
                        _ost.pending_ticks = 0

        _recover_vert = (_position_engine.player_z_enabled()
                         or _position_engine.contact_z_enabled())
        for ti in range(ticks):
            ball_x = self.state.last_ball_x
            ball_y = self.state.last_ball_y
            if _recover_vert:
                _position_engine.recover_vertical_states(
                    self.position_engine.states, self.state.match_clock_s + DT)
            self._offball_tick_seq += 1
            for team in (home, away):
                has_ball = (team == home) == home_has_ball
                for pname in self.position_engine.team_rosters.get(team, []):
                    self._offball_move_player(
                        pname, team, ball_x, ball_y, has_ball,
                        danger.get(team, 0.0), cross_team, DT,
                        include_on_ball=self._DEAD_TIME_ON_BALL)
            # Fix 7 (position level) -- same invariant during dead phases.
            if not self.position_engine.setpiece_active():
                for _t in (home, away):
                    self.position_engine.separate_bodies(_t)
            # FIX 6 cont'd -- a collected ball stays at the carrier's feet.
            _on = self._dead_ball_owner
            if _on is not None:
                _ost = self.position_engine.states.get(_on)
                if _ost is not None:
                    _od = math.hypot(_ost.current_x - ball_x,
                                     _ost.current_y - ball_y)
                    if not self._dead_ball_carried and _od <= 2.5:
                        self._dead_ball_carried = True
                    if self._dead_ball_carried and _od > 1e-6:
                        _ux = (ball_x - _ost.current_x) / _od
                        _uy = (ball_y - _ost.current_y) / _od
                        _gx = _ost.current_x + _ux * 0.45
                        _gy = _ost.current_y + _uy * 0.45
                        _gd = math.hypot(_gx - ball_x, _gy - ball_y)
                        _cap = (self._top_speed_cache.get(_on, 7.0)
                                * 0.85 * DT)
                        if _gd > 1e-9:
                            _st = min(_gd, _cap)
                            ball_x += (_gx - ball_x) / _gd * _st
                            ball_y += (_gy - ball_y) / _gd * _st
                            self.state.last_ball_x = ball_x
                            self.state.last_ball_y = ball_y
                            # Keep the ball-path cursor in agreement, or the
                            # next chain's fetch bridge would drag the ball
                            # back to where it rested before the man picked it
                            # up -- a visible snap backwards.
                            self._last_path_x = ball_x
                            self._last_path_y = ball_y
            # Checkpoint 39 -- keep run segments alive through dead-time
            # possession too (the tracker's GAP_S guard bridges any break).
            self._sample_run_tracking(self.state.match_clock_s, home_has_ball)
            self.state.match_clock_s += DT
            if ti % 10 == 0:
                self._append_ball_point(
                    self.state.match_clock_s, ball_x, ball_y, "rest",
                    self.state.possession_team or "")
            if ti % 2 == 0:
                self._record_player_tick(self.state.match_clock_s, home, away)
            if self.gps is not None:
                self.gps.record_tick(
                    minute, self.state.match_clock_s, self.position_engine,
                    home, away, ball_x, ball_y,
                    skip_accumulate=skip)

    def _maybe_loose_ball(
        self, minute, shot_result, attacking_team, defending_team,
        att_players, def_players, attacks_right,
    ) -> bool:
        """#4 -- after a saved/blocked shot the ball is a LIVE loose entity that
        nearby players race for on the continuous clock (resolve_loose_ball).
        We resolve who wins it and fold the scramble onto the global timeline
        + possession clock, so second balls are no longer teleported away.

        Returns True when the match ended (an own goal off the second-ball
        clearance) so the caller can stop the minute.
        """
        from possession_physics import PossessionEpisode
        from event_chain import ChainDispatcher, BaseChain, EventType as ET
        saved = any(
            getattr(e.event_type, "name", "")
            in ("SHOT_SAVED", "SHOT_BLOCKED")
            for e in shot_result.events
        )
        if not saved or self.position_engine is None:
            return False
        sx = sy = None
        ox = None
        for e in shot_result.events:
            if getattr(e.event_type, "name", "") in ("SHOT_SAVED", "SHOT_BLOCKED"):
                sx = e.end_x if e.end_x is not None else e.location_x
                sy = e.end_y if e.end_y is not None else e.location_y
                ox = e.location_x if ox is None else ox
        if sx is None:
            sx, sy = self.state.last_ball_x, self.state.last_ball_y
        # A SAVE's end point is the goal mouth, so "in the box" is true for a
        # 30-metre daisy-cutter too. A second-ball clearance only exists when
        # the shot itself was struck from inside the box -- that is the
        # scramble. A long-range save is the keeper's ball.
        shot_from_box = ox is not None and (
            (ox >= 83.0) if attacks_right else (ox <= 22.0))
        att_m = [BaseChain._moving_player(p, self.position_engine)
                 for p in att_players if getattr(p, "position", "") != "GK"]
        defe_m = [BaseChain._moving_player(p, self.position_engine)
                  for p in def_players if getattr(p, "position", "") != "GK"]
        ep = PossessionEpisode()
        winner = ep.resolve_loose_ball(sx, sy, att_m, defe_m)
        team = attacking_team if winner == "attack" else defending_team

        # Fold the scramble onto the single global match timeline (#1/#4).
        base = self.state.match_clock_s
        for p in ep.ball_path:
            self._append_ball_point(
                base + float(p.get("t", 0.0)),
                float(p.get("x", sx)), float(p.get("y", sy)),
                "loose", team)
        self.state.match_clock_s += ep.elapsed
        if ep.ball_path:
            _lp = ep.ball_path[-1]
            self._last_path_x = float(_lp.get("x", self._last_path_x))
            self._last_path_y = float(_lp.get("y", self._last_path_y))
        self._credit_possession(team, ep.elapsed, None)

        ball_ev = getattr(ET, "BALL_RECOVERY", None)
        if ball_ev is not None:
            self.timeline.append(MatchEvent(
                minute=minute, second=int(self.state.match_clock_s % 60),
                event_type=ball_ev, team=team, player="",
                location_x=sx, location_y=sy,
                phase=self.state.phase, game_state=self.state.game_state,
            ))
        return self._maybe_second_ball_clearance(
            minute, sx, sy, team, attacking_team, defending_team,
            att_players, def_players, attacks_right,
            shot_from_box=shot_from_box,
        )

    def _maybe_second_ball_clearance(self, minute, sx, sy, winning_team,
                                     attacking_team, defending_team,
                                     att_players, def_players,
                                     attacks_right, shot_from_box=True) -> bool:
        """THE SECOND-BALL CLEARANCE SITE (lever 2, 2026-12-04).

        A save or a block in the box rarely ends the danger: the ball spills
        to a loose man and the first defender to it hammers it away. The
        engine had no such site — ``CLEARANCE`` was only emitted from a WON
        aerial on a cross/corner/long throw — so a defender standing in his
        own six-yard box with a loose second ball logged a PASS or a TACKLE,
        never a clearance. Measured over 108 stored matches: 2,725 clearance
        events, of which 37% were in the box and none came from a rebound.

        Gated on the DEFENCE winning the loose ball INSIDE its own box (the
        attacking team winning it is a shooting chance, not a clearance).
        The act is the same danger-scaled choice ``_defensive_recovery``
        gives deep turnovers — the brain owns the verb.

        ``PLOFA_SECOND_BALL=0`` switches the site off for A/B work.
        Returns True when the match ended.
        """
        if os.environ.get("PLOFA_SECOND_BALL", "1") == "0":
            return False
        if winning_team != defending_team:
            return False
        if not shot_from_box:
            return False
        # The defending team's own box sits at the goal it defends, which is
        # the box the ATTACKING team attacks toward.
        in_own_box = (sx >= 83.0) if attacks_right else (sx <= 22.0)
        if not in_own_box:
            return False
        # A SAVE's end point is the GOAL MOUTH, not where the ball spilled.
        # Clamp the clearance origin into the six-yard box so the hoof starts
        # where a defender can actually play it.
        sx = min(sx, 99.5) if attacks_right else max(sx, 5.5)
        # Own-eyes read by the nearest defender (legacy omniscient danger when
        # PLOFA_DEF_VISION=0).
        danger, perception_mult, read_meta, _read = self._perceived_danger(
            defending_team, sx, sy, attacks_right)
        # A box rebound is a scramble, not a rare event: most spills are
        # hacked clear.  The attempt is keyed to the material situation; the
        # believed danger still steers the act.
        _urgency = self._attempt_danger(defending_team, danger)
        prob = 0.55 + min(0.25, _urgency / 400.0)
        if not self._recovery_commit(
                defending_team, sx, sy, _read, def_players, minute,
                mode="race", legacy_prob=prob):
            return False
        return self._defensive_act_at(
            minute, attacking_team, defending_team,
            att_players, def_players, attacks_right,
            sx, sy,
            ball_aerial=False,          # a rebound is at ground level
            ball_z=None,
            danger=danger, perception_mult=perception_mult,
            def_avg_stamina=None,
            fallback="clearance", site="second_ball",
            read_meta=read_meta,
            read=_read,
        )

    def _run_minute(self, minute: int):
        """Kept for API symmetry; the real driver is the closure in simulate()."""
        raise NotImplementedError

    # ─────────────────────────────────────────────────────────────
    # EXTRA TIME + PENALTY SHOOTOUT (audit §16 phase 5, plan §10/§11)
    # ─────────────────────────────────────────────────────────────
    #
    # Everything in this block is behind `config.extra_time` /
    # `config.penalties`, both of which default to False. A 26/27 league match
    # never enters it, so its output is byte-identical to before (plan §19).
    #
    # TWO DESIGN RULES, both load-bearing:
    #
    # 1. The shootout draws from `_COSMETIC_RNG`, the dedicated cosmetic
    #    stream, NOT the football RNG. A penalty shootout is the resolution of a
    #    tie, not part of the football -- if it consumed the seeded sequence it
    #    would change every event after it and destroy reproducibility. This is
    #    the same discipline already used for goal-celebration durations.
    #
    # 2. Extra time runs through the SAME `_run_minute` closure as the first 90.
    #    There is no second, simplified "cup mode" -- the same brains, chains,
    #    physics and substitutions play out, on tired legs.

    #: Real extra time is two 15-minute periods with a short break between.
    EXTRA_TIME_PERIOD_MINUTES = 15
    #: The break before the second ET period buys far less than half-time's 18%.
    EXTRA_TIME_BREAK_RECOVERY = 0.06
    #: Standard shootout: five kicks each, then sudden death.
    SHOOTOUT_INITIAL_KICKS = 5

    def _extra_time_needed(self) -> bool:
        """A tie is level after 90 (+added) and the competition allows ET."""
        return self.config.extra_time and \
            self.state.home_goals == self.state.away_goals

    def _play_extra_time(self, run_minute) -> int:
        """Play up to 30 minutes of extra time. Returns minutes actually played.

        Ends the moment either side leads by two, which is the real rule and
        also keeps a decided tie from grinding out dead minutes.
        """
        start = 90 + self.state.added_time + 1
        played = 0
        self.state.went_to_extra_time = True
        self.state.in_extra_time = True
        self.state.extra_time_minutes = 0

        for offset in range(self.EXTRA_TIME_PERIOD_MINUTES * 2):
            # the interval before the second period
            if offset == self.EXTRA_TIME_PERIOD_MINUTES and \
                    self.sub_controller is not None:
                for team_players in self.active_players.values():
                    for p in team_players:
                        state = self.sub_controller.stamina.get(
                            getattr(p, "name", ""))
                        if state and not state.is_injured:
                            state.half_time_recovery(
                                recovery_pct=self.EXTRA_TIME_BREAK_RECOVERY)

            minute = start + offset
            run_minute(minute)
            played += 1
            self.state.extra_time_minutes = played

            if abs(self.state.home_goals - self.state.away_goals) >= 2:
                break

        self.state.in_extra_time = False
        return played

    def _shootout_takers(self, team: str) -> List[Any]:
        """Kick order for one side: outfield starters first, then substitutes.

        Real teams send their best takers first; the squad is already ordered
        that way, so outfielders-before-keepers-then-bench is a faithful
        approximation without inventing a separate "penalty taker" ranking.
        """
        squad = (self.squads.get(team) or {})
        outfield, keepers = [], []
        for p in squad.get("starters", []):
            (keepers if str(getattr(p, "position", "")).upper() == "GK"
             else outfield).append(p)
        return outfield + keepers + list(squad.get("substitutes", []))

    def _run_penalty_shootout(self) -> Dict[str, Any]:
        """Decide a level tie from the spot. Returns the shootout record.

        Deterministic and self-contained: five kicks each, alternating with the
        home side first, stopping the instant the tie is mathematically decided,
        then sudden death. Drawn from `_COSMETIC_RNG` so it cannot perturb the
        seeded football sequence.
        """
        home = self.config.home_team
        away = self.config.away_team
        takers = {home: self._shootout_takers(home),
                  away: self._shootout_takers(away)}

        scored = {home: 0, away: 0}
        taken = {home: 0, away: 0}
        rounds: List[Dict[str, Any]] = []
        self.state.shootout_played = True

        def _kick(team: str, round_no: int, sudden: bool) -> bool:
            order = takers[team]
            idx = taken[team]
            taken[team] += 1
            player = order[idx] if idx < len(order) else None
            name = getattr(player, "name", f"{team} taker {idx + 1}")
            # a taken penalty goes in far more often than it is saved
            converted = _COSMETIC_RNG.random() < 0.76
            if converted:
                scored[team] += 1
            self.state.match_clock_s += 25  # ~25s per penalty, incl. the run-up
            minute, second = divmod(int(self.state.match_clock_s), 60)
            # A penalty is taken from the SPOT, 11 m from the goal line -- not
            # from the centre circle this event used to inherit by default
            # (`MatchEvent.location_x` defaults to 50.0). Which end is a
            # convention here: the engine models no shootout goal, because a
            # real shootout has both teams kicking at the SAME one. So the
            # home-attacking end is used and the value is LABELLED, rather than
            # being indistinguishable from an observed coordinate.
            spot_x = 105.0 - 11.0
            self.timeline.append(MatchEvent(
                minute=minute, second=second,
                event_type=(EventType.PENALTY_SCORED if converted
                            else EventType.PENALTY_MISSED),
                team=team, player=name,
                phase=self.state.phase, game_state=self.state.game_state,
                location_x=spot_x, location_y=34.0,
                metadata={"round": round_no, "sudden_death": sudden,
                          "taker_index": idx,
                          "location_source": "shootout_spot_convention"},
            ))
            if not self.quiet:
                mark = "✔" if converted else "✘"
                print(f"  ⚽ {minute}' PEN {name} ({team}) {mark} "
                      f"[{scored[home]}-{scored[away]}]")
            return converted

        def _decided(n: int) -> bool:
            """Is the tie decided after n kicks each (or in sudden death)?"""
            remaining = self.SHOOTOUT_INITIAL_KICKS - n
            return (scored[home] > scored[away] + remaining
                    or scored[away] > scored[home] + remaining)

        # ── initial five each ──
        for n in range(self.SHOOTOUT_INITIAL_KICKS):
            _kick(home, n + 1, sudden=False)
            if _decided(n + 1):
                break
            _kick(away, n + 1, sudden=False)
            if _decided(n + 1):
                break
            rounds.append({"round": n + 1, "home": scored[home],
                           "away": scored[away], "sudden_death": False})

        winner = ""
        if not _decided(self.SHOOTOUT_INITIAL_KICKS):
            # ── sudden death: one each, until they differ ──
            n = self.SHOOTOUT_INITIAL_KICKS
            while not winner:
                n += 1
                before = (scored[home], scored[away])
                _kick(home, n, sudden=True)
                _kick(away, n, sudden=True)
                rounds.append({"round": n, "home": scored[home],
                               "away": scored[away], "sudden_death": True})
                if scored[home] != scored[away]:
                    winner = home if scored[home] > scored[away] else away
                assert (scored[home], scored[away]) != before or winner

        if not winner:
            # the loop above always terminates on a difference; if the initial
            # five decided it, settle it here
            winner = home if scored[home] > scored[away] else away

        self.state.home_pens = scored[home]
        self.state.away_pens = scored[away]
        self.state.shootout_winner = winner
        self.state.shootout_rounds = rounds
        return {
            "home_team": home,
            "away_team": away,
            "home_pens": scored[home],
            "away_pens": scored[away],
            "winner": winner,
            "kicks": {home: taken[home], away: taken[away]},
            "rounds": rounds,
        }

    def _resolve_winner_team(self) -> str:
        """The team that advanced, or "" for a draw / a league match.

        Deliberately empty for an ordinary league result: a league match has no
        winner concept, and reporting the leader as "the winner" would leak
        knockout semantics into every 26/27 row in the warehouse.
        """
        if not (self.config.extra_time or self.config.penalties
                or self.config.aggregate):
            return ""
        if self.state.shootout_winner:
            return self.state.shootout_winner
        hg, ag = self.state.home_goals, self.state.away_goals
        if hg > ag:
            return self.config.home_team
        if ag > hg:
            return self.config.away_team
        if self.config.away_goals_rule and self.config.aggregate:
            prior_h, prior_a = self.config.aggregate
            if prior_h + hg > prior_a + ag:
                return self.config.home_team
            if prior_a + ag > prior_h + hg:
                return self.config.away_team
        return ""

    def _resolve_aggregate(self) -> Optional[Tuple[int, int]]:
        """Running two-legged aggregate, or None for a single match.

        ``MatchContextFragment.aggregate`` carries the score BEFORE this leg, so
        the total is prior + this leg's goals (a shootout does not count -- the
        modern UEFA convention, and the away-goals rule is dead anyway).
        """
        if not self.config.aggregate:
            return None
        prior_h, prior_a = self.config.aggregate
        return (prior_h + self.state.home_goals,
                prior_a + self.state.away_goals)

    def simulate(self) -> "MatchResult":
        """
        Run the full match simulation.
        Returns a MatchResult containing all events and derived stats.
        Substitution logic and stamina tracking run in parallel.
        """
        # A staged decision never survives a match boundary: the pending
        # buffer in player_learning belongs to one match only.
        try:
            from player_learning import reset_pending as _pl_reset
            _pl_reset()
        except Exception:
            pass
        self._initialize_simulation()

        def _run_minute(minute: int):
            self.state.minute = minute
            # Extra time plays under the ADDED_TIME phase (minutes past 90 are
            # the highest-tension phase in the model). The guard is written so
            # that with `in_extra_time` False -- i.e. every 26/27 match -- this
            # evaluates to exactly the expression it always did.
            self.state.phase  = (MatchPhase.ADDED_TIME if self.state.in_extra_time
                                 else PhaseEngine.get_phase(minute))

            # ── MANAGER COLLECTION CHECKPOINT (Phase 7, opt-in) ──
            if _collection_checkpoint_hook is not None and minute % 5 == 0:
                _collection_checkpoint_hook(self, minute)

            # ── KICKOFF TRIGGERS ────────────────────────────────────────
            if minute == 1 and not self.state.pending_kickoff_for:
                self.state.pending_kickoff_for = self.state.first_half_kickoff_team
            if minute == 46 and self.state.pending_second_half_kickoff:
                # Laws of the game: the team that did NOT kick off the first
                # half kicks off the second.  State-derived, not a fresh coin.
                if self.state.first_half_kickoff_team == self.config.home_team:
                    second_half_team = self.config.away_team
                else:
                    second_half_team = self.config.home_team
                self.state.pending_kickoff_for = second_half_team
                self.state.pending_second_half_kickoff = False

            # ── TOUCHLINE MANAGER / BENCH STAFF (opt-in, default OFF) ──
            # Runs even when no sub_controller is wired (e.g. isolated harnesses).
            self._maybe_apply_touchline_manager(minute)

            # ── SUBSTITUTION CHECK (before the minute plays out) ──
            if self.sub_controller is not None:
                # Phase 6 -- push brain-manager sub urgency into the controller
                # so check_stamina_sub can modulate. At flag-off or when no
                # brain-manager is wired the dict stays empty -> urgency_for
                # returns the neutral 0.5 (factor 1.0) so the base sub
                # probability is unchanged.
                if USE_MANAGER_BRAIN:
                    from manager_profile import Manager as _BrainManager
                    for _team, _mgr in (
                        (self.config.home_team, self.home_manager),
                        (self.config.away_team, self.away_manager),
                    ):
                        if _mgr is not None and isinstance(_mgr, _BrainManager) \
                                and hasattr(_mgr, "_current_urgency"):
                            self.sub_controller.set_manager_urgency(
                                _team, _mgr._current_urgency
                            )
                gd_home = self.state.home_goals - self.state.away_goals
                gd_away = -gd_home
                subs = self.sub_controller.process_minute(
                    minute, self.active_players, gd_home, gd_away
                )
                for sub in subs:
                    self._execute_substitution(sub, minute)

            # ── PER-MINUTE BASELINE STAMINA DRAIN (ALL ACTIVE) ────
            # Every player on the pitch loses stamina continuously
            # regardless of whether they appear in a discrete event.
            # This models the constant running, positioning and effort
            # that doesn't generate a logged event.
            if self.sub_controller is not None:
                for team, players in self.active_players.items():
                    team_style = (
                        self.home_profile.style.value
                        if team == self.config.home_team
                        else self.away_profile.style.value
                    )
                    intensity = (
                        self.home_profile.intensity.value
                        if team == self.config.home_team
                        else self.away_profile.intensity.value
                    )
                    # Intensity multiplier on baseline
                    intensity_mult = {
                        "low": 0.82, "medium": 1.00,
                        "high": 1.18, "very_high": 1.35
                    }.get(intensity, 1.0)

                    for player in players:
                        name = getattr(player, "name", "")
                        if not getattr(player, "_subbed_off", False):
                            state = self.sub_controller.stamina.get(name)
                            if state and not state.is_injured:
                                # Bug fix: intensity used to be applied AFTER
                                # the fact by reading back the player's
                                # CUMULATIVE "standing" drain-to-date and
                                # subtracting a fraction of that whole total,
                                # every minute -- a compounding loop (bigger
                                # cumulative total -> bigger top-up -> even
                                # bigger cumulative total next minute) that
                                # produced >1000% "Total Drained" figures for
                                # high-intensity teams. Now intensity_mult is
                                # folded directly into the single drain call
                                # for THIS minute's marginal cost only.
                                weather_mult = (
                                    WeatherPhysics.stamina_drain_mult(self.weather_condition)
                                    if getattr(self.state, "weather_enabled", False) else 1.0
                                )
                                state.drain_baseline(team_style, intensity_mult=intensity_mult, weather_mult=weather_mult)
                                state.update_performance_mult()

            # ── CHECKPOINT 29: OPPONENT BLOCK SHAPES ────────────────
            # Refresh both teams' defensive BlockShapes from the live
            # spatial states (as of the end of the previous minute) so
            # pass selection this minute can navigate the block.
            self._update_block_shapes(minute)
            # Feed the same shapes to the drift engine -- the in-possession
            # team's CAMs/CMs/CFs occupy the block's half-space channels
            # (HalfSpaceMagnet) while pass selection orbits them.
            self.position_engine.set_block_context(
                self.state.home_block, self.state.away_block
            )

            # ── FEATURE #1/#2: IN-MATCH SHAPE (once per minute per team) ──
            # The manager reacts to the scoreline/clock by (1) adopting a
            # FORMATION STANCE (chasing shape, see-it-out block, man-down
            # compactness) and (2) committing the likely ball-carrier to an
            # ATTACK PATTERN (overload side, box midfield ...) for the next
            # ~5-minute chunk. Both are applied to the PositionEngine's home
            # anchors BEFORE the minute's sequences so the pass network /
            # width steering / restart snaps immediately reflect the new XI.
            from tactical_shapes import formation_stance_for
            from attack_patterns import pattern_for
            _poss_h, _poss_a = PossessionEngine.calculate_possession_split(
                *_brain_possession_profiles(
                    self.home_profile, self.away_profile,
                    self.home_manager, self.away_manager),
                self.state,
                self.config.home_team,
            )
            _gd_h = self.state.home_goals - self.state.away_goals
            for _team, _prof, _reds, _mgr, _is_home in (
                (self.config.home_team, self.home_profile,
                 self.state.home_red_cards, self.home_manager, True),
                (self.config.away_team, self.away_profile,
                 self.state.away_red_cards, self.away_manager, False),
            ):
                _stance = formation_stance_for(
                    _prof, self.state, _team, self.config.home_team,
                    manager=_mgr,
                )
                if self.position_engine.apply_formation_stance(
                    _team, _stance,
                    own_red_cards=_reds,
                    avg_stamina=self._avg_stamina(_team),
                    # The defensive TEMPERAMENT. `formation_stance_for` picks
                    # the stance from the scoreline and the clock and does not
                    # read the style itself -- its docstring used to claim it
                    # did, which is how a park-the-bus side and a
                    # gegenpressing side came to hold an identical back line
                    # until the scoreline moved. The style is passed here
                    # instead, where it belongs: as an input to the DELTAS,
                    # stacked under the game-state stance rather than
                    # competing with it.
                    style=getattr(getattr(_prof, "style", None), "value", None),
                ):
                    self._shape_apply_clock[_team] = self.state.match_clock_s
                self.state.team_stances[_team] = _stance

                # Posession-based pattern: the likely carrier of this minute
                # leans on its identity overload; the defending side holds a
                # pure defensive stance (no possession pattern).
                _likely_carrier = (self.config.home_team if _poss_h >= _poss_a
                                   else self.config.away_team)
                _chasing = (
                    (_gd_h <= -1 if _is_home else _gd_h >= 1)
                    and minute >= 60
                )
                _protecting = (
                    (_gd_h >= 1 if _is_home else _gd_h <= -1)
                    and minute >= 70
                )
                _pattern = pattern_for(
                    getattr(getattr(_prof, "style", None), "value", "balanced"),
                    self.state, _team, self.config.home_team, minute,
                    chasing=_chasing, protecting=_protecting,
                    manager=_mgr,
                )
                if _team != _likely_carrier:
                    _pattern = AttackPattern.NONE
                if self.position_engine.apply_attack_pattern(_team, _pattern):
                    self._shape_apply_clock[_team] = self.state.match_clock_s
                self.state.team_patterns[_team] = _pattern

                # Phase 8 v1 -- coach width instruction ("stay wide" /
                # "tuck in", stored-posture read). Static / BALANCED /
                # flag OFF yields width 0 -> apply_coach_width is a no-op.
                if USE_MANAGER_BRAIN:
                    from coach_instructions import instructions_for_manager as _instr_for
                    _ci = _instr_for(_mgr, _pattern)
                    if self.position_engine.apply_coach_width(
                            _team, _ci.width_cmd if _ci is not None else 0.0):
                        self._shape_apply_clock[_team] = self.state.match_clock_s

            # ── SIMULATE MINUTE ────────────────────────────────────
            # Single-clock bookkeeping: anchor the minute's start so the
            # off-ball integrator can measure the rest of the minute and keep
            # the global clock spanning the full 90'.
            self._minute_start_clock = self.state.match_clock_s
            self._on_ball_this_minute = set()
            self._patrol = {}
            self._chase_state = {}
            self._shape_read_state = None
            self._marking_state = {}
            self._marking_claims_cache = {}
            self._marking_resolve_seq = {}
            self._marking_tick_cache = {}
            self._marking_last_defend_seq = {}
            self._marking_seq = -1
            self._team_press_g_cache = {}
            self._offball_press_cache = {}
            self._minute_start_snapshot = {}
            for _t in (self.config.home_team, self.config.away_team):
                self._minute_start_snapshot.update(
                    self.position_engine.snapshot_positions(_t))
            if not self._top_speed_cache:
                for _tm, _pls in self.active_players.items():
                    for _p in _pls:
                        _pace = float(getattr(getattr(getattr(_p, "dna", None),
                                                     "physical", None), "pace", 60.0))
                        self._top_speed_cache[_p.name] = 5.0 + _pace * 0.052
                # Hand the SAME speeds to the run tracker, so its jump guard
                # uses the integrator's real limit. Without this the tracker
                # has no way to tell a 99 m possession-episode position sync
                # from a sprint, and fired run predicates off it (12.6% of
                # observed runs). Read from the engine rather than recomputed:
                # `top_speed_mpm` on the spatial state is a per-minute STEP
                # distance, not a speed, and conflating the two is what made two
                # earlier attempts report wildly wrong contamination figures.
                if self.run_tracker is not None:
                    self.run_tracker.set_top_speeds(self._top_speed_cache)
            self._simulate_minute(minute, TeamStyle)

            # ── CONTINUOUS OFF-BALL PHYSICS (single 10 Hz clock) ─────
            # Replace the old once-per-minute net drift with a per-tick
            # integrator: every off-ball player is moved toward a live
            # ball-compacted target each 0.1 s for the remainder of the
            # minute, and REAL path-distance + sprint SEGMENTS are recorded.
            # This makes off-ball distance/sprints physically measured (not a
            # snapshot delta) and keeps the whole match on one continuous
            # clock spanning the full 90'.
            total_seq = self._minute_home_seq + self._minute_away_seq
            if total_seq > 0:
                home_has_ball = self._minute_home_seq >= self._minute_away_seq
            else:
                home_has_ball = self.state.possession_team == self.config.home_team
            gd_home_now = self.state.home_goals - self.state.away_goals
            _danger = {
                self.config.home_team: self.threat.danger_at(self.config.home_team),
                self.config.away_team: self.threat.danger_at(self.config.away_team),
            }
            self._continuous_offball_phase(minute, home_has_ball, gd_home_now, _danger)

            # ── DEFENSIVE BLOCK COORDINATION (Checkpoint defensive-awareness) ──
            # The out-of-possession team with a live threat (danger >= 25, ball in
            # its own half) pulls its GK/CB/LB/RB/CDM line into a compact
            # goal-side block -- ball-side CBs shift hardest, so the right/left
            # centre-back naturally covers the channel the ball is being played
            # into. No-op at low danger -> baseline drift is untouched.
            blocking_team = (
                self.config.away_team if home_has_ball else self.config.home_team
            )
            attacking_team = (
                self.config.home_team if home_has_ball else self.config.away_team
            )
            def_att_right = self.position_engine.team_attacks_right.get(blocking_team, True)
            own_goal_x = 0.0 if def_att_right else 105.0
            block_danger = _danger.get(blocking_team, 0.0)
            if block_danger >= 25.0:
                block_profile = (
                    self.away_profile if blocking_team == self.config.away_team
                    else self.home_profile
                )
                # Fix 12: the block is a SHAPE, and a shape is approached by
                # running, not by jumping. `defensive_block` pulls each man a
                # fraction of the way to his mark in one call -- honest as a
                # final geometry, a teleport on the broadcast (measured 17.4 m
                # between two 0.1 s samples: Finn Larsson 59.7,50.6 ->
                # 67.8,35.2 at 75:30). Bound the instant displacement and
                # leave the remainder as a target the 10 Hz integrator serves.
                _pre_block = {
                    _n: (_s.current_x, _s.current_y)
                    for _n, _s in self.position_engine.states.items()
                }
                self.position_engine.defensive_block(
                    blocking_team,
                    self.state.last_ball_x,
                    self.state.last_ball_y,
                    own_goal_x=own_goal_x,
                    danger_level=block_danger,
                    minute=minute,
                    defensive_line=getattr(block_profile, "defensive_line", 0.5),
                    compactness=getattr(block_profile, "compactness", 0.0),
                    attacking_team=attacking_team,
                )
                self._clamp_block_step(_pre_block)

            # Checkpoint 26 -- refresh the velocity-aware pitch-control
            # cache from the just-updated drift velocities. Consumers
            # (e.g. winger half-space openness) read it via
            # position_engine.pitch_control_result/field.
            self.position_engine.update_pitch_control(
                self.config.home_team, self.config.away_team, minute=minute,
            )

            # ── GOALKEEPER ANCHOR INVARIANT ────────────────────────
            # Re-assert that no keeper finished the off-ball phase at the far
            # end of the pitch. The anchor itself only runs inside
            # `record_touch`, so it never saw the off-ball shape writes.
            # Measured pre-fix on a real match: 168 of 325 keeper writes at
            # x >= 40 (peaking 80-105), which is what pushed the home
            # keeper's average x to 26.5-27.6 against a ceiling of 25 in
            # tests.py::test_pass_network_positions_stay_realistic. Enforced
            # HERE, at the single boundary of the off-ball phase, so it is
            # one choke point rather than ~30 individual write sites, and a
            # shape rule added later cannot bypass it.
            for _t in (self.config.home_team, self.config.away_team):
                self.position_engine.enforce_gk_anchor(_t)

            # ── OPTA TELEMETRY LOGGING ─────────────────────────────
            # Per-minute snapshot of every player's live spatial state plus
            # the scoreline. Feeds the post-match analytics module (distance
            # covered, line positions, game-state minutes, momentum series).
            # Each player's row now also carries this minute's REAL movement
            # (touch + drift distance, touch count, peak touch jump) --
            # genuinely derived from the simulation, not an authored
            # baseline -- which opta_analytics.py uses as its primary
            # distance/sprint signal.
            frame = {
                "minute": minute,
                "home": [],
                "away": [],
                "home_goals": self.state.home_goals,
                "away_goals": self.state.away_goals,
                "possession_team": self.state.possession_team,
                "phase": self.state.phase.value,
                "home_stance": getattr(
                    self.state.team_stances.get(self.config.home_team),
                    "value", "baseline",
                ),
                "away_stance": getattr(
                    self.state.team_stances.get(self.config.away_team),
                    "value", "baseline",
                ),
                "home_pattern": getattr(
                    self.state.team_patterns.get(self.config.home_team),
                    "value", "none",
                ),
                "away_pattern": getattr(
                    self.state.team_patterns.get(self.config.away_team),
                    "value", "none",
                ),
            }
            for team in (self.config.home_team, self.config.away_team):
                side = "home" if team == self.config.home_team else "away"
                for r in self.position_engine.snapshot(team):
                    activity = self.position_engine.pop_minute_activity(r["player"])
                    row = {
                        "player": r["player"],
                        "position": r["position"],
                        "x": r["current_x"],
                        "y": r["current_y"],
                        "distance_touch": activity["distance_touch"],
                        "distance_drift": activity["distance_drift"],
                        "distance_total": activity["distance_total"],
                        "touches": activity["touches"],
                        "peak_touch_jump": activity["peak_touch_jump"],
                        "physics_distance_m": activity.get("physics_distance_m", 0.0),
                        "physics_standing_time_s": activity.get("physics_standing_time_s", 0.0),
                        "physics_walk_time_s": activity.get("physics_walk_time_s", 0.0),
                        "physics_jog_time_s": activity.get("physics_jog_time_s", 0.0),
                        "physics_running_time_s": activity.get("physics_running_time_s", 0.0),
                        "physics_sprint_time_s": activity.get("physics_sprint_time_s", 0.0),
                        "physics_sprint_count": activity.get("physics_sprint_count", 0.0),
                        "physics_high_speed_sprint_count": activity.get("physics_high_speed_sprint_count", 0.0),
                        "physics_top_speed_mps": activity.get("physics_top_speed_mps", 0.0),
                    }
                    if _position_engine.vertical_export_enabled():
                        row["z"] = r.get("z", 0.0)
                        row["vz"] = r.get("vz", 0.0)
                        row["grounded"] = r.get("grounded", True)
                        row["vertical_mode"] = r.get("vertical_mode", "grounded")
                    frame[side].append(row)
            self.position_log.append(frame)

            # ── MOMENTUM DECAY ─────────────────────────────────────
            self.state.momentum = MomentumEngine.natural_decay(
                self.state, self.config.home_team, self.home_profile
            )
            self.momentum_log.append({
                "minute": minute,
                "momentum": round(self.state.momentum, 2),
                "home_goals": self.state.home_goals,
                "away_goals": self.state.away_goals,
            })

        # First 90 minutes
        for minute in range(1, 91):
            _run_minute(minute)
            self._maybe_apply_touchline_manager(minute)

            # ── HALF-TIME RECOVERY (minute 45) ──────────────────────
            # In real football the 15-minute half-time break does not fully
            # reset players, but it does provide acute recovery (~18% of
            # max stamina). This is applied here so the second half starts
            # with visibly fresher players, matching real match dynamics.
            if minute == 45 and self.sub_controller is not None:
                for team_players in self.active_players.values():
                    for p in team_players:
                        name = getattr(p, "name", "")
                        state = self.sub_controller.stamina.get(name)
                        if state and not state.is_injured:
                            state.half_time_recovery(recovery_pct=0.18)
                # Realism: players retreat to their own halves during the
                # break so the second half starts from clean shapes.
                self._reset_positions_to_halves()

            # Phase 2 -- synthetic HALF_TIME trigger at minute 46
            if minute == 46:
                self.manager_last_trigger = "HALF_TIME"

            # Phase 2 -- synthetic HOUR_MARK trigger at minute 60
            if minute == 60:
                self.manager_last_trigger = "HOUR_MARK"

        # Added time (decided after full 90)
        added = self._decide_added_time()
        for minute in range(91, 91 + added):
            self.state.phase = MatchPhase.ADDED_TIME
            _run_minute(minute)

        # ── EXTRA TIME + PENALTY SHOOTOUT (audit §16 phase 5) ────────
        # Behind two config flags that both default to False, so a 26/27 league
        # match never reaches this code and its output is unchanged.
        if self.config.extra_time or self.config.penalties:
            if self._extra_time_needed():
                self._play_extra_time(_run_minute)
            if (self.config.penalties
                    and self.state.home_goals == self.state.away_goals):
                self._run_penalty_shootout()

        # Final whistle -- any possession carry armed by the LAST sequence (a
        # turnover in the closing seconds that the next sequence never got to
        # consume) is moot: the match is over. Clear it so no dangling carry
        # leaks past full-time.
        self.state.possession_winner = ""

        # Persist touchline staff notebook/careers (default ON; set PLOFA_MANAGER_TOUCHLINE=0 to disable).
        if os.environ.get("PLOFA_MANAGER_TOUCHLINE", "1") == "1" and hasattr(self, "_touchline_benches"):
            try:
                from coaching_staff import persist_staff_bench
                for _bench in (self._touchline_benches or {}).values():
                    for _m in getattr(_bench, "members", []):
                        _m.career_matches += 1
                    persist_staff_bench(_bench)
            except Exception:
                pass

        # Final whistle -- set minutes for everyone still on pitch.
        # Extra time counts towards minutes played, so a player who survives to
        # the end of a shootout-tied match is credited for it.
        total_mins = 90 + added + self.state.extra_time_minutes
        for team_players in self.active_players.values():
            for p in team_players:
                if (hasattr(p, "dna") and p.dna.minutes_played == 0
                        and getattr(p, "sub_in_minute", None) is None):
                    p.dna.minutes_played = total_mins

        # Also finalise substitutes who came on. Bench players carry a
        # pre-planned sub_in_minute from the roster (the "sub ~65'" tag),
        # so only credit minutes to those who actually entered the pitch --
        # otherwise unused bench players get phantom minutes and all-zero
        # statlines.
        for team_squad in self.squads.values():
            for p in team_squad.get("substitutes", []):
                if (hasattr(p, "dna") and p.dna.minutes_played == 0
                        and getattr(p, "_entered_pitch", False)
                        and getattr(p, "sub_in_minute", None) is not None):
                    p.dna.minutes_played = total_mins - p.sub_in_minute

        result = MatchResult(
            config=self.config,
            state=self.state,
            timeline=self.timeline,
            goals=self.goals,
            cards=self.cards,
            subs=self.subs,
            squads=self.squads,
            threat=self.threat,
            position_log=self.position_log,
            momentum_log=self.momentum_log,
            gps=self.gps,
            chronology=self.chronograph(),
            # ── knockout resolution (audit §16 phase 5) ──
            went_to_extra_time=self.state.went_to_extra_time,
            extra_time_minutes=self.state.extra_time_minutes,
            shootout=({
                "home_team": self.config.home_team,
                "away_team": self.config.away_team,
                "home_pens": self.state.home_pens,
                "away_pens": self.state.away_pens,
                "winner": self.state.shootout_winner,
                "rounds": self.state.shootout_rounds,
            } if self.state.shootout_played else None),
            winner_team=self._resolve_winner_team(),
            final_score=(self.state.home_goals, self.state.away_goals),
            aggregate=self._resolve_aggregate(),
        )
        # ── RUN TAXONOMIES, attached to the result ──────────────────────
        # Both live on the ENGINE, not the result, and neither was reachable
        # from an exporter that only sees the result. So they are attached here
        # rather than threaded through every call site.
        #
        #   run_profile           RunTracker's six GEOMETRICALLY OBSERVED types
        #                         (advance/overlap/underlap/far_side/forward/
        #                         support) - what the movement actually did.
        #   intended_run_profile  the behaviour engines' own vocabulary
        #                         (behind/cut/orbit/overlap/...) - what they
        #                         DECIDED. Set as plain attributes rather than
        #                         MatchResult fields so no caller that builds a
        #                         result by hand can be broken by them.
        #
        # This is the shape fact world.ingest already had to work around for
        # sub_controller: post-match facts that live on an object the result
        # does not carry are silently lost by an adapter reading the result
        # alone. Pinning it here is the fix, not another gap.
        result.run_profile = self.get_run_profile()
        result.intended_run_profile = self.intended_runs.profile()
        # Same shape trap as run_profile: a post-match fact that lives only on
        # the engine is lost by anything reading just the result, and the bar
        # that decides what counts as a run is exactly the thing you need to
        # see when the numbers look wrong.
        result.intended_run_diagnostics = self.intended_runs.diagnostics()

        # Phase 6 -- Manager Brains end-of-match callback (opt-in): each wired
        # brain-manager closes its loop here -- the mind updates composure/
        # stress from the final result and the episodic memory records the
        # conviction it committed to (see manager_profile.Manager.end_of_match).
        if USE_MANAGER_BRAIN:
            from manager_profile import Manager as _BrainManager
            for _team, _mgr in (
                (self.config.home_team, self.home_manager),
                (self.config.away_team, self.away_manager),
            ):
                if _mgr is not None and isinstance(_mgr, _BrainManager):
                    _mgr.end_of_match(result, _team)

        return result

    def chronograph(self) -> MatchChronology:
        """Stamp every chain event with its TRUE match-second on the single
        global clock.

        The engine keeps one continuous clock (``state.match_clock_s``) that the
        possession episodes advance via ``_absorb_motion``. The timeline's
        ``MatchEvent.second`` is only a bucket (mostly a placeholder random
        value); this recreates the real chronology afterwards using the exact
        window each chain actually occupied (recorded as ``_chain_clock_marks``).

        Purely additive: reads marks + timeline, mutates nothing, changes no
        outcome -- a goal chain collapses to its chain-start clock because its
        motion was never folded (``motion_folded=False``).
        """
        idx_by_id = {id(e): i for i, e in enumerate(self.timeline)}
        events: List[TimedEvent] = []
        for mark in self._chain_clock_marks:
            n = len(mark.events)
            if n == 0:
                continue
            span = mark.end_clock - mark.start_clock
            # THE PLACEMENT (2026-10-21).  The events used to be spread
            # EVENLY across the chain's window, which put a possession's
            # twenty-six actions inside seven seconds and then left the
            # next fifty seconds empty.  They are now placed by the
            # FOOTBALL's own weights -- a long pass occupies more of the
            # sequence than a short one, and a decision takes time -- so the
            # timeline reads like a possession rather than a burst.
            #
            # The first event still sits at the chain's start and the last
            # still at its end, so the window is fully used and the clock
            # stays monotonic.
            weights = match_timeline.placement_weights(mark.events)
            gap_total = sum(weights[:max(n - 1, 0)]) or 1.0
            cum = 0.0
            for i, ev in enumerate(mark.events):
                if n == 1:
                    at = mark.start_clock + span * 0.5
                elif i < n - 1:
                    at = mark.start_clock + span * (cum / gap_total)
                    cum += weights[i]
                else:
                    at = mark.start_clock + span
                if span > 0.0 and i < n - 1:
                    nxt = mark.start_clock + span * (cum / gap_total)
                    dur = nxt - at
                else:
                    dur = 0.0
                # WRITE THE TRUTH BACK ONTO THE EVENT (2026-10-20).  The
                # chronology already knows each event's real time; stamping
                # it here makes it available to EVERY consumer -- the JSON
                # timeline, the provider-style export (which already prefers
                # `match_clock_s`), and the shot map (which sorts and
                # positions shots by `minute * 60 + second`, i.e. it was
                # placing them at random positions inside the minute).
                # The event's `second` stays as it was -- it is the minute
                # bucket the chain was in -- so nothing that reads it changes
                # behaviour; the true time is ADDED, never substituted.
                #
                # ONE number, used for BOTH the event and the TimedEvent.
                # The first version stamped `round(at, 3)` while the
                # chronology carried `round(at, 2)`, so the two disagreed on
                # 2,648 of 3,052 events -- and on the events that sit on a
                # minute boundary the disagreement moved the SECOND from
                # 0.0 to 59.999, i.e. a floating-point hair decided which
                # minute an event belonged to.  The stamp and the chronology
                # must be the same value, or one of them is a second truth.
                at = round(at, 2)
                if getattr(ev, "match_clock_s", None) is None:
                    ev.match_clock_s = at
                ev_type = getattr(ev.event_type, "name", str(ev.event_type))
                events.append(TimedEvent(
                    minute=mark.minute,
                    second=round(min(at % 60.0, 59.9), 1),
                    match_clock_s=at,
                    duration=round(dur, 2),
                    event_type=ev_type,
                    team=ev.team,
                    player=ev.player,
                    secondary_player=ev.secondary_player,
                    location_x=ev.location_x,
                    location_y=ev.location_y,
                    end_x=ev.end_x,
                    end_y=ev.end_y,
                    goal=ev_type in ("GOAL", "OWN_GOAL", "PENALTY_SCORED"),
                    source_event_index=idx_by_id.get(id(ev), -1),
                ))
        events.sort(key=lambda te: (te.match_clock_s, te.minute))

        measured_play_s = sum(
            m.end_clock - m.start_clock
            for m in self._chain_clock_marks if m.motion_folded
        )
        match_duration_s = self.state.match_clock_s
        covered = {id(e) for m in self._chain_clock_marks for e in m.events}
        unmarked = sum(1 for e in self.timeline if id(e) not in covered)
        return MatchChronology(
            events=events,
            match_duration_s=round(match_duration_s, 2),
            measured_play_s=round(measured_play_s, 2),
            dead_time_s=round(max(0.0, match_duration_s - measured_play_s), 2),
            n_chains=len(self._chain_clock_marks),
            n_unmarked_events=unmarked,
        )

    # ── goal-mouth coordinate ───────────────────────────────────────
    def _goal_mouth(self, team: str) -> Tuple[float, float]:
        """The centre of the goal `team` attacks, in the home-attacks-right frame.

        Needed because `MatchEvent.location_x`/`location_y` DEFAULT to
        (50.0, 34.0) (`MatchEvent`, below) -- the CENTRE SPOT. So an event built
        with no location does not read as absent, it reads as a measurement of
        the centre circle. A goal celebration or a goal ruled out for offside,
        recorded at the centre spot, is football nonsense that exports as
        truth. `team_attacks_right` is set once per team at `initialize_team`
        and never flipped at half-time (home is always True, away always
        False), which is the frame this whole file already uses.
        """
        right = True
        if self.position_engine is not None:
            right = self.position_engine.team_attacks_right.get(team, True)
        return (105.0, 34.0) if right else (0.0, 34.0)

    def _execute_substitution(self, sub: dict, minute: int):
        """
        Apply a substitution decided by SubstitutionController.
        Swaps player_off out of active_players, player_on in.
        Emits substitution event to timeline.
        """
        from event_chain import EventType as ET
        team      = sub["team"]
        name_off  = sub["player_off"]
        name_on   = sub["player_on"]

        # Find PlayerProfile objects
        player_off_obj = next(
            (p for p in self.active_players.get(team, [])
             if getattr(p, "name", "") == name_off), None
        )
        player_on_obj = next(
            (p for p in self.squads.get(team, {}).get("substitutes", [])
             if getattr(p, "name", "") == name_on), None
        )

        if player_off_obj is None or player_on_obj is None:
            return

        # Bench watcher mental readiness/carryover (watching with eyes+memory, not playing).
        try:
            watchers = (getattr(self, "_bench_watchers", {}) or {}).get(team, [])
            w = next((x for x in watchers if getattr(x, "name", "") == name_on), None)
            if w is not None:
                from bench_watchers import build_entry_carryover
                carry = build_entry_carryover(w, minute)
                carry["sub_in_minute"] = int(minute)
                player_on_obj._bench_watch_readiness = carry.get("mental_readiness", 0.45)
                player_on_obj._bench_watch_notes = carry.get("notes_count", 0)
                player_on_obj._bench_watch_carryover = carry
                player_on_obj.sub_in_minute = minute
                # Small bounded entry boost: mentally ready subs start a bit sharper.
                if self.sub_controller is not None and hasattr(self.sub_controller, "stamina"):
                    st = self.sub_controller.stamina.get(name_on)
                    if st is not None and hasattr(st, "current_stamina"):
                        bonus = max(0.0, min(2.5, (float(carry.get("mental_readiness", 0.45)) - 0.45) * 6.0))
                        st.current_stamina = min(100.0, float(st.current_stamina) + bonus)
                # Bench/staff briefing note (staff pointing + watcher memory).
                try:
                    bench = (getattr(self, "_touchline_benches", {}) or {}).get(team)
                    if bench is not None and getattr(w, "notes", None):
                        top = w.notes[-1]
                        bench.notebook.add(minute, f"Sub in {name_on}: watched '{top.topic}' before entry.", source="BENCH_WATCH", importance=0.45)
                except Exception:
                    pass
        except Exception:
            pass

        # ── ONE KEEPER ON THE PITCH ─────────────────────────────────────
        # The picking layer refuses to send a keeper on for an outfielder
        # (squad_manager._ranked_bench), but a late forced change can still
        # leave a keeper as the only man on the bench. He then plays the role
        # he replaced rather than becoming a second keeper: every keeper code
        # path scans the roster and `break`s on the FIRST keeper, so a second
        # one is never moved at all. Measured in Hartwell 2-2 Thornfield
        # (seed 42): Luca Ferrini (CM) off at 80' for Joel Trent (GK), who
        # then stood at x=11.9 for 19 minutes with 0.0 m covered and a top
        # speed of 0.00 m/s while Keano Walsh played on.
        def _pos_of(p):
            for _src in (getattr(p, "dna", None), p):
                if _src is None:
                    continue
                _p = getattr(_src, "position", None)
                if isinstance(_p, str) and _p:
                    return _p.rstrip("0123456789").upper()
            return ""

        _role_override = None
        if _pos_of(player_on_obj) == "GK" and _pos_of(player_off_obj) != "GK":
            _already = any(
                _pos_of(_p) == "GK"
                for _p in self.active_players.get(team, [])
                if getattr(_p, "name", "") != name_off
            )
            if _already:
                _role_override = _pos_of(player_off_obj) or "CM"

        # Swap in active_players
        active = self.active_players[team]
        idx = next((i for i, p in enumerate(active)
                    if getattr(p, "name", "") == name_off), None)
        if idx is not None:
            active[idx] = player_on_obj
            # Mark actual pitch entry -- the roster's pre-planned
            # sub_in_minute alone does NOT mean the player came on,
            # so final-whistle minutes must key off this flag.
            player_on_obj._entered_pitch = True

        # Mark outgoing player off-pitch and stop tracking them. The movement
        # and run-sampling loops iterate position_engine.team_rosters, so
        # leaving a subbed-off player there keeps accumulating distance, runs
        # and activity seconds for the rest of the match (measured: a starter
        # subbed off at 20' accumulated 98 minutes of activity).
        if player_off_obj is not None:
            player_off_obj._subbed_off = True
        if self.position_engine is not None:
            roster = self.position_engine.team_rosters.get(team)
            if roster and name_off in roster:
                roster.remove(name_off)

        # Set minutes
        if hasattr(player_off_obj, "dna"):
            player_off_obj.dna.minutes_played = minute
        if hasattr(player_on_obj, "dna") and player_on_obj.dna.minutes_played == 0:
            player_on_obj.dna.minutes_played = 0  # will be set at final whistle
            player_on_obj.sub_in_minute = minute

        # Checkpoint 5: give the incoming sub a fresh home position
        # anchored to their actual role, rather than inheriting nothing
        # (which would leave them with no spatial state at all).
        team_profile = self.home_profile if team == self.config.home_team else self.away_profile
        self.position_engine.register_substitute(team, player_on_obj, team_profile,
                                                 position=_role_override)

        # Update state sub counters
        if team == self.config.home_team:
            self.state.home_subs_made += 1
        else:
            self.state.away_subs_made += 1

        # ── WHERE the outgoing player was standing ──────────────────
        # Both the INJURY and the SUBSTITUTION event used to be built with no
        # location at all. That is NOT the same as "no location": `MatchEvent`
        # defaults `location_x`/`location_y` to (50.0, 34.0) -- the CENTRE SPOT --
        # and nothing downstream can tell a default from a measurement. So
        # every substitution in a match was exported as having happened on the
        # centre circle. `tracked_position` rather than `get_position`, because
        # the latter answers (50.0, 34.0) for an untracked player -- the same
        # value, for the same reason, one layer down.
        #
        # Computed BEFORE the injury block: the INJURY event is emitted first
        # on purpose (it is the cause), so it reads these two variables too.
        off_loc = (self.position_engine.tracked_position(name_off)
                   if self.position_engine is not None else None)
        off_x, off_y = off_loc if off_loc is not None else (50.0, 34.0)
        loc_source = "tracked" if off_loc is not None else "untracked_default"

        # Injury milestone: when the sub was forced by an in-match injury,
        # surface an INJURY event BEFORE the substitution so the timeline
        # (and exports) show the causality: the injury, then the change.
        # Build it first so it lands ahead of the SUBSTITUTION event below.
        ilabel = sub.get("reason", "tactical").lower()
        inj_event = None
        if ilabel == "injury":
            inj_meta = {}
            st_state = (self.sub_controller.stamina.get(name_off)
                        if self.sub_controller is not None else None)
            if st_state is not None:
                inj_meta.update({
                    "injury_type": st_state.injury_type or "unknown",
                    "injury_severity": round(st_state.injury_severity, 1),
                    "injury_minute": st_state.injury_minute,
                })
            inj_event = MatchEvent(
                minute=minute, second=0,
                event_type=EventType.INJURY,
                team=team,
                player=name_off,
                phase=self.state.phase,
                game_state=self.state.game_state,
                location_x=off_x,
                location_y=off_y,
                metadata={**inj_meta, "location_source": loc_source},
            )

        # Emit substitution event
        carry = getattr(player_on_obj, "_bench_watch_carryover", None)
        sub_event = MatchEvent(
            minute=minute,
            second=0,
            event_type=EventType.SUBSTITUTION,
            team=team,
            player=name_off,
            secondary_player=name_on,
            phase=self.state.phase,
            game_state=self.state.game_state,
            location_x=off_x,
            location_y=off_y,
            metadata={
                "reason":    sub.get("reason", "tactical"),
                "freshness": sub.get("freshness", 1.0),
                "stamina_at_exit": sub.get("stamina_at_exit", 0),
                "location_source": loc_source,
                "bench_watch_readiness": getattr(player_on_obj, "_bench_watch_readiness", None),
                "bench_watch_cues": list((carry or {}).get("cues", {}).keys()) if isinstance(carry, dict) else [],
            }
        )
        if inj_event is not None:
            self.timeline.append(inj_event)
        self.timeline.append(sub_event)
        self.subs.append(sub_event)

        reason_icon = {
            "tactical": "🔄", "stamina": "😮‍💨",
            "injury": "🤕", "game_state": "♟️",
        }.get(sub.get("reason", "tactical"), "🔄")
        if not self.quiet:
            print(f"  {reason_icon} SUB {minute}' -- {name_off} -> {name_on} ({team}) "
              f"[{sub.get('reason','tactical')}]")

    def _initialize_simulation(self):
        """Set up initial state before the whistle."""
        self._chain_clock_marks.clear()

        # Opt-in perception seeding. A caller that wants replayable-but-varied
        # perception noise sets MatchConfig.perception_seed; everyone else
        # (including the live 26/27 path) keeps the legacy global config
        # untouched, so this is a no-op unless explicitly asked for.
        _apply_perception_seed(getattr(self.config, "perception_seed", None))

        # Opt-in continuous physics. Constructed here so the adapter's clock can
        # be seeded from the engine's own continuous clock (MatchState already
        # carries one), and only when asked for -- with physics_enabled False the
        # engine never touches physics/ at all.
        self._init_physics()

        if random.random() < 0.5:
            self.state.possession_team = self.config.home_team
            self.state.first_half_kickoff_team = self.config.home_team
        else:
            self.state.possession_team = self.config.away_team
            self.state.first_half_kickoff_team = self.config.away_team
        self.state.pending_second_half_kickoff = True

        # Apply home advantage to starting momentum
        home_crowd_factor = 5.0 if not self.config.is_derby else 8.0
        self.state.momentum = home_crowd_factor

    # ── CONTINUOUS PHYSICS (opt-in) ─────────────────────────────────────
    #
    # Everything below is additive and inert unless MatchConfig.physics_enabled
    # is True. With it False -- the default, and what the live 26/27 season uses
    # -- ``self.physics`` stays None and none of this is reachable, so the
    # existing code path is unchanged.
    #
    # The physics layer answers "how long does this physically take?" and
    # nothing else. What a player SHOULD do remains the brain's business, and
    # where a player IS remains PositionEngine's. This only supplies durations
    # and arrival times.

    def _init_physics(self) -> None:
        """Attach a physics adapter, if the config asked for one."""
        self.physics = None
        self.physics_unavailable = False
        # Clear the module slot FIRST, unconditionally. The possession chains
        # read it, and a stale adapter from the previous match would apply that
        # match's stamina and clock to this one -- the id()-reuse class of bug,
        # in a single global.
        #
        # Looked up in sys.modules rather than imported. An earlier version did
        # `from physics.adapter import set_active_adapter` here, which meant the
        # DISABLED path imported the whole package -- quietly breaking the
        # additive guarantee this engine relies on to leave 26/27 untouched.
        # If the module was never loaded there is no slot to clear, so there is
        # no reason to load it.
        try:
            import sys as _sys
            _mod = _sys.modules.get("physics.adapter")
            if _mod is not None:
                _mod.set_active_adapter(None)
        except Exception:
            pass
        if not getattr(self.config, "physics_enabled", False):
            return
        try:
            from physics.adapter import EngineAdapter
        except Exception:
            # Physics is an enhancement. If the package is unavailable the match
            # still plays -- losing the layer is strictly better than losing a
            # season.
            self.physics_unavailable = True
            return

        self.physics = EngineAdapter(
            self,
            weather=getattr(self.config, "weather", None),
        )
        self.physics.sync_clock(self.state.match_clock_s)
        # Publish to the single module slot the possession chains read. Written
        # here and, crucially, ALSO written on the disabled path below, so the
        # slot can never outlive the match that filled it.
        from physics.adapter import set_active_adapter
        set_active_adapter(self.physics)

    @property
    def physics_enabled(self) -> bool:
        return getattr(self, "physics", None) is not None

    def resolve_pass_physically(self, start, end, kind: str = "short",
                                 *, intended: str = "",
                                 names=None):
        """Plan a pass in real coordinates and resolve it by arrival time.

        Returns the ``PassResolution``, or ``None`` when physics is disabled --
        so a caller can write the same code either way and let the flag decide.
        The engine does not yet route its own passes through here; this is the
        seam a caller uses, and the hook the internal routing will call.
        """
        if self.physics is None:
            return None
        self.physics.sync_clock(self.state.match_clock_s)
        return self.physics.resolve_pass(start, end, kind=kind,
                                         intended=intended, names=names)

    def _maybe_apply_touchline_manager(self, minute: int) -> None:
        """Touchline manager control (default ON).

        Gated by PLOFA_MANAGER_TOUCHLINE (default 1; set =0 to disable).
        Reads the game through manager_perception (coarse/delayed, no internals)
        and applies manager instructions to tactical profile + substitution urgency.
        """
        if os.environ.get("PLOFA_MANAGER_TOUCHLINE", "1") != "1":
            return
        try:
            from touchline_manager import touchline_instructions
        except Exception:
            return

        if not hasattr(self.state, "touchline_instructions"):
            self.state.touchline_instructions = {}
        if not hasattr(self.state, "touchline_history"):
            self.state.touchline_history = []
        if not hasattr(self, "_touchline_benches"):
            self._touchline_benches = {}
            try:
                from coaching_staff import get_or_create_staff_bench
                for _t, _m in ((self.config.home_team, getattr(self, "home_manager", None)), (self.config.away_team, getattr(self, "away_manager", None))):
                    name = getattr(_m, "name", "Head Coach") if _m is not None else "Head Coach"
                    self._touchline_benches[_t] = get_or_create_staff_bench(_t, manager_name=str(name))
            except Exception:
                self._touchline_benches = {}

        for team_name, profile, manager in (
            (self.config.home_team, self.home_profile, getattr(self, "home_manager", None)),
            (self.config.away_team, self.away_profile, getattr(self, "away_manager", None)),
        ):
            try:
                inst = touchline_instructions(self, team_name, brain=None, mind=getattr(manager, "mind", None))
            except Exception:
                continue

            # Bench staff reads (analysts/software/medical) -> coach decides.
            bench_decision = None
            bench = (getattr(self, "_touchline_benches", {}) or {}).get(team_name)
            if bench is not None:
                try:
                    from coaching_staff import bench_update
                    b = bench_update(self, team_name, bench)
                    bench_decision = b.get("decision")
                    self.state.touchline_instructions[f"__bench__{team_name}"] = bench_decision
                except Exception:
                    bench_decision = None

            # Bench watchers (subs/unavailable watching with eyes+memory).
            try:
                from bench_watchers import update_bench_watchers, refresh_active_carryovers
                if minute % 5 == 0:
                    bw = update_bench_watchers(self, minute)
                    self.state.touchline_instructions["__bench_watchers__"] = bw
                else:
                    # keep carryover decay active between watcher updates
                    self.state.touchline_instructions["__active_carryovers__"] = refresh_active_carryovers(self, minute)
            except Exception:
                pass

            posture = inst.posture
            sub_urgency = float(inst.sub_urgency)
            if bench_decision:
                tpost = str(bench_decision.get("tactical_posture") or posture)
                if tpost in ("HOLD", "PRESS", "PROTECT", "COMMIT", "RESET"):
                    # Coach listens to bench but keeps own read as base.
                    if tpost != posture:
                        posture = tpost
                sub_urgency = max(sub_urgency, float(bench_decision.get("sub_urgency", sub_urgency)))

            # Tactical control (bounded nudge). Stronger when manager is losing late.
            gd = (self.state.home_goals - self.state.away_goals) if team_name == self.config.home_team else (self.state.away_goals - self.state.home_goals)
            alpha = 0.45 if (gd < 0 and minute >= 60) else 0.30
            if hasattr(profile, "press_intensity"):
                profile.press_intensity = max(0.05, min(1.0, float(profile.press_intensity) * (1 - alpha) + inst.pressing_intensity * alpha))
            if hasattr(profile, "defensive_line"):
                line_target = {"PROTECT": 0.32, "HOLD": 0.50, "RESET": 0.45, "PRESS": 0.64, "COMMIT": 0.74}.get(posture, 0.5)
                profile.defensive_line = max(0.05, min(1.0, float(profile.defensive_line) * (1 - alpha) + line_target * alpha))
            if hasattr(profile, "width"):
                profile.width = max(0.05, min(1.0, float(getattr(profile, "width", 0.5)) * (1 - alpha) + inst.width * alpha))
            if hasattr(profile, "tempo"):
                profile.tempo = max(0.05, min(1.0, float(getattr(profile, "tempo", 0.5)) * (1 - alpha) + inst.tempo * alpha))
            if hasattr(profile, "directness"):
                direct_target = 0.62 if posture == "COMMIT" else (0.56 if posture == "PRESS" else (0.40 if posture == "PROTECT" else 0.50))
                profile.directness = max(0.05, min(1.0, float(getattr(profile, "directness", 0.5)) * (1 - alpha) + direct_target * alpha))
            if hasattr(profile, "compactness"):
                compact_target = 0.62 if posture in ("PROTECT", "RESET") else (0.48 if posture == "COMMIT" else 0.52)
                profile.compactness = max(0.05, min(1.0, float(getattr(profile, "compactness", 0.5)) * (1 - alpha) + compact_target * alpha))

            # Stance control.
            try:
                if hasattr(self.state, "team_stances") and isinstance(self.state.team_stances, dict):
                    stance = {"HOLD":"BALANCED","PRESS":"PRESSING","PROTECT":"DEFENSIVE","COMMIT":"ATTACKING","RESET":"BALANCED"}.get(posture, inst.team_stance)
                    self.state.team_stances[team_name] = stance
            except Exception:
                pass

            # Substitution control (manager urgency + player targets). This feeds existing sub controller.
            try:
                if self.sub_controller is not None and hasattr(self.sub_controller, "set_manager_urgency"):
                    self.sub_controller.set_manager_urgency(team_name, float(max(0.0, min(1.0, sub_urgency))))
                if self.sub_controller is not None and hasattr(self.sub_controller, "set_sub_targets") and bench_decision:
                    targets = list(bench_decision.get("sub_targets") or [])
                    # Rotation/protect-star plan: in low-risk matches, if comfortable after 60,
                    # rest heavy-minute players and give bench/youth minutes.
                    try:
                        from coaching_staff import season_context_snapshot
                        from rotation_policy import rotation_advice
                        ctx = season_context_snapshot(self, team_name)
                        heavy = [t.get("name") for t in targets if isinstance(t, dict) and t.get("name")]
                        mgr = getattr(self, "home_manager" if team_name == self.config.home_team else "away_manager", None)
                        personality = str(getattr(mgr, "personality", getattr(getattr(mgr, "profile", None), "personality", "balanced")))
                        ra = rotation_advice(team_name, str(ctx.get("opponent") or ""), team_rank=ctx.get("team_rank"), opp_rank=ctx.get("opp_rank"),
                                             heavy_minute_players=heavy, manager_personality=personality)
                        self.state.touchline_instructions[f"__rotation__{team_name}"] = ra.to_dict()
                        if ra.rotation_window and minute >= 60 and gd >= 0:
                            # increase urgency slightly for planned protection
                            sub_urgency = max(sub_urgency, 0.55)
                            if self.sub_controller is not None and hasattr(self.sub_controller, "set_manager_urgency"):
                                self.sub_controller.set_manager_urgency(team_name, float(max(0.0, min(1.0, sub_urgency))))
                            for t in targets:
                                if isinstance(t, dict):
                                    t["urgency"] = max(float(t.get("urgency", 0.5)), 0.55)
                    except Exception:
                        pass
                    bench_players = [p for p in (self.squads.get(team_name, {}).get("substitutes", []) or []) if not getattr(p, "_used_as_sub", False)]
                    used = set()
                    for t in targets:
                        if not isinstance(t, dict): continue
                        off_name = t.get("name")
                        off = next((p for p in (self.active_players.get(team_name, []) or []) if getattr(p, "name", "") == off_name), None)
                        pos = getattr(getattr(off, "dna", None), "position", getattr(off, "position", "")) if off else ""
                        cand = None
                        for bp in bench_players:
                            bname = getattr(bp, "name", "")
                            if bname in used: continue
                            bpos = getattr(getattr(bp, "dna", None), "position", getattr(bp, "position", ""))
                            if pos and bpos == pos:
                                cand = bp; break
                        if cand is None:
                            for bp in bench_players:
                                bname = getattr(bp, "name", "")
                                if bname not in used:
                                    cand = bp; break
                        if cand is not None:
                            t["preferred_on"] = getattr(cand, "name", "")
                            used.add(t["preferred_on"])
                    self.sub_controller.set_sub_targets(team_name, targets)
            except Exception:
                pass

            # Expose for inspection/export.
            try:
                payload = inst.to_dict()
                payload["final_posture"] = posture
                payload["final_sub_urgency"] = round(float(sub_urgency), 3)
                if bench_decision:
                    payload["bench_decision"] = bench_decision
                self.state.touchline_instructions[team_name] = payload
                history = self.state.touchline_history
                if not history or history[-1].get("minute") != minute or history[-1].get("team") != team_name:
                    # Keep sparse history (changes / key minutes).
                    prev = self.state.touchline_instructions.get(f"__prev__{team_name}")
                    changed = (prev != (posture, round(inst.pressing_intensity, 2), round(float(sub_urgency), 2)))
                    if changed or minute in (1, 10, 30, 45, 46, 60, 75, 85, 90):
                        history.append({
                            "minute": minute,
                            "team": team_name,
                            "posture": posture,
                            "stance": {"HOLD":"BALANCED","PRESS":"PRESSING","PROTECT":"DEFENSIVE","COMMIT":"ATTACKING","RESET":"BALANCED"}.get(posture, inst.team_stance),
                            "pressing": round(inst.pressing_intensity, 3),
                            "sub_urgency": round(float(sub_urgency), 3),
                            "reason": inst.reason,
                            "bench": (bench_decision.get("decision") if bench_decision else None),
                        })
                        self.state.touchline_instructions[f"__prev__{team_name}"] = (posture, round(inst.pressing_intensity, 2), round(float(sub_urgency), 2))
                        if len(history) > 120:
                            del history[:-120]
            except Exception:
                pass

    def physics_report(self) -> str:
        """Diagnostics for the physics layer, or a note that it is off."""
        if self.physics is None:
            return ("physics: disabled (MatchConfig.physics_enabled is False, "
                    "so this match ran entirely on the legacy path)")
        lines = [self.physics.report()]
        if getattr(self.config, "physics_strict", False):
            self.physics.world.assert_clean()
            lines.append("strict mode: no physics violations recorded")
        return "\n".join(lines)

    def _reset_positions_to_halves(self):
        """Reset positions for a kickoff restart.
        
        Physics: the KICKING team's attackers step up to the centre circle
        because they are the ones who initiate play. The defending team
        holds its defensive shape. A hard snap is correct here because
        the whistle gives everyone ~10 seconds to station themselves.
        """
        kickoff_team = self.state.pending_kickoff_for or self.state.possession_team
        defending_team = (
            self.config.away_team if kickoff_team == self.config.home_team
            else self.config.home_team
        )
        z_on = _position_engine.player_z_enabled()
        for team_name, team_players in self.active_players.items():
            for p in team_players:
                name = getattr(p, "name", "")
                state = self.position_engine.states.get(name)
                if not state:
                    continue
                if z_on:
                    _position_engine.reset_vertical_state(state, now_s=self.state.match_clock_s)
                if team_name != kickoff_team:
                    # Fix 3: migrate as a pending sprint target, never a snap.
                    # The body jogs home over the celebration window (GOAL
                    #_CELEBRATION draws 10–30 s); halftime/kickoff callers with
                    # no celebration see the same pending target serve from
                    # the next dead-phase tick, which is also how the
                    # broadcast records it.
                    rx = state.home_x
                    ry = state.home_y
                    own_goal_x = 0.0 if team_name == self.config.home_team else 105.0
                    if (team_name == self.config.home_team and rx > 52.5) or (
                        team_name == self.config.away_team and rx < 52.5
                    ):
                        rx = own_goal_x + (52.5 - own_goal_x) * 0.5
                    state.pending_x = max(0.0, min(105.0, rx))
                    state.pending_y = max(0.0, min(68.0, ry))
                    state.pending_ticks = 0
                    continue
                # Kicking team: push attackers toward the centre circle in a
                # deterministic kickoff shape (sorted by name within the unit,
                # evenly spaced around the centre -- no random jitter).
                pos = getattr(p, "position", "")
                if pos in ("ST", "LW", "RW", "CAM"):
                    group = sorted(
                        (getattr(pl, "name", "") for pl in team_players
                         if getattr(pl, "position", "") in
                         ("ST", "LW", "RW", "CAM")))
                    gi = group.index(name) if name in group else 0
                    n = max(1, len(group))
                    rx = 50.0 + ((gi % 3) - 1) * 2.0
                    ry = 34.0 + (gi - (n - 1) / 2.0) * 5.0
                elif pos in ("CM", "CDM"):
                    group = sorted(
                        (getattr(pl, "name", "") for pl in team_players
                         if getattr(pl, "position", "") in ("CM", "CDM")))
                    gi = group.index(name) if name in group else 0
                    n = max(1, len(group))
                    rx = 42.0 + ((gi % 3) - 1) * 2.0
                    ry = 34.0 + (gi - (n - 1) / 2.0) * 6.0
                else:
                    rx = state.home_x
                    ry = state.home_y
                state.pending_x = max(0.0, min(105.0, rx))
                state.pending_y = max(0.0, min(68.0, ry))
                state.pending_ticks = 0

    def _pick_kickoff_taker(self, team_name: str) -> str:
        """Pick a realistic kickoff taker from the active squad.
        
        Real football: the player who steps up is almost always an
        attacker or midfielder (CAM, CM, LW, RW, CDM) -- the same
        players who naturally stand closest to the centre circle
        after the teams reset. CBs and fullbacks do not take kickoffs.
        """
        players = self.active_players.get(team_name, [])
        if not players:
            return "Kickoff Taker"

        preferred = ["CAM", "CM", "LW", "RW", "CDM"]
        candidates = [
            p for p in players
            if getattr(p, "position", "") in preferred
        ]
        if not candidates:
            candidates = list(players)

        def dist_to_centre(p):
            s = self.position_engine.states.get(getattr(p, "name", ""))
            if s:
                return ((s.current_x - 52.5) ** 2 + (s.current_y - 34.0) ** 2) ** 0.5
            return 999.0

        candidates.sort(key=dist_to_centre)
        return candidates[0].name

    def _decide_added_time(self) -> int:
        """Realistic added time based on match events."""
        # Base: 2-6 minutes
        # More goals, cards, and subs = more added time
        base = random.randint(2, 6)
        goal_bonus = len(self.goals) * 0.5
        card_bonus = len(self.cards) * 0.3
        sub_bonus = (self.state.home_subs_made + self.state.away_subs_made) * 0.15
        added = int(base + goal_bonus + card_bonus + sub_bonus)
        self.state.added_time = min(added, 12)  # Cap at 12
        return self.state.added_time

    def _simulate_minute(self, minute: int, style: TeamStyle):
        """
        Simulate a single minute of football.

        Real football generates 22-28 events per minute (StatsBomb standard).
        This method runs 2-4 possession sequences per minute, each generating
        8-15 events through the full causal chain:
            carry -> pass -> ball_receipt -> pressure -> carry -> pass...

        Target: 1,500-3,400 total events per match.
        """
        from event_chain import ChainDispatcher

        phase     = self.state.phase
        home_team = self.config.home_team
        away_team = self.config.away_team

        # Checkpoint 6.1 -- possession-share tracking for THIS minute.
        # Used by _run_minute (after this method returns) to decide each
        # team's attacking/defensive SHAPE for the drift that precedes the
        # next minute. Previously that decision used self.state.possession_team
        # captured BEFORE this method ran -- i.e. whoever last had the ball at
        # the END of the PREVIOUS minute -- even though possession flips 2-4
        # times inside this very method. Counting actual sequences here closes
        # that staleness gap.
        self._minute_home_seq = 0
        self._minute_away_seq = 0

        # Checkpoint 11 -- a cross situation only shapes the current minute.
        self.state.cross_active = False
        self.state.cross_corner_done = False

        # ── POSSESSION SPLIT ──────────────────────────────────────────
        home_poss, away_poss = PossessionEngine.calculate_possession_split(
            *_brain_possession_profiles(
                self.home_profile, self.away_profile,
                self.home_manager, self.away_manager),
            self.state, home_team
        )

        # ── SEQUENCES PER MINUTE ──────────────────────────────────────
        # Real football: possession changes hands multiple times per minute.
        # High-tempo styles (gegenpressing, ultra-attacking) generate more.
        # Low-tempo styles (park-the-bus) generate fewer.
        # Checkpoint 23: proactive styles tick one extra sequence per minute.
        # Per-sequence shot probability is divided by n_sequences below, so
        # this raises PASS VOLUME (real matches: 450-700 passes/team, hub
        # midfielders 60-90 passes) without inflating shots or scorelines.
        # Combined with tempo circulation, the extra sequences are spent
        # weaving the middle-third web rather than producing more chances.
        base_sequences = {
            "ultra_attacking":      random.randint(4, 5),
            "attacking":            random.randint(4, 5),
            "gegenpressing":        random.randint(4, 5),
            "tiki_taka":            random.randint(4, 5),
            "vertical_tiki_taka":   random.randint(4, 5),
            "balanced":             random.randint(3, 4),
            "structured_possession": random.randint(3, 4),
            "fluid_counter":        random.randint(2, 4),
            "wing_play":            random.randint(3, 4),
            "defensive":            random.randint(2, 3),
            "route_one":            random.randint(2, 3),
            "park_the_bus":         random.randint(1, 3),
            "ultra_defensive":      random.randint(1, 2),
        }
        # Use the more active team's style to determine match tempo
        home_style = self.home_profile.style.value
        away_style = self.away_profile.style.value
        tempo_style = home_style if home_poss >= away_poss else away_style
        n_sequences = base_sequences.get(tempo_style, random.randint(2, 4))

        # Added time is more frantic
        if self.state.phase.value == "added_time":
            n_sequences = min(n_sequences + 1, 5)

        # ── SIMULATE EACH SEQUENCE ────────────────────────────────────
        for seq_idx in range(n_sequences):
            # ── KICKOFF (Start of half / After Goal) ──────────────────
            kickoff_this_seq = False
            if self.state.pending_kickoff_for:
                kickoff_team = self.state.pending_kickoff_for
                self.state.pending_kickoff_for = ""
                self.state.possession_team = kickoff_team
                self.state.possession_winner = ""  # restart owns possession
                self.state.last_ball_x = 52.5
                self.state.last_ball_y = 34.0

                # Realism: snap both teams back to their formation halves
                # so the restart begins from a clean shape, not a scrambled
                # goal-sequence tail.
                self._reset_positions_to_halves()

                # Checkpoint 9 -- ball back at centre circle: both teams'
                # danger returns to the low kickoff baseline.
                self.threat.on_kickoff(minute)
                
                taker = self._pick_kickoff_taker(kickoff_team)
                
                self.timeline.append(MatchEvent(
                    minute=minute, second=0,
                    # The TRUE clock (2026-10-20).  A kickoff is emitted by
                    # the engine directly, so no chain mark covers it and
                    # the chronology cannot stamp it.  Without this the
                    # event had NO clock, the exporter fell back to
                    # `minute * 60 + second` (= 60 s), and the exported
                    # timeline went BACKWARDS at the first event -- the
                    # kickoff at "60 s" followed by a pass at 0.0 s.
                    match_clock_s=round(float(self.state.match_clock_s), 2),
                    event_type=EventType.KICKOFF,
                    team=kickoff_team,
                    player=taker,
                    location_x=52.5, location_y=34.0,
                    phase=self.state.phase, game_state=self.state.game_state
                ))
                
                # After kickoff, the sequence proceeds with kickoff_team in
                # possession. The kickoff team is NOT re-rolled by the normal
                # possession split below (that would randomise a restart away
                # ~50% of the time); it keeps the ball for this sequence.
                attacking_team = kickoff_team
                defending_team = home_team if kickoff_team == away_team else away_team
                kickoff_this_seq = True
                if kickoff_team == home_team:
                    self._minute_home_seq += 1
                else:
                    self._minute_away_seq += 1
            else:
                pass
                
            # ── CHECKPOINT 6: CONSUME A PENDING CORNER FIRST ──────────
            # If a chain earlier this minute reported corner_won, that
            # team is OWED this sequence as an actual corner -- not a
            # fresh random roll of possession/situation. This is what
            # makes corners a genuine consequence of a blocked shot or
            # defensive clearance rather than an independently-drawn
            # situation that merely happened to coincide.
            # Fix: anchor corner to state.last_ball_x/y so there's no teleport.
            pending_corner_home = self.state.pending_corners_home > 0
            pending_corner_away = self.state.pending_corners_away > 0
            if pending_corner_home or pending_corner_away:
                if pending_corner_home:
                    corner_team = home_team
                    self.state.pending_corners_home -= 1
                else:
                    corner_team = away_team
                    self.state.pending_corners_away -= 1
                corner_opponent = away_team if corner_team == home_team else home_team
                self.state.possession_team = corner_team
                self.state.possession_winner = ""  # restart owns possession
                if corner_team == home_team:
                    self._minute_home_seq += 1
                else:
                    self._minute_away_seq += 1
                # Anchor corner to last ball position -- a corner doesn't
                # teleport the ball; it was won from a blocked shot/clearance
                # right there, and the set piece delivery is from that context.
                #
                # `attacks_right` was MISSING here, so it took the
                # `set_piece` default of True and every away-team corner was
                # resolved as if that team attacked the right-hand goal. Its
                # box grid, its taker, its delivery target, the contact point
                # and any loose-ball follow-up were all placed at the away
                # team's OWN end. Measured: 6 of 36 shots in a two-match
                # sample were taken on the shooting team's own half, all of
                # them the away side, split between the corner shot itself and
                # the open-play shot that followed the loose ball. The other
                # four `set_piece` call sites (penalty, offside FK, foul FK,
                # and the in-play branch) already passed it, which is why the
                # frame was right everywhere except corners.
                self.state.last_ball_x = min(105.0, max(83.0, self.state.last_ball_x))
                self.state.last_ball_y = max(5.0, min(63.0, self.state.last_ball_y))
                sp_result = ChainDispatcher.set_piece(
                    minute, corner_team, corner_opponent,
                    self.active_players.get(corner_team, []),
                    self.active_players.get(corner_opponent, []),
                    self.state, SituationType.CORNER,
                    attacks_right=(corner_team == home_team),
                    position_engine=self.position_engine,
                    routine=self._sp_routine(
                        corner_team, SituationType.CORNER, minute,
                        self.active_players.get(corner_team, [])),
                )
                if self._absorb_chain(sp_result, minute): break
                continue

            # ── CHECKPOINT X: CONSUME A PENDING PENALTY FIRST ──────────
            # A foul the defending team committed inside its own box wins a
            # spot kick for the fouled side. Like won corners, this queues
            # the ACTUAL penalty sequence rather than leaving PENALTY_WON as
            # a dangling event. The fouled team kicks toward the same goal it
            # was attacking when the foul was drawn.
            pending_pen_home = self.state.pending_penalty_home > 0
            pending_pen_away = self.state.pending_penalty_away > 0
            if pending_pen_home or pending_pen_away:
                pen_team = home_team if pending_pen_home else away_team
                if pending_pen_home:
                    self.state.pending_penalty_home -= 1
                else:
                    self.state.pending_penalty_away -= 1
                pen_opponent = away_team if pen_team == home_team else home_team
                self.state.possession_team = pen_team
                self.state.possession_winner = ""  # restart owns possession
                if pen_team == home_team:
                    self._minute_home_seq += 1
                else:
                    self._minute_away_seq += 1
                # The conceding (defending/fouling) side is charged with the
                # spot -- this is what the per-team CAP reads so a siege can't
                # cascade into a string of penalties against the same defence.
                self.state.penalties_taken[pen_opponent] = self.state.penalties_taken.get(pen_opponent, 0) + 1
                pen_result = ChainDispatcher.set_piece(
                    minute, pen_team, pen_opponent,
                    self.active_players.get(pen_team, []),
                    self.active_players.get(pen_opponent, []),
                    self.state, SituationType.PENALTY,
                    attacks_right=(pen_team == home_team),
                    position_engine=self.position_engine,
                )
                if self._absorb_chain(pen_result, minute): break
                continue

            # ── CHECKPOINT 8: RESTART SEQUENCES ─────────────────────────
            # Goal kick first (direct from shot-end on goal line), then
            # throw-in (wide of the posts, on the sideline).
            if self.state.pending_goal_kick_for:
                gk_team = self.state.pending_goal_kick_for
                self.state.pending_goal_kick_for = ""
                gk_opponent = home_team if gk_team == away_team else away_team
                self.state.possession_team = gk_team
                self.state.possession_winner = ""  # restart owns possession
                if gk_team == home_team:
                    self._minute_home_seq += 1
                else:
                    self._minute_away_seq += 1
                gk_result = ChainDispatcher.goal_kick(
                    minute, gk_team, gk_opponent,
                    self.active_players.get(gk_team, []),
                    self.active_players.get(gk_opponent, []),
                    self.home_profile if gk_team == home_team else self.away_profile,
                    self.state,
                    position_engine=self.position_engine,
                )
                if self._absorb_chain(gk_result, minute): break
                continue

            if self.state.pending_throw_in_for:
                throw_team = self.state.pending_throw_in_for
                self.state.pending_throw_in_for = ""
                throw_opponent = home_team if throw_team == away_team else away_team
                self.state.possession_team = throw_team
                self.state.possession_winner = ""  # restart owns possession
                if throw_team == home_team:
                    self._minute_home_seq += 1
                else:
                    self._minute_away_seq += 1
                throw_result = ChainDispatcher.throw_in(
                    minute, throw_team, throw_opponent,
                    self.active_players.get(throw_team, []),
                    self.active_players.get(throw_opponent, []),
                    self.home_profile if throw_team == home_team else self.away_profile,
                    self.state,
                    self.state.pending_restart_x,
                    self.state.pending_restart_y,
                    position_engine=self.position_engine,
                )
                if self._absorb_chain(throw_result, minute): break
                continue

            # Checkpoint 19 -- offside free kicks: when a pass in open play
            # is detected as offside, the defending team gets a free kick
            # at the offside location (not a random zone).
            if self.state.pending_offside_fk_for:
                fk_team = self.state.pending_offside_fk_for
                self.state.pending_offside_fk_for = ""
                fk_opponent = home_team if fk_team == away_team else away_team
                self.state.possession_team = fk_team
                self.state.possession_winner = ""  # restart owns possession
                if fk_team == home_team:
                    self._minute_home_seq += 1
                else:
                    self._minute_away_seq += 1
                fk_result = ChainDispatcher.set_piece(
                    minute, fk_team, fk_opponent,
                    self.active_players.get(fk_team, []),
                    self.active_players.get(fk_opponent, []),
                    self.state, SituationType.DIRECT_FREEKICK,
                    attacks_right=(fk_team == home_team),
                    context_x=self.state.pending_offside_fk_x,
                    context_y=self.state.pending_offside_fk_y,
                    position_engine=self.position_engine,
                    routine=self._sp_routine(
                        fk_team, SituationType.DIRECT_FREEKICK, minute,
                        self.active_players.get(fk_team, []),
                        fk_context=(self.state.pending_offside_fk_x,
                                    self.state.pending_offside_fk_y)),
                )
                # Stamp the actual offside location onto the FREEKICK_WON event
                # so the exporter records it at the correct coordinates.
                for ev in fk_result.events:
                    if ev.event_type == EventType.FREEKICK_WON:
                        ev.location_x = self.state.pending_offside_fk_x
                        ev.location_y = self.state.pending_offside_fk_y
                        break
                if self._absorb_chain(fk_result, minute): break
                continue

            # ── FOUL-AWARDED FREE KICK (consume) ────────────────────────
            # The counterpart to the foul award. Placed at the FOUL SPOT, not
            # at the offside spot, so `attacks_right` here is the foul victim's
            # direction and the spot is already in absolute pitch coordinates.
            # The chain decides direct-vs-crossed from the geometry
            # (event_chain._freekick_chain: x > 78 when attacking right),
            # which is why direct free kicks finally become reachable.
            pending_foul_home = self.state.pending_foul_fk_home > 0
            pending_foul_away = self.state.pending_foul_fk_away > 0
            if pending_foul_home or pending_foul_away:
                if pending_foul_home:
                    foul_fk_team = home_team
                    self.state.pending_foul_fk_home -= 1
                else:
                    foul_fk_team = away_team
                    self.state.pending_foul_fk_away -= 1
                foul_fk_opponent = (away_team if foul_fk_team == home_team
                                    else home_team)
                self.state.possession_team = foul_fk_team
                self.state.possession_winner = ""  # restart owns possession
                if foul_fk_team == home_team:
                    self._minute_home_seq += 1
                else:
                    self._minute_away_seq += 1
                fk_result = ChainDispatcher.set_piece(
                    minute, foul_fk_team, foul_fk_opponent,
                    self.active_players.get(foul_fk_team, []),
                    self.active_players.get(foul_fk_opponent, []),
                    self.state, SituationType.DIRECT_FREEKICK,
                    attacks_right=(foul_fk_team == home_team),
                    context_x=self.state.pending_foul_fk_x,
                    context_y=self.state.pending_foul_fk_y,
                    position_engine=self.position_engine,
                    routine=self._sp_routine(
                        foul_fk_team, SituationType.DIRECT_FREEKICK, minute,
                        self.active_players.get(foul_fk_team, []),
                        fk_context=(self.state.pending_foul_fk_x,
                                    self.state.pending_foul_fk_y)),
                )
                for ev in fk_result.events:
                    if ev.event_type == EventType.FREEKICK_WON:
                        ev.location_x = self.state.pending_foul_fk_x
                        ev.location_y = self.state.pending_foul_fk_y
                        break
                if self._absorb_chain(fk_result, minute): break
                continue

            # Decide which team has possession this sequence
            # weighted by possession split. The kickoff sequence keeps the ball
            # with the kicking team (set above) and is NOT re-rolled here.
            if not kickoff_this_seq:
                # Causal possession carry (Checkpoint): a team that just WON
                # the ball in open play is OWED this sequence -- real possession
                # chains are causal, not a memoryless coin flip. Applied
                # ~POSSESSION_CARRY_PROB of the time so the possession-target
                # weighting and calibrated split stay enforceable.
                attacking_team, defending_team = self._resolve_sequence_attacker(
                    home_poss, home_team, away_team
                )
                self.state.possession_team = attacking_team
                if attacking_team == home_team:
                    self._minute_home_seq += 1
                else:
                    self._minute_away_seq += 1

            from tactical_ai import TacticalAI
            att_raw_profile = self.home_profile if attacking_team == home_team else self.away_profile
            def_raw_profile = self.away_profile if attacking_team == home_team else self.home_profile

            # Calculate average stamina for each team
            def get_avg_stamina(team_name):
                if not self.sub_controller: return 100.0
                players = self.active_players.get(team_name, [])
                staminas = [self.sub_controller.stamina[p.name].current_stamina for p in players if getattr(p, 'name', '') in self.sub_controller.stamina]
                return sum(staminas) / len(staminas) if staminas else 100.0

            att_avg_stamina = get_avg_stamina(attacking_team)
            def_avg_stamina = get_avg_stamina(defending_team)

            att_profile = TacticalAI.adjust(
                att_raw_profile, self.state, attacking_team, home_team,
                red_cards_against=self.state.home_red_cards if attacking_team != home_team
                                else self.state.away_red_cards,
                avg_stamina=att_avg_stamina,
                manager=(self.home_manager if attacking_team == home_team
                         else self.away_manager),
                engine=self,
            )
            def_profile = TacticalAI.adjust(
                def_raw_profile, self.state, defending_team, home_team,
                red_cards_against=self.state.home_red_cards if defending_team != home_team
                                else self.state.away_red_cards,
                avg_stamina=def_avg_stamina,
                manager=(self.home_manager if defending_team == home_team
                         else self.away_manager),
                engine=self,
            )

            att_players = self.active_players.get(attacking_team, [])
            def_players = self.active_players.get(defending_team, [])

            if not att_players:
                continue

            # ── MOMENTUM & GAME STATE ────────────────────────────────
            att_manager = (self.home_manager if attacking_team == home_team
                           else self.away_manager)
            att_composure = getattr(att_manager, "composure_scale", lambda: 1.0)() \
                if att_manager is not None else 1.0
            momentum_mod    = MomentumEngine.get_attacking_probability_modifier(
                self.state, attacking_team, home_team)
            game_state_mod  = MomentumEngine.get_game_state_modifier(
                self.state, attacking_team, home_team, composure=att_composure)
            phase_goal_mult = PhaseEngine.goal_mult(phase)

            attacks_right = (attacking_team == home_team)

            # ── TRANSITION PRESS ─────────────────────────────────────
            # A dedicated transition event happens ~25% of sequences
            # (on top of the pressure events embedded in PossessionChain)
            press_prob = (
                def_profile.press_intensity
                * PhaseEngine.press_mult(phase)
                * 0.25
            )
            if random.random() < press_prob:
                trans_cp = None
                if self.state.counterpress_active(defending_team):
                    trans_cp = {"active": True,
                                "x": self.state.counterpress_x,
                                "y": self.state.counterpress_y}
                trans_result = ChainDispatcher.transition(
                    minute, defending_team, attacking_team,
                    def_players, att_players, def_profile, self.state,
                    position_engine=self.position_engine,
                    attacks_right=attacks_right,
                    counterpress=trans_cp,
                )
                if self._absorb_chain(trans_result, minute): break
                if trans_result.possession_lost:
                    # Ball changes hands -- the team that just lost it arms a
                    # counterpress burst at the recovery zone for the next few
                    # seconds of match clock. The recovering team is OWED the
                    # next sequence (real possession is causal), barring a
                    # restart redirect.
                    self._arm_possession_winner(defending_team, trans_result)
                    self.state.set_counterpress(
                        attacking_team,
                        self.state.last_ball_x,
                        self.state.last_ball_y,
                    )
                    # Next sequence starts with the recovering team
                    continue

            # ── POSSESSION SEQUENCE ──────────────────────────────────
            # Sequence length varies by style and game state
            seq_length = PossessionEngine.sequence_length(
                att_profile, self.state,
                oppressor_starve=getattr(def_profile, "starve", 0.0),
            )

            # Pass defending players into possession chain so it can
            # generate realistic pressure events at the right locations.
            # Checkpoint 15: the DEFENDING team's live (TacticalAI-adjusted)
            # press intensity and pressing style are passed through so the
            # possession chain resolves the correct pressing profile for the
            # cover-shadow geometry and per-profile press probabilities
            def_press = def_profile.press_intensity
            if getattr(self.state, "weather_enabled", False):
                def_press *= WeatherPhysics.pressing_intensity_mult(self.weather_condition)

            poss_cp = None
            if self.state.counterpress_active(defending_team):
                poss_cp = {"active": True,
                           "x": self.state.counterpress_x,
                           "y": self.state.last_ball_y}
            # Phase 8 v1 -- coach-to-player instructions (opt-in): the
            # attacking team's live manager speaks to this sequence's
            # carriers (stored posture read -- no decide() poll). Static /
            # BALANCED / flag OFF yields None -> chain byte-identical.
            _coach_instr = None
            if USE_MANAGER_BRAIN:
                from coach_instructions import instructions_for_manager as _instr_for
                _att_mgr = (self.home_manager if attacking_team == home_team
                            else self.away_manager)
                _coach_instr = _instr_for(
                    _att_mgr, self.state.team_patterns.get(attacking_team))
            poss_result = ChainDispatcher.possession(
                minute, attacking_team, att_players,
                att_profile, self.state, seq_length,
                defending_players=def_players,
                position_engine=self.position_engine,
                context_x=self.state.last_ball_x,
                context_y=self.state.last_ball_y,
                attacks_right=attacks_right,
                def_press_intensity=def_press,
                def_style_key=def_raw_profile.style.value,
                att_style_key=att_raw_profile.style.value,
                counterpress=poss_cp,
                coach_instructions=_coach_instr,
            )
            self._credit_possession(
                attacking_team, poss_result.sequence_duration_s,
                poss_result.player_possession_s,
            )
            if self._absorb_chain(poss_result, minute): break

            if poss_result.possession_lost:
                # Turnover: the attacking team just lost the ball. The
                # recovering (defending) team is OWED the next open-play
                # sequence -- real possession chains are causal. Arm their
                # counterpress burst anchored at the recovery zone (where the
                # ball ended) so the NEXT sequence's defending pressures spike
                # around that zone instead of reverting to the static line.
                self._arm_possession_winner(defending_team, poss_result)
                self.state.set_counterpress(
                    attacking_team,
                    self.state.last_ball_x,
                    self.state.last_ball_y,
                )
                if self._defensive_recovery(
                    minute, poss_result, attacking_team, defending_team,
                    att_players, def_players, attacks_right, def_avg_stamina,
                ):
                    break
                continue  # Next sequence starts with the recovering team (carried above)

            # ── ATTACKING MATRIX SHOT HAND-OFF (Checkpoint 10) ──────────
            # The possession chain's per-touch matrix resolved SHOOT: the ball
            # carrier's touch already set the shot anchor. Dispatch the existing
            # AttackChain shot pipeline anchored at that position (reusing its
            # xG / body-part / angle-difficulty / GK / woodwork / corner /
            # restart logic unchanged), then hand control back to the loop --
            # the attack chain's outcome (goal / save / miss / block) already
            # determined possession for the next sequence. `continue` also
            # guarantees the independent shot_prob block below never fires a
            # second chance from the same sequence.
            if poss_result.shoot_decision:
                att_result = ChainDispatcher.attack(
                    minute, attacking_team, defending_team,
                    att_players, def_players,
                    att_profile, def_profile, self.state, SituationType.OPEN_PLAY,
                    position_engine=self.position_engine,
                    context_x=poss_result.shoot_x,
                    context_y=poss_result.shoot_y,
                    attacks_right=attacks_right,
                    # The possession chain already recorded WHO decided to
                    # shoot (`PossessionChain` sets `shoot_player` at all three
                    # SHOOT sites). Passing it makes the shot CAUSED by the
                    # play: the pass that delivered the ball is then the key
                    # pass and its passer the assist. It used to be dropped
                    # here, so the shooter was re-drawn by role weight and
                    # distance to the ball -- which is how a goal ended up
                    # scored from 25 m by a man who never touched the ball.
                    shooter_name=poss_result.shoot_player,
                    # ...and the real passer, so the assist is TRUE TRACKING
                    # instead of a role-weighted random draw. "" means nobody
                    # passed to him, i.e. an UNASSISTED goal -- which is a real
                    # and common outcome, and is recorded as absent rather than
                    # filled with a plausible name.
                    assister_name=poss_result.shoot_assister,
                    # The brain's decision, carried through so the SHOT_* event
                    # AttackChain writes can carry it too. None on the matrix-
                    # authority paths, where no brain decision was taken.
                    decision_meta=poss_result.decision_meta,
                )
                self._maybe_var_overturn(att_result, poss_result, minute, attacking_team)
                if self._absorb_chain(att_result, minute): break
                if self._maybe_loose_ball(
                    minute, att_result, attacking_team, defending_team,
                    att_players, def_players, attacks_right,
                ):
                    break
                continue

            # ── DEFENSIVE CONTEST (Checkpoint 6 + Checkpoint 9) ─────────
            # Causal gating fix: standalone tackles/interceptions/clearances/
            # blocks (DefensiveChain) previously never fired in open play at
            # all -- this is what "a tackle = pressure but not vice versa"
            # actually requires. A defensive action here is now GATED behind
            # a real PRESS event having occurred earlier in this same
            # possession sequence (PossessionChain's embedded pressure
            # checks), and its frequency scales directly with the defending
            # team's press_intensity -- a high-press side genuinely racks up
            # more tackles/clearances/blocks, not just more presses.
            #
            # Checkpoint 9 -- the DANGER LEVEL now steers WHICH action the
            # defence reaches for: when the ball is close to their goalpost
            # xy, they get it away (clearance/block bias); when danger is
            # low they win it back (tackle/interception bias). The defender
            # picks the action closest to the ball, and clears an AERIAL
            # ball with a headed clearance vs a low ball with a foot one.
            # Checkpoint -- TACKLE VOLUME fix (why teams were seeing too few
            # tackles):
            # Defensive contests were GATED behind a PRESS event having
            # happened in this exact sequence (the `pressure_occurred` guard
            # below). But a press is a narrow, probabilistically-scored event
            # (engagement range x zone prob x intensity), so many possessions
            # produced NO press roll at all -- silently starving the entire
            # defensive chain (tackles + interceptions + blocks) of chances to
            # fire. That is precisely "a tackle = pressure but not vice versa":
            # proactive defending should generate its own contests, not wait
            # for a press event to happen to unlock them.
            #
            # Fix: the defensive contest now fires on its OWN probability,
            # proportional to the defending team's press_intensity (how
            # engaged the whole team is) and the phase multiplier -- 
            # INDEPENDENT of whether a PRESS event happened to roll -- so a
            # pressing side records tackles at realistic volume. A press event
            # in the sequence still nudges the chance up (pressing player IS
            # closer to the ball), but it is no longer a hard pre-requisite.
            pressure_occurred = any(
                e.event_type == EventType.PRESS for e in poss_result.events
            )
            base_contest = def_profile.press_intensity * PhaseEngine.press_mult(phase)
            # Whether a press event actually happened boosts the raw contest
            # chance (the pressing defender is tight to the ball).
            if pressure_occurred:
                base_contest += 0.18
            contest_prob = min(0.72, base_contest * 0.6)
            if random.random() < contest_prob:
                    last_evt = poss_result.events[-1]
                    ctx_x = last_evt.end_x if last_evt.end_x is not None else last_evt.location_x
                    ctx_y = last_evt.end_y if last_evt.end_y is not None else last_evt.location_y
                    danger = self.threat.danger_at(defending_team)
                    # PERCEPTION-GATED DANGER: with PLOFA_DEF_VISION=1 this is                    # the acting defender's OWN read (eyes + DNA); the legacy
                    # team-level danger modulation is the gate-off path.
                    danger, perception_mult, read_meta, read = \
                        self._perceived_danger(
                            defending_team, ctx_x, ctx_y, attacks_right)
                    own_goal_x = 105.0 if attacks_right else 0.0
                    _read_bx = read.perceived_x if read is not None \
                        else self.state.last_ball_x
                    _read_by = read.perceived_y if read is not None \
                        else self.state.last_ball_y
                    # DEFENSIVE CONTEST OWNERSHIP: the deterministic owner is
                    # the actor for the facing, tightness, action choice and
                    # chain execution (None when the gate is off).
                    _owner = self._owner_name_for(
                        defending_team, ctx_x, ctx_y, read)
                    _face_x, _face_y = self._defender_facing_at(
                        defending_team,
                        read.perceived_x if read is not None else ctx_x,
                        read.perceived_y if read is not None else ctx_y,
                        own_goal_x,
                        defender_name=_owner)
                    _opp_dist = self._contest_distance(
                        defending_team, attacking_team, ctx_x, ctx_y,
                        defender_name=_owner)
                    # Action type: the acting defender's own DNA + read
                    # (with the learned DefensiveActionBrain as situational
                    # prior when loaded).  The physical clearance/block
                    # feasibility grip lives inside _def_action_choice (a
                    # "clearance" 60 m from our own goal line is a turnover,
                    # not an act).
                    action_type = _def_action_choice(
                        self, defending_team, attacking_team,
                        danger, ctx_x, ctx_y,
                        self._infer_aerial_ball(poss_result.events, last_evt),
                        _opp_dist,
                        attacks_right,
                        _read_bx, _read_by,
                        press_occurred=pressure_occurred,
                        site="contest",
                        owner_name=_owner,
                        perception_mult=perception_mult,
                        read=read,
                    )
                    if action_type == "contain":
                        # Owner chose to jockey: no event, no phantom duel;
                        # the attacking sequence simply continues.
                        pass
                    else:
                        def_result = ChainDispatcher.defensive_action(
                            minute, defending_team, attacking_team,
                            def_players, att_players, self.state, action_type,
                            context_x=ctx_x, context_y=ctx_y,
                            attacks_right=attacks_right,
                            danger_level=danger,
                            perception_mult=perception_mult,
                            ball_aerial=self._infer_aerial_ball(poss_result.events, last_evt),
                            own_goal_x=own_goal_x,
                            position_engine=self.position_engine,
                            ball_z=self._infer_ball_height(poss_result.events, last_evt),
                            defender_facing_x=_face_x,
                            defender_facing_y=_face_y,
                            opponent_distance=_opp_dist,
                            stamina=def_avg_stamina,
                            referee_strictness=self.config.referee_strictness,
                            def_read_meta=read_meta,
                            owner_name=_owner,
                        )
                        if self._absorb_chain(def_result, minute): break
                        if def_result.possession_lost:
                            self._arm_possession_winner(defending_team, def_result)
                            continue  # Defense won the ball -- next sequence is theirs

            # ── DIRECT CLEARANCE (even without press) ─────────────
            if not poss_result.possession_lost:
                last_evt = poss_result.events[-1]
                ctx_x = last_evt.end_x if last_evt.end_x is not None else last_evt.location_x
                ctx_y = last_evt.end_y if last_evt.end_y is not None else last_evt.location_y
                dangerous_def = ctx_x > 80 if attacks_right else ctx_x < 25
                _direct_commit = False
                danger_now = perception_mult = read_meta = read = None
                if dangerous_def:
                    # Own-eyes read: the defender's believed danger decides
                    # whether this is a panic hoof or a calm act. When the
                    # read says the ball is not near our goal, the hardcoded
                    # "clearance" fallback is withdrawn and the acting
                    # defender's own DNA/read choose the act.
                    danger_now, perception_mult, read_meta, read = \
                        self._perceived_danger(
                            defending_team, ctx_x, ctx_y, attacks_right)
                    _direct_commit = self._recovery_commit(
                        defending_team, ctx_x, ctx_y, read, def_players,
                        minute, mode="race", legacy_prob=0.50)
                if dangerous_def and _direct_commit:
                    _own_goal_x = 105.0 if attacks_right else 0.0
                    _owner = self._owner_name_for(
                        defending_team, ctx_x, ctx_y, read)
                    _face_x, _face_y = self._defender_facing_at(
                        defending_team,
                        read.perceived_x if read is not None else ctx_x,
                        read.perceived_y if read is not None else ctx_y,
                        _own_goal_x,
                        defender_name=_owner)
                    _opp_dist = self._contest_distance(
                        defending_team, attacking_team, ctx_x, ctx_y,
                        defender_name=_owner)
                    _calm = read is not None and danger_now < 35.0
                    # Same learned action controller as the open-play contest:
                    # the trigger (dead ball in our third) is a material FEASIBILITY
                    # fact, but WHICH act (clearance/block/tackle/interception) is
                    # the brain's call, not a hardcoded "clearance".
                    action_type = _def_action_choice(
                        self, defending_team, attacking_team,
                        danger_now, ctx_x, ctx_y,
                        self._infer_aerial_ball(poss_result.events, last_evt),
                        _opp_dist,
                        attacks_right,
                        read.perceived_x if read is not None else self.state.last_ball_x,
                        read.perceived_y if read is not None else self.state.last_ball_y,
                        press_occurred=pressure_occurred,
                        fallback=None if _calm else "clearance",
                        site="direct_clearance",
                        owner_name=_owner,
                        perception_mult=perception_mult,
                        read=read,
                    )
                    if action_type == "contain":
                        # Owner chose to jockey: no event, no phantom duel;
                        # the attacking sequence simply continues.
                        pass
                    else:
                        def_result = ChainDispatcher.defensive_action(
                            minute, defending_team, attacking_team,
                            def_players, att_players, self.state, action_type,
                            context_x=ctx_x, context_y=ctx_y,
                            attacks_right=attacks_right,
                            danger_level=danger_now,
                            perception_mult=perception_mult,
                            ball_aerial=self._infer_aerial_ball(poss_result.events, last_evt),
                            own_goal_x=_own_goal_x,
                            position_engine=self.position_engine,
                            ball_z=self._infer_ball_height(poss_result.events, last_evt),
                            defender_facing_x=_face_x,
                            defender_facing_y=_face_y,
                            opponent_distance=_opp_dist,
                            stamina=def_avg_stamina,
                            referee_strictness=self.config.referee_strictness,
                            def_read_meta=read_meta,
                            owner_name=_owner,
                        )
                        if self._absorb_chain(def_result, minute): break
                        if def_result.possession_lost:
                            self._arm_possession_winner(defending_team, def_result)
                            continue

            # ── GAME STATE: shot volume and quality modifiers ────────
            gd = self.state.home_goals - self.state.away_goals
            att_gd = gd if attacking_team == home_team else -gd

            shot_prob = (
                att_profile.shots_per_sequence
                * momentum_mod
                * game_state_mod
                * phase_goal_mult
                # Divide by n_sequences so total shots/game stays realistic
                # despite multiple sequences per minute.
                #
                # FIX (scoreline realism): the divisor was `n_sequences * 0.7`,
                # which under-divided and let an Attacking/High-Press team
                # (0.18-0.22 shots/sequence) rack up 40-55 shots/team/game --
                # far above the realistic 12-18 band. Raising it to
                # `n_sequences * 1.0` pulls per-sequence shot probability down
                # proportionally so total shots land in the real-football range.
                / max(1, n_sequences * 1.0)
            )

            if att_gd <= -2 and minute >= 60:
                shot_prob *= 1.30
                _xg_quality_mult = 0.80
            elif att_gd == -1 and minute >= 70:
                shot_prob *= 1.15
                _xg_quality_mult = 0.90
            elif att_gd >= 4:
                # Parking the bus -- winning comfortably, barely attacking
                shot_prob *= 0.45
                _xg_quality_mult = 1.20
            elif att_gd == 3:
                # Well ahead -- sitting deep, occasional break
                shot_prob *= 0.55
                _xg_quality_mult = 1.18
            elif att_gd >= 2:
                # Comfortable -- conservative but not passive
                shot_prob *= 0.65
                _xg_quality_mult = 1.15
            elif att_gd == 1 and minute >= 75:
                shot_prob *= 0.82
                _xg_quality_mult = 1.05
            else:
                _xg_quality_mult = 1.0

            # FIX (scoreline realism): the scoreline governor `_xg_quality_mult`
            # was computed in every branch above but NEVER applied -- grep showed
            # zero usages. This is what let a 6-0 runaway keep producing
            # high-quality chances at full volume, inflating scorelines to
            # 8-8 / 10-4. It is now multiplied into shot_prob so the scoreline
            # feeds back: a team 2+ down (0.80) creates fewer chances, a team
            # cruising 2+ up (1.15) creates more but is already ahead -- this
            # compresses runaway scorelines toward realistic 2-3 goal margins.
            shot_prob *= _xg_quality_mult

            # Red card: 10-man team creates less
            if (attacking_team == home_team and self.state.home_red_cards > 0) or \
               (attacking_team == away_team and self.state.away_red_cards > 0):
                shot_prob *= 0.80

            # ── CHANCE / SHOT ────────────────────────────────────────
            # shot_taken guards against double-firing a shot in the same
            # sequence if the attacking matrix already resolved one (it would
            # normally be skipped via the continue above -- this is belt and
            # braces).
            #
            # CALIBRATION (real-football shot origination): the per-minute
            # shot_prob funnel may only dispatch a shot when the ball is
            # INSIDE the attacking third (within ~42m of the goal it attacks).
            # Previously a team in midfield possession would fire the attack
            # chain from its own half and release 35-68m pot-shots at volume --
            # real teams take ~95% of their shots from the final third. The
            # distance propensity AT the contact point is then handled by the
            # AttackChain geometry selector (_select_action_from_position).
            ball_x = self.state.last_ball_x
            in_final_third = (
                (attacks_right and ball_x >= 63.0)
                or (not attacks_right and ball_x <= 42.0)
            )
            if random.random() < shot_prob and not poss_result.shot_taken \
                    and in_final_third:
                # This funnel produced the BULK of the match's shots and it
                # used to pass no names at all, so AttackChain drew the
                # shooter by role weight and distance -- a player who may
                # never have touched the ball, shooting from a position he
                # was not at. The possession episode that just ran knows
                # exactly who holds the ball and who gave it to him, so
                # pass both. This is the same causation the matrix hand-off
                # above established; leaving it off here was why the engine
                # could name a creator for 2 shots in a match while its own
                # ledger found a real setup pass for 30.
                #
                # `ball_carrier` is empty when the possession did not end
                # with the ball at a player's feet (a turnover, a throw-in, a
                # goal kick). `_named_shooter` resolves "" to None, so the
                # chain falls back exactly as it did before -- we do not
                # invent a name to fill the slot.
                #
                # Situation is not prenamed: this is an in-play final-third
                # chance (open play by cause). Corners/penalties/free kicks are
                # created by their own causal queues and restart chains.
                att_result = ChainDispatcher.attack(
                    minute, attacking_team, defending_team,
                    att_players, def_players,
                    att_profile, def_profile, self.state,
                    SituationType.OPEN_PLAY,
                    position_engine=self.position_engine,
                    context_x=self.state.last_ball_x,
                    context_y=self.state.last_ball_y,
                    attacks_right=attacks_right,
                    shooter_name=poss_result.shoot_player
                                 or poss_result.ball_carrier,
                    assister_name=poss_result.shoot_assister
                                  or poss_result.ball_carrier_passed_by,
                )
                self._maybe_var_overturn(att_result, poss_result, minute, attacking_team)
                if self._absorb_chain(att_result, minute): break


        # ── FOUL / DISCIPLINE ────────────────────────────────────
        # Rolled ONCE per minute (not once per sequence) so foul volume
        # stays realistic no matter how many sequences a minute produces
        # or how often possession changes hands. Real football: ~20-30
        # fouls and ~3-5 yellows per match (~0.25-0.3 fouls/minute).
        # The referee's strictness shapes how often a foul becomes a
        # card -- a lenient ref doesn't make players foul less, he just
        # books fewer of them.
        last_attacker = self.state.possession_team or home_team
        fouling_team = away_team if last_attacker == home_team else home_team
        att_right = (last_attacker == home_team)
        foul_prob = (
            0.23
            * PhaseEngine.card_mult(phase)
        )
        if random.random() < foul_prob:
            # PHYSICS-ANCHORED FOUL LOCATION.
            # A defensive foul happens at the live engagement point -- where
            # the defending team is actually challenging the ball -- NOT at an
            # arbitrary random spot. We anchor to the ball; the foul drifts a
            # few metres around that contest (striker checked, second ball,
            # shoulder in the channel).
            lx = self.state.last_ball_x
            ly = self.state.last_ball_y
            foul_x = min(101.0, max(6.0, lx + random.gauss(0, 16.0)))
            foul_y = min(63.0, max(5.0, ly + random.gauss(0, 4.5)))

            # PHYSICS-GROUNDED PENALTY CONVICTION.
            # A foul inside the box is NOT automatically a spot-kick. The ref
            # only gives one when the defending team's lunge actually denied a
            # clear scoring opportunity -- i.e. the ball really was deep in its
            # OWN box and live danger was high (defenders scrambling). We drive
            # that straight off the ThreatEngine's pure ball↔goal geometry, and
            # keep it deliberately scarce: a real penalty roughly every 3-5
            # matches, never one per match. A per-team cap stops a siege turning
            # into a spot-kick carnival.
            box_conviction = 0.0
            ball_in_deny_zone = (lx >= 84) if att_right else (lx <= 21)
            if ball_in_deny_zone:
                danger_def = self.threat.danger_at(fouling_team)
                taken = self.state.penalties_taken.get(fouling_team, 0)
                if taken < MatchState.PENALTY_CAP_PER_TEAM:
                    box_conviction = 0.04 + 0.09 * (danger_def / 100.0)   # ~0.04-0.13
                    if taken >= 1:
                        box_conviction *= 0.35   # a second spot is a rare table-tilt
                    box_conviction = min(0.5, box_conviction)
            disc_result = ChainDispatcher.discipline(
                minute, fouling_team, last_attacker,
                self.active_players.get(fouling_team, []),
                self.active_players.get(last_attacker, []),
                self.state,
                referee_strictness=self.config.referee_strictness,
                x=foul_x, y=foul_y,
                attacks_right=att_right,
                box_penalty_chance=box_conviction,
                position_engine=self.position_engine,
            )
            self._absorb_chain(disc_result, minute)

            # ── FOUL -> FREE KICK AWARD ────────────────────────────────
            # A defensive foul is a free kick to the fouled side, taken from
            # the spot. This is the award that was missing: until now a foul
            # produced a card and maybe a penalty, and nothing else, so
            # `pending_offside_fk_for` was the only thing that ever fed
            # `_freekick_chain`. Queued (not taken inline) so it is consumed
            # at the top of the next minute's sequence loop, exactly like the
            # corner and penalty awards at 5637 / 5649 -- an immediate restart
            # would restart play inside the same sequence that produced the
            # foul.
            #
            # A foul that CONVICTED a penalty is not also given a free kick:
            # the spot kick supersedes it, and `penalty_won` is the flag the
            # penalty award already keys off.
            #
            # Nor is a foul INSIDE the box given a direct free kick when the
            # referee declined to award a penalty. Measured on a real match,
            # this was awarding "direct free kicks" from x=101.0 -- 4 m from
            # the goal line -- because `foul_x` is clamped to 101.0 above and a
            # box foul that fails the conviction test still falls through
            # here. A dead ball 4 m out is a tap-in, not a free kick, and it
            # dragged the keeper to the goal line and dragged the wall on top
            # of him: `tests.py::test_pass_network_positions_stay_realistic`
            # failed with the home keeper averaging x=26.6 because of it.
            # In real football a box foul that is not a penalty is an INDIRECT
            # free kick, which cannot be shot; the honest model is to award
            # no set piece at all and let play restart, which is what leaving
            # the queue empty does. The foul and any card are still recorded.
            # Test the FOUL SPOT against the real penalty-area boundary
            # (x >= 88 attacking right / x <= 17 attacking left), NOT against
            # `ball_in_deny_zone` (x >= 84). The deny zone is a deliberately
            # generous "is there danger here" test used to scale penalty
            # CONVICTION; using it here as the box test excluded every
            # legitimate direct free kick taken from 78-84 m and cut the
            # measured rate to 1.5/match. A direct free kick from 80 m is
            # exactly the shot this whole branch exists for. The box is 88.
            in_box_foul = (foul_x >= 88.0) if att_right else (foul_x <= 17.0)

            # Only SOME fouls are awarded as a free kick. Awarding every one
            # produced 40 free kicks a match (22 fouls + 21 offside
            # restarts), and that volume -- not the wall, and not the keeper
            # placement -- is what broke
            # `tests.py::test_pass_network_positions_stay_realistic`: the home
            # keeper's average x rose to 27.6 against an asserted ceiling of
            # 25. Each awarded kick is a full restart that costs a sequence,
            # resets the shape and pulls the defensive block upfield, so
            # roughly doubling the restart count moves the keeper for reasons
            # that have nothing to do with set pieces. Isolated by disabling
            # this award alone, which made the test pass.
            #
            # Real football does not restart for every foul: many are played
            # on as an advantage, and the ones that do stop play tend to be in
            # the attacking half, where the restart actually matters. Keeping
            # the award to those is the honest restriction -- it is a
            # consequence of where fouls happen, not a rate invented to make
            # a number fit.
            worth_restarting = (foul_x >= 63.0) if att_right else (foul_x <= 42.0)

            if (disc_result.foul_committed
                    and not disc_result.penalty_won
                    and not in_box_foul
                    and worth_restarting):
                if last_attacker == home_team:
                    self.state.pending_foul_fk_home += 1
                else:
                    self.state.pending_foul_fk_away += 1
                self.state.pending_foul_fk_x = foul_x
                self.state.pending_foul_fk_y = foul_y

    def _recovery_commit(self, defending_team, ctx_x, ctx_y, read, def_players,
                         minute, mode="race", legacy_prob=0.22) -> bool:
        """Does the defending player himself decide to go and win this ball?

        With PLOFA_DEF_AUTHORITY on (default), the defender whose own read
        named him commits on his DNA + read (``defender_commits``: stakes,
        certainty, proximity, material floor).  The old urgency-keyed coin is
        the PLOFA_DEF_AUTHORITY=0 / no-read fallback only.
        """
        if _def_authority_on():
            try:
                import defensive_authority as _da
                if read is not None:
                    pname = getattr(read, "name", None)
                    player = next(
                        (p for p in (def_players or [])
                         if getattr(p, "name", None) == pname), None)
                    if player is not None:
                        st_pos = self.position_engine.states.get(pname)
                        dist = 0.0
                        if (st_pos is not None
                                and getattr(st_pos, "current_x", None) is not None):
                            dist = math.hypot(
                                float(st_pos.current_x) - float(ctx_x),
                                float(st_pos.current_y) - float(ctx_y))
                        stakes = _da.stakes_factor(
                            self.state, self, defending_team, read,
                            mode="engage")
                        return _da.defender_commits(
                            read, player, mode=mode, stakes=stakes,
                            distance=dist)
            except Exception:
                pass
        return random.random() < legacy_prob

    def _defensive_recovery(self, minute, poss_result, attacking_team,
                            defending_team, att_players, def_players,
                            attacks_right: bool, def_avg_stamina) -> bool:
        """Checkpoint 29 -- defensive wins inside PossessionChain (physics
        race-to-ball interceptions, miscontrols, lost duels) previously died
        at the possession_lost continue and never reached the DefensiveChain
        dispatcher, so deep clearances/blocks collapsed to ~1/match. When a
        sequence is turned over in the defending third, the defence now gets
        a danger-scaled chance to hammer it away (clearance-heavy), feeding
        the same clearance/corner/own-goal pipeline as the contest path.
        Returns True when the match ended during the recovery."""
        if not poss_result.events:
            return False
        last_evt = poss_result.events[-1]
        if last_evt.event_type in (EventType.CLEARANCE, EventType.BLOCK):
            return False
        ctx_x = last_evt.end_x if last_evt.end_x is not None else getattr(last_evt, "location_x", None)
        ctx_y = last_evt.end_y if last_evt.end_y is not None else getattr(last_evt, "location_y", None)
        if ctx_x is None:
            return False
        deep_zone = ctx_x > 70.0 if attacks_right else ctx_x < 35.0
        if not deep_zone:
            return False
        # Own-eyes read: a defender who believes the ball is not near his own
        # goal is calm and does not force a recovery; one who sees it in the
        # six-yard box is urgent.  Gate off -> the legacy omniscient danger.
        danger, perception_mult, read_meta, _read = self._perceived_danger(
            defending_team, ctx_x, ctx_y, attacks_right)
        # The ATTEMPT is forced by the material situation (a real chance must
        # really force a response); the belief above still chooses the act.
        _urgency = self._attempt_danger(defending_team, danger)
        recovery_prob = 0.22 + min(0.20, _urgency / 250.0)
        if not self._recovery_commit(
                defending_team, ctx_x, ctx_y, _read, def_players, minute,
                mode="race", legacy_prob=recovery_prob):
            return False
        return self._defensive_act_at(
            minute, attacking_team, defending_team,
            att_players, def_players, attacks_right,
            ctx_x, ctx_y,
            ball_aerial=self._infer_aerial_ball(poss_result.events, last_evt),
            ball_z=self._infer_ball_height(poss_result.events, last_evt),
            danger=danger, perception_mult=perception_mult,
            def_avg_stamina=def_avg_stamina,
            fallback="clearance", site="recovery",
            read_meta=read_meta,
            read=_read,
        )

    def _defensive_act_at(self, minute, attacking_team, defending_team,
                          att_players, def_players, attacks_right,
                          ctx_x, ctx_y, ball_aerial, ball_z,
                          danger, perception_mult, def_avg_stamina,
                          fallback="clearance", site="contest",
                          read_meta=None, read=None) -> bool:
        """Resolve ONE defensive act at ``(ctx_x, ctx_y)`` through the same
        brain/chain pipeline, and absorb it onto the timeline.

        This is the shared body of every "the defence reacts to a loose or
        deep ball" site: the Checkpoint-29 deep recovery AND the new
        second-ball site after a save/block in the box. The act itself
        (clearance vs block vs tackle vs interception) is the brain's call
        (``_def_action_choice``), with ``fallback`` applied when no brain is
        loaded and ``site`` recorded only for collector probes.
        """
        # DEFENSIVE CONTEST OWNERSHIP: the same owner reads/decides/executes.
        # Contain is never allowed here (recovery / second_ball are forced
        # material get-it-away acts; defensive_ownership.can_contain_at).
        owner = self._owner_name_for(defending_team, ctx_x, ctx_y, read)
        opponent_distance = self._contest_distance(
            defending_team, attacking_team, ctx_x, ctx_y,
            defender_name=owner)
        action_type = _def_action_choice(
            self, defending_team, attacking_team,
            danger, ctx_x, ctx_y,
            ball_aerial,
            opponent_distance,
            attacks_right,
            self.state.last_ball_x, self.state.last_ball_y,
            press_occurred=False,
            fallback=fallback,
            site=site,
            owner_name=owner,
            perception_mult=perception_mult,
            read=read,
        )
        # Defensive guard: contain is not a legal act at the forced sites.
        if action_type == "contain":
            action_type = fallback or "clearance"
        # The turnover already happened: the ball is loose or defensive. A
        # "tackle"/"interception" here is a phantom contest against a man who
        # no longer has the ball (duel_audit: a second duel loss for one
        # steal). The recovery is a get-it-away act, as its docstring says.
        if (os.environ.get("PLOFA_DUEL_CALIB", "0") == "1"
                and action_type in ("tackle", "interception")):
            action_type = "clearance"
        own_goal_x = 105.0 if attacks_right else 0.0
        from event_chain import ChainDispatcher
        facing_x, facing_y = self._defender_facing_at(
            defending_team, ctx_x, ctx_y, own_goal_x,
            defender_name=owner)
        def_result = ChainDispatcher.defensive_action(
            minute, defending_team, attacking_team,
            def_players, att_players, self.state, action_type,
            context_x=ctx_x, context_y=ctx_y,
            attacks_right=attacks_right,
            danger_level=danger,
            perception_mult=perception_mult,
            ball_aerial=ball_aerial,
            own_goal_x=own_goal_x,
            position_engine=self.position_engine,
            ball_z=ball_z,
            defender_facing_x=facing_x,
            defender_facing_y=facing_y,
            opponent_distance=opponent_distance,
            stamina=def_avg_stamina,
            referee_strictness=self.config.referee_strictness,
            def_read_meta=read_meta,
            owner_name=owner,
        )
        # Tag the act with its call site so a census can tell a deep
        # recovery from a box second ball. Engine-internal metadata only.
        for _e in def_result.events:
            if _e.event_type in (EventType.CLEARANCE, EventType.BLOCK):
                _md = _e.metadata
                if isinstance(_md, dict):
                    _md.setdefault("site", site)
        return self._absorb_chain(def_result, minute)

    # ── OWN-EYES DEFENSIVE READ (2026-12-18) ───────────────────────
    # The omniscient shortcut: ``self.threat.danger_at(team)`` knows the TRUE
    # ball x/y, so every defender read the same number regardless of what he
    # could see or how well his DNA reads a game.  ``defensive_vision``
    # replaces it with the acting defender's own ball estimate (FOV cone,
    # scan cadence, head turn, last-known memory) and his own DNA-derived
    # reading quality.  The legacy path is untouched when PLOFA_DEF_VISION=0.
    def _owner_name_for(self, defending_team: str, ctx_x: float,
                        ctx_y: float, read: Any = None) -> Optional[str]:
        """Acting contest owner name when PLOFA_DEF_OWNERSHIP is ON, else None.

        The owner must be the same man across the read, the action choice and
        the chain execution.  When a read exists it already names the owner;
        otherwise (e.g. DEF_VISION off) select deterministically here.
        """
        if not _def_ownership_on():
            return None
        if read is not None:
            nm = getattr(read, "name", None)
            if nm:
                return str(nm)
        try:
            import defensive_ownership as _do
            own = _do.select_owner(self, defending_team, ctx_x, ctx_y)
            return own.owner if own is not None else None
        except Exception:
            return None

    def _def_vision_read(self, defending_team: str, ctx_x: float,
                         ctx_y: float, attacks_right: bool):
        """Nearest outfield defender's own read of the ball, or None.

        With PLOFA_DEF_OWNERSHIP=1 this is the deterministic CONTEST OWNER's
        own read (the man who will decide and execute), not merely the
        nearest tracked body.
        """
        try:
            import defensive_vision as _dv
        except Exception:
            return None
        if not _dv.enabled():
            return None
        pe = getattr(self, "position_engine", None)
        if pe is None:
            return None
        ownership = None
        if _def_ownership_on():
            try:
                import defensive_ownership as _do
                ownership = _do.select_owner(
                    self, defending_team, float(ctx_x), float(ctx_y))
            except Exception:
                ownership = None
        # ``perceive_ball`` wants the player's OWN attacking direction; the
        # ``attacks_right`` passed around the engine is the ATTACKING team's.
        try:
            own_dir = bool(pe.team_attacks_right.get(defending_team,
                                                     not attacks_right))
        except Exception:
            own_dir = not attacks_right
        clock_s = float(getattr(self.state, "match_clock_s", 0.0) or 0.0)

        if ownership is not None:
            pname = ownership.owner
            player = next(
                (p for p in self.active_players.get(defending_team, [])
                 if getattr(p, "name", "") == pname), None)
            if player is None:
                return None
            read = _dv.perceive_defensive_threat(
                self, player, defending_team, float(ctx_x), float(ctx_y),
                clock_s / 60.0, attacks_right=own_dir,
            )
        else:
            def_names = [n for n in pe.team_rosters.get(defending_team, [])
                         if getattr(pe.states.get(n), "position", "") != "GK"]
            if not def_names:
                return None
            nearest = min(
                def_names,
                key=lambda n: (
                    math.hypot(
                        self.position_engine.states[n].current_x - ctx_x,
                        self.position_engine.states[n].current_y - ctx_y)
                    if self.position_engine.states.get(n) and
                    self.position_engine.states[n].current_x is not None
                    else 999
                ),
            )
            pname = nearest
            player = next((p for p in self.active_players.get(defending_team, []) if p.name == nearest), None)
            if player is None:
                return None
            read = _dv.perceive_defensive_threat(
                self, player, defending_team, float(ctx_x), float(ctx_y),
                clock_s / 60.0, attacks_right=own_dir,
            )
        if ownership is not None:
            try:
                read.extra["ownership"] = ownership.as_meta()
            except Exception:
                pass
        return read

    def _perceived_danger(self, defending_team: str, ctx_x: float,
                          ctx_y: float, attacks_right: bool):
        """(danger, perception_mult, read_meta, read) for one contest point.

        With the read available the danger IS what the defender believes;
        otherwise the legacy omniscient danger + perception modulation runs
        exactly as before (byte-identical when the gate is off).
        """
        read = self._def_vision_read(defending_team, ctx_x, ctx_y,
                                     attacks_right)
        if read is None:
            base = self.threat.danger_at(defending_team)
            danger, mult = self._modulate_danger_perception(
                base, defending_team, ctx_x, ctx_y)
            return danger, mult, None, None
        meta = read.as_meta()
        own_meta = None
        try:
            own_meta = (getattr(read, "extra", None) or {}).get("ownership")
        except Exception:
            own_meta = None
        if own_meta:
            meta.update(own_meta)
            meta["def_true_x"] = round(float(read.true_x), 1)
            meta["def_true_y"] = round(float(read.true_y), 1)
        return read.danger, read.perception_mult, meta, read

    def _attempt_danger(self, defending_team: str, belief: float) -> float:
        """Danger that triggers a defensive ATTEMPT (not the choice).

        The owner's split (2026-12-18): an attacking side creating a real
        chance must really force a response, so the attempt probability is
        keyed to the material situation.  The defender's BELIEF still owns
        which act he picks and how well he executes it.  Gate off, or
        PLOFA_DEF_MATERIAL_ATTEMPT=0, returns the belief unchanged.
        """
        try:
            import defensive_vision as _dv
            if _dv.enabled() and _dv.material_attempt():
                return self.threat.danger_at(defending_team)
        except Exception:
            pass
        return belief

    # ── PERCEPTION-GATED DANGER (2026-10-27) ───────────────────────
    # The base ``danger_level`` from the threat engine is team-level and
    # omniscient — it knows exactly where the ball is relative to goal.
    # But a real defender doesn't.  A CB who has lost sight of the ball
    # feels more danger than the objective position warrants — he panics.
    # A CB who just scanned and sees exactly where the ball is feels calm
    # and makes a composed decision.
    #
    # This method finds the nearest defender to the contest point, looks
    # up his ball-certainty (from ball_vision's per-player track), and
    # modulates danger: blind = up to 1.5x, seen = 1.0x.  High composure
    # dampens the panic.  The modulated danger feeds ``_def_action_choice``
    # which weights clearance/tackle/interception/block by perceived danger.
    def _modulate_danger_perception(self, base_danger: float,
                                     defending_team: str,
                                     ctx_x: float, ctx_y: float):
        """Return ``(modulated_danger, perception_multiplier)``.

        ``perception_multiplier`` is the raw multiplier (1.0 = calm,
        1.0-1.5 = panicked).  It is passed to the clearance outcome
        formulas so a panicked clearance fails more often and slices
        more easily.
        """
        # 1. Find nearest outfield defender to the contest point.
        nearest_name = None
        nearest_dist = 9999.0
        for pn in self.position_engine.team_rosters.get(defending_team, []):
            st = self.position_engine.states.get(pn)
            if st is None or getattr(st, "position", "") == "GK":
                continue
            d = math.hypot(st.current_x - ctx_x, st.current_y - ctx_y)
            if d < nearest_dist:
                nearest_dist = d
                nearest_name = pn
        if nearest_name is None:
            return min(100.0, base_danger), 1.0
        # 2. Get ball certainty from ball_vision track. Here, it means: 
        tracks = _bv_tracks(self)
        track = tracks.get(nearest_name)
        certainty = 1.0
        if track is not None and track.seen:
            elapsed = max(0.0, float(self.state.minute) - track.t)
            stale_sigma = 8.0 * elapsed  # ball_stale_growth
            certainty = 1.0 / (1.0 + stale_sigma)
        elif track is not None and not track.seen:
            # Never seen the ball — moderate uncertainty by default
            certainty = 0.3
        else:
            # No track at all — ball-vision hasn't been initialized
            # for this player (on-ball carrier or GK).  Assume full
            # certainty (no perception tax for the ball-carrier).
            certainty = 1.0
        # 3. Composure dampener: read from the nearest defender's DNA.
        st = self.position_engine.states.get(nearest_name)
        composure = max(0.0, min(1.0,
            getattr(st, "geometric_awareness", 50.0) / 100.0))
        # 4. Compute perception multiplier.
        #    panic_base = 0.5 at composure=0, 0.0 at composure=100
        panic_base = 0.5 * (1.0 - composure)
        perception_mult = 1.0 + panic_base * (1.0 - certainty)
        # 5. Apply and clamp.
        modulated = base_danger * perception_mult
        return min(100.0, modulated), perception_mult

    def _infer_aerial_ball(self, events, last_evt) -> bool:
        """
        Checkpoint 9 -- is the ball currently in the air when the defence
        has to react? A cross / corner / free-kick cross / aerial duel /
        headed touch just before the defensive action means the defender
        clears with their HEAD; a low ball is cleared with the FOOT.

        Checkpoint 11 -- the geometric CrossDetector's `is_airborne` stamp
        (set on every qualifying cross) is authoritative when present; a
        low driven cross is correctly routed to a FOOT clearance.
        """
        if last_evt is None:
            return False
        meta = getattr(last_evt, "metadata", None) or {}
        if meta.get("is_airborne") is True:
            return True
        if getattr(last_evt, "body_part", "") == "head":
            return True
        if last_evt.event_type in (
            EventType.CROSS_ATTEMPT, EventType.CROSS_SUCCESS,
            EventType.CORNER_TAKEN, EventType.FREEKICK_CROSS,
            EventType.AERIAL_DUEL,
        ):
            return True
        for e in reversed(events[-4:]):
            m = getattr(e, "metadata", None) or {}
            if m.get("is_airborne") is True:
                return True
            if getattr(e, "body_part", "") == "head":
                return True
            if e.event_type in (
                EventType.CROSS_ATTEMPT, EventType.CROSS_SUCCESS,
                EventType.CORNER_TAKEN, EventType.FREEKICK_CROSS,
            ):
                return True
        return False

    def _near_ball_counts(self, bx: float, by: float) -> Dict[str, int]:
        """
        Checkpoint 9 -- how many outfield bodies from each team are within
        ~8m of the ball right now. Feeds the danger assessment's pressure
        factor (a striker unmarked at the penalty spot is worse than a
        5-on-1 scramble). Reads the Position Engine's live spatial state.
        """
        counts: Dict[str, int] = {}
        for team, players in self.active_players.items():
            n = 0
            for p in players:
                if getattr(p, "position", "") == "GK":
                    continue
                px, py = self.position_engine.get_position(p.name)
                if (px - bx) ** 2 + (py - by) ** 2 <= 64.0:   # 8m radius
                    n += 1
            counts[team] = n
        return counts

    def _infer_ball_height(self, events, last_evt) -> float:
        """
        Ball height (metres) for defensive reaction/clearance choice.

        Prefer a measured z from event metadata (physics/flight/contact).
        Fall back to a deterministic cause-based default from event type.
        No random: same situation should not produce arbitrary height noise.
        """
        def _coerce_z(v):
            try:
                z = float(v)
            except Exception:
                return None
            if not math.isfinite(z):
                return None
            return max(0.0, min(5.0, z))

        def _z_from_event(evt):
            if evt is None:
                return None
            md = getattr(evt, "metadata", None) or {}
            for key in ("ball_z", "contact_z", "z", "end_z", "target_z", "shot_z"):
                z = _coerce_z(md.get(key))
                if z is not None:
                    return z
            physics = md.get("physics")
            if isinstance(physics, dict):
                for key in ("ball_z", "contact_z", "z", "end_z", "target_z"):
                    z = _coerce_z(physics.get(key))
                    if z is not None:
                        return z
            return None

        z = _z_from_event(last_evt)
        if z is None:
            for evt in reversed(events or []):
                z = _z_from_event(evt)
                if z is not None:
                    break

        if z is not None:
            return round(z, 2)

        # No measured z: deterministic cause-based fallback.
        if self._infer_aerial_ball(events, last_evt):
            return 1.8
        return 0.6

    def _defender_facing_at(self, def_team: str, bx: float, by: float,
                            own_goal_x: float,
                            defender_name: Optional[str] = None) -> Tuple[float, float]:
        """
        Checkpoint 10 -- which way is the nearest defender facing when they
        react to the ball? A defender still goal-side of the ball faces the
        ball (Optimal zone). A defender who has been BEATEN (ball closer to
        their own goalpost xy than they are) is sprinting back and faces their
        own goal -- the Blind/Panic zone where sliced clearances and own goals
        live.

        With defender_name (ownership ON) the facing belongs to the ACTING
        owner instead of the nearest tracked body.
        """
        from threat_engine import defender_facing_point
        if defender_name:
            for p in self.active_players.get(def_team, []):
                if getattr(p, "name", "") != defender_name:
                    continue
                st = self.position_engine.states.get(defender_name)
                if st is not None:
                    dx, dy = st.current_x, st.current_y
                else:
                    try:
                        dx, dy = self.position_engine.get_position(defender_name)
                    except Exception:
                        break
                return defender_facing_point(dx, dy, bx, by, own_goal_x)
        best = None
        for p in self.active_players.get(def_team, []):
            if getattr(p, "position", "") == "GK":
                continue
            dx, dy = self.position_engine.get_position(p.name)
            d = (dx - bx) ** 2 + (dy - by) ** 2
            if best is None or d < best[0]:
                best = (d, dx, dy)
        if best is None:
            return None, None
        return defender_facing_point(best[1], best[2], bx, by, own_goal_x)

    def _contest_distance(self, def_team: str, att_team: str,
                          bx: float, by: float,
                          defender_name: Optional[str] = None) -> Optional[float]:
        """
        Checkpoint 10 -- how CONTESTED is the clearing defender? The distance
        (metres) from the defender nearest the ball to the nearest attacking
        player. 0.5m = fully contested (spec); under ~2m it starts amplifying
        P_fail. None when there's no attacker near enough to care.

        With defender_name (ownership ON) the tightness is measured for the
        ACTING owner, matching the actor who reads and decides.
        """
        dx = dy = None
        if defender_name:
            st = self.position_engine.states.get(defender_name)
            if st is not None:
                dx, dy = st.current_x, st.current_y
            else:
                try:
                    dx, dy = self.position_engine.get_position(defender_name)
                except Exception:
                    dx = dy = None
        if dx is None:
            near_def = []
            for p in self.active_players.get(def_team, []):
                if getattr(p, "position", "") == "GK":
                    continue
                px, py = self.position_engine.get_position(p.name)
                if (px - bx) ** 2 + (py - by) ** 2 <= 225.0:   # within 15m of ball
                    near_def.append((px, py))
            if not near_def:
                return None
            dx, dy = min(near_def, key=lambda q: (q[0] - bx) ** 2 + (q[1] - by) ** 2)
        best = None
        for p in self.active_players.get(att_team, []):
            if getattr(p, "position", "") == "GK":
                continue
            ax, ay = self.position_engine.get_position(p.name)
            d = math.hypot(ax - dx, ay - dy)
            if best is None or d < best:
                best = d
        return round(best, 2) if best is not None else None

    def _maybe_var_overturn(self, att_result, poss_result, minute: int,
                            attacking_team: str) -> None:
        """VAR review for an open-play goal (delayed-offside overturn).

        If PossessionChain found the eventual scorer in an offside position
        earlier in THIS possession but the flag stayed down (the
        unflagged_offside_* stamp), the goal is reviewed and ruled out.
        Penalties and own goals are offside-exempt. Uses the shared
        event_chain.mark_var_disallowed so the timeline gets OFFSIDE (stats),
        GOAL is stripped, and the offside free kick is armed via the existing
        offside_detected path in _absorb_chain.
        """
        if att_result is None or not getattr(att_result, "goal_scored", False):
            return
        if getattr(att_result, "delayed_offside", False):
            return
        if getattr(att_result, "own_goal", False):
            return
        if not any(e.event_type == EventType.GOAL for e in att_result.events):
            return  # penalties / non-open-play goals are offside-exempt
        stamp = getattr(poss_result, "unflagged_offside_player", "") if poss_result else ""
        if not stamp or att_result.goal_scorer != stamp:
            return
        from event_chain import mark_var_disallowed
        mark_var_disallowed(
            att_result, minute, attacking_team,
            self.state.phase, self.state.game_state, stamp,
            getattr(poss_result, "unflagged_offside_x", 0.0),
            getattr(poss_result, "unflagged_offside_y", 0.0),
        )

    def _absorb_chain(self, chain_result, minute: int) -> bool:
        """
        Read a ChainResult and update the engine's timeline + match state.
        This is the single point where chain outputs become match facts.
        Also drains stamina from every player involved in each event.
        """
        from squad_manager import get_stamina_action
        # Phase 6 -- Manager Brains: reset the "most recent goal" stamp, then
        # credit it from this chain BEFORE the event feed below so managers
        # can attribute GOAL/PENALTY_SCORED/OWN_GOAL events to the right
        # side (goal_team is the CREDITED team -- for an own goal that is the
        # attacker, not the defender whose error put it in). A VAR-disallowed
        # goal (delayed_offside) is cancelled: no stamp.
        self.state.last_goal_team = None
        if chain_result.goal_scored and not getattr(chain_result, "delayed_offside", False):
            self.state.last_goal_team = chain_result.goal_team
        # Chronography: the global clock at the moment this chain starts being
        # absorbed. _absorb_motion (folded at the tail) will advance it by the
        # chain's physics duration; goal chains that early-return keep start==end.
        _chain_start_clock = self.state.match_clock_s
        # Track which players were actually ON THE BALL this chain so the
        # continuous off-ball integrator skips them (they're already moved by
        # the episode). NOTE: we use the chain's ball-action EVENTS, NOT the
        # episode's distance-stats dict -- the episode traces every registered
        # player (both teams), so the stats dict would flag ~all 22 and freeze
        # the off-ball integrator for everyone.
        for ev in chain_result.events:
            if getattr(ev.event_type, "name", "") in self._ON_BALL_EVENTS:
                if getattr(ev, "player", None):
                    self._on_ball_this_minute.add(ev.player)
                if getattr(ev, "secondary_player", None):
                    self._on_ball_this_minute.add(ev.secondary_player)
        # Add all events to the timeline + drain stamina
        for event in chain_result.events:
            self.timeline.append(event)
            # Cognition tap: feed the event into the involved players' minds
            # (no-op unless engage_mind_observer() has been called).
            _cognition_observe(event)
            # Habit-layer tap: the action event updates the learner of the
            # player whose staged decision caused it (no-op when not armed).
            _player_learning_tap(event)

            # ── STAMINA DRAIN ──────────────────────────────────────
            # Checkpoint 15: pressing-profile fatigue tax. PRESS events
            # carry the defending profile's stamina_tax multiplier; a
            # gegenpress team pays 1.35x per press while a low block pays
            # 1.0x. That tax drains team stamina faster, TacticalAI lowers
            # the effective press intensity, and the press weakens -- the
            # "press yourself into exhaustion" loop.
            press_tax = float(
                (getattr(event, "metadata", None) or {}).get("press_tax", 1.0)
            )
            # ── DRAIN STAMINA (single site, fixed 2026-10-14) ────
            # The primary actor was being charged TWICE for the same event:
            # once here with press_tax, and again at the old :5854 block with
            # the full STAMINA_COSTS entry and no press_tax. Every player
            # burned 2x the designed per-event drain, and because roll_injury
            # and check_stamina_sub both live inside process_action, every
            # physical event also rolled TWO injury draws and TWO stamina-sub
            # draws -- so the effective in-match injury rate was double the
            # table in squad_manager.roll_injury.
            #
            # One site now, and press_tax applies to the primary actor (it is
            # the whole point of the variable -- the Checkpoint 15 press tax
            # is what stops a press from exhausting itself).
            if self.sub_controller is not None:
                action_key = get_stamina_action(event.event_type.name)
                if action_key is None and event.event_type.name:
                    print(f"  ⚠️ No stamina mapping for: {event.event_type.name}")

                if action_key:
                    if event.player:
                        self.sub_controller.process_action(
                            event.player, action_key, event.team, minute,
                            drain_mult=press_tax,
                        )
                    # Secondary actors get reduced drain -- they are involved
                    # (a duel, a challenge) but not the actor who chose it.
                    if event.secondary_player:
                        self.sub_controller.process_action(
                            event.secondary_player, action_key, event.team, minute,
                            drain_mult=press_tax, is_secondary=True,
                        )

            # Checkpoint 6.3 -- pass energy cost: long/difficult passes drain
            # extra mental/physical energy from the passer. A 40m diagonal
            # under pressure costs more than a 5m safe pass, modelling the
            # real-life "mental battery" drain Enzo/Rice-level midfielders
            # manage by choosing the right pass at the right time.
            _meta = getattr(event, "metadata", None) or {}
            pass_energy = _meta.get("pass_energy_cost")
            if (pass_energy is not None and event.player
                    and self.sub_controller is not None):
                state = self.sub_controller.stamina.get(event.player)
                if state is not None and not state.is_injured:
                    extra_drain = 0.02 + float(pass_energy) * 0.12
                    state.drain("pass_energy", extra_drain)
                    state.update_performance_mult()

            # Checkpoint 5: keep the Position Engine's live spatial state
            # truthful -- every event with real coordinates updates the
            # involved player(s)' current position, not just the ball's.
            if event.location_x is not None and event.location_y is not None:
                self.position_engine.record_touch(
                    event.player, event.location_x, event.location_y, minute
                )
                if event.secondary_player:
                    # Use end coordinates if present (e.g. pass receiver),
                    # else the same location (duels, presses).
                    sx = event.end_x if event.end_x is not None else event.location_x
                    sy = event.end_y if event.end_y is not None else event.location_y
                    self.position_engine.record_touch(
                        event.secondary_player, sx, sy, minute
                    )

            # DELETED 2026-10-14 -- the second drain site for the same event.
            # It charged event.player the full STAMINA_COSTS entry with no
            # press_tax, immediately after the block above had already
            # charged him once WITH press_tax, and re-charged the secondary
            # actor of a duel/tackle at full cost where the block above had
            # correctly charged him at is_secondary rate. Both blocks call
            # process_action, and process_action runs roll_injury and the
            # stamina-sub check internally, so every event produced two
            # injury rolls and two sub-checks. The unified block above is
            # now the only drain site in _absorb_chain.

            # Checkpoint 7 -- persistent ball-state: keep state.last_ball_x/y
            # truthful to whatever actually just happened, in event order,
            # so the LAST event of this chain is what the NEXT sequence's
            # starting position anchors off. Prefer end_x/end_y (where the
            # ball ended up after a pass/carry/clearance) and fall back to
            # location_x/y for events with no distinct end point (duels,
            # tackles, presses).
            bx = event.end_x if event.end_x is not None else event.location_x
            by = event.end_y if event.end_y is not None else event.location_y
            if bx is not None and by is not None:
                self.state.last_ball_x = bx
                self.state.last_ball_y = by

            # ── CHECKPOINT 11: CROSS SITUATION TRIGGER ──────────────
            # A detected cross delivery (engine CROSS_ATTEMPT/SUCCESS/corner
            # OR any pass the geometric CrossDetector stamped `cross: true`)
            # arms this minute's box-crash run for the attacking team. The
            # threat engine independently forces the defending danger to
            # HIGH/CRITICAL in observe_event via the same metadata. cross_x/y
            # is the DELIVERY ORIGIN (the wide crossing zone), which is what
            # the attacking_crash gate keys off.
            _meta = getattr(event, "metadata", None) or {}
            _etype = getattr(event.event_type, "name", "")
            if _etype in ("CROSS_ATTEMPT", "CROSS_SUCCESS", "CORNER_TAKEN") \
                    or _meta.get("cross"):
                ox = event.location_x if event.location_x is not None else bx
                oy = event.location_y if event.location_y is not None else by
                self.state.cross_active = True
                self.state.cross_team = event.team or ""
                self.state.cross_player = event.player or ""
                self.state.cross_x = ox
                self.state.cross_y = oy
                self.state.cross_attacks_right = (event.team == self.config.home_team)

                # Realistic corner causality (not a random draw): a live cross
                # into the box that is NOT converted is regularly put behind by
                # the defender/keeper for a corner -- the single most common
                # corner origin in real football. Only awarded when the cross
                # is genuinely delivered (CROSS_SUCCESS) or contested, capped
                # at one per minute so an uncontested delivery can't pile up
                # corners. This raises corner volume with a CAUSAL source
                # instead of inflating the random CORNER situation weight.
                if (_etype == "CROSS_SUCCESS" or _meta.get("cross")) \
                        and not self.state.cross_corner_done \
                        and not chain_result.corner_won \
                        and event.team:
                    # Defenders typically clear the high-ball behind when they
                    # are under real pressure near their own goal (danger high).
                    danger = self.threat.danger_at(
                        self.config.home_team if event.team != self.config.home_team
                        else self.config.away_team
                    )
                    behind_prob = 0.15 + 0.22 * min(1.0, max(0.0, danger / 100.0))
                    if random.random() < behind_prob:
                        self.state.cross_corner_done = True
                        chain_result.corner_won = True
                        chain_result.corner_team = event.team
                        self.state.cross_active = False

            # Checkpoint 9 -- Threat Engine: keep both teams' live danger level
            # truthful to the ball's actual position every single event. Near-
            # ball player counts (who has bodies on the ball) feed the pressure
            # factor of the danger assessment.
            self.threat.observe_event(
                event, minute,
                near_counts=self._near_ball_counts(bx, by),
            )

            # Phase 6 -- Manager Brains event feed (opt-in). After EACH event
            # the wired brain-managers (if any) are told what happened. The
            # mind ignores everything except goal outcomes, which it uses to
            # update composure/stress via Manager.on_event. Cheap no-op for
            # other event types.
            if USE_MANAGER_BRAIN:
                from manager_profile import Manager as _BrainManager
                _etype_name = getattr(event.event_type, "name", "")
                for _team, _mgr in (
                    (self.config.home_team, self.home_manager),
                    (self.config.away_team, self.away_manager),
                ):
                    if _mgr is not None and isinstance(_mgr, _BrainManager):
                        _mgr.on_event(_etype_name, self, _team)

            # Phase 2 -- Manager trigger event stamping
            _etype_name = getattr(event.event_type, "name", "")
            if _etype_name in MANAGER_TRIGGER_EVENTS:
                self.manager_last_trigger = _etype_name


        # Checkpoint 6 -- corner causality: a chain reporting corner_won is
        # no longer a discarded flag. It queues the ACTUAL next set-piece
        # sequence for the team that won it, consumed at the top of
        # _simulate_minute's sequence loop. Turned into a per-team COUNTER so
        # corners won in the SAME sequence can never overwrite (drop) each
        # other -- each win survives until the loop takes it.
        if chain_result.corner_won and chain_result.corner_team:
            if chain_result.corner_team == self.config.home_team:
                self.state.pending_corners_home += 1
            else:
                self.state.pending_corners_away += 1

        # Checkpoint X -- penalty causality: a foul a defending team committed
        # inside its OWN box is a spot-kick offence. The fouling team's box
        # foul means the FOULED side takes the kick, so we queue the fouled
        # team. The PENALTY_WON event's `.team` is the fouled (attacking)
        # side. This converts a won penalty into an ACTUAL spot-kick sequence
        # rather than leaving it as a dangling one-off timeline event.
        if chain_result.penalty_won:
            _fouled = ""
            for _ev in chain_result.events:
                if _ev.event_type == EventType.PENALTY_WON:
                    _fouled = _ev.team
                    break
            if _fouled:
                if _fouled == self.config.home_team:
                    self.state.pending_penalty_home += 1
                else:
                    self.state.pending_penalty_away += 1

        # Checkpoint 8 -- restart causality: goal kicks and throw-ins
        # When a chain reports restart_required, queue the actual restart
        # chain (in _simulate_minute) rather than emitting a stub event.
        # This lets GoalKickChain and ThrowInChain model their full logic
        # (short vs. long build-up, footedness bias, Brentford long throws...)
        if chain_result.restart_required:
            restart_team = chain_result.restart_team
            if not restart_team:
                if chain_result.restart_type == "throw_in":
                    restart_team = (self.config.away_team if self.state.possession_team == self.config.home_team 
                                   else self.config.home_team)
                elif chain_result.restart_type == "goal_kick":
                    restart_team = (self.config.away_team if self.state.possession_team == self.config.home_team 
                                   else self.config.home_team)
            
            if chain_result.restart_type == "throw_in":
                self.state.pending_throw_in_for = restart_team
            elif chain_result.restart_type == "goal_kick":
                self.state.pending_goal_kick_for = restart_team
            self.state.pending_restart_x = chain_result.restart_x
            self.state.pending_restart_y = chain_result.restart_y

        # Checkpoint 19 -- offside detection: queue a free kick at the
        # offside location for the defending team. The free kick is NOT
        # placed in a random zone -- it is placed exactly where the
        # offside occurred, which is what the real laws of the game prescribe.
        if getattr(chain_result, 'offside_detected', False):
            offside_attacking_team = getattr(chain_result, 'offside_team', self.state.possession_team)
            defending_team = (
                self.config.away_team if offside_attacking_team == self.config.home_team
                else self.config.home_team
            )
            self.state.pending_offside_fk_for = defending_team
            self.state.pending_offside_fk_x = getattr(chain_result, 'offside_x', 0.0)
            self.state.pending_offside_fk_y = getattr(chain_result, 'offside_y', 0.0)


        # Goal
        if chain_result.goal_scored:
            if getattr(chain_result, 'delayed_offside', False):
                # VAR DISALLOWED GOAL
                var_x, var_y = self._goal_mouth(chain_result.goal_team)
                if not self.quiet:
                    print(f"  ❌ GOAL RULED OUT (VAR/Offside)! {minute}' -- {chain_result.goal_scorer}")
                self.timeline.append(MatchEvent(
                    minute=minute, second=0,
                    event_type=EventType.VAR_DISALLOWED_GOAL,
                    team=chain_result.goal_team,
                    player=chain_result.goal_scorer,
                    phase=self.state.phase, game_state=self.state.game_state,
                    # A goal ruled out for offside happened AT THE GOAL, not on
                    # the centre circle this used to default to. The offside
                    # itself was at `pending_offside_fk_x/y`, queued just above;
                    # the goal attempt is what this event records, so the goal
                    # mouth is the honest place.
                    location_x=var_x, location_y=var_y,
                    metadata={"location_source": "goal_mouth",
                              "offside_x": getattr(chain_result, 'offside_x', None),
                              "offside_y": getattr(chain_result, 'offside_y', None)},
                ))
                # The restart is the offside free kick queued by the
                # offside_detected block above -- clear any kickoff so that
                # free kick is the only restart on the ball.
                self.state.pending_kickoff_for = ""
            else:
                # Find the goal event already in timeline (including an
                # own goal -- a critical clearance failure redirects the
                # ball into the defender's own net -- and penalties, which
                # also set goal_scored but emit PENALTY_SCORED).
                goal_events = [e for e in chain_result.events
                               if e.event_type in (EventType.GOAL, EventType.OWN_GOAL,
                                                   EventType.PENALTY_SCORED)]
                for ge in goal_events:
                    self.goals.append(ge)
                if chain_result.goal_team == self.config.home_team:
                    self.state.home_goals += 1
                else:
                    self.state.away_goals += 1
                self.state.momentum = MomentumEngine.after_goal(
                    self.state, chain_result.goal_team, self.config.home_team
                )
                if getattr(chain_result, "own_goal", False):
                    if not self.quiet:
                        print(f"  🥅 OWN GOAL! {minute}' -- {chain_result.goal_scorer} "
                              f"({chain_result.goal_team}) [{self.state.score_str}]")
                else:
                    if not self.quiet:
                        print(f"  ⚽ GOAL! {minute}' -- {chain_result.goal_scorer} "
                              f"({chain_result.goal_team}) [{self.state.score_str}]")
                # Set up Kickoff for conceding team
                conceding_team = self.config.away_team if chain_result.goal_team == self.config.home_team else self.config.home_team
                self.state.pending_kickoff_for = conceding_team
                # Realism: snap both teams back to their halves so the restart
                # begins from clean defensive shapes rather than a scrambled
                # goal-mouth tail.
                self._reset_positions_to_halves()
                # Checkpoint 9 -- the threat was realised: the conceding team's
                # danger PEAKS (a goal came from it), then resets at kickoff.
                self.threat.on_goal(conceding_team, minute)
                self._chain_clock_marks.append(ChainClockMark(
                    minute=minute, start_clock=_chain_start_clock,
                    end_clock=self.state.match_clock_s, motion_folded=False,
                    events=list(chain_result.events),
                ))
                # GOAL CELEBRATION -- the fixed real-world pause (10-30s) between
                # a goal and the center restart. The chain span above was folded
                # at the pre-celebration clock, so the celebration time lands in
                # dead_time rather than inflating the goal chain's measured play.
                # Drawn from the cosmetic RNG so presentation randomness never
                # perturbs the seeded football sequence.
                celebration_s = _COSMETIC_RNG.randint(10, 30)
                self.state.match_clock_s += celebration_s
                # Fix 3: migrate the reset as a physical jog over the
                # celebration window (sampled, so the broadcast sees the
                # re-stationing instead of an instant snap). Bodies keep pace
                # telemetry honest via _record_offball_distance.
                try:
                    _mig_home, _mig_away = self.config.home_team, self.config.away_team
                    # FIX 10: THE BALL COMES BACK WITH THE PLAYERS.
                    # The goal leaves the ball in the net, and the celebration
                    # used to walk all 22 men to the halfway line while the
                    # ball sat on the goal line untouched -- measured as the
                    # single worst "ball alone" window of the match: 21.5 s
                    # motionless with the nearest body 18.4 m away. The
                    # restarting side rolls it back to the centre spot at a
                    # pace that arrives before the whistle, so the ball is
                    # never abandoned.
                    _cbx, _cby = self.state.last_ball_x, self.state.last_ball_y
                    _cgap = math.hypot(52.5 - _cbx, 34.0 - _cby)
                    _cpace = min(6.0, _cgap / max(1.0, celebration_s * 0.85))
                    for _ti in range(max(1, int(celebration_s / 0.1))):
                        for _tm in (_mig_home, _mig_away):
                            for _pr in self.position_engine.states.values():
                                if getattr(_pr, "team", "") != _tm:
                                    continue
                                if getattr(_pr, "pending_x", None) is None:
                                    continue
                                _dx = _pr.pending_x - _pr.current_x
                                _dy = _pr.pending_y - _pr.current_y
                                _d = math.hypot(_dx, _dy)
                                if _d <= 2.0:
                                    _pr.pending_x = None; _pr.pending_y = None
                                    continue
                                _tgt = self._top_speed_cache.get(
                                    getattr(_pr, "player_name", ""), 7.0)
                                _step = min(_tgt * 0.85 * 0.1 + 1e-9, _d)
                                _pr.current_x += _dx / _d * _step
                                _pr.current_y += _dy / _d * _step
                                self._record_offball_distance(
                                    getattr(_pr, "player_name", ""),
                                    _step, _tgt * 0.85, _tgt * 0.85, 0.1)
                                _pr.pending_ticks += 1
                                if _pr.pending_ticks > 600:
                                    _pr.pending_x = None; _pr.pending_y = None
                        # Fix 7 (position level) during the reset walk too:
                        # two men handed the same kickoff post must not settle
                        # on one coordinate (measured 0.22 m at 78:00).
                        for _st in (_mig_home, _mig_away):
                            self.position_engine.separate_bodies(_st)
                        if _ti % 2 == 0:
                            self._record_player_tick(
                                self.state.match_clock_s - celebration_s + _ti * 0.1 + 1e-9,
                                _mig_home, _mig_away)
                        # FIX 10 cont'd -- the ball is carried back to the
                        # centre spot by the restarting side, at a pace that
                        # arrives before the whistle.
                        if _cgap > 0.05:
                            _cstep = min(_cgap, _cpace * 0.1)
                            _cbx += (52.5 - _cbx) / _cgap * _cstep
                            _cby += (34.0 - _cby) / _cgap * _cstep
                            _cgap = math.hypot(52.5 - _cbx, 34.0 - _cby)
                            self.state.last_ball_x = _cbx
                            self.state.last_ball_y = _cby
                            self._last_path_x = _cbx
                            self._last_path_y = _cby
                            if _ti % 2 == 0:
                                self._append_ball_point(
                                    self.state.match_clock_s
                                    - celebration_s + _ti * 0.1 + 1e-9,
                                    _cbx, _cby, "carry",
                                    chain_result.goal_team or "")
                except Exception:
                    pass
                ce_min, ce_sec = divmod(int(self.state.match_clock_s), 60)
                # The scorer celebrates where he scored. This event used to
                # inherit the (50.0, 34.0) centre-spot default, so every
                # celebration in every match was exported on the centre circle.
                # Note this fires AFTER `_reset_positions_to_halves()`, so the
                # tracked positions are already the kickoff shape -- the goal
                # mouth, not the engine's current state, is the truthful answer.
                cel_x, cel_y = self._goal_mouth(chain_result.goal_team)
                self.timeline.append(MatchEvent(
                    minute=ce_min, second=ce_sec,
                    match_clock_s=round(float(self.state.match_clock_s), 2),
                    event_type=EventType.GOAL_CELEBRATION,
                    team=chain_result.goal_team,
                    player=chain_result.goal_scorer,
                    phase=self.state.phase, game_state=self.state.game_state,
                    location_x=cel_x, location_y=cel_y,
                    metadata={"duration": celebration_s,
                              "location_source": "goal_mouth"},
                ))
                if not self.quiet:
                    print(f"  🎉 CELEBRATION ({celebration_s}s)"
                          f" @ {ce_min}'{ce_sec:02d}")
                return True # Break sequence loop

        # Penalty scored (separate event type)
        pen_goals = [e for e in chain_result.events if e.event_type == EventType.PENALTY_SCORED]
        for pe_ev in pen_goals:
            if pe_ev not in self.goals:
                self.goals.append(pe_ev)
            if chain_result.goal_team == self.config.home_team:
                self.state.home_goals += 1
            else:
                self.state.away_goals += 1
            self.state.momentum = MomentumEngine.after_goal(
                self.state, chain_result.goal_team, self.config.home_team
            )
            if not self.quiet:
                print(f"  ⚽ PENALTY! {minute}' -- {chain_result.goal_scorer} "
                      f"({chain_result.goal_team}) [{self.state.score_str}]")

            # xG accumulation
            # xG accumulation
        if chain_result.xg_generated > 0:
            # Attribute xG to whichever team actually took the shot, not to
            # self.state.possession_team. possession_team can be stale here --
            # e.g. a successful TransitionChain press flips the ball to the
            # pressing/counter-attacking team, but possession_team is only
            # updated for the NEXT sequence, not before this chain result is
            # absorbed. That silently misattributed every successful counter's
            # xG to the team that had just been dispossessed, causing
            # state.home_xg/away_xg (used by the shot-map PNG, summary PNG,
            # and console summary) to diverge from the per-event totals used
            # by the Excel/CSV/JSON exports (which read event.team directly).
            _SHOT_TYPES = (
                EventType.SHOT_ON_TARGET, EventType.SHOT_OFF_TARGET,
                EventType.SHOT_BLOCKED, EventType.GOAL,
                EventType.PENALTY_SCORED, EventType.PENALTY_MISSED,
                EventType.HIT_WOODWORK,
            )
            shot_event = next(
                (e for e in chain_result.events if e.event_type in _SHOT_TYPES),
                None,
            )
            xg_team = shot_event.team if shot_event is not None else self.state.possession_team
            if xg_team == self.config.home_team:
                self.state.home_xg += chain_result.xg_generated
            else:
                self.state.away_xg += chain_result.xg_generated

        # Cards
        if chain_result.card_issued:
            card_events = [
                e for e in chain_result.events
                if e.event_type in (EventType.YELLOW_CARD, EventType.RED_CARD)
            ]
            for ce in card_events:
                self.cards.append(ce)
                player_name = ce.player
                card_team = ce.team

                if ce.event_type == EventType.YELLOW_CARD:
                    # Track booking -- first yellow for this player
                    self.state.booked_players[player_name] = self.state.booked_players.get(player_name, 0) + 1
                    if not self.quiet:
                        print(f"  🟨 YELLOW CARD! {minute}' -- {player_name} ({card_team})")

                elif ce.event_type == EventType.RED_CARD:
                    # Check if it's a second yellow
                    was_booked = self.state.booked_players.get(player_name, 0) > 0
                    if was_booked:
                        if not self.quiet:
                            print(f"  🟥🟨 SECOND YELLOW! {minute}' -- {player_name} ({card_team}) SENT OFF")
                    else:
                        if not self.quiet:
                            print(f"  🟥 RED CARD! {minute}' -- {player_name} ({card_team}) SENT OFF")

                    # Credit minutes up to the sending-off BEFORE removal --
                    # the final-whistle pass only covers players still in the
                    # active pools, so skipping this leaves the red-carded
                    # player at minutes_played=0 and breaks every per-90 stat.
                    for _p in self.active_players.get(card_team, []):
                        if getattr(_p, "name", "") == player_name and hasattr(_p, "dna"):
                            _p.dna.minutes_played = minute

                    if card_team == self.config.home_team:
                        self.state.home_red_cards += 1
                    else:
                        self.state.away_red_cards += 1
                    # Remove player from the active pool
                    self.active_players[card_team] = [
                        p for p in self.active_players.get(card_team, [])
                        if p.name != player_name
                    ]

                    self.state.sent_off_players.append(player_name)
                    self.state.booked_players.pop(player_name, None)  # Clear booking record
                    if self.position_engine is not None:
                        self.position_engine.remove_player(card_team, player_name)
                    self.state.momentum = MomentumEngine.after_red_card(
                        self.state, card_team, self.config.home_team
                    )

        # Checkpoint -- fold this chain's continuous ball_path onto the single
        # global match clock so the whole 90' reads as one timeline (#1).
        self._absorb_motion(chain_result)

        # Feed the on-ball possession-episode movement into the virtual GPS so
        # its physical totals stay complete (the off-ball sampler only covers
        # the continuous integrator, not the episode's own physics trace).
        if self.gps is not None:
            pds = getattr(chain_result, "player_distance_stats", None) or {}
            if pds:
                self.gps.ingest_episode_stats(pds, minute)

        # Chronography: the chain's real span on the global clock (its motion is
        # folded above, so end_clock is strictly after start_clock).
        self._chain_clock_marks.append(ChainClockMark(
            minute=minute, start_clock=_chain_start_clock,
            end_clock=self.state.match_clock_s, motion_folded=True,
            events=list(chain_result.events),
        ))
        return False

    def _emit_event(self, minute: int, event_type: EventType, team: str,
                    player: str, **kwargs) -> MatchEvent:
        """Create and record an event."""
        # The TRUE clock (2026-10-20).  These events are emitted by the
        # engine directly, so no chain mark covers them and the chronology
        # cannot stamp them -- this is where they get their real time.  The
        # `second` placeholder is left alone (it is the minute bucket) and
        # the truth is ADDED alongside it.
        kwargs.setdefault('match_clock_s', round(float(self.state.match_clock_s), 2))
        event = MatchEvent(
            minute=minute,
            second=kwargs.pop('second', random.randint(0, 59)),
            event_type=event_type,
            team=team,
            player=player,
            phase=self.state.phase,
            game_state=self.state.game_state,
            **kwargs
        )
        self.timeline.append(event)
        return event

    # ── HELPER METHODS ───────────────────────────────────────

@dataclass
class MatchResult:
    """
    The complete output of a simulated match.
    Contains the full event timeline and final state.
    Stat accumulation and export happen in the next module.
    """
    config: MatchConfig
    state: MatchState
    timeline: List[MatchEvent]
    goals: List[MatchEvent]
    cards: List[MatchEvent]
    subs: List[MatchEvent]
    squads: Dict
    threat: ThreatEngine
    position_log: List[Dict] = field(default_factory=list)
    momentum_log: List[Dict] = field(default_factory=list)
    gps: Optional[VirtualGPS] = None
    chronology: Optional["MatchChronology"] = None
    # ── knockout resolution (audit §16 phase 5) ──
    went_to_extra_time: bool = False
    extra_time_minutes: int = 0
    shootout: Optional[Dict[str, Any]] = None
    winner_team: str = ""
    final_score: Optional[Tuple[int, int]] = None
    aggregate: Optional[Tuple[int, int]] = None

    @property
    def is_knockout_decided(self) -> bool:
        """True when a knockout tie has an outright winner (shootout or ET)."""
        return bool(self.winner_team)


    @property
    def home_goals(self) -> int:
        return self.state.home_goals

    @property
    def away_goals(self) -> int:
        return self.state.away_goals

    @property
    def score_str(self) -> str:
        return (
            f"{self.config.home_team} {self.home_goals}-"
            f"{self.away_goals} {self.config.away_team}"
        )

    @property
    def home_xg(self) -> float:
        return round(self.state.home_xg, 2)

    @property
    def away_xg(self) -> float:
        return round(self.state.away_xg, 2)

    @property
    def home_possession_pct(self) -> float:
        tot = self.state.home_possession_s + self.state.away_possession_s
        return round(100.0 * self.state.home_possession_s / tot, 1) if tot > 0 else 50.0

    @property
    def away_possession_pct(self) -> float:
        return round(100.0 - self.home_possession_pct, 1)

    # ── GLOBAL CONTINUOUS TIMELINE (#1) ──────────────────────────
    @property
    def match_clock_s(self) -> float:
        return round(self.state.match_clock_s, 1)

    @property
    def full_match_ball_path(self) -> List[Dict[str, Any]]:
        """The whole 90' as one monotonic, time-ordered ball trajectory."""
        return self.state.match_ball_path

    @property
    def full_match_player_path(self) -> Dict[str, Any]:
        """~5 Hz per-player positions on the global clock (passive recorder).

        Returns {"path": {name: [(t, x, y), ...]}, "team": {name: team}}.
        """
        return {
            "path": self.state.player_path or {},
            "team": self.state.player_team or {},
        }

    # ── REAL PHYSICS DISTANCE / SPRINT TOTALS ──────────────────────
    def physics_totals(self) -> Dict[str, Dict[str, float]]:
        """Aggregate the per-minute physics store across the whole match.

        Distance/sprints here are derived from ACTUAL 10 Hz movement
        integration (on-ball via PossessionEpisode traces, off-ball via the
        continuous off-ball integrator) -- not snapshot baselines. Returns a
        mapping player_name -> {distance_m, sprint_count,
        high_speed_sprint_count, top_speed_mps}.
        """
        out: Dict[str, Dict[str, float]] = {}
        for frame in self.position_log:
            for side in ("home", "away"):
                for row in frame.get(side, []):
                    name = row["player"]
                    agg = out.setdefault(name, {
                        "distance_m": 0.0, "sprint_count": 0.0,
                        "high_speed_sprint_count": 0.0, "top_speed_mps": 0.0,
                    })
                    agg["distance_m"] += float(row.get("physics_distance_m", 0.0))
                    agg["sprint_count"] += float(row.get("physics_sprint_count", 0.0))
                    agg["high_speed_sprint_count"] += float(
                        row.get("physics_high_speed_sprint_count", 0.0))
                    agg["top_speed_mps"] = max(
                        agg["top_speed_mps"],
                        float(row.get("physics_top_speed_mps", 0.0)))
        for agg in out.values():
            agg["distance_m"] = round(agg["distance_m"], 1)
            agg["sprint_count"] = round(agg["sprint_count"], 1)
            agg["high_speed_sprint_count"] = round(agg["high_speed_sprint_count"], 1)
            agg["top_speed_mps"] = round(agg["top_speed_mps"], 2)
        return out

    # ── POSSESSION ANALYTICS (#5) ────────────────────────────────
    def territorial_possession(self) -> Dict[str, Dict[str, float]]:
        """Share of ball-time spent in each third, per team (from the global
        continuous timeline). Answers 'territorial dominance' -- not just who
        had the ball, but WHERE on the pitch they had it."""
        from collections import defaultdict
        counts: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        total: Dict[str, float] = defaultdict(float)
        for pt in self.state.match_ball_path:
            x = pt.get("x", 52.5)
            team = pt.get("team", "")
            third = "def_third" if x < 35.0 else ("mid_third" if x < 70.0 else "att_third")
            counts[team][third] += 1.0
            total[team] += 1.0
        out: Dict[str, Dict[str, float]] = {}
        for team, d in counts.items():
            t = total[team] or 1.0
            out[team] = {k: round(100.0 * v / t, 1) for k, v in d.items()}
        return out

    def press_responsiveness(self) -> Dict[str, Optional[float]]:
        """Pressing intensity that actually converts: share of a team's press
        actions that are followed by a ball win (interception/tackle/recovery).
        Evaluated from the live timeline, not a roll."""
        from collections import defaultdict
        press = defaultdict(int)
        wins = defaultdict(int)
        for e in self.timeline:
            name = getattr(e.event_type, "name", "")
            if name == "PRESS":
                press[e.team] += 1
            elif name in ("INTERCEPTION", "TACKLE_WON", "BALL_RECOVERY"):
                wins[e.team] += 1
        out: Dict[str, Optional[float]] = {}
        teams = set(list(press.keys()) + list(wins.keys()))
        for team in teams:
            p = press.get(team, 0)
            w = wins.get(team, 0)
            out[team] = round(100.0 * w / p, 1) if p else None
        return out

    # ── SHOT SPEED (Opta-style) ─────────────────────────────────
    def shot_speed_stats(self) -> Dict[str, Any]:
        """Per-team average/max shot velocity across the match, Opta-style.

        Reads the launch velocity stamped on each shot-attempt event
        (``metadata["shot_speed_kmh"]`` -- set by every shot-producing chain).
        GOAL events are excluded so a goal's paired SHOT_ON_TARGET isn't
        counted twice; headers count but contribute their (slower, ~5-12 m/s)
        velocities naturally.
        """
        attempt_types = frozenset({
            EventType.SHOT_ON_TARGET, EventType.SHOT_OFF_TARGET,
            EventType.SHOT_BLOCKED, EventType.HIT_WOODWORK,
            EventType.PENALTY_SCORED, EventType.PENALTY_MISSED,
        })
        from collections import defaultdict
        by_team: Dict[str, list] = defaultdict(list)
        shots_total = 0
        shots_with_speed = 0
        for e in self.timeline:
            if e.event_type not in attempt_types:
                continue
            shots_total += 1
            md = e.metadata or {}
            speed = md.get("shot_speed_kmh")
            if speed is None:
                speed = (md.get("physics") or {}).get("shot_speed_kmh")
            if speed:
                shots_with_speed += 1
                by_team[e.team].append(float(speed))
        out: Dict[str, Any] = {}
        all_speeds: List[float] = []
        for team, vals in by_team.items():
            out[f"{team}"] = {
                "avg_kmh": round(sum(vals) / len(vals), 1),
                "max_kmh": round(max(vals), 1),
                "shots": len(vals),
            }
            all_speeds.extend(vals)
        out["match_avg_kmh"] = (
            round(sum(all_speeds) / len(all_speeds), 1) if all_speeds else None
        )
        out["shots_with_speed"] = shots_with_speed
        out["shots_total"] = shots_total
        out["coverage_pct"] = (
            round(100.0 * shots_with_speed / shots_total, 1) if shots_total else 0.0
        )
        return out

    def summary(self) -> str:
        lines = [
            f"\n{'='*50}",
            f"  {self.score_str}",
            f"  xG: {self.config.home_team} {self.home_xg} -- {self.away_xg} {self.config.away_team}",
            f"  Possession: {self.config.home_team} {self.home_possession_pct}% -- "
            f"{self.away_possession_pct}% {self.config.away_team}",
            f"  Territorial (att%/mid%/def%): "
            f"{self.config.home_team} "
            #f"{_terrs(self.territorial_possession().get(self.config.home_team, {}))} | "
            f"{self.config.away_team} "
            #f"{_terrs(self.territorial_possession().get(self.config.away_team, {}))}",
            f"  Press responsiveness: "
            #f"{_pcts(self.press_responsiveness().get(self.config.home_team))} / "
            #f"{_pcts(self.press_responsiveness().get(self.config.away_team))}",
            f"  Goals: {len(self.goals)} | Cards: {len(self.cards)}",
            f"  Timeline events: {len(self.timeline)}",
            f"  Added time: {self.state.added_time}'",
            f"{'='*50}",
        ]
        for g in self.goals:
            assist = (f" (assist: {g.secondary_player})"
                      if g.secondary_player and g.event_type != EventType.OWN_GOAL else "")
            lines.append(f"  ⚽ {g.minute}' {g.player}{assist} -- {g.team}")
        for c in self.cards:
            icon = "🟥" if c.event_type == EventType.RED_CARD else "🟨"
            lines.append(f"  {icon} {c.minute}' {c.player} -- {c.team}")
        return "\n".join(lines)
