"""Attack-penetration pins (plan 2026-12-07, §9).

Five tests, all fast:

1. `_build_options` offers EVERY teammate -- a man 60 m away still yields an
   option. This pins the §4 finding that the high-wide scarcity is
   POSITIONAL, not a filtered-out distance cap, so nobody "fixes" a cap that
   does not exist.
2. The cross step rule honours a sampled `CROSS` at the byline and from the
   wide attacking third (Package A).
3. With `PLOFA_CROSS_ANY_STEP=0` the rule is exactly the old byline corridor
   (default-preserving).
4. The delivery decision consumes no RNG draw on the policy path -- the
   branch's seeded stream stays intact.
5. The winger's in-possession home anchor is already HIGH and WIDE, which is
   Package C's premise: if the census finds wingers deep, movement is
   overriding the anchor, not the anchor being mis-set.

Deliberately NOT duplicated here: `tests/test_clearance_concentration.py`
(15 tests) and the `w_wide_push` pins in `tests/test_ball_centric_ellipse.py`
(P11).
"""
from __future__ import annotations

import math

import pytest

import attacking_matrix as AM
import event_chain as EC
from match_engine import (
    Intensity, PlayingStyle, TeamProfile, TeamStyle,
    TRANSITION_RUN_MAX_X, needs_transition_run,
)
from player_dna import SquadBuilder
from position_engine import FormationEngine, PositionEngine

ROLES = [
    ("GK", ["sweeper_keeper"]),
    ("CB", ["stopper_defender"]),
    ("CB", ["ball_playing_cb"]),
    ("LB", ["aggressive_fullback"]),
    ("RB", ["overlapping_fullback"]),
    ("CDM", ["anchor_man"]),
    ("CM", ["engine"]),
    ("CAM", ["creator"]),
    ("LW", ["winger"]),
    ("RW", ["winger"]),
    ("ST", ["fox_in_box"]),
]


def _squad(team="Home FC"):
    starters = [(f"{team[:3]} {pos} {i}", pos, specs, 26)
                for i, (pos, specs) in enumerate(ROLES)]
    return SquadBuilder.build(team, starters)["starters"]


def _engine(team="Home FC", attacks_right=True):
    pe = PositionEngine()
    profile = TeamProfile(name=team, style=TeamStyle.BALANCED,
                          playing_style=PlayingStyle.MIXED,
                          intensity=Intensity.MEDIUM)
    squad = _squad(team)
    pe.initialize_team(team, squad, profile, attacks_right=attacks_right)
    return pe, squad


# ── 1. scarcity is positional, not a distance filter ─────────────────

def test_build_options_offers_every_teammate():
    pe, squad = _engine()
    carrier = next(p for p in squad if p.position == "CB")
    far = next(p for p in squad if p.position == "RW")

    cst = pe.states[carrier.name]
    cst.current_x, cst.current_y = 40.0, 34.0
    fst = pe.states[far.name]
    fst.current_x, fst.current_y = 100.0, 4.0

    teammates = [p for p in squad if p.name != carrier.name]
    opts = AM.AttackingMatrix._build_options(
        carrier, teammates, [], 40.0, 34.0, pe, True,
    )

    names = {o.target.name for o in opts}
    assert far.name in names, "a 60 m teammate must still be offered"
    opt = next(o for o in opts if o.target.name == far.name)
    assert math.hypot(100.0 - 40.0, 4.0 - 34.0) > 60.0
    assert opt.dist > 60.0

    # every outfield teammate is offered; only the GK is skipped
    assert len(opts) == len(teammates) - 1


# ── 2-4. the cross step rule (Package A) ─────────────────────────────

def test_cross_any_step_fires_at_the_byline(monkeypatch):
    monkeypatch.setattr(EC, "PLOFA_CROSS_ANY_STEP", True)

    # The byline corridor works for the role FALLBACK (today's generator).
    assert EC._cross_delivery_ok(True, False, 84.0) is True
    # And a sampled intent there is honoured, as before.
    assert EC._cross_delivery_ok(False, True, 84.0) is True
    # The defect Package A fixes: the intent was sampled in the wide final
    # third but the corridor only began at x>80, so it was silently dropped.
    assert EC._cross_delivery_ok(False, True, 72.0) is True
    # A CROSS intent from deep is still NOT a delivery.
    assert EC._cross_delivery_ok(False, True, 40.0) is False
    # Role behaviour alone (no intent) outside the corridor stays off.
    assert EC._cross_delivery_ok(False, False, 72.0) is False


def test_cross_any_step_off_is_final_step_only(monkeypatch):
    monkeypatch.setattr(EC, "PLOFA_CROSS_ANY_STEP", False)

    # Old behaviour, exactly: the byline corridor is the only gate.
    assert EC._cross_delivery_ok(True, True, 84.0) is True
    assert EC._cross_delivery_ok(True, False, 84.0) is True
    # A sampled CROSS outside the corridor is dropped, flag off.
    assert EC._cross_delivery_ok(False, True, 72.0) is False
    assert EC._cross_delivery_ok(False, True, 84.0) is False


def test_cross_any_step_does_not_consume_extra_rng():
    draws = []

    def rng():
        draws.append(1.0)
        return 0.0

    # Policy path: fires WITHOUT drawing (RNG-stream stability).
    assert EC._cross_roll_fires(0.07, True, rng=rng) is True
    assert draws == []

    # Fallback path: exactly one draw, reused for the decision.
    assert EC._cross_roll_fires(0.07, False, rng=rng) is True
    assert len(draws) == 1

    draws.clear()
    assert EC._cross_roll_fires(0.07, False, rng=lambda: 0.99) is False
    assert draws == []          # injected rng, so no module randoms either


# ── 5. Package C's premise: the anchor is already high and wide ──────

def test_winger_home_anchor_is_attacking_third():
    profile = TeamProfile(name="Neutral", style=TeamStyle.BALANCED,
                          playing_style=PlayingStyle.MIXED,
                          intensity=Intensity.MEDIUM)
    for pos in ("LW", "RW"):
        x, y = FormationEngine.compute_home(pos, profile)
        assert x >= 80.0, f"{pos} home x {x} is not in the final third"
        assert abs(y - 34.0) >= 24.0, f"{pos} home y {y} is not a flank"

    lw = FormationEngine.compute_home("LW", profile)
    rw = FormationEngine.compute_home("RW", profile)
    # mirrored around the centre line
    assert abs((lw[1] - 34.0) + (rw[1] - 34.0)) < 0.01


# ── 6. transition run: the winger must SPRINT back into the attack ────

def test_transition_run_defaults_off():
    import match_engine as ME
    # The shipped default must be byte-identical: the ladder is untouched.
    assert ME.PLOFA_TRANSITION_RUN is False


def test_transition_run_fires_behind_the_play():
    # Measured census shape: winger at attack-frame x 49, ball at 62.
    assert needs_transition_run(True, "LW", 49.0, 62.0) is True
    assert needs_transition_run(True, "RW", 49.0, 62.0) is True


def test_transition_run_needs_possession():
    assert needs_transition_run(False, "LW", 49.0, 62.0) is False


def test_transition_run_needs_the_ball_ahead():
    # Ball level with him, or behind him: ordinary shape jogging.
    assert needs_transition_run(True, "LW", 60.0, 62.0) is False
    assert needs_transition_run(True, "LW", 60.0, 50.0) is False


def test_transition_run_stops_in_the_final_third():
    # Already up the pitch: no recovery run needed.
    assert needs_transition_run(True, "LW", TRANSITION_RUN_MAX_X + 5.0, 85.0) is False
    assert needs_transition_run(True, "LW", 64.0, 85.0) is True


def test_transition_run_is_wingers_only():
    for pos in ("ST", "CB", "CDM", "CM", "LB", "RB", "CAM", "GK"):
        assert needs_transition_run(True, pos, 40.0, 70.0) is False


def test_transition_run_is_mirror_invariant():
    # The caller converts to the attack frame, so an away-side winger at
    # absolute x 56 (attacking left, frame 49) gets the same answer.
    me_ax = 105.0 - 56.0
    ball_ax = 105.0 - 43.0
    assert needs_transition_run(True, "LW", me_ax, ball_ax) is True
