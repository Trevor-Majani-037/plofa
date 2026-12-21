"""CARRIER FACING — step 1 of the "vision without looking" seam (2026-12-01).

The on-ball carrier was the only player on the pitch whose cone was pinned
forward: `_facing_angle` returns the attacking direction whenever the ball
is at his feet, so the man actually making the decision could not inherit
the check he made two seconds earlier.

WHAT THIS FILE PINS
-------------------
1. ON by default in the `clamp` arm since 2026-12-21 (owner decision,
   overriding a failed outcome gate); `PLOFA_CARRIER_FACING=0` disarms.
2. Ball vision RECORDS a held heading from its scans, published under the
   match's position engine so the decision path can read it with no plumbing.
3. A ball at the feet does NOT erase the held heading (that is the point).
4. `perceive()` with a held heading sees an actor behind the forward cone;
   without one it is byte-identical to legacy.
5. No held heading (never scanned / GK / fresh substitute) -> legacy cone.
6. Determinism and cache clearing.
7. The seam is actually wired into the shipped decision path (source guard,
   because a dead seam is the failure mode this repo has hit before).

Run:  python -m tests.test_carrier_facing
"""
from __future__ import annotations

import inspect
import math
import os
import unittest
from types import SimpleNamespace

import numpy as np

import ball_vision
from ball_vision import clear_caches, facing_for, perceive_ball
from perception import PerceptionConfig, perceive, set_perception, get_perception_config
import situational_decision


class _State:
    def __init__(self, x, y):
        self.current_x = x
        self.current_y = y


class _Pos:
    def __init__(self):
        self.states = {}
        self.team_rosters = {}
        self.team_attacks_right = {}


class _Engine:
    def __init__(self):
        self.position_engine = _Pos()

    def register(self, name, x, y):
        self.position_engine.states[name] = _State(x, y)


class _PE:
    """Position engine with real coordinates for the actor gate."""

    def __init__(self, positions=None):
        self.pos = dict(positions or {})

    def get_position(self, name):
        return self.pos.get(name)


class FakeGameState:
    def __init__(self):
        self.name = "LEVEL"
        self.home_score = 0
        self.away_score = 0
        self.minute = 45.0


def _player(vision=90.0, anticipation=90.0, stamina=100.0):
    return SimpleNamespace(
        name="P",
        position="CAM",
        dna=SimpleNamespace(
            mental=SimpleNamespace(vision=vision, anticipation=anticipation,
                                   composure=75.0, decisions=75.0),
            physical=SimpleNamespace(stamina=stamina),
        ),
    )


def _cfg():
    return PerceptionConfig(
        enabled=True, ball_vision=True, role_blocks=False,
        fov_deg=150.0, range_min=4.0, range_max=35.0, noise_base=0.0,
        max_actors=None, seed=123,
    )


class CarrierFacingTests(unittest.TestCase):

    def setUp(self):
        self.old_cfg = get_perception_config()
        self.old_flag = os.environ.pop("PLOFA_CARRIER_FACING", None)
        clear_caches()

    def tearDown(self):
        set_perception(self.old_cfg)
        if self.old_flag is not None:
            os.environ["PLOFA_CARRIER_FACING"] = self.old_flag
        else:
            os.environ.pop("PLOFA_CARRIER_FACING", None)
        clear_caches()

    # ── 1. default: clamp arm, disarmed only by an explicit 0 ─────
    def test_switch_defaults_to_clamp_and_can_be_disarmed(self):
        self.assertEqual(situational_decision._carrier_facing_mode(), "clamp")
        self.assertTrue(situational_decision._carrier_facing_armed())
        os.environ["PLOFA_CARRIER_FACING"] = "1"
        self.assertEqual(situational_decision._carrier_facing_mode(), "clamp")
        self.assertTrue(situational_decision._carrier_facing_armed())
        os.environ["PLOFA_CARRIER_FACING"] = "raw"
        self.assertEqual(situational_decision._carrier_facing_mode(), "raw")
        self.assertTrue(situational_decision._carrier_facing_armed())
        os.environ["PLOFA_CARRIER_FACING"] = "0"
        self.assertFalse(situational_decision._carrier_facing_armed())

    def test_no_facing_argument_is_byte_identical(self):
        set_perception(_cfg())
        p = _player()
        pe = _PE({"P": (50.0, 34.0), "DEF": (60.0, 34.0)})
        defs = [SimpleNamespace(name="DEF", position="CB")]
        kwargs = dict(minute=45.0, team_possession=True, score_diff=0,
                      config=_cfg())
        a = perceive(p, 50.0, 34.0, [], defs, pe, False, True,
                     FakeGameState(), **kwargs)
        b = perceive(p, 50.0, 34.0, [], defs, pe, False, True,
                     FakeGameState(), **kwargs)
        c = perceive(p, 50.0, 34.0, [], defs, pe, False, True,
                     FakeGameState(), facing=None, **kwargs)
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.array_equal(a, c))

    # ── 2/3. ball vision records and holds ─────────────────────────
    def test_a_scan_records_a_held_heading(self):
        set_perception(_cfg())
        engine = _Engine()
        engine.register("P", 50.0, 34.0)
        p = _player()
        for step in range(120):                 # 12 s at 10 Hz
            perceive_ball(engine, "P", p, True,
                          38.0, 34.0, step * 0.1 / 60.0)  # ball behind
        held = facing_for(engine.position_engine, "P")
        self.assertIsNotNone(held, "no scan ever set a held heading")
        self.assertGreater(abs(held), math.radians(20.0),
                           "the recorded heading never left dead ahead")

    def test_ball_at_his_feet_does_not_erase_the_held_heading(self):
        set_perception(_cfg())
        engine = _Engine()
        engine.register("P", 50.0, 34.0)
        p = _player()
        for step in range(120):
            perceive_ball(engine, "P", p, True,
                          38.0, 34.0, step * 0.1 / 60.0)
        before = facing_for(engine.position_engine, "P")
        self.assertIsNotNone(before)
        # The ball arriving at his feet used to spin the head to `forward`
        # (arctan2(0, 0)); the held check must survive that moment.
        perceive_ball(engine, "P", p, True, 50.5, 34.0, 20.0)
        after = facing_for(engine.position_engine, "P")
        self.assertAlmostEqual(float(after), float(before), places=9)

    def test_a_dna_less_movement_stub_does_not_overwrite_a_real_check(self):
        set_perception(_cfg())
        engine = _Engine()
        engine.register("P", 50.0, 34.0)
        p = _player()
        for step in range(120):
            perceive_ball(engine, "P", p, True,
                          38.0, 34.0, step * 0.1 / 60.0)
        before = facing_for(engine.position_engine, "P")
        # movement_ball's stub: a name and a position, no DNA.
        stub = SimpleNamespace(name="P", position="CAM")
        perceive_ball(engine, "P", stub, True, 50.0 - 9.0, 34.0, 30.0)
        self.assertAlmostEqual(
            float(facing_for(engine.position_engine, "P")),
            float(before), places=9,
            msg="a DNA-less movement stub must not replace a real player's check")

    # ── 4. the on-ball cone reads it ───────────────────────────────
    def test_held_heading_reveals_an_actor_the_forward_cone_hides(self):
        set_perception(_cfg())
        bearing = math.radians(140.0)
        p = _player()
        pe = _PE({
            "P": (50.0, 34.0),
            "BEHIND": (50.0 + 9.0 * math.cos(bearing),
                       34.0 + 9.0 * math.sin(bearing)),
        })
        defs = [SimpleNamespace(name="BEHIND", position="CB")]
        common = dict(config=_cfg(), team_possession=True, score_diff=0,
                      minute=45.0)
        forward = perceive(p, 50.0, 34.0, [], defs, pe, False, True,
                           FakeGameState(), **common)
        turned = perceive(p, 50.0, 34.0, [], defs, pe, False, True,
                          FakeGameState(), facing=bearing, **common)
        # Slot 5 = defenders within 5 m; slot 6 = defenders within 10 m.
        # The man 9 m behind is invisible facing forward, visible facing 140°.
        self.assertLess(forward[6], turned[6],
                        "the held check did not bring the man behind into view")

    def test_clamp_keeps_dead_ahead_inside_the_cone(self):
        """The repaired arm: a check survives, a 180° turn does not."""
        set_perception(_cfg())
        p = _player()                      # CAM -> 135° cone, clamp +/-55°
        pe = _PE({"P": (50.0, 34.0),
                  "AHEAD": (60.0, 34.0)})  # a teammate dead ahead
        mates = [SimpleNamespace(name="AHEAD", position="ST")]
        common = dict(config=_cfg(), team_possession=True, score_diff=0,
                      minute=45.0)
        behind = math.radians(170.0)       # the failed raw arm's heading
        raw = perceive(p, 50.0, 34.0, mates, [], pe, False, True,
                       FakeGameState(), facing=behind, **common)
        fixed = perceive(p, 50.0, 34.0, mates, [], pe, False, True,
                         FakeGameState(), facing=behind, clamp_facing=True,
                         **common)
        # Slot 7 = best_forward_dist (0 = a man right there).  Raw lost him;
        # clamped must keep him.
        # Slot 7 is 0.0 when NO forward man is seen (brain_sensors:280);
        # a man 10 m ahead reads 10/40 = 0.25.
        self.assertGreater(fixed[7], raw[7],
                           "the clamped check did not restore the forward man")

    def test_clamp_does_not_flatten_an_in_cone_check(self):
        set_perception(_cfg())
        p = _player()
        pe = _PE({"P": (50.0, 34.0)})
        common = dict(config=_cfg(), team_possession=True, score_diff=0,
                      minute=45.0)
        a = perceive(p, 50.0, 34.0, [], [], pe, False, True,
                     FakeGameState(), facing=math.radians(30.0), **common)
        b = perceive(p, 50.0, 34.0, [], [], pe, False, True,
                     FakeGameState(), facing=math.radians(30.0),
                     clamp_facing=True, **common)
        self.assertTrue(np.array_equal(a, b),
                        "clamping must leave an already-forward check untouched")

    # ── 5. honest fallback ─────────────────────────────────────────
    def test_no_heading_means_legacy_cone(self):
        engine = _Engine()
        self.assertIsNone(facing_for(engine.position_engine, "P"))
        self.assertEqual(facing_for(engine.position_engine, "P", 0.0), 0.0)

    # ── 6. hygiene ─────────────────────────────────────────────────
    def test_clear_caches_drops_held_headings(self):
        set_perception(_cfg())
        engine = _Engine()
        engine.register("P", 50.0, 34.0)
        p = _player()
        for step in range(120):
            perceive_ball(engine, "P", p, True,
                          38.0, 34.0, step * 0.1 / 60.0)
        self.assertIsNotNone(facing_for(engine.position_engine, "P"))
        clear_caches()
        self.assertIsNone(facing_for(engine.position_engine, "P"))

    def test_same_seed_and_scene_give_the_same_heading(self):
        set_perception(_cfg())
        headings = []
        for _ in range(2):
            engine = _Engine()
            engine.register("P", 50.0, 34.0)
            p = _player()
            for step in range(120):
                perceive_ball(engine, "P", p, True,
                              38.0, 34.0, step * 0.1 / 60.0)
            headings.append(facing_for(engine.position_engine, "P"))
        self.assertIsNotNone(headings[0])
        self.assertEqual(headings[0], headings[1])

    # ── 7. no dead seam ────────────────────────────────────────────
    def test_the_shipped_decision_path_consumes_the_heading(self):
        src = inspect.getsource(situational_decision.SituationalDecisionBrain.decide)
        self.assertIn("_carrier_facing_mode()", src,
                      "the facing switch is not consulted by decide()")
        self.assertIn("facing=carrier_facing", src,
                      "the held heading is computed but never fed to perceive()")
        self.assertIn("clamp_facing=(carrier_mode == \"clamp\")", src,
                      "the clamp mode is not passed to perceive()")


if __name__ == "__main__":
    unittest.main(verbosity=2)
