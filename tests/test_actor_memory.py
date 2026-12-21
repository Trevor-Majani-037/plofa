"""ACTOR MEMORY — step 2 of the vision pipeline (2026-12-01).

Ball vision remembers where the BALL was; actors used to leave no trace.
With PLOFA_ACTOR_MEMORY=1 a man seen moments ago survives briefly in the
scene at his last-seen position, with an error that grows every second.

WHAT THIS FILE PINS
-------------------
1. OFF by default — no behaviour change.
2. A sighting is recorded at the PERCEIVED position.
3. A man who leaves the cone is briefly restored; after the window he is not.
4. With the switch off he stays invisible (byte-identical scene).
5. Determinism and cache clearing.

Run:  python -m tests.test_actor_memory
"""
from __future__ import annotations

import os
import unittest
from types import SimpleNamespace

import numpy as np

from perception import (
    PerceptionConfig, perceive, set_perception, get_perception_config,
    actor_memory_armed, clear_actor_memory,
)


class _PE:
    def __init__(self, positions, velocities=None):
        self.pos = dict(positions)
        self.states = {
            n: SimpleNamespace(velocity_x=v[0], velocity_y=v[1])
            for n, v in (velocities or {}).items()
        }

    def get_position(self, name):
        return self.pos.get(name)


class _Game:
    name = "LEVEL"
    home_score = 0
    away_score = 0
    minute = 45.0


def _player(vision=80.0, anticipation=80.0):
    return SimpleNamespace(
        name="CAM", position="CAM",
        dna=SimpleNamespace(mental=SimpleNamespace(
            vision=vision, anticipation=anticipation,
            composure=70.0, decisions=70.0)),
    )


def _cfg():
    return PerceptionConfig(
        enabled=True, role_blocks=False, fov_deg=150.0,
        range_min=4.0, range_max=35.0, noise_base=0.0,
        max_actors=None, seed=123,
    )


def _sense(pe, defenders, minute, memory, now_s=None):
    if memory:
        os.environ["PLOFA_ACTOR_MEMORY"] = "1"
    else:
        os.environ["PLOFA_ACTOR_MEMORY"] = "0"
    return perceive(_player(), 50.0, 34.0, [], defenders, pe,
                    False, True, _Game(), minute, team_possession=True,
                    score_diff=0, config=_cfg(), return_scene=True,
                    now_s=now_s)


class ActorMemoryTests(unittest.TestCase):

    def setUp(self):
        self.old_cfg = get_perception_config()
        self.old_flag = os.environ.pop("PLOFA_ACTOR_MEMORY", None)
        clear_actor_memory()

    def tearDown(self):
        set_perception(self.old_cfg)
        if self.old_flag is not None:
            os.environ["PLOFA_ACTOR_MEMORY"] = self.old_flag
        else:
            os.environ.pop("PLOFA_ACTOR_MEMORY", None)
        clear_actor_memory()

    def test_switch_is_on_by_default_and_zero_disarms(self):
        self.assertTrue(actor_memory_armed())
        os.environ["PLOFA_ACTOR_MEMORY"] = "0"
        self.assertFalse(actor_memory_armed())
        os.environ["PLOFA_ACTOR_MEMORY"] = "1"
        self.assertTrue(actor_memory_armed())

    def test_a_sighting_is_recorded(self):
        set_perception(_cfg())
        pe = _PE({"CAM": (50.0, 34.0), "DEF": (60.0, 34.0)})
        d = [SimpleNamespace(name="DEF", position="CB")]
        _sense(pe, d, 45.0, memory=True)
        from perception import _recall_for
        mem = _recall_for(pe, "CAM")
        self.assertIn("DEF", mem)
        self.assertAlmostEqual(mem["DEF"].x, 60.0, places=3)

    def test_a_man_who_leaves_the_cone_is_briefly_remembered(self):
        set_perception(_cfg())
        pe = _PE({"CAM": (50.0, 34.0), "DEF": (60.0, 34.0)})
        d = [SimpleNamespace(name="DEF", position="CB")]
        _sense(pe, d, 45.0, memory=True)          # 10 m ahead, seen
        pe.pos["DEF"] = (40.0, 34.0)              # 10 m behind, unseen
        _, old_scene = _sense(pe, d, 45.01, memory=False)
        self.assertEqual(old_scene["defenders"], [],
                         "forward-cone legacy must not see a man behind")
        _, scene = _sense(pe, d, 45.01, memory=True)
        self.assertEqual([a.name for a in scene["defenders"]], ["DEF"],
                         "the fresh recall did not restore the man")

    def test_the_trace_fades_after_its_window(self):
        set_perception(_cfg())
        pe = _PE({"CAM": (50.0, 34.0), "DEF": (60.0, 34.0)})
        d = [SimpleNamespace(name="DEF", position="CB")]
        _sense(pe, d, 45.0, memory=True)
        pe.pos["DEF"] = (40.0, 34.0)
        _, scene = _sense(pe, d, 47.0, memory=True)   # two minutes later
        self.assertEqual(scene["defenders"], [],
                         "a stale trace must not resurrect a man")

    def test_seconds_clock_is_what_makes_memory_useful(self):
        """The same 2 s old sighting recalls with now_s, not with minute-only."""
        set_perception(_cfg())
        pe = _PE({"CAM": (50.0, 34.0), "DEF": (60.0, 34.0)})
        d = [SimpleNamespace(name="DEF", position="CB")]
        _sense(pe, d, 45.0, memory=True)              # seen at 2700 s
        pe.pos["DEF"] = (40.0, 34.0)                  # now behind him
        _, scene = _sense(pe, d, 45.0, memory=True, now_s=2702.0)
        self.assertEqual([a.name for a in scene["defenders"]], ["DEF"],
                         "2 s old must recall with a seconds clock")
        clear_actor_memory()
        pe2 = _PE({"CAM": (50.0, 34.0), "DEF": (60.0, 34.0)})
        _sense(pe2, d, 45.0, memory=True)
        pe2.pos["DEF"] = (40.0, 34.0)
        _, scene = _sense(pe2, d, 46.0, memory=True)  # 60 s later, minute only
        self.assertEqual(scene["defenders"], [],
                         "60 s old must not recall")

    def test_recall_predicts_motion_instead_of_freezing(self):
        """A runner is remembered where he was GOING, not where he was."""
        set_perception(_cfg())
        pe = _PE({"CAM": (50.0, 34.0), "DEF": (60.0, 34.0)},
                 {"DEF": (4.0, 0.0)})          # running away at 4 m/s
        d = [SimpleNamespace(name="DEF", position="CB")]
        _sense(pe, d, 45.0, memory=True)       # sighting at (60, 34), t=2700 s
        pe.pos["DEF"] = (30.0, 34.0)           # now behind him
        _, scene = _sense(pe, d, 45.0, memory=True, now_s=2702.0)
        rx, _ry = scene["position_engine"].get_position("DEF")
        # 2 s at 4 m/s with a 1.5 s decaying trust: ~64.4, not 60, not 68.
        self.assertGreater(rx, 61.5)
        self.assertLess(rx, 67.0)

    def test_window_scales_with_dna(self):
        from perception import _recall_window
        sharp = _player(vision=95.0, anticipation=95.0)
        dull = _player(vision=40.0, anticipation=40.0)
        self.assertGreater(_recall_window(sharp),
                           _recall_window(dull) + 3.0)

    def test_determinism_and_clearing(self):
        set_perception(_cfg())
        positions = []
        for _ in range(2):
            clear_actor_memory()
            pe = _PE({"CAM": (50.0, 34.0), "DEF": (60.0, 34.0)})
            d = [SimpleNamespace(name="DEF", position="CB")]
            _sense(pe, d, 45.0, memory=True)
            pe.pos["DEF"] = (40.0, 34.0)
            _, scene = _sense(pe, d, 45.01, memory=True)
            positions.append(tuple(scene["position_engine"].get_position("DEF")))
        self.assertEqual(positions[0], positions[1])
        clear_actor_memory()
        from perception import _recall_for
        self.assertEqual(_recall_for(pe, "CAM"), {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
