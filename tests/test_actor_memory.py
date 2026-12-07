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
    def __init__(self, positions):
        self.pos = dict(positions)

    def get_position(self, name):
        return self.pos.get(name)


class _Game:
    name = "LEVEL"
    home_score = 0
    away_score = 0
    minute = 45.0


def _player():
    return SimpleNamespace(
        name="CAM", position="CAM",
        dna=SimpleNamespace(mental=SimpleNamespace(
            vision=80.0, anticipation=80.0, composure=70.0, decisions=70.0)),
    )


def _cfg():
    return PerceptionConfig(
        enabled=True, role_blocks=False, fov_deg=150.0,
        range_min=4.0, range_max=35.0, noise_base=0.0,
        max_actors=None, seed=123,
    )


def _sense(pe, defenders, minute, memory):
    if memory:
        os.environ["PLOFA_ACTOR_MEMORY"] = "1"
    else:
        os.environ.pop("PLOFA_ACTOR_MEMORY", None)
    return perceive(_player(), 50.0, 34.0, [], defenders, pe,
                    False, True, _Game(), minute, team_possession=True,
                    score_diff=0, config=_cfg(), return_scene=True)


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

    def test_switch_is_off_by_default(self):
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
