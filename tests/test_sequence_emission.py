"""The situational corpus keeps isolated touches, and records direction.

Two changes made on 2026-12-14, both measured before they were written:

1. ``_emit_sequence`` used to drop every 1-step chunk.  On the first v9
   collection that lost 76 % of WING touches (17/72 kept), 55 % of AM
   (10/22) and 47 % of ST (65/123), against 6 % of CB — the creators are
   the ones whose touches are spaced apart.  A 1-step sequence is a valid
   BPTT input: the GRU starts from zeros and the loop is ``range(T)``.

2. ``attacks_right`` is recorded on every step.  ``state[0]`` is the
   ABSOLUTE ball x / 105, so the final third is x >= 70 for a side
   attacking right and x <= 35 for a side attacking left.  Without the
   flag an audit cannot normalise the away side's rows.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import surrogate_collect as SC  # noqa: E402
from event_chain import PlayerIntent  # noqa: E402
from situational_brain import (  # noqa: E402
    MEMORY_D, N_MAX, PLAN_D, ROLE_D, STATE_D, TOKEN_D,
)


def _rec(order=0, attacks_right=True, player="LW", position="LW"):
    return SC.DecisionRecord(
        player, position, 10.0, order,
        np.zeros(24), PlayerIntent.PROGRESSIVE_PASS,
        team="Probe FC",
        tokens=np.zeros((N_MAX, TOKEN_D)), token_mask=np.ones(N_MAX),
        role=np.zeros(ROLE_D), memory=np.zeros(MEMORY_D),
        plan=np.zeros(PLAN_D), phase=1,
        attacks_right=attacks_right,
    )


class IsolatedTouchesAreKept(unittest.TestCase):
    def test_one_touch_is_a_one_step_sequence(self):
        seqs = SC.build_situational_sequences([_rec()])
        self.assertEqual(len(seqs), 1)
        self.assertEqual(len(seqs[0]["steps"]), 1)

    def test_a_gap_cut_keeps_both_sides_even_as_singletons(self):
        seqs = SC.build_situational_sequences([_rec(order=0), _rec(order=50)])
        self.assertEqual(sorted(len(s["steps"]) for s in seqs), [1, 1])

    def test_contiguous_touches_still_group_into_one_sequence(self):
        seqs = SC.build_situational_sequences(
            [_rec(order=0), _rec(order=1), _rec(order=2)])
        self.assertEqual(len(seqs), 1)
        self.assertEqual(len(seqs[0]["steps"]), 3)

    def test_attacks_right_is_recorded_per_step(self):
        seqs = SC.build_situational_sequences(
            [_rec(order=0, attacks_right=False),
             _rec(order=1, attacks_right=False)])
        self.assertTrue(all(s["attacks_right"] is False
                            for s in seqs[0]["steps"]))

    def test_attacks_right_defaults_true_for_old_records(self):
        seqs = SC.build_situational_sequences([_rec()])
        self.assertTrue(seqs[0]["steps"][0]["attacks_right"] is True)


class OneStepSequencesTrain(unittest.TestCase):
    """NON-VACUITY: the trainer must accept T = 1 and reduce the loss."""

    def test_a_corpus_of_singletons_trains(self):
        from situational_distill import Sequence, distill_situational

        rng = np.random.default_rng(7)
        seqs = []
        for _ in range(6):
            T = 1
            seqs.append(Sequence(
                tokens=rng.normal(size=(T, N_MAX, TOKEN_D)),
                token_mask=np.ones((T, N_MAX)),
                state=rng.normal(size=(T, STATE_D)),
                role=rng.normal(size=(T, ROLE_D)),
                memory=rng.normal(size=(T, MEMORY_D)),
                plan=rng.normal(size=(T, PLAN_D)),
                intent=np.zeros(T, dtype=np.int64),
                phase=np.zeros(T, dtype=np.int64),
                position="WING",
            ))

        class FakeSurrogate:
            def expected_success(self, sensors, intent, position):
                return 1.0 if intent.value == "PROGRESSIVE_PASS" else 0.0

        _brain, report = distill_situational(
            "WING", FakeSurrogate(), seqs, epochs=40, learning_rate=0.02,
            seed=3)
        self.assertLess(report["loss_last"], report["loss_first"])
        self.assertGreater(report["mix"].get("PROGRESSIVE_PASS", 0), 0.5)


if __name__ == "__main__":
    unittest.main()
