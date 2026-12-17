"""The teacher's evidence rules — the fix for the v9 over-shoot.

Two defects were measured in the v9 distillation target (2026-12-16):

1. NO-EVIDENCE PRIOR.  ``expected_success`` returns ``prior`` (0.0) for an
   intent the surrogate has never seen in the situation.  0.0 is not neutral
   next to a negative observed value: DRIBBLE is never observed for CB / FB /
   AM / GK / CM / ST, and the teacher's argmax was that unobserved action on
   21.6 % of CB states and 23.9 % of AM states.  The distilled student
   reproduced it (CB DRIBBLE 20 %, FB 24 %, AM 29 %).

2. OVERRIDDEN VERB.  The causal join credits a decision with the first action
   event of its own chain whatever it is; the engine overrides the brain's
   verb on most decisions.  A THROUGH_BALL intent became PASS 52 % of the
   time and an actual THROUGH_BALL 0.9 % of the time, so
   ``expected_success(state, THROUGH_BALL)`` was the reward of the pass the
   engine played anyway — TB became the teacher's argmax for CB / DM / CM
   and the student followed it into 27 % TB intents and 13.7 through balls a
   match (v8: 1.7).

These tests pin the two rules:
  * an unobserved intent takes the situation's mean (not 0.0) and cannot win;
  * a THROUGH_BALL pair is evidence about THROUGH_BALL only when the event
    is a THROUGH_BALL; other intents keep their pairs;
  * the old behaviour is still reachable (faithful_only=()).
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decision_brain import PlayerIntent
from situational_distill import (
    _teacher_values, _vocabulary, intent_target_distribution, intent_targets,
)
from surrogate_collect import FitnessSurrogate, FAITHFUL_ONLY_INTENTS


class _LadderSurrogate:
    """A surrogate that has evidence for only some intents."""

    def __init__(self, values, observed):
        self.values = dict(values)
        self.observed = set(observed)

    def bucket_keys(self, sensors):
        return ("k",)

    def _pooled_value(self, keys, ik, pos):
        return self.values.get(ik, 0.0) if ik in self.observed else None

    def expected_success(self, sensors, intent, position):
        return float(self.values.get(intent.value, 0.0))


def test_unobserved_intent_takes_the_situation_mean_not_zero():
    """A never-seen intent must not outrank negative observed values."""
    sur = _LadderSurrogate(
        {"SHOOT": -0.2, "CROSS": -0.3, "DRIBBLE": 0.0},
        observed={"SHOOT", "CROSS"})
    vocab = _vocabulary("WING")
    row = np.zeros(24)
    vals = _teacher_values(sur, row, "WING", vocab)
    shoot = [i.value for i in vocab].index("SHOOT")
    cross = [i.value for i in vocab].index("CROSS")
    drib = [i.value for i in vocab].index("DRIBBLE")
    # observed values are untouched
    assert vals[shoot] == -0.2 and vals[cross] == -0.3
    # every unobserved intent gets the observed mean (-0.25), not 0.0
    assert np.isclose(vals[drib], -0.25)
    assert np.all(vals <= -0.2 + 1e-12)


def test_unobserved_intent_cannot_win_the_argmax():
    sur = _LadderSurrogate(
        {"SHOOT": -0.2, "CROSS": -0.3, "DRIBBLE": 0.0},
        observed={"SHOOT", "CROSS"})
    state = np.zeros((1, 24))
    hard = intent_targets(sur, state, "WING")
    assert hard[0] == [p.value for p in PlayerIntent].index("SHOOT")
    dist = intent_target_distribution(sur, state, "WING", temperature=0.1)
    # the unobserved DRIBBLE keeps only its (mean) share, not a dominant one
    drib = [p.value for p in PlayerIntent].index("DRIBBLE")
    shoot = [p.value for p in PlayerIntent].index("SHOOT")
    assert dist[0, shoot] > dist[0, drib]


def test_all_unobserved_is_a_tie_not_a_win():
    sur = _LadderSurrogate({}, observed=set())
    vocab = _vocabulary("CB")
    vals = _teacher_values(sur, np.zeros(24), "CB", vocab)
    assert np.allclose(vals, 0.0)


def test_stub_without_ladder_is_trusted():
    class _Stub:
        def expected_success(self, sensors, intent, position):
            return {"SHOOT": 0.8, "CROSS": 0.7}.get(intent.value, 0.0)

    vocab = _vocabulary("WING")
    vals = _teacher_values(_Stub(), np.zeros(24), "WING", vocab)
    shoot = [i.value for i in vocab].index("SHOOT")
    assert vals[shoot] == 0.8


def _pair(intent, event_type, reward=0.0, pos="CB", x=0.0):
    return (np.array([x] * 24, dtype=float), PlayerIntent(intent), float(reward),
            event_type, pos)


def _count(sur, intent_name):
    total = 0
    for store in (sur.counts, sur.family_counts):
        for pos in store.values():
            for key in pos.values():
                total += key.get(intent_name, 0)
    return total


def test_through_ball_pairs_are_only_evidence_when_the_event_is_a_through_ball():
    data = [
        _pair("THROUGH_BALL", "PASS", 0.5),
        _pair("THROUGH_BALL", "PROGRESSIVE_PASS", 0.4),
        _pair("THROUGH_BALL", "THROUGH_BALL", -0.01),
        _pair("SAFE_PASS", "PASS", 0.1),
        _pair("SAFE_PASS", "CARRY", 0.0),
    ]
    sur = FitnessSurrogate().fit(data)
    per_pair = len(set(sur.bucket_keys(np.zeros(24)))) * 3  # CB, global, family
    # the TB cell holds only the faithful event
    assert _count(sur, "THROUGH_BALL") == per_pair
    # a pass intent keeps both of its pairs (PASS and the CARRY override)
    assert _count(sur, "SAFE_PASS") == 2 * per_pair
    assert "THROUGH_BALL" in FAITHFUL_ONLY_INTENTS


def test_faithful_filter_can_be_disabled():
    data = [
        _pair("THROUGH_BALL", "PASS", 0.5),
        _pair("THROUGH_BALL", "THROUGH_BALL", -0.01),
    ]
    sur = FitnessSurrogate().fit(data, faithful_only=frozenset())
    per_pair = len(set(sur.bucket_keys(np.zeros(24)))) * 3
    assert _count(sur, "THROUGH_BALL") == 2 * per_pair
