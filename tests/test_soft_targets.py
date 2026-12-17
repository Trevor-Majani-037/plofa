"""The teacher's SOFT target: the fix for the v9 intent over-shoot.

v9 was distilled against a hard argmax of the surrogate's value vector.  On
held-out states the top-1/top-2 margin is below 0.05 (scaled units) on 36-54 %
of steps, so the argmax is a coin flip there — and the student trained on
those labels over-shot the teacher's own mix (WING SHOOT 54 % vs 33 %, ST 62 %
vs 41 %, CM THROUGH_BALL 33 % vs 22 %).

These tests pin the soft target:
  * it is a distribution over the role vocabulary (rows sum to 1, no mass
    outside the vocabulary);
  * its argmax is the teacher's argmax (the ordering is unchanged);
  * temperature 0 is the OLD one-hot objective, byte-for-byte;
  * training with it produces a calibrated student (the runner-up keeps mass
    instead of collapsing to the hard label);
  * the default path is untouched.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decision_brain import PlayerIntent
from situational_brain import (
    HIDDEN_D, MEMORY_D, N_MAX, PLAN_D, ROLE_D, STATE_D, TOKEN_D,
)
from situational_distill import (
    Sequence, _vocabulary, distill_situational, intent_target_distribution,
    intent_targets,
)

LABELS = [p.value for p in PlayerIntent]


class _FakeSurrogate:
    """Values fixed per intent, independent of the state."""

    def __init__(self, values):
        self.values = dict(values)

    def expected_success(self, sensors, intent, position):
        return float(self.values.get(intent.value, 0.0))


def _state(n=4, seed=0):
    return np.random.default_rng(seed).normal(size=(n, 24))


def test_soft_distribution_is_normalised_over_the_vocabulary():
    sur = _FakeSurrogate({"SHOOT": 0.8, "CROSS": 0.7, "SAFE_PASS": 0.1})
    dist = intent_target_distribution(sur, _state(), "WING", temperature=0.1)
    vocab = {i.value for i in _vocabulary("LW")}
    assert dist.shape == (4, len(PlayerIntent))
    assert np.allclose(dist.sum(axis=1), 1.0)
    for j, name in enumerate(LABELS):
        if name not in vocab:
            assert np.all(dist[:, j] == 0.0), name


def test_soft_target_argmax_is_the_teacher_argmax():
    sur = _FakeSurrogate({"SHOOT": 0.8, "CROSS": 0.7, "SAFE_PASS": 0.1})
    state = _state(6, seed=3)
    dist = intent_target_distribution(sur, state, "WING", temperature=0.1)
    hard = intent_targets(sur, state, "WING")
    assert np.array_equal(dist.argmax(axis=1), hard)


def test_zero_temperature_is_the_hard_argmax_objective():
    sur = _FakeSurrogate({"SHOOT": 0.8, "CROSS": 0.7})
    state = _state(3)
    soft0 = intent_target_distribution(sur, state, "WING", temperature=0.0)
    hard = intent_targets(sur, state, "WING")
    expect = np.zeros_like(soft0)
    expect[np.arange(3), hard] = 1.0
    assert np.allclose(soft0, expect)


def test_soft_target_flattens_as_temperature_rises():
    sur = _FakeSurrogate({"SHOOT": 0.8, "CROSS": 0.78, "SAFE_PASS": 0.1})
    state = _state(2)

    def entropy(d):
        return float(-(d * np.log(np.clip(d, 1e-12, 1))).sum(axis=1).mean())

    cold = intent_target_distribution(sur, state, "WING", temperature=0.01)
    warm = intent_target_distribution(sur, state, "WING", temperature=0.25)
    hot = intent_target_distribution(sur, state, "WING", temperature=50.0)
    assert entropy(cold) < entropy(warm) < entropy(hot)
    # cold: essentially one-hot on the top intent
    # (T=0.01 on a 0.02 margin: exp(2)/(exp(2)+1) ~ 0.88)
    assert cold.max(axis=1).mean() > 0.85
    # warm: the near-tied runner-up keeps real mass
    assert warm[:, LABELS.index("CROSS")].mean() > 0.2
    # hot: close to uniform over the vocabulary
    vocab_n = len(_vocabulary("LW"))
    assert np.allclose(hot.max(axis=1), 1.0 / vocab_n, atol=0.01)


def _seqs(n=5, T=3, position="WING", seed=7):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append(Sequence(
            tokens=rng.normal(size=(T, N_MAX, TOKEN_D)),
            token_mask=np.ones((T, N_MAX)),
            state=rng.normal(size=(T, STATE_D)),
            role=rng.normal(size=(T, ROLE_D)),
            memory=rng.normal(size=(T, MEMORY_D)),
            plan=rng.normal(size=(T, PLAN_D)),
            intent=np.zeros(T, dtype=np.int64),
            phase=np.zeros(T, dtype=np.int64),
            position=position,
        ))
    return out


def test_soft_training_keeps_the_runner_up_alive():
    """Two nearly-tied intents: hard target collapses onto the winner, soft
    target leaves the runner-up real probability mass."""
    sur = _FakeSurrogate({"SHOOT": 0.80, "CROSS": 0.78, "SAFE_PASS": 0.0})

    hard_seqs = _seqs()
    hard_brain, hard_rep = distill_situational(
        "WING", sur, hard_seqs, epochs=40, learning_rate=0.02, seed=3)
    soft_seqs = _seqs()
    soft_brain, soft_rep = distill_situational(
        "WING", sur, soft_seqs, epochs=40, learning_rate=0.02, seed=3,
        target_temperature=0.1)

    assert hard_rep["target_temperature"] == 0.0
    assert soft_rep["target_temperature"] == pytest.approx(0.1)
    assert hard_seqs[0].target is None
    assert soft_seqs[0].target is not None

    def mean_prob(brain, name):
        j = LABELS.index(name)
        ps = []
        for s in _seqs():
            logits, _pl, _h, _c = brain.forward_sequence(
                s.tokens, s.token_mask, s.state, s.role, s.memory, s.plan,
                np.zeros(HIDDEN_D))
            z = logits - logits.max(axis=1, keepdims=True)
            e = np.exp(z)
            ps.append((e / e.sum(axis=1, keepdims=True))[:, j])
        return float(np.concatenate(ps).mean())

    # the soft student is less certain about the winner and keeps the runner-up
    assert mean_prob(soft_brain, "CROSS") > mean_prob(hard_brain, "CROSS") + 0.05
    assert mean_prob(soft_brain, "SHOOT") < mean_prob(hard_brain, "SHOOT")
    # and the winner is still the argmax
    assert mean_prob(soft_brain, "SHOOT") > mean_prob(soft_brain, "CROSS")
    assert soft_rep["loss_last"] < soft_rep["loss_first"]


def test_soft_and_hard_paths_are_both_available():
    """The hard path is the default (v9 reproducible); the soft path is opt-in."""
    sur = _FakeSurrogate({"SHOOT": 1.0, "CROSS": 0.0})
    brain, rep = distill_situational(
        "WING", sur, _seqs(3, 2), epochs=5, learning_rate=0.02, seed=3)
    assert rep["target_temperature"] == 0.0
    assert "target_temperature" in rep
