"""Learning-curve probe for the per-player habit layer (``player_learning``).

Two measurements:

1. A controlled contextual bandit on REAL state vectors from the v9 corpus.
   A fixed "true" preference ``theta*`` is the environment; the player starts
   with a neutral system prior (zero logits) and learns from the reward.  The
   same task is run for several eta values (and eta = 0).  If eta is a real
   learning speed, the reward curve must rise faster for larger eta and stay
   flat for eta = 0.

2. The learning-rate trait across a real squad: ``learning_rate_for`` on each
   starter's DNA (age + attention), sorted — who learns faster, who slower.

Usage:
    .venv/Scripts/python.exe tools/diag/_diag_learning_curve.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from player_learning import (  # noqa: E402
    FEATURE_SLOTS, INTENT_COUNT, PHI_DIM, PlayerLearner, context_features,
    learning_rate_for,
)


def _softmax(v):
    v = np.asarray(v, dtype=np.float64)
    e = np.exp(v - v.max())
    return e / e.sum()


def _true_theta() -> np.ndarray:
    """A plausible football preference in the same 10 x PHI_DIM space.

    Columns follow context_features: 0 intercept, then FEATURE_SLOTS
    (12 final third, 13 own half, 16 pressure, 4 def dist, 9 space ahead,
    10 crossing zone, 11 near goal, 15 central, 8 fwd openness, 18 score,
    19 minute, 17 fatigue).
    """
    col = {slot: i + 1 for i, slot in enumerate(FEATURE_SLOTS)}
    t = np.zeros((INTENT_COUNT, PHI_DIM), dtype=np.float64)
    # PROGRESSIVE_PASS: space ahead + forward openness
    t[0, col[9]] = 1.2
    t[0, col[8]] = 0.8
    # SAFE_PASS: pressure, own half; worse in final third
    t[1, col[16]] = 1.0
    t[1, col[13]] = 0.5
    t[1, col[12]] = -0.8
    # THROUGH_BALL: final third + forward openness
    t[2, col[12]] = 1.5
    t[2, col[8]] = 1.0
    # SWITCH: central lane
    t[3, col[15]] = 0.6
    # CARRY: space ahead
    t[4, col[9]] = 0.5
    # DRIBBLE: pressure slightly
    t[5, col[16]] = 0.4
    # CROSS: crossing zone + final third
    t[6, col[10]] = 1.2
    t[6, col[12]] = 0.5
    # SHOOT: near goal + final third
    t[7, col[11]] = 2.0
    t[7, col[12]] = 1.0
    # RECYCLE: worse in final third
    t[8, col[12]] = -0.5
    # PROTECT_POSSESSION: pressure
    t[9, col[16]] = 0.8
    return t


#: The v9 corpus threat-return scale (|reward| mean ~0.008, q90 0.018).
#: The learner normalises the advantage by a running scale, so the probe
#: uses corpus-scale rewards to exercise the same path a match does.
REWARD_SCALE = 0.02


def _reward(theta, phi, a) -> float:
    return REWARD_SCALE * float(np.tanh(theta[a] @ phi))


def load_states(corpus_path: str, limit: int = 600) -> np.ndarray:
    d = json.load(open(corpus_path, encoding="utf-8"))
    rows = []
    for s in d.get("sequences", []):
        for st in s.get("steps", []):
            rows.append(st["state"])
            if len(rows) >= limit:
                return np.asarray(rows, dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def run_bandit(states: np.ndarray, eta: float, steps: int, seed: int,
               theta=None, noise: float = 0.001):
    if theta is None:
        theta = _true_theta()
    rng = np.random.default_rng(seed)
    learner = PlayerLearner(eta=eta, decay=1.0)
    phis = [context_features(s) for s in states]
    n_ctx = len(phis)
    rewards = []
    for t in range(steps):
        phi = phis[t % n_ctx]
        p = _softmax(learner.bias(phi))
        a = int(rng.choice(INTENT_COUNT, p=p))
        r = _reward(theta, phi, a) + rng.normal(0.0, noise)
        learner.update(phi, a, p, r)
        rewards.append(r)
    # greedy expected reward over the context set under the learned policy
    exp_r = 0.0
    for phi in phis:
        p = _softmax(learner.bias(phi))
        exp_r += sum(p[a] * _reward(theta, phi, a) for a in range(INTENT_COUNT))
    return np.asarray(rewards), exp_r / max(1, n_ctx)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="brains_trainer/corpus_v9_a.sequences.json")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    states = load_states(args.corpus)
    print(f"contexts: {len(states)} state vectors from {args.corpus}")
    etas = [0.0, 0.005, 0.015, 0.03, 0.06, 0.12]
    windows = [(0, 100), (400, 500), (900, 1000), (1400, 1500)]
    print("\nControlled contextual bandit — mean reward per window (reward-scale units)")
    print(f"{'eta':>7} | " + " | ".join(f"w{a}-{b}" for a, b in windows)
          + " | final greedy E[r]")
    best = 0.0
    rows = {}
    for eta in etas:
        curves = []
        finals = []
        for seed in range(args.seeds):
            r, exp_r = run_bandit(states, eta, args.steps, seed)
            curves.append(r)
            finals.append(exp_r)
        r = np.mean(curves, axis=0)
        means = [float(r[a:b].mean()) for a, b in windows]
        fin = float(np.mean(finals))
        best = max(best, fin)
        rows[eta] = (means, fin)
        print(f"{eta:7.3f} | " + " | ".join(f"{m / REWARD_SCALE:7.3f}" for m in means)
              + f" | {fin / REWARD_SCALE:7.3f}")

    # steps to reach 80 % of the best final greedy reward
    print("\nSteps to 80 % of best final greedy E[r] (mean over seeds):")
    for eta in etas:
        hits = []
        for seed in range(args.seeds):
            r, _ = run_bandit(states, eta, args.steps, seed)
            cs = np.cumsum(r) / np.arange(1, len(r) + 1)
            idx = np.where(cs >= 0.8 * best)[0]
            hits.append(int(idx[0]) if len(idx) else -1)
        print(f"  eta={eta:5.3f}: {int(np.mean(hits)) if all(h > 0 for h in hits) else 'not reached'}")

    print("\nLearning-rate trait across a squad (age + mental attention):")
    import random
    from player_dna import SquadBuilder
    from surrogate_collect import TEMPLATE_ATT
    random.seed(0)
    sq = SquadBuilder.build("Probe FC", list(TEMPLATE_ATT),
                            [("SUB1", "ST"), ("SUB2", "CM"), ("SUB3", "CB")])
    rows_t = []
    for p in sq["starters"]:
        dna = p.dna
        m = dna.mental
        rows_t.append((learning_rate_for(dna), p.name, p.position, dna.age,
                       (m.decisions + m.anticipation + m.concentration) / 3.0))
    rows_t.sort(reverse=True)
    for eta, name, pos, age, att in rows_t:
        print(f"  {name:<10} {pos:<4} age {age:>2}  attention {att:5.1f}  eta {eta:.4f}")


if __name__ == "__main__":
    main()
