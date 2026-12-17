"""Saturation probe — does a career pin the adapter, or does forgetting save it?

The bandit probe (``_diag_learning_curve.py``) reports "saturation at the
trust-region ceiling for every eta >= 0.015", but it runs with ``decay=1.0``:
forgetting switched off.  Production runs ``decay=0.999`` per update, so the
equilibrium is a balance between how fast an update grows ``theta`` and how
fast decay shrinks it.  If the ceiling arrives in ~200 decisions, then a player
who plays every week reaches it before the season is a third old, every adapter
sits on the same ball, and "who learns faster" is decoration — the trait would
only change WHO saturates FIRST.

This measures the thing that decides it, on the real v9 states, with the
learner built the way a match builds it (production defaults):

    |theta|(t) and greedy E[r](t) for t = 0..N decisions, per eta

and prints, per eta:

    steps to 90 % of the final norm        (how long learning stays alive)
    steps to the trust region              ("never" is the healthy answer)
    final |theta| / |theta|max             (headroom left at the season's end)

Run it before trusting any match-level learning-speed claim.

Usage:
    .venv/Scripts/python.exe tools/diag/_diag_learning_saturation.py --steps 1200
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from player_learning import (  # noqa: E402
    INTENT_COUNT, PlayerLearner, context_features,
)
from _diag_learning_curve import (  # noqa: E402
    REWARD_SCALE, _reward, _softmax, _true_theta, load_states,
)


def _greedy_exp_r(learner, phis, theta) -> float:
    total = 0.0
    for phi in phis:
        p = _softmax(learner.bias(phi))
        total += sum(p[a] * _reward(theta, phi, a) for a in range(INTENT_COUNT))
    return total / max(1, len(phis))


def _run(phis, theta, eta, steps, seed, snap_every=25, noise=0.001,
         decay=None):
    rng = np.random.default_rng(seed)
    learner = PlayerLearner(eta=eta) if decay is None else \
        PlayerLearner(eta=eta, decay=decay)      # production defaults
    norms, rewards = [], []
    for t in range(steps + 1):
        if t % snap_every == 0:
            norms.append(float(np.linalg.norm(learner.theta)))
            rewards.append(_greedy_exp_r(learner, phis, theta))
        if t == steps:
            break
        phi = phis[int(rng.integers(len(phis)))]
        p = _softmax(learner.bias(phi))
        a = int(rng.choice(INTENT_COUNT, p=p))
        r = _reward(theta, phi, a) + rng.normal(0.0, noise)
        learner.update(phi, a, p, r)
    return np.array(norms), np.array(rewards), learner


def _steps_to(arr, target, snap_every=25):
    hit = np.nonzero(arr >= target)[0]
    return int(hit[0] * snap_every) if len(hit) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="brains_trainer/corpus_v9_a.sequences.json")
    ap.add_argument("--states", type=int, default=600)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--etas", default="0.005,0.015,0.030,0.060")
    ap.add_argument("--decays", default="",
                    help="comma list; switches to the eta x decay grid mode")
    a = ap.parse_args()

    states = load_states(a.corpus, limit=a.states)
    phis = [context_features(s) for s in states]
    theta = _true_theta()
    etas = [float(x) for x in a.etas.split(",")]
    print(f"states {len(states)}  decisions {a.steps}  seeds {a.seeds}  "
          f"production decay / trust region / gain\n")

    if a.decays:
        decays = [float(x) for x in a.decays.split(",")]
        print(f"GRID  states {len(states)}  decisions {a.steps}  seeds {a.seeds}")
        print(f"{'eta':>6} {'decay':>6} {'|th|@200':>9} {'|th|@end':>9} "
              f"{'%ceil':>6} {'90%':>7} {'E[r]@400':>9} {'E[r]@end':>9}  "
              f"half-life")
        for eta in etas:
            for d in decays:
                curves = [_run(phis, theta, eta, a.steps, seed, decay=d)
                          for seed in range(a.seeds)]
                norms = np.mean([c[0] for c in curves], axis=0)
                rews = np.mean([c[1] for c in curves], axis=0)
                ceiling = curves[0][2].max_norm
                final = float(norms[-1])
                t90 = _steps_to(norms, 0.9 * final)

                def at(arr, t):
                    return arr[min(len(arr) - 1, t // 25)]

                half = int(round(np.log(0.5) / np.log(d))) if 0.0 < d < 1.0 \
                    else 0
                print(f"{eta:>6.3f} {d:>6.3f} {at(norms, 200):>9.3f} "
                      f"{final:>9.3f} {final / ceiling:>5.0%} "
                      f"{'-' if t90 is None else t90:>7} "
                      f"{at(rews, 400):>9.3f} {at(rews, a.steps):>9.3f}  "
                      f"{half:>5} decisions")
        print("\nA career is ~600-1200 on-ball decisions for a regular starter. "
              "'%ceil' well under 100 and '90%' late means learning keeps "
              "moving all season;\nhalf-life is how many decisions a habit "
              "takes to fade without reinforcement.")
        return

    hdr = f"{'eta':>6} " + " ".join(f"{'|th|@' + str(t):>10}"
                                    for t in (0, 100, 200, 400, 800, a.steps))
    print(hdr)
    print(f"{'':>6} " + " ".join(f"{'E[r]@' + str(t):>10}"
                                 for t in (0, 100, 200, 400, 800, a.steps)))
    for eta in etas:
        curves = [_run(phis, theta, eta, a.steps, seed) for seed in range(a.seeds)]
        norms = np.mean([c[0] for c in curves], axis=0)
        rews = np.mean([c[1] for c in curves], axis=0)

        def at(arr, t):
            i = min(len(arr) - 1, t // 25)
            return arr[i]

        marks = (0, 100, 200, 400, 800, a.steps)
        print(f"{eta:>6.3f} " + " ".join(f"{at(norms, t):>10.3f}" for t in marks))
        print(f"{'':>6} " + " ".join(f"{at(rews, t):>10.3f}" for t in marks))

        ceiling = curves[0][2].max_norm
        final = float(norms[-1])
        t90 = _steps_to(norms, 0.9 * final)
        tceil = _steps_to(norms, ceiling - 1e-9)
        print(f"{'':>6}     final |theta| {final:.3f} = {final / ceiling:.0%} of "
              f"the trust region;  90 % of final norm at "
              f"{'n/a' if t90 is None else str(t90) + ' decisions'};  "
              f"ceiling {'never reached' if tceil is None else 'reached at ' + str(tceil)}\n")

    print("Read: 'ceiling never reached' is the healthy answer — learning stays "
          "alive across a career.\nIf an eta pins |theta| inside a season "
          "(~1-2k decisions per player), that eta is a one-time rewrite and "
          "the trait is cosmetic.")


if __name__ == "__main__":
    main()
