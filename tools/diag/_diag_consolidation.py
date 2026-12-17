"""Consolidation probe — is the "sleep" step worth anything?

The claim (``player_learning.PlayerLearner.consolidate``) has TWO parts, and
they are falsified separately:

  selection   "rehearse only the DECISIVE decisions" — decisive transitions
              must teach more per rehearsal than ordinary ones;
  budget      rehearsal must be worth what it costs, measured against fresh
              experience of the SAME learning-rate budget (rehearsal runs at
              ``CONSOLIDATE_ETA_SCALE`` of the live rate).

Four arms, same controlled bandit, same real v9 state vectors, same seed per
seed so the live path is identical until an arm's own rehearsal starts:

  A  no rehearsal        300 online decisions
  B  decisive rehearsal  300 online decisions + ``consolidate()`` after each
                         of the 4 block boundaries (|adv| >= CONSOLIDATE_ADV_MIN)
  C  equal eta budget    A, then ``round(n_reh * eta_scale)`` FRESH decisions
  D  random rehearsal    identical live path to B, but each night it rehearses
                         the same NUMBER of stored transitions drawn uniformly
                         instead of the decisive ones

Read it as:

  B > C   rehearsal beats fresh experience of the same learning-rate budget
          (it should NOT — rehearsal is the same step; equality is correct)
  B > D   *which* transitions are stored matters                    (selection)
  B == D  "rehearse the decisive ones" is a no-op label: any stored
          transition teaches the same amount, so the selection rule is
          decoration and the doc must stop crediting it.

TWO TRAPS THIS PROBE FELL INTO AND NOW AVOIDS, both measured:

  1. Saturation.  At eta 0.03 / decay 0.999 every arm that rehearsed ended ON
     the trust region (||theta|| = 2.000) and all four arms read 0.452 to
     three decimals.  The probe was measuring the projection, not the update.
     It now uses the production learner (decay on) and prints ||theta||.
  2. Unequal budget.  The first "equal budget" control gave C as many FRESH
     steps as B had rehearsals, ignoring that rehearsal runs at half eta —
     so C got 2x the learning rate and beat B by construction.  C is now
     eta-budget matched.

Rewards are corpus-scale (|r| ~ 0.008-0.02) on the real 24-d state vectors, so
the learner's advantage normalisation runs exactly as it does in a match.

Usage:
    .venv/Scripts/python.exe tools/diag/_diag_consolidation.py --steps 300
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from player_learning import (  # noqa: E402
    CONSOLIDATE_ADV_MIN, CONSOLIDATE_ETA_SCALE, DEFAULT_BASE_ETA, INTENT_COUNT,
    PlayerLearner, context_features,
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


def _decide(learner, phis, theta, rng, noise=0.001):
    """One environment step; returns (reward, advantage)."""
    phi = phis[int(rng.integers(len(phis)))]
    p = _softmax(learner.bias(phi))
    a = int(rng.choice(INTENT_COUNT, p=p))
    r = _reward(theta, phi, a) + rng.normal(0.0, noise)
    adv = learner.update(phi, a, p, r)
    return r, adv


def _consolidate_random(learner: PlayerLearner, rng, adv_min: float,
                        eta_scale: float) -> tuple[int, float]:
    """Rehearse the same COUNT of transitions, chosen uniformly.

    The selection arm keeps only ``|adv| >= adv_min``; this keeps the number
    and throws the criterion away, so a difference between the arms is the
    criterion and nothing else.
    """
    if not learner.recent:
        return 0, 0.0
    k = sum(1 for t in learner.recent if abs(float(t[3])) >= float(adv_min))
    buffer = list(learner.recent)
    learner.recent.clear()
    if k <= 0:
        return 0, 0.0
    idx = rng.choice(len(buffer), size=min(k, len(buffer)), replace=False)
    total_abs = 0.0
    for j in idx:
        phi, chosen, q, adv = buffer[int(j)]
        learner._apply(float(adv), int(chosen), q, phi, eta_scale=eta_scale)
        total_abs += abs(float(adv))
    learner.consolidated += len(idx)
    return len(idx), total_abs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="brains_trainer/corpus_v9_a.sequences.json")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--block", type=int, default=75)
    ap.add_argument("--eta", type=float, default=DEFAULT_BASE_ETA)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()

    states = load_states(a.corpus)
    phis = [context_features(s) for s in states]
    theta = _true_theta()
    print(f"contexts: {len(states)} from {a.corpus}  eta={a.eta}  "
          f"online steps={a.steps}  block={a.block}  seeds={a.seeds}  "
          f"rehearsal eta-scale={CONSOLIDATE_ETA_SCALE}")

    finals = {k: [] for k in ("A", "B", "C", "D")}
    learners = {k: [] for k in ("A", "B", "C", "D")}
    reh_counts = {"B": [], "D": []}
    adv_abs = {"B": [], "D": []}
    for seed in range(a.seeds):
        # A — no rehearsal
        rng = np.random.default_rng(seed)
        l_a = PlayerLearner(eta=a.eta)
        for _ in range(a.steps):
            _decide(l_a, phis, theta, rng)
        finals["A"].append(_greedy_exp_r(l_a, phis, theta))
        learners["A"].append(l_a)

        # B — decisive rehearsal between "matchdays"
        rng = np.random.default_rng(seed)
        l_b = PlayerLearner(eta=a.eta)
        n_b = 0
        sum_abs = 0.0
        for i in range(a.steps):
            if i and i % a.block == 0:
                selected = [t for t in l_b.recent
                            if abs(float(t[3])) >= CONSOLIDATE_ADV_MIN]
                sum_abs += sum(abs(float(t[3])) for t in selected)
                n_b += l_b.consolidate()
            _decide(l_b, phis, theta, rng)
        selected = [t for t in l_b.recent
                    if abs(float(t[3])) >= CONSOLIDATE_ADV_MIN]
        sum_abs += sum(abs(float(t[3])) for t in selected)
        n_b += l_b.consolidate()
        finals["B"].append(_greedy_exp_r(l_b, phis, theta))
        learners["B"].append(l_b)
        reh_counts["B"].append(n_b)
        adv_abs["B"].append(sum_abs / max(1, n_b))

        # D — same live path and same rehearsal BUDGET, random selection
        rng_d = np.random.default_rng(seed)
        l_d = PlayerLearner(eta=a.eta)
        n_d = 0
        sum_abs_d = 0.0
        for i in range(a.steps):
            if i and i % a.block == 0:
                k, sa = _consolidate_random(l_d, rng_d, CONSOLIDATE_ADV_MIN,
                                            CONSOLIDATE_ETA_SCALE)
                n_d += k
                sum_abs_d += sa
            _decide(l_d, phis, theta, rng_d)
        k, sa = _consolidate_random(l_d, rng_d, CONSOLIDATE_ADV_MIN,
                                    CONSOLIDATE_ETA_SCALE)
        n_d += k
        sum_abs_d += sa
        finals["D"].append(_greedy_exp_r(l_d, phis, theta))
        learners["D"].append(l_d)
        reh_counts["D"].append(n_d)
        adv_abs["D"].append(sum_abs_d / max(1, n_d))

        # C — A, then as many FRESH steps as B's rehearsals are WORTH in
        # learning-rate terms: rehearsal runs at CONSOLIDATE_ETA_SCALE, so
        # 228 rehearsals are ~114 full-rate decisions.  Budget-matched, or the
        # control is simply "B with twice the eta" and beats it by design
        # (measured: B 0.339 vs C 0.376 when C spent 2x).
        l_c = PlayerLearner(eta=a.eta)
        rng_c = np.random.default_rng(seed)
        extra = int(round(n_b * CONSOLIDATE_ETA_SCALE))
        for _ in range(a.steps + extra):
            _decide(l_c, phis, theta, rng_c)
        finals["C"].append(_greedy_exp_r(l_c, phis, theta))
        learners["C"].append(l_c)

    norms = {k: [float(np.linalg.norm(l.theta)) for l in learners[k]]
             for k in finals}
    label = {
        "A": "A no rehearsal",
        "B": "B decisive rehearsal",
        "C": "C +fresh steps (equal eta budget)",
        "D": "D random rehearsal (B's budget)",
    }
    print(f"\nrehearsed per run: B {np.mean(reh_counts['B']):.0f}  "
          f"D {np.mean(reh_counts['D']):.0f}  "
          f"mean |adv| rehearsed: B {np.mean(adv_abs['B']):.3f}  "
          f"D {np.mean(adv_abs['D']):.3f}")
    print(f"\n{'arm':<34} {'greedy E[r]':>12} {'|theta|':>9}")
    means = {}
    for arm in ("A", "B", "C", "D"):
        means[arm] = float(np.mean(finals[arm]) / REWARD_SCALE)
        print(f"{label[arm]:<34} {means[arm]:>12.3f} {np.mean(norms[arm]):>9.3f}")

    ceiling = learners["B"][0].max_norm
    pinned = sum(1 for n in norms["B"] if n >= ceiling - 1e-9)
    if pinned:
        print(f"\nNOTE: {pinned}/{len(norms['B'])} B runs sit ON the trust "
              f"region ({ceiling}); the comparison is then measuring the "
              f"projection, not the update.")

    def _paired(x, y):
        w = sum(1 for p, q in zip(finals[x], finals[y]) if p > q)
        return w, float(np.mean(finals[x]) - np.mean(finals[y]))

    w, d = _paired("B", "C")
    print(f"\nbudget    B vs C: {w}/{len(finals['B'])} seeds, "
          f"delta {d / REWARD_SCALE:+.3f}")
    w, d = _paired("B", "D")
    print(f"selection B vs D: {w}/{len(finals['B'])} seeds, "
          f"delta {d / REWARD_SCALE:+.3f}")
    print("\nIf the selection delta is noise-sized, 'rehearse the decisive "
          "ones' is decoration: any stored transition teaches the same amount.")


if __name__ == "__main__":
    main()
