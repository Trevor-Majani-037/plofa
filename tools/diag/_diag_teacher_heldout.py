"""Does the surrogate's value table PREDICT, or is its argmax noise?

WHY THIS EXISTS
---------------
The v9 distillation copies the surrogate's argmax. ``_diag_teacher_fidelity.py``
then measured that argmax against the action the engine actually took and found
it agrees on 7.5-20.3 % of touches — LESS often than "always do the commonest
action" (by 13-40 points). That looks damning, but it is not conclusive: a
critic is not an imitator, and disagreeing with the engine is the entire point
of criticising it.

The question that decides it is the one the corpora can answer: **does the
value the table assigns to an action predict the reward that action earns?**
This probe answers it out of sample, with no simulation:

1. split the raw pairs 50/50 by row (seeded),
2. fit a surrogate on half A with the production fitter,
3. on half B, group pairs by (position, bucket),
4. within each group, compare the realised reward of the table's ARGMAX action
   with the realised reward of the rest of that group's actions,
5. and report the correlation between the table's value and the realised
   reward for the action taken.

Step 4 is the one that matters: same situation, real data, teacher's pick
versus the alternatives. If it is not positive, the distillation target is not
a teacher — it is a coin with an agenda, and the census numbers are reporting
the coin.

CAVEAT (stated, not hidden): the split is by ROW, not by possession or match,
because the raw corpus does not carry a sequence id. Touches inside a
possession are correlated, so the held-out half is not perfectly independent.
It is still a genuine test of the SHRINKAGE and of the bucket resolution: cells
in half A are built from different observations than the outcomes they are
scored against.

Usage:
    .venv/Scripts/python.exe tools/diag/_diag_teacher_heldout.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import numpy as np  # noqa: E402

from role_features import canonical_position  # noqa: E402
from situational_distill import _position_family, _vocabulary  # noqa: E402
from surrogate_collect import FitnessSurrogate  # noqa: E402

FAMILIES = ("GK", "CB", "FB", "DM", "CM", "AM", "WING", "ST")


def _spearman(a: List[float], b: List[float]) -> float:
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(np.asarray(a, dtype=float)))
    rb = np.argsort(np.argsort(np.asarray(b, dtype=float)))
    sd = float(np.std(ra)) * float(np.std(rb))
    if sd == 0.0:
        return float("nan")
    return float(np.mean((ra - ra.mean()) * (rb - rb.mean())) / sd)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="brains_trainer/corpus_v9_a.raw.json")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    with open(a.raw, encoding="utf-8") as fh:
        pairs = json.load(fh)["pairs"]
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(pairs))
    half = len(pairs) // 2
    idx_a = order[:half]
    idx_b = order[half:]

    def _tuples(idx) -> List[Tuple[Any, ...]]:
        out = []
        for i in idx:
            p = pairs[int(i)]
            out.append((np.asarray(p["sensors"], dtype=float),
                        str(p["intent"]), float(p["reward"]),
                        str(p.get("event_type", "")), str(p.get("position", ""))))
        return out

    train = _tuples(idx_a)
    held = _tuples(idx_b)
    surrogate = FitnessSurrogate().fit(train)
    print(f"raw pairs {len(pairs)}  fit on {len(train)}  held out {len(held)}\n")

    # ---- 1. calibration: does the value of the TAKEN action track its reward?
    print("1. value vs realised reward, on the action actually taken (held-out)")
    for fam in FAMILIES:
        vals, rews = [], []
        for sensors, intent, reward, _et, position in held:
            if _position_family(position or "") != fam:
                continue
            pos = canonical_position(fam)
            vals.append(float(surrogate.expected_success(sensors[:24], intent,
                                                         pos)))
            rews.append(reward)
        if len(vals) < 30:
            continue
        rho = _spearman(vals, rews)
        print(f"   {fam:<5} n={len(vals):>5}  spearman {rho:+.3f}")

    # ---- 2. same situation: the teacher's pick versus the alternatives -----
    print("\n2. within one situation, does the table's argmax action earn more?")
    print(f"{'family':<7}{'groups':>8}{'pairs':>7}  {'teacher - rest':>15}"
          f"  {'groups better':>14}")
    print("-" * 56)

    out: Dict[str, Any] = {}
    for fam in FAMILIES:
        pos = canonical_position(fam)
        vocab = [i.value for i in _vocabulary(pos)]
        groups: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
        for sensors, intent, reward, _et, position in held:
            if _position_family(position or "") != fam:
                continue
            for key in surrogate.bucket_keys(sensors[:24]):
                groups[key].append((intent, reward))

        diffs: List[Tuple[float, int]] = []
        for key, rows in groups.items():
            intents = {i for i, _ in rows}
            if len(intents) < 2 or len(rows) < 4:
                continue
            # the teacher's pick in this bucket, from the HALF-A table
            best, best_v = None, None
            for ik in vocab:
                v = surrogate._pooled_value((key,), ik, pos)
                if v is None:
                    continue
                if best_v is None or v > best_v:
                    best, best_v = ik, v
            if best is None:
                continue
            picked = [r for i, r in rows if i == best]
            rest = [r for i, r in rows if i != best]
            if not picked or not rest:
                continue
            diffs.append((float(np.mean(picked) - np.mean(rest)), len(rows)))

        if not diffs:
            print(f"{fam:<7}   (no comparable buckets)")
            continue
        w = sum(n for _, n in diffs)
        weighted = sum(d * n for d, n in diffs) / w
        better = sum(1 for d, _ in diffs if d > 0) / len(diffs)
        out[fam] = {"groups": len(diffs), "pairs": w,
                    "teacher_minus_rest": weighted, "groups_better": better}
        print(f"{fam:<7}{len(diffs):>8}{w:>7}  {weighted:>+15.4f}"
              f"  {better:>13.1%}")

    if out:
        all_w = sum(v["pairs"] for v in out.values())
        overall = sum(v["teacher_minus_rest"] * v["pairs"] for v in out.values()) / all_w
        print(f"\nweighted overall: {overall:+.4f}")
        if overall > 0:
            print("VERDICT: the table's argmax earns MORE than the alternatives in "
                  "the same situation.\n  The teacher is a critic, not an "
                  "imitator: disagreeing with the engine is the job.")
        else:
            print("VERDICT: the table's argmax does NOT out-earn the alternatives. "
                  "The distillation target\n  is then not a preference but noise, "
                  "and no amount of BPTT will fix that.")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
