"""What does the TEACHER's value vector look like on held-out states?

WHY THIS EXISTS
---------------
The v9 distillation trains the brain on ``intent_targets`` = the argmax of
``FitnessSurrogate.expected_success`` over the role vocabulary — a ONE-HOT
label.  The v9 census then found the student over-shooting the teacher's own
argmax mix: WING SHOOT 54 % vs a 33 % teacher, ST 62 % vs 41 %, CM
THROUGH_BALL 33 % vs 22 %.  Three explanations compete:

  A. the teacher itself is over-confident (its top-1 is a noise pick), so a
     faithful student inherits an over-peaked policy;
  B. the hard argmax target throws away the teacher's uncertainty, so the
     student is pushed to a one-hot and its argmax concentrates on the
     easy-to-separate class;
  C. the student is under-fitted / over-fitted and needs more data.

This probe measures A and the raw material for B: on the held-out states, the
teacher's value vector (in the units ``expected_success`` returns — already
divided by the position scale), the top-1/top-2 margin, the fraction of steps
whose margin is tiny, and what a softmax over the values would put its mass on
at several temperatures.  It trains nothing and runs no matches.

Usage:
    .venv/Scripts/python.exe tools/diag/_diag_teacher_values.py
"""
from __future__ import annotations

import argparse
import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from decision_brain import PlayerIntent                      # noqa: E402
from role_features import canonical_position, _role_family   # noqa: E402
from situational_distill import (                            # noqa: E402
    _vocabulary, _position_family, load_sequences, split_sequences,
)
from surrogate_collect import FitnessSurrogate               # noqa: E402

LABELS = [p.value for p in PlayerIntent]
IDX = {p.value: i for i, p in enumerate(PlayerIntent)}
TEMPERATURES = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)


def _values(sur, state: np.ndarray, position: str, vocab) -> np.ndarray:
    """(n, V) teacher value matrix, full 10-wide with -inf outside vocab."""
    v = np.full((len(state), len(PlayerIntent)), -1e9, dtype=np.float64)
    for i, row in enumerate(state):
        for intent in vocab:
            v[i, IDX[intent.value]] = float(
                sur.expected_success(row[:24], intent, position))
    return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="brains_trainer/corpus_v9_a.sequences.json")
    ap.add_argument("--surrogate", default="brains_v9/surrogate_pos_v9_situational.json")
    ap.add_argument("--raw", default="brains_trainer/corpus_v9_a.raw.json")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--holdout", type=float, default=0.2)
    args = ap.parse_args()

    sur = FitnessSurrogate.load(args.surrogate)
    seqs = load_sequences(args.corpus)

    by_fam: dict = collections.defaultdict(list)
    for s in seqs:
        by_fam[_position_family(s.position or "")].append(s)

    print(f"corpus    {args.corpus}")
    print(f"surrogate {args.surrogate}")
    print(f"split     seed {args.seed}, holdout {args.holdout:.0%}, BY SEQUENCE\n")
    print("scales (expected_success divides the table by these):")
    print("  " + "  ".join(f"{k}={v:.4f}" for k, v in sorted(sur.scales.items())))

    # Engine's own action mix per family, from the raw pairs.
    raw = collections.defaultdict(collections.Counter)
    try:
        import json
        pairs = json.load(open(args.raw))["pairs"]
        for p in pairs:
            fam = _role_family(p.get("position", "")) or p.get("position", "")
            raw[fam][p.get("intent", "?")] += 1
    except Exception as exc:                       # noqa: BLE001
        print(f"(raw mix unavailable: {exc})")

    for family in ("GK", "CB", "FB", "DM", "CM", "AM", "WING", "ST"):
        fseqs = by_fam.get(family) or []
        if not fseqs:
            continue
        _train, held = split_sequences(fseqs, seed=args.seed, holdout=args.holdout)
        held = held or fseqs
        pos = canonical_position(family)
        vocab = _vocabulary(pos)
        state = np.vstack([s.state for s in held])
        V = _values(sur, state, pos, vocab)
        valid = V > -1e8
        vv = np.where(valid, V, -1e9)
        order = np.argsort(-vv, axis=1)
        top1 = vv[np.arange(len(vv)), order[:, 0]]
        top2 = vv[np.arange(len(vv)), order[:, 1]]
        margin = top1 - top2
        n = len(state)

        # argmax mix (the teacher's current hard target)
        arg = order[:, 0]
        mix = collections.Counter(LABELS[int(i)] for i in arg)
        mix_s = " ".join(f"{k} {100*v/n:.1f}%" for k, v in mix.most_common(5))

        print(f"\n=== {family}  held-out steps {n}  pos {pos}  vocab {len(vocab)}")
        print(f"  argmax mix   {mix_s}")
        print(f"  top1 value   mean {top1.mean():+.4f}  sd {top1.std():.4f}"
              f"   top2 mean {top2.mean():+.4f}")
        print(f"  margin       mean {margin.mean():.4f}  median {np.median(margin):.4f}"
              f"  q10 {np.quantile(margin,0.1):.4f}  q90 {np.quantile(margin,0.9):.4f}")
        print(f"  margin <0.05 {100*np.mean(margin<0.05):5.1f}%   "
              f"<0.10 {100*np.mean(margin<0.10):5.1f}%   "
              f"<0.25 {100*np.mean(margin<0.25):5.1f}%")
        # value spread across the vocab per state (how far apart the options are)
        spread = (vv.max(axis=1) - vv.min(axis=1))
        print(f"  value range  mean {spread.mean():.4f}  median {np.median(spread):.4f}")

        # softmax at several temperatures -> expected argmax mix + entropy
        for T in TEMPERATURES:
            z = np.where(valid, V / T, -1e9)
            z = z - z.max(axis=1, keepdims=True)
            p = np.exp(z)
            p = p / p.sum(axis=1, keepdims=True)
            ent = -(np.where(p > 0, p * np.log(np.clip(p, 1e-12, 1)), 0)).sum(axis=1)
            soft_arg = p.argmax(axis=1)
            smix = collections.Counter(LABELS[int(i)] for i in soft_arg)
            top_share = float(np.mean(p.max(axis=1)))
            print(f"  T={T:<5} mean max prob {top_share:.3f}  mean entropy {ent.mean():.2f}"
                  f"  argmax top: " +
                  " ".join(f"{k} {100*v/n:.0f}%" for k, v in smix.most_common(3)))

        if family in raw:
            rc = raw[family]
            tot = sum(rc.values())
            print("  engine mix   " + " ".join(
                f"{k} {100*v/tot:.1f}%" for k, v in rc.most_common(5)))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
