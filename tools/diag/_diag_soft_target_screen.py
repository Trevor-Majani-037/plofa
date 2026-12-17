"""Does the SOFT teacher target reduce the v9 over-shoot? (held-out screen)

Trains one family on the train split with the hard argmax target (T=0, the v9
objective) and with the soft target at several temperatures, then reports on
the held-out split: agreement with the teacher's argmax and the intent mix.
Cheap: no matches, no gates.

Usage:
    .venv/Scripts/python.exe tools/diag/_diag_soft_target_screen.py \
        --families WING ST CM --temps 0.0 0.1 0.25 --epochs 60
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from decision_brain import PlayerIntent                          # noqa: E402
from role_features import canonical_position, _role_family       # noqa: E402
from situational_distill import (                                # noqa: E402
    _position_family, _vocabulary, distill_situational, intent_targets,
    load_sequences, split_sequences,
)
from situational_brain import HIDDEN_D                           # noqa: E402
from surrogate_collect import FitnessSurrogate                   # noqa: E402

LABELS = [p.value for p in PlayerIntent]


def _mix(brain, seqs, labels):
    counts = {}
    agree = 0
    n = 0
    for s in seqs:
        logits, _pl, _h, _c = brain.forward_sequence(
            s.tokens, s.token_mask, s.state, s.role, s.memory, s.plan,
            np.zeros(HIDDEN_D))
        for idx in logits.argmax(axis=1):
            counts[labels[int(idx)]] = counts.get(labels[int(idx)], 0) + 1
            n += 1
    total = max(1, sum(counts.values()))
    return {k: v / total for k, v in sorted(counts.items(), key=lambda kv: -kv[1])}, n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="brains_trainer/corpus_v9_a.sequences.json")
    ap.add_argument("--surrogate", default="brains_v9/surrogate_pos_v9_situational.json")
    ap.add_argument("--families", nargs="+", default=["WING", "ST", "CM"])
    ap.add_argument("--temps", nargs="+", type=float, default=[0.0, 0.1, 0.25])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--holdout", type=float, default=0.2)
    args = ap.parse_args()

    sur = FitnessSurrogate.load(args.surrogate)
    seqs = load_sequences(args.corpus)
    by_fam = {}
    for s in seqs:
        by_fam.setdefault(_position_family(s.position or ""), []).append(s)

    for fam in args.families:
        fseqs = by_fam.get(fam) or []
        if not fseqs:
            continue
        train, held = split_sequences(fseqs, seed=args.seed, holdout=args.holdout)
        held = held or fseqs
        pos = canonical_position(fam)
        # teacher argmax mix on the held-out split
        tgt = [intent_targets(sur, s.state, pos) for s in held]
        tc = {}
        for t in tgt:
            for i in t:
                tc[LABELS[int(i)]] = tc.get(LABELS[int(i)], 0) + 1
        tn = sum(tc.values())
        print(f"\n=== {fam}  train {len(train)} seqs / held {len(held)} seqs ({tn} steps)")
        print("  teacher   " + "  ".join(f"{k} {100*v/tn:.1f}%" for k, v in sorted(tc.items(), key=lambda kv: -kv[1])[:5]))
        for T in args.temps:
            brain, rep = distill_situational(
                pos, sur, list(train), epochs=args.epochs,
                learning_rate=0.01, seed=args.seed, verbose=False,
                target_temperature=T)
            mix, n = _mix(brain, held, LABELS)
            agree = 0
            for s, t in zip(held, tgt):
                logits, _pl, _h, _c = brain.forward_sequence(
                    s.tokens, s.token_mask, s.state, s.role, s.memory, s.plan,
                    np.zeros(HIDDEN_D))
                agree += int((logits.argmax(axis=1) == t).sum())
            top = "  ".join(f"{k} {100*v:.1f}%" for k, v in sorted(mix.items(), key=lambda kv: -kv[1])[:5])
            print(f"  T={T:<5} agree {agree/max(1,n):.3f}  loss {rep['loss_last']:.4f}  mix {top}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
