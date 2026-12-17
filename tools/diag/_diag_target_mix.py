"""What does the SURROGATE label each family with, before a distillation?

WHY THIS EXISTS
---------------
The distillation's target is not the corpus's behaviour — it is
``intent_targets(surrogate, state, position)``, i.e. the surrogate table's
argmax.  So a distilled brain can only ever learn the surrogate's labelling,
and if that labelling has collapsed to one intent, the distillation will
"successfully" reproduce the collapse and the census will flag it only after a
60-epoch run.

The v9 smoke hit exactly this shape: 2 epochs of CB gave RECYCLE 98 %, which is
either (a) undertraining or (b) the target being 98 % RECYCLE.  Those two need
completely different responses, and the smoke cannot tell them apart because it
reports the DISTILLED mix, not the TARGET mix.

This probe reports the target.  Cheap: it reads the corpus and the table, runs
no matches and trains nothing.

Usage:
    python tools/diag/_diag_target_mix.py \
        --corpus brains_trainer/corpus_v9_a.sequences.json \
        --surrogate brains_v9/surrogate_pos_v9_situational.json
"""
from __future__ import annotations

import argparse
import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from situational_distill import (          # noqa: E402
    PlayerIntent, _role_family, _vocabulary, load_sequences, intent_targets,
)
from surrogate_collect import FitnessSurrogate   # noqa: E402

#: Above this share a single intent is a collapse, not a preference: the brain
#: can no longer express a choice.  Mirrors situational_distill's census.
COLLAPSE_SHARE = 0.90


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="brains_trainer/corpus_v9_a.sequences.json")
    ap.add_argument("--surrogate",
                    default="brains_v9/surrogate_pos_v9_situational.json")
    args = ap.parse_args()

    sur = FitnessSurrogate.load(args.surrogate)
    seqs = load_sequences(args.corpus)
    print(f"corpus: {args.corpus}  ({len(seqs)} sequences)")
    print(f"surrogate: {args.surrogate}")

    by_family = collections.defaultdict(collections.Counter)
    fam_pos = {}
    for seq in seqs:
        pos = seq.position
        family = _role_family(pos) or pos
        fam_pos.setdefault(family, collections.Counter())[pos] += len(seq.state)
        if not _vocabulary(pos):
            continue
        targets = intent_targets(sur, np.asarray(seq.state), pos)
        names = [i.name for i in PlayerIntent]
        for t in targets:
            by_family[family][names[int(t)]] += 1

    print(f"\n{'family':<6} {'steps':>6}  {'intents':>7}  argmax mix")
    collapsed = []
    for family in sorted(by_family):
        mix = by_family[family]
        total = sum(mix.values())
        if not total:
            continue
        top, top_n = mix.most_common(1)[0]
        share = top_n / total
        if share >= COLLAPSE_SHARE:
            collapsed.append((family, top, share))
        parts = ", ".join(f"{k} {v / total:.0%}"
                          for k, v in mix.most_common(6))
        flag = "  <-- COLLAPSE" if share >= COLLAPSE_SHARE else ""
        print(f"{family:<6} {total:>6}  {len(mix):>7}  {parts}{flag}")

    print("\npositions per family (steps):")
    for family, counts in sorted(fam_pos.items()):
        print(f"  {family:<6} " + ", ".join(f"{p}={n}" for p, n in counts.most_common()))

    if collapsed:
        print("\nCOLLAPSED TARGETS (>= %.0f%% one intent):" % (COLLAPSE_SHARE * 100))
        for family, top, share in collapsed:
            print(f"  {family}: {top} at {share:.1%}")
        print("\nA distillation cannot beat its labels.  Fix the surrogate's "
              "labelling for these families (spread/value calibration, more "
              "samples in the competing cells) before training — do not tune "
              "epochs around a collapsed target.")
        return 1
    print("\nNo family's target collapses to one intent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
