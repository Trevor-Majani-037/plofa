"""End-to-end smoke of the v9 data path.  Run it AFTER a 1-2 match collection.

The point is to fail in 5 minutes, not after a 6-hour collection.  It walks the
whole chain once, on the smallest corpus that can support it:

    corpus -> structural audit -> surrogate fit -> distill one family -> reload

What it proves, in order:

  1. the FRESH corpus loads (role width 19, not the v8 9 or the 10/24 13)
  2. the plan INPUT is the runtime ``TeamPlan``, not a one-hot at 1.0
  3. state slots 2-3 are goal geometry, not a copy of slots 0-1
  4. a surrogate fits on the raw pairs from the same collection
  5. one family distils, writes a 57-d brain, and the file RELOADS as
     ``v6_situational`` with the width the loader now refuses to silently slice

Every check is delegated to ``audit_corpus_v9`` so there is exactly one
definition of each rule.

NOT A GATE.  A gate is a real match with the new brain on the pitch; this only
says the plumbing is not broken.

Usage:
    python tools/ops/smoke_v9.py --corpus brains_trainer/smoke_v9.sequences.json \
        --raw brains_trainer/smoke_v9.raw.json --out brains_v9_smoke
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_corpus_v9 import audit  # noqa: E402
from situational_brain import SituationalBrain  # noqa: E402
from situational_distill import distill_all, load_sequences  # noqa: E402
from surrogate_collect import FitnessSurrogate, load_raw_corpus  # noqa: E402

#: family -> a position file name the registration expects.
CANON = {"GK": "GK", "CB": "CB", "FB": "LB", "DM": "CDM", "CM": "CM",
         "AM": "CAM", "WING": "LW", "ST": "ST"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--corpus", required=True)
    p.add_argument("--raw", required=True)
    p.add_argument("--out", default="brains_v9_smoke")
    p.add_argument("--epochs", type=int, default=2)
    A = p.parse_args()

    print("== 1. structural audit ==")
    a = audit(A.corpus, A.raw, "smoke")
    print(a.render())
    if a.failed:
        print("\nSMOKE FAILS: the corpus is structurally wrong; fix the data "
              "path before collecting again.")
        return 1

    seqs = load_sequences(A.corpus)
    steps = sum(len(s) for s in seqs)
    print(f"\n{len(seqs)} sequences, {steps} steps")

    fam = collections.Counter()
    for s in seqs:
        fam[s.position or "?"] += len(s)
    if not fam:
        print("SMOKE FAILS: no sequences at all.")
        return 1
    print("family steps:", dict(fam.most_common()))

    print("\n== 2. surrogate ==")
    raw = load_raw_corpus(A.raw)
    print("raw pairs:", len(raw))
    if not raw:
        print("SMOKE FAILS: the raw corpus is empty; the surrogate has nothing "
              "to fit, so the intent targets would be the prior.")
        return 1
    sur = FitnessSurrogate().fit(raw)
    sur_path = os.path.join(A.out, "surrogate_smoke.json")
    os.makedirs(A.out, exist_ok=True)
    sur.save(sur_path)
    print("surrogate fitted and saved:", sur_path)

    print("\n== 3. distill the largest family ==")
    fam_name, n = fam.most_common(1)[0]
    pos = CANON[fam_name]
    print(f"family {fam_name} -> position file {pos}.json ({n} steps, "
          f"epochs={A.epochs})")
    report = distill_all([pos], A.corpus, sur, A.out, epochs=A.epochs,
                         verbose=True)
    if pos not in report["reports"]:
        print(f"SMOKE FAILS: no brain was written for {pos}.")
        return 1

    print("\n== 4. reload ==")
    path = os.path.join(A.out, f"{pos}.json")
    brain = SituationalBrain.load(path)
    meta = json.load(open(path, encoding="utf-8"))["meta"]
    print("reloaded", path, "w_q", brain.w_q.shape,
          "schema", meta.get("sensor_schema"),
          "input_size", meta.get("input_size"))
    if brain.w_q.shape[0] != 57:
        print("SMOKE FAILS: the brain is not 57-d.")
        return 1
    if meta.get("sensor_schema") != "v6_situational":
        print("SMOKE FAILS: the brain does not declare v6_situational.")
        return 1

    print("\nSMOKE PASSES: corpus -> surrogate -> 57-d brain -> reload")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
