"""Time ONE family's situational distillation at the shipped settings.

    python tools\\diag\\_diag_situational_distill_timing.py [family] [epochs]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from critic_surrogate import load_any_surrogate
import situational_distill as sd
from situational_distill import load_sequences, split_sequences, distill_situational

# The shipped v8 corpus carries a 9-wide role block; the module constant
# drifted to 19 after the role-block refactor.  Pin it to the corpus for
# this timing probe only (a real retrain must fix the corpus/collector).
sd.ROLE_D = 9

SUR = "brains/surrogate_pos_v8_situational.json"
CORPUS = "brains/surrogate_pos_v8_situational.sequences.json"
FAM = sys.argv[1] if len(sys.argv) > 1 else "CM"
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 80

all_seqs = load_sequences(CORPUS)
by = {}
for s in all_seqs:
    by.setdefault(s.position or "", []).append(s)
seqs = by.get(FAM, [])
print("corpus families:", {k: len(v) for k, v in sorted(by.items())})
print("family %s: %d sequences" % (FAM, len(seqs)))
if not seqs:
    raise SystemExit("no sequences for family")
train, eval_ = split_sequences(seqs, seed=123, holdout=0.2)
sur = load_any_surrogate(SUR)
t0 = time.time()
brain, rep = distill_situational(FAM, sur, train, epochs=EPOCHS, seed=123)
el = time.time() - t0
print("train=%d steps=%d epochs=%d elapsed=%.2fs agreement=%.3f" % (
    len(train), sum(len(s) for s in train), EPOCHS, el, rep["agreement"]))
