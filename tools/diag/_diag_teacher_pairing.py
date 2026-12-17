"""How much of the teacher's label is the intent and how much is the engine?

The surrogate's per-intent value is fitted on raw pairs
``(sensors, intent, reward, event_type, position)``.  The causal join credits
a decision with the FIRST action event of its own chain by the same player —
whatever that event is.  The engine overrides the brain's verb on most
decisions, so the pair's ``event_type`` frequently does NOT match the
``intent`` that was sampled:

    THROUGH_BALL intents  ->  52 % PASS, 28 % PROGRESSIVE_PASS, 18 % CARRY,
                               0.9 % THROUGH_BALL
    SHOOT intents         ->  74 % PASS, 10 % CARRY, 4.3 % real shots
    CROSS intents         ->  82 % PASS

So ``expected_success(state, THROUGH_BALL)`` is not "the value of a through
ball" — it is "the value of whatever the engine did when the brain sampled
THROUGH_BALL", which is 81 % a pass.  Within a cell that makes the intents
nearly indistinguishable; the argmax is then decided by noise and the
distilled student over-shoots it.

This probe fits two surrogates on the same corpus — (A) all pairs, the
current teacher; (B) only intent-faithful pairs, where the event type is the
action the intent names — and reports the argmax target mix and the
top-1/top-2 margin for each, per family.  Read-only; trains no brain.

Usage:
    .venv/Scripts/python.exe tools/diag/_diag_teacher_pairing.py
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from decision_brain import PlayerIntent                                  # noqa: E402
from role_features import _role_family, canonical_position               # noqa: E402
from situational_distill import _vocabulary, _position_family            # noqa: E402
from surrogate_collect import FitnessSurrogate                           # noqa: E402

#: Which event type is the action this intent names.  A pass-like verb is
#: faithful to any pass event the engine classified from the delivery
#: (PASS / PROGRESSIVE_PASS / SWITCH_OF_PLAY); a shot only to a shot; a
#: through ball only to a THROUGH_BALL; a cross to a cross attempt/outcome;
#: a dribble to a dribble outcome; a carry to a carry.
_PASS_EVENTS = frozenset({"PASS", "PROGRESSIVE_PASS", "SWITCH_OF_PLAY"})
_SHOT_EVENTS = frozenset({"SHOT_ON_TARGET", "SHOT_OFF_TARGET", "SHOT_BLOCKED",
                          "GOAL", "HIT_WOODWORK", "PENALTY_SCORED",
                          "PENALTY_MISSED"})
COMPAT = {
    "SAFE_PASS": _PASS_EVENTS,
    "RECYCLE": _PASS_EVENTS,
    "PROGRESSIVE_PASS": _PASS_EVENTS,
    "SWITCH": _PASS_EVENTS,
    "PROTECT_POSSESSION": _PASS_EVENTS,
    "THROUGH_BALL": frozenset({"THROUGH_BALL"}),
    "SHOOT": _SHOT_EVENTS,
    "CROSS": frozenset({"CROSS_ATTEMPT", "CROSS_SUCCESS"}),
    "DRIBBLE": frozenset({"DRIBBLE_SUCCESS", "DRIBBLE_FAIL"}),
    "CARRY": frozenset({"CARRY"}),
}


def _target_stats(sur, pairs, families, labels):
    """Argmax mix + top1/top2 margin of a surrogate over the pair states."""
    out = {}
    for fam in families:
        pos = canonical_position(fam)
        vocab = _vocabulary(pos)
        if not vocab:
            continue
        idx = {p.value: i for i, p in enumerate(PlayerIntent)}
        mix = collections.Counter()
        margins = []
        for p in pairs:
            if _position_family(p["position"] or "") != fam:
                continue
            vals = [float(sur.expected_success(np.asarray(p["sensors"])[:24],
                                               it, pos)) for it in vocab]
            order = np.argsort(vals)[::-1]
            mix[vocab[int(order[0])].value] += 1
            if len(order) > 1:
                margins.append(vals[order[0]] - vals[order[1]])
        n = max(1, sum(mix.values()))
        m = np.asarray(margins) if margins else np.zeros(1)
        out[fam] = (n, mix, m)
    return out


def _print(tag, stats):
    for fam in sorted(stats):
        n, mix, m = stats[fam]
        top = "  ".join(f"{k} {100*v/n:.0f}%" for k, v in mix.most_common(5))
        print(f"  {tag} {fam:<5} n={n:<5} margin<0.05 {100*np.mean(m < 0.05):4.0f}%  "
              f"med {np.median(m):.4f}  {top}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="brains_trainer/corpus_v9_a.raw.json")
    ap.add_argument("--families", nargs="+",
                    default=["GK", "CB", "FB", "DM", "CM", "AM", "WING", "ST"])
    args = ap.parse_args()

    with open(args.raw) as fh:
        pairs = json.load(fh)["pairs"]
    labels = [p.value for p in PlayerIntent]

    print(f"corpus {args.raw}: {len(pairs)} pairs")
    print("\nintent-faithful share (event type == the action the intent names):")
    for fam in args.families:
        fp = [p for p in pairs if _position_family(p["position"] or "") == fam]
        if not fp:
            continue
        ok = sum(1 for p in fp if p["event_type"] in COMPAT.get(p["intent"], ()))
        c = collections.Counter(p["intent"] for p in fp)
        print(f"  {fam:<5} {ok}/{len(fp)} ({100*ok/len(fp):4.1f}%)  "
              + " ".join(f"{k}={v}" for k, v in c.most_common(4)))

    sur_all = FitnessSurrogate().fit(
        [(np.asarray(p["sensors"], dtype=float), PlayerIntent(p["intent"]),
          float(p["reward"]), p["event_type"], p["position"]) for p in pairs])
    matched = [p for p in pairs
               if p["event_type"] in COMPAT.get(p["intent"], ())]
    sur_match = FitnessSurrogate().fit(
        [(np.asarray(p["sensors"], dtype=float), PlayerIntent(p["intent"]),
          float(p["reward"]), p["event_type"], p["position"]) for p in matched])
    print(f"\nmatched pairs: {len(matched)}/{len(pairs)}")
    print("\n(A) CURRENT TEACHER — all pairs (intent = sampled verb, "
          "reward = whatever event followed)")
    _print("all", _target_stats(sur_all, pairs, args.families, labels))
    print("\n(B) INTENT-FAITHFUL TEACHER — only pairs whose event is the "
          "action the intent names")
    _print("match", _target_stats(sur_match, pairs, args.families, labels))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
