"""Teacher fidelity — does the surrogate agree with what the engine actually did?

WHY THIS EXISTS
---------------
Distillation fits the surrogate's argmax. So the brain can only be as sensible
as the table it copies, and the census/baseline probes measure the STUDENT. This
one measures the TEACHER, against the only ground truth the project has: the
action the engine took in that state, recorded in the corpus.

Two numbers per family:

    agreement   P(teacher's argmax == the intent the engine performed)
    mix delta   teacher mix minus observed mix, per intent

The corpus was collected with an epsilon-exploration policy over
``ROLE_INTENTS``, so the observed mix is not pure football either — it is what
was EXECUTED. Agreement is therefore not an accuracy score; it is a fidelity
score. A teacher that disagrees with the engine on most touches is teaching the
brain a game the engine does not play (v9's CB/DM teacher prices THROUGH_BALL
on 29-35 % of touches, which is why this probe exists).

Usage:
    .venv/Scripts/python.exe tools/diag/_diag_teacher_fidelity.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import numpy as np  # noqa: E402

from role_features import canonical_position  # noqa: E402
from situational_distill import _position_family, _vocabulary  # noqa: E402

FAMILIES = ("GK", "CB", "FB", "DM", "CM", "AM", "WING", "ST")


def _argmax_intent(surrogate: Any, sensors: List[float], position: str) -> str:
    vocab = _vocabulary(position)
    best, best_v = None, None
    for intent in vocab:
        v = float(surrogate.expected_success(np.asarray(sensors[:24]), intent,
                                             position))
        if best_v is None or v > best_v:
            best, best_v = intent, v
    return best.value if best is not None else ""


def _priced(surrogate: Any, sensors: List[float], position: str) -> Dict[str, Any]:
    """How many of the role's actions have a REAL cell in this state?

    ``expected_success`` returns ``surrogate.prior`` when the bucket has no
    sample of that action.  A teacher that picks the first vocabulary member on
    a tie between two priors is not expressing an opinion, it is expressing the
    enumeration order — so the number of unpriced actions beside the argmax
    decides whether the target is information or noise.
    """
    keys = surrogate.bucket_keys(np.asarray(sensors[:24]))
    prior = float(getattr(surrogate, "prior", 0.0))
    n_priced = 0
    argmax_priced = False
    best, best_v = None, None
    for intent in _vocabulary(position):
        ik = intent.value
        raw = surrogate._pooled_value(keys, ik, position)
        priced = raw is not None
        n_priced += int(priced)
        v = float(surrogate.expected_success(np.asarray(sensors[:24]), intent,
                                             position))
        if best_v is None or v > best_v:
            best, best_v, argmax_priced = intent, v, priced
    return {"n_priced": n_priced, "argmax_priced": argmax_priced,
            "prior": prior}


def _share(counts: Dict[str, int]) -> Dict[str, float]:
    total = max(1, sum(counts.values()))
    return {k: v / total for k, v in sorted(counts.items())}


def _top(mix: Dict[str, float], n: int = 4) -> str:
    return ", ".join(f"{k} {v:.0%}"
                     for k, v in sorted(mix.items(), key=lambda kv: -kv[1])[:n])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="brains_trainer/corpus_v9_a.raw.json")
    ap.add_argument("--surrogate",
                    default="brains_v9/surrogate_pos_v9_situational.json")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    from critic_surrogate import load_any_surrogate
    surrogate = load_any_surrogate(a.surrogate)
    with open(a.raw, encoding="utf-8") as fh:
        pairs = json.load(fh)["pairs"]

    by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in pairs:
        fam = _position_family(row.get("position", "") or "")
        by_fam[fam].append(row)

    print(f"raw pairs {len(pairs)}   surrogate {a.surrogate}\n")
    print(f"{'family':<7}{'n':>6}  {'agree':>7}  {'majority':>8}  {'delta':>7}   "
          f"{'priced cells / role actions':<28}")
    print("-" * 72)

    out: Dict[str, Any] = {}
    for fam in FAMILIES:
        rows = by_fam.get(fam) or []
        if not rows:
            continue
        pos = canonical_position(fam)
        observed = Counter()
        teacher = Counter()
        hits = 0
        n_priced = 0
        argmax_priced = 0
        for row in rows:
            obs = str(row.get("intent") or row.get("event_type") or "")
            teach = _argmax_intent(surrogate, row["sensors"], pos)
            px = _priced(surrogate, row["sensors"], pos)
            observed[obs] += 1
            teacher[teach] += 1
            hits += int(obs == teach)
            n_priced += px["n_priced"]
            argmax_priced += int(px["argmax_priced"])
        n = len(rows)
        obs_mix, tea_mix = _share(observed), _share(teacher)
        majority = max(obs_mix.values())
        agree = hits / n
        out[fam] = {
            "n": n,
            "agreement": agree,
            "majority_class": majority,
            "observed": obs_mix,
            "teacher": tea_mix,
            "priced_per_state": round(n_priced / n, 2),
            "argmax_priced_pct": round(100.0 * argmax_priced / n, 1),
            "delta": {k: round(tea_mix.get(k, 0.0) - obs_mix.get(k, 0.0), 4)
                      for k in set(obs_mix) | set(tea_mix)},
        }
        print(f"{fam:<7}{n:>6}  {agree:>6.1%}  {majority:>7.1%}  "
              f"{agree - majority:>+6.1%}   "
              f"priced {n_priced / n:.1f}/{len(_vocabulary(pos))}  "
              f"argmax priced {100.0 * argmax_priced / n:5.1f}%")
        print(f"{'':7} observed {_top(obs_mix)}")
        print(f"{'':7} teacher  {_top(tea_mix)}")
        big = sorted(out[fam]["delta"].items(), key=lambda kv: -abs(kv[1]))[:3]
        print(f"{'':7} biggest deltas  " +
              ", ".join(f"{k} {v:+.0%}" for k, v in big if abs(v) >= 0.02))
        print()

    if out:
        worst = max(out.items(), key=lambda kv: -abs(kv[1]["agreement"]
                                                    - kv[1]["majority_class"]))
        print(f"best teacher lift over majority: {worst[0]} "
              f"({worst[1]['agreement']:.1%} vs {worst[1]['majority_class']:.1%})")
        flat = [f for f, r in out.items()
                if abs(r["agreement"] - r["majority_class"]) < 0.05]
        print(f"families where the teacher is no better than 'always do the "
              f"commonest thing': {', '.join(flat) or 'none'}")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
