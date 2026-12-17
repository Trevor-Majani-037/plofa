"""Baseline probe — what does the SHIPPED brain do on the v9 held-out states?

WHY THIS EXISTS
---------------
The v9 distillation (60 epochs) finished with four census flags:

    GK: PROTECT_POSSESSION at 47%
    CB: only 4 intents
    WING: SHOOT at 54%        (LW and RW)
    ST:  SHOOT at 62-64%      (ST and CF)

The census bar is "no single intent over 40%, at least five intents". Before
that is read as a v9 defect, it has to be compared against two things that are
already true:

  * the TEACHER's own mix.  ``_diag_target_mix.py`` reported ST SHOOT 45% over
    the whole corpus.  A student that faithfully matches a teacher whose mix is
    45% SHOOT CANNOT pass a 40% census.  A census that no faithful student can
    pass is measuring the teacher, not the student.
  * the SHIPPED v8 brain's mix on the SAME held-out states.  That is the
    incumbent, and it is the only comparison that answers "is v9 more collapsed
    than what is on the pitch".

The measure is deliberately identical to ``situational_distill._mix_over``:
per-step argmax over ``PlayerIntent``, zero initial hidden state, the brain
slicing its own role block.  Nothing about the v9 brain is re-tuned here.

WHAT IS REPORTED, PER FAMILY (on the held-out split)
----------------------------------------------------
    teacher   the surrogate's argmax mix, over the family vocabulary
    v8        the shipped brain's argmax mix
    v9        the challenger's argmax mix
    agree     argmax == teacher's argmax, for each brain
    plan      plan head argmax == engine phase; v8 is the baseline the plan
              must be judged against (the plan file asks for this first)
    TV        total-variation distance between two mixes (0 = identical)

Usage:
    .venv/Scripts/python.exe tools/diag/_diag_brain_baseline.py
    .venv/Scripts/python.exe tools/diag/_diag_brain_baseline.py --json out.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import numpy as np  # noqa: E402

from decision_brain import PlayerIntent  # noqa: E402
from role_features import ROLE_FAMILY, _role_family, canonical_position  # noqa: E402
from situational_brain import HIDDEN_D, SituationalBrain  # noqa: E402
from situational_distill import (  # noqa: E402
    _mix_over, _position_family, census_flags, intent_targets, load_sequences,
    positions_for_family, split_sequences,
)

LABELS = [p.value for p in PlayerIntent]


def _stack_state(seqs) -> np.ndarray:
    return np.vstack([s.state for s in seqs]) if seqs else np.zeros((0, 24))


def _brain_mix(brain: SituationalBrain, seqs) -> Dict[str, int]:
    """Per-step argmax counts, exactly as ``_mix_over`` computes them."""
    counts: Dict[str, int] = {}
    for seq in seqs:
        logits, _pl, _h, _c = brain.forward_sequence(
            seq.tokens, seq.token_mask, seq.state, seq.role, seq.memory,
            seq.plan, np.zeros(HIDDEN_D))
        for idx in logits.argmax(axis=1):
            name = LABELS[int(idx)]
            counts[name] = counts.get(name, 0) + 1
    return counts


def _intent_agreement(brain: SituationalBrain, seqs, targets: List[np.ndarray]) -> float:
    hits = 0
    n = 0
    for seq, tgt in zip(seqs, targets):
        logits, _pl, _h, _c = brain.forward_sequence(
            seq.tokens, seq.token_mask, seq.state, seq.role, seq.memory,
            seq.plan, np.zeros(HIDDEN_D))
        hits += int((logits.argmax(axis=1) == tgt).sum())
        n += len(tgt)
    return hits / max(1, n)


def _plan_agreement(brain: SituationalBrain, seqs) -> Optional[float]:
    """How often does the plan head name the engine's own phase?

    Steps whose phase is unknown (-1) are skipped — the same mask the training
    loss uses, so the number is comparable to the loss term.
    """
    hits = 0
    n = 0
    for seq in seqs:
        _l, plan_logits, _h, _c = brain.forward_sequence(
            seq.tokens, seq.token_mask, seq.state, seq.role, seq.memory,
            seq.plan, np.zeros(HIDDEN_D))
        phase = np.asarray(seq.phase)
        mask = phase >= 0
        if not mask.any():
            continue
        hits += int((plan_logits[mask].argmax(axis=1) == phase[mask]).sum())
        n += int(mask.sum())
    return hits / n if n else None


def _share(counts: Dict[str, int]) -> Dict[str, float]:
    total = max(1, sum(counts.values()))
    return {k: v / total for k, v in sorted(counts.items())}


def _tv(a: Dict[str, float], b: Dict[str, float]) -> float:
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)


def _top(mix: Dict[str, float], n: int = 3) -> str:
    return ", ".join(f"{k} {v:.0%}"
                     for k, v in sorted(mix.items(), key=lambda kv: -kv[1])[:n])


def _fmt(x: Optional[float]) -> str:
    return "  -  " if x is None else f"{x:5.1%}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default="brains_trainer/corpus_v9_a.sequences.json")
    ap.add_argument("--surrogate",
                    default="brains_v9/surrogate_pos_v9_situational.json")
    ap.add_argument("--old", default="brains", help="incumbent brain dir (v8)")
    ap.add_argument("--new", default="brains_v9", help="challenger brain dir (v9)")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    from critic_surrogate import load_any_surrogate
    surrogate = load_any_surrogate(a.surrogate)

    print(f"corpus    {a.corpus}")
    print(f"surrogate {a.surrogate}")
    print(f"incumbent {a.old}   challenger {a.new}")
    print(f"split     seed {a.seed}, holdout {a.holdout:.0%}, BY SEQUENCE\n")

    all_seqs = load_sequences(a.corpus)
    by_fam: Dict[str, list] = {}
    for seq in all_seqs:
        by_fam.setdefault(_position_family(seq.position or ""), []).append(seq)

    header = (f"{'family':<7}{'steps':>7}  {'agree v8':>9}{'agree v9':>9}"
              f"  {'plan v8':>8}{'plan v9':>8}  {'TV v8/v9':>9}")
    print(header)
    print("-" * len(header))

    report: Dict[str, Any] = {}
    for family in ("GK", "CB", "FB", "DM", "CM", "AM", "WING", "ST"):
        seqs = by_fam.get(family) or []
        if not seqs:
            print(f"{family:<7}   (no sequences)")
            continue
        _train, held = split_sequences(seqs, seed=a.seed, holdout=a.holdout)
        held = held or seqs

        pos_name = (positions_for_family(family) or [family])[0]
        # The teacher's own argmax over the SAME held-out states.  The trainer
        # used canonical_position(family); reuse it so the vocabulary matches.
        targets = [intent_targets(surrogate, s.state, canonical_position(family))
                   for s in held]
        teacher_counts: Dict[str, int] = {}
        for tgt in targets:
            for idx in tgt:
                teacher_counts[LABELS[int(idx)]] = teacher_counts.get(
                    LABELS[int(idx)], 0) + 1

        row: Dict[str, Any] = {"steps": int(sum(len(s) for s in held)),
                               "teacher": _share(teacher_counts)}
        for tag, dirpath in (("v8", a.old), ("v9", a.new)):
            path = os.path.join(dirpath, f"{pos_name}.json")
            if not os.path.exists(path):
                row[tag] = None
                continue
            brain = SituationalBrain.load(path)
            counts = _brain_mix(brain, held)
            row[tag] = {
                "path": path,
                "input_size": int(brain.w_q.shape[0]),
                "mix": _share(counts),
                "agree": _intent_agreement(brain, held, targets),
                "plan": _plan_agreement(brain, held),
                "flags": census_flags(pos_name, _share(counts)),
            }

        v8, v9 = row.get("v8"), row.get("v9")
        tv = (_tv(v8["mix"], v9["mix"]) if v8 and v9 else None)
        print(f"{family:<7}{row['steps']:>7}  "
              f"{_fmt(v8['agree'] if v8 else None):>9}"
              f"{_fmt(v9['agree'] if v9 else None):>9}  "
              f"{_fmt(v8['plan'] if v8 else None):>8}"
              f"{_fmt(v9['plan'] if v9 else None):>8}  "
              f"{('  -  ' if tv is None else f'{tv:9.2f}')}")

        print(f"{'':7} teacher  {_top(row['teacher'])}")
        if v8:
            print(f"{'':7} v8       {_top(v8['mix'])}"
                  + (f"   FLAGS: {'; '.join(v8['flags'])}" if v8["flags"] else ""))
        if v9:
            print(f"{'':7} v9       {_top(v9['mix'])}"
                  + (f"   FLAGS: {'; '.join(v9['flags'])}" if v9["flags"] else ""))

        report[family] = {"position": pos_name, **row, "tv": tv}
        print()

    # ---- the two questions that decide how to read the census flags ------
    def _fails(entry, tag) -> bool:
        b = entry.get(tag)
        return bool(b and b["flags"])

    print("CENSUS FLAGS, SIDE BY SIDE")
    any_old = [f for f, r in report.items() if _fails(r, "v8")]
    any_new = [f for f, r in report.items() if _fails(r, "v9")]
    print(f"  incumbent v8 fails: {', '.join(any_old) or 'none'}")
    print(f"  challenger v9 fails: {', '.join(any_new) or 'none'}")
    if any_new and not any_old:
        print("  -> v9 introduced collapse where v8 had none: read the gate with "
              "suspicion.")
    elif any_new and any_old:
        print("  -> v8 already fails where v9 fails: the census is reading the "
              "TEACHER / the role's football, not a v9 regression.")
    print()
    print("REVERSE CHECK (the one the plan asks for): does the teacher's own mix "
          "pass the same census?")
    for family, row in report.items():
        t_flags = census_flags(row["position"], row["teacher"])
        if t_flags:
            print(f"  teacher {family:<5} FAILS: {'; '.join(t_flags)}")
    print("  (a teacher that fails the census makes a passing student "
          "impossible, and that is a census/teacher question, not a training one)")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
