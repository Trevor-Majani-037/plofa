"""Is a census flag bigger than sampling error? (Wilson intervals, no simulation)

WHY THIS EXISTS
---------------
`_diag_brain_baseline.py` reports argmax mixes for the teacher, the shipped v8
brain and the v9 brain on the SAME held-out steps, and the plan's census rule
then flags any family whose largest single share exceeds 40 %. The two families
where v9 genuinely amplifies the teacher are also the two smallest held-out
samples (WING 173 steps, ST 239), so before that is called "over-fitting the
majority class" it has to clear the noise floor.

This probe answers one question per family: **does the 95 % interval of the
student's largest share contain the teacher's share of the same intent?** If it
does, the flag is inside sampling error and the census cannot distinguish the
student from the teacher. If it does not, the gap is real at that sample size.

Notes on method (stated because the choice matters):
  * Wilson intervals, not Wald — shares near 0.5 with n in the low hundreds are
    exactly where the normal approximation misbehaves.
  * The comparison is an interval-versus-point check, NOT a paired test. The
    teacher and the student argmax are measured on the same steps, so a paired
    test would be sharper; the JSON does not carry per-step pairs, so this is
    the conservative reading. "Outside the interval" is therefore strong
    evidence of a real gap; "inside" is not proof of equality.
  * `steps_needed` is the held-out size at which a ±3-point half-width would be
    reached at the observed share. It converts "collect more data" from advice
    into a number.

Usage:
    .venv/Scripts/python.exe tools/diag/_diag_census_ci.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Tuple

FAMILIES = ("GK", "CB", "FB", "DM", "CM", "AM", "WING", "ST")
Z95 = 1.959963984540054


def _wilson(p: float, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    z2 = Z95 * Z95
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = (Z95 * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _steps_for(p: float, half_width: float) -> int:
    """Held-out n at which the Wilson half-width is ``half_width``."""
    if not 0.0 < p < 1.0 or half_width <= 0.0:
        return 0
    return int(math.ceil(p * (1.0 - p) / (half_width ** 2)))


def _top(mix: Dict[str, float]) -> Tuple[str, float]:
    if not mix:
        return ("", 0.0)
    k = max(mix, key=lambda x: mix[x])
    return (k, float(mix[k]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", default="brains_v9/_baseline_vs_v8.json")
    ap.add_argument("--half-width", type=float, default=0.03,
                    help="target Wilson half-width for the steps_needed column")
    a = ap.parse_args()

    with open(a.json, encoding="utf-8") as fh:
        data: Dict[str, Any] = json.load(fh)

    print(f"source {a.json}   Wilson 95 % intervals   "
          f"target half-width {a.half_width:.0%}\n")
    hdr = (f"{'family':<7}{'steps':>6}  {'student':>9} {'share':>6} "
           f"{'95 % interval':>16}  {'teacher':>6}  {'inside?':>8}  "
           f"{'v8 share':>8}  {'n for +/-3pt':>12}")
    print(hdr)
    print("-" * len(hdr))

    rows: List[Dict[str, Any]] = []
    for fam in FAMILIES:
        rec = data.get(fam)
        if not rec:
            continue
        steps = int(rec.get("steps") or 0)
        v9 = (rec.get("v9") or {}).get("mix") or {}
        v8 = (rec.get("v8") or {}).get("mix") or {}
        teacher = rec.get("teacher") or {}
        s_intent, s_share = _top(v9)
        t_share = float(teacher.get(s_intent, 0.0))
        v8_share = float(v8.get(s_intent, 0.0))
        lo, hi = _wilson(s_share, steps)
        inside = lo <= t_share <= hi
        needed = _steps_for(s_share, a.half_width)
        rows.append({"family": fam, "steps": steps, "intent": s_intent,
                     "student": s_share, "lo": lo, "hi": hi,
                     "teacher": t_share, "inside": inside,
                     "v8": v8_share, "needed": needed})
        print(f"{fam:<7}{steps:>6}  {s_intent[:9]:>9} {s_share:>6.1%} "
              f"{lo:>7.1%}-{hi:<8.1%}  {t_share:>6.1%}  "
              f"{'yes' if inside else 'NO':>8}  {v8_share:>8.1%}  "
              f"{needed:>12,}")

    print()
    real = [r for r in rows if not r["inside"]]
    noise = [r for r in rows if r["inside"]]
    print(f"gaps beyond sampling error ({len(real)}): "
          + (", ".join(f"{r['family']} {r['student']:.0%} vs {r['teacher']:.0%}"
                       for r in real) or "none"))
    print(f"gaps inside sampling error ({len(noise)}): "
          + (", ".join(f"{r['family']} {r['student']:.0%} vs {r['teacher']:.0%}"
                       for r in noise) or "none"))
    over = [r for r in rows if r["student"] > 0.40]
    print(f"\nfamilies over the plan's 40 % census line: "
          + (", ".join(f"{r['family']} {r['student']:.0%}" for r in over)
             or "none"))
    if over:
        print("of those, outside sampling error: "
              + (", ".join(r["family"] for r in over if not r["inside"])
                 or "none"))
    print("\nn for a +/-3-point half-width at the observed share "
          "(the honest size of 'collect more data'):")
    for r in sorted(rows, key=lambda x: -x["needed"])[:4]:
        print(f"   {r['family']:<5} {r['needed']:>6,} held-out steps "
              f"(has {r['steps']:,})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
