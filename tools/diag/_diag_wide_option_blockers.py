#!/usr/bin/env python
"""Why is a high-and-wide receiver not chosen?

`w_wide_push` moved wide touches a little (wide>80 8 -> 12) but not crosses,
and at higher weights it suppressed shots. Before trying another valuation
weight, find the BINDING constraint on a high-wide option. `_build_options`
computes `value = lane * (...)` and then multiplies by the ball-centric
ellipse floor. Three suspects, in order of how often they zero/kill an option:

  1. lane == 0   -- `lane_clearance` returns 0 as soon as ANY defender is
                    within 1.2 m of the carrier->target segment. A 30-40 m
                    diagonal to a wide forward almost always crosses one.
                    This is the SAME defect the cross option fixed with a
                    delivery lane; long wide passes may still be killed by it.
  2. value == 0  -- everything multiplied to nothing.
  3. ellipse     -- the lateral taper, composed at a 0.35 floor.

This wraps `AttackingMatrix._build_options`, classifies every option whose
TARGET is high and wide (attack-frame x > 65 and y outside 24..44), and
reports how many were killed by the lane vs merely out-valued. If most are
lane-zeroed, the fix is a lofted/switch lane for long wide passes, not another
weight.

Run: .venv\\Scripts\\python.exe tools/diag/_diag_wide_option_blockers.py --seeds 123
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import attacking_matrix as AM                       # noqa: E402
from duel_audit import build_match                  # noqa: E402

C = Counter()

_ORIG_BUILD = AM.AttackingMatrix.__dict__["_build_options"].__func__


def _build(cls, carrier, teammates, defenders, x, y, position_engine,
           attacks_right, team_profile=None):
    opts = _ORIG_BUILD(carrier, teammates, defenders, x, y,
                       position_engine, attacks_right, team_profile)
    C["calls"] += 1
    hw = []
    for o in opts:
        tx, ty = position_engine.get_position(o.target.name)
        tx_att = tx if attacks_right else (105.0 - tx)
        if tx_att > 65.0 and (ty < 24.0 or ty > 44.0):
            hw.append(o)
    if hw:
        C["hw_options"] += len(hw)
        C["hw_lane0"] += sum(1 for o in hw if o.lane <= 0.0)
        C["hw_value0"] += sum(1 for o in hw if o.value <= 0.0)
        best_hw = max(hw, key=lambda o: o.value)
        C["hw_best_value_x1000"] += int(best_hw.value * 1000)
    if opts:
        best = max(opts, key=lambda o: o.value)
        tx, ty = position_engine.get_position(best.target.name)
        tx_att = tx if attacks_right else (105.0 - tx)
        if tx_att > 65.0 and (ty < 24.0 or ty > 44.0):
            C["calls_best_is_hw"] += 1
        C["best_value_x1000"] += int(best.value * 1000)
    return opts


AM.AttackingMatrix._build_options = classmethod(_build)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[123])
    args = ap.parse_args()

    os.environ.setdefault("PLOFA_CLEAR_CONC", "1")
    os.environ.setdefault("PLOFA_SECOND_BALL", "1")
    os.environ.setdefault("PLOFA_BOX_OCCUPY", "1")

    for seed in args.seeds:
        engine, _ = build_match(seed)
        engine.simulate()
        print(f"  seed {seed} done", flush=True)

    calls = max(1, C["calls"])
    hw = C["hw_options"]
    print("\n  --- across all decisions ---", flush=True)
    print(f"  option sets          {C['calls']}", flush=True)
    print(f"  high-wide options    {hw}"
          f"  ({hw/calls:.2f} per decision)", flush=True)
    print(f"  ... lane == 0        {C['hw_lane0']}"
          f"  ({100*C['hw_lane0']/max(1,hw):.1f}% of high-wide)", flush=True)
    print(f"  ... value == 0       {C['hw_value0']}"
          f"  ({100*C['hw_value0']/max(1,hw):.1f}%)", flush=True)
    print(f"  best option is high-wide  {C['calls_best_is_hw']}"
          f"  ({100*C['calls_best_is_hw']/calls:.1f}% of decisions)", flush=True)
    print(f"  mean best value (all)     {C['best_value_x1000']/calls/1000:.3f}",
          flush=True)
    if hw:
        print(f"  mean best high-wide value "
              f"{C['hw_best_value_x1000']/calls/1000:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
