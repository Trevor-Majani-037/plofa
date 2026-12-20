#!/usr/bin/env python
"""Where does a FORWARD option lose?  Lane, freedom, or progress.

Step 1 of the possession-ladder follow-up (docs/POSSESSION_LADDER_2026-12-17.md
section 7): the ladder moved the shape, but the ball still finds men at ~halfway.
Before touching a weight, decompose the price of the best forward option on
every in-possession touch.

`_build_options` already computes, per candidate: lane, progress, freedom,
depth and the final value.  This wraps it and, per option set:

  * finds the best option overall and the best FORWARD option (target at
    least 2 m ahead of the carrier in the attacking frame), split into a
    NEAR band (2-15 m, inside the close network) and a FAR band (> 15 m,
    the runner the ladder exists to create),
  * records how often such an option exists at all,
  * splits its value into the core terms (w_progress*progress,
    w_freedom*freedom, w_depth*depth) so the dominant term is visible,
  * records the lane counterfactual `value/lane - value`: the value it
    would carry with a clear lane.  If that closes most of the gap to the
    best option, the binding constraint is GEOMETRY, not the weights.

Decision rule, written before running: if far-forward options mostly carry
lane > 0 and still lose on the freedom term, step 2 is the weight A/B.  If
they mostly carry lane == 0 (or do not exist at all), the next change is
geometric (support / delivery), not a re-weight.

Run: .venv\\Scripts\\python.exe tools/diag/_diag_value_decomp.py --seeds 123
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import attacking_matrix as AM                       # noqa: E402
from duel_audit import build_match                  # noqa: E402

_ORIG_BUILD = AM.AttackingMatrix.__dict__["_build_options"].__func__

FWD_MIN_M = 2.0
NEAR_MAX_M = 15.0        # CLOSE_NETWORK_M
W = AM.MATRIX_WEIGHTS

_EMPTY = lambda: {
    "n": 0, "have": 0, "best_is_fwd": 0,
    "lane0": 0, "all_lane0": 0,
    "lanegain_x1000": 0, "gap_x1000": 0, "gap_after_lane_x1000": 0,
    "core_p_x1000": 0, "core_f_x1000": 0, "core_d_x1000": 0,
    "rank_x10": 0,
}
REC: dict = defaultdict(_EMPTY)
#: Rule-8 forward-override counterfactuals: would the bounded override fire if
#: its lane test read the GROUND lane (shipped) or the DELIVERY lane?
R8: dict = defaultdict(int)


def _acc(key: str, subset: list, best, opts: list) -> None:
    r = REC[key]
    r["n"] += 1
    if not subset:
        return
    r["have"] += 1
    ordered = sorted(opts, key=lambda o: o.value, reverse=True)
    rank_of = {id(o): i + 1 for i, o in enumerate(ordered)}
    bf = max(subset, key=lambda o: o.value)
    r["rank_x10"] += int(rank_of[id(bf)] * 10)
    if bf.lane <= 0.0:
        r["lane0"] += 1
    if all(o.lane <= 0.0 for o in subset):
        r["all_lane0"] += 1
    r["core_p_x1000"] += int(W["w_progress"] * bf.progress * 1000)
    r["core_f_x1000"] += int(W["w_freedom"] * bf.freedom * 1000)
    r["core_d_x1000"] += int(W["w_depth"] * bf.depth * 1000)
    r["gap_x1000"] += int((best.value - bf.value) * 1000)
    if bf.lane > 0.0:
        v_lane1 = bf.value / bf.lane
        r["lanegain_x1000"] += int((v_lane1 - bf.value) * 1000)
        r["gap_after_lane_x1000"] += int((best.value - v_lane1) * 1000)
    if bf.value >= best.value - 1e-9:
        r["best_is_fwd"] += 1


def _build(cls, carrier, teammates, defenders, x, y, position_engine,
           attacks_right, team_profile=None):
    opts = _ORIG_BUILD(carrier, teammates, defenders, x, y,
                       position_engine, attacks_right, team_profile)
    if not opts or position_engine is None:
        return opts
    st = position_engine.states.get(carrier.name)
    role = getattr(st, "position", "?") if st is not None else "?"
    car_ax = x if attacks_right else 105.0 - x
    best = max(opts, key=lambda o: o.value)

    fwd, near, far = [], [], []
    for o in opts:
        tx, _ty = position_engine.get_position(o.target.name)
        tx_att = tx if attacks_right else 105.0 - tx
        lead = tx_att - car_ax
        if lead > FWD_MIN_M:
            fwd.append(o)
            (near if lead <= NEAR_MAX_M else far).append(o)

    _acc(f"{role}", fwd, best, opts)
    _acc(f"{role}|near", near, best, opts)
    _acc(f"{role}|far", far, best, opts)
    _acc("ALL", fwd, best, opts)
    _acc("ALL|near", near, best, opts)
    _acc("ALL|far", far, best, opts)

    # Rule-8 forward-override counterfactual (see the FORWARD_OVERRIDE_* block
    # in attacking_matrix): an upper bound, since earlier rules may pre-empt
    # rule 8 on some touches.
    close = [o for o in opts if o.zone == "close"]
    far_fwd = [o for o in fwd if o.zone == "far"]
    if close and far_fwd:
        bc = max(close, key=lambda o: o.value)
        bf = max(far_fwd, key=lambda o: o.value)
        R8["both"] += 1
        dl = AM._delivery_lane(x, y, defenders, position_engine)
        lane_g = bf.lane >= AM.FORWARD_OVERRIDE_LANE
        lane_d = max(bf.lane, dl) >= AM.FORWARD_OVERRIDE_LANE
        prog = bf.progress - bc.progress >= AM.FORWARD_OVERRIDE_PROGRESS
        val = bf.value >= bc.value * AM.FORWARD_OVERRIDE_MARGIN
        R8["lane_ground"] += int(lane_g)
        R8["lane_delivery"] += int(lane_d)
        R8["progress"] += int(prog)
        R8["value"] += int(val)
        R8["fire_ground"] += int(lane_g and prog and val)
        R8["fire_delivery"] += int(lane_d and prog and val)
        if not (lane_g and prog and val) and (lane_d and prog and val):
            R8["saved_by_delivery"] += 1
        if lane_g and prog and bc.value > 0.0:
            ratio = bf.value / bc.value
            for th in (0.5, 0.7, 0.85, 1.0):
                R8[f"ratio_ge_{th}"] += int(ratio >= th)
    return opts


AM.AttackingMatrix._build_options = classmethod(_build)


def _pct(a, b):
    return 100.0 * a / b if b else 0.0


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

    print(f"\nweights progress/freedom/depth = "
          f"{W['w_progress']}/{W['w_freedom']}/{W['w_depth']}")
    print("forward = target >= 2 m ahead (attack frame); "
          f"near <= {NEAR_MAX_M:.0f} m < far\n")
    hdr = (f"{'group':<12} {'n':>6} {'have%':>6} {'best%':>6} "
           f"{'lane0%':>7} {'rank':>5} {'core p/f/d':>16} "
           f"{'gap':>5} {'lane$':>6} {'left':>5}")
    print(hdr)
    print("-" * len(hdr))
    roles = ["GK", "CB", "LB", "RB", "CDM", "CM", "CAM", "LW", "RW", "ST", "CF"]
    keys = ["ALL", "ALL|near", "ALL|far"]
    for role in roles:
        keys.extend([role, f"{role}|near", f"{role}|far"])
    for key in keys:
        r = REC.get(key)
        if not r or r["n"] < 30:
            continue
        hv = max(1, r["have"])
        print(f"{key:<12} {r['n']:>6} {_pct(r['have'], r['n']):>6.0f} "
              f"{_pct(r['best_is_fwd'], hv):>6.0f} "
              f"{_pct(r['lane0'], hv):>7.0f} {r['rank_x10']/hv/10:>5.1f} "
              f"{r['core_p_x1000']/hv/1000:>5.2f}/{r['core_f_x1000']/hv/1000:<5.2f}/"
              f"{r['core_d_x1000']/hv/1000:<4.2f} "
              f"{r['gap_x1000']/hv/1000:>5.2f} "
              f"{r['lanegain_x1000']/hv/1000:>6.2f} "
              f"{r['gap_after_lane_x1000']/hv/1000:>5.2f}")
    print("\n  have%  = decisions with at least one forward option")
    print("  best%  = of those, the best forward IS the best option")
    print("  gap    = mean(best option value - best forward value)")
    print("  lane$  = mean value the best forward would gain with lane = 1")
    print("  left   = mean gap that survives the lane counterfactual")
    print(f"\n  forward-delivery probe: {AM._FWD_DELIVERY_PROBE}")
    if R8.get("both"):
        print("\n  RULE-8 FORWARD-OVERRIDE COUNTERFACTUAL (upper bound)")
        print(f"    decisions with a close AND a far forward option: {R8['both']}")
        for k in ("lane_ground", "lane_delivery", "progress", "value",
                  "fire_ground", "fire_delivery", "saved_by_delivery",
                  "ratio_ge_0.5", "ratio_ge_0.7", "ratio_ge_0.85",
                  "ratio_ge_1.0"):
            if k not in R8:
                continue
            print(f"    {k:<18} {R8[k]:>6}"
                  f"  ({100.0 * R8[k] / R8['both']:.1f}% of them)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
