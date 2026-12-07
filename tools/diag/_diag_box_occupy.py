#!/usr/bin/env python
"""Does the pre-cross box-occupation steer actually run, and does it arrive?

Wraps `PositionEngine.box_occupation` and records every call: the ball, the
returned targets, and where the front three actually are at that moment.
Then reports, per role, how often the steer was issued and where the man
was standing.

Run: python tools/diag/_diag_box_occupy.py --seed 123
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import position_engine as PE                      # noqa: E402
from duel_audit import build_match                # noqa: E402

_CALLS = []
_ORIG = PE.PositionEngine.__dict__["box_occupation"]


def _wrapped(self, team_name, ball_x, ball_y, has_ball=True,
             attacks_right=True, carrier_name=None):
    out = _ORIG(self, team_name, ball_x, ball_y, has_ball,
                attacks_right, carrier_name)
    snap = {}
    for name in out:
        st = self.states.get(name)
        if st is not None:
            snap[name] = (st.position, st.current_x, st.current_y)
    _CALLS.append({"team": team_name, "bx": ball_x, "by": ball_y,
                   "right": attacks_right, "out": dict(out), "snap": snap})
    return out


PE.PositionEngine.box_occupation = _wrapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    engine, _squads = build_match(args.seed)
    engine.simulate()

    c = Counter()
    per_role = defaultdict(Counter)
    xs = defaultdict(list)
    for k in _CALLS:
        c["calls"] += 1
        if not k["out"]:
            c["empty"] += 1
            continue
        c["fired"] += 1
        for name, (alpha, tx, ty) in k["out"].items():
            c["targets"] += 1
            snap = k["snap"].get(name)
            if snap is None:
                c["untracked"] += 1
                continue
            pos, x, y = snap
            per_role[pos]["n"] += 1
            # Distance FROM THE ATTACKING GOAL, so both teams read the same
            # way: 0 is the goal line, 16.5 is the edge of the box.
            from_goal = (105.0 - x) if k["right"] else x
            xs[pos].append(from_goal)
            dist = ((x - tx) ** 2 + (y - ty) ** 2) ** 0.5
            c["dist_x10"] += int(10 * min(dist, 99.0))
            if dist <= 8.0:
                c["already_there"] += 1
            elif dist >= 30.0:
                c["far_away"] += 1

    print(f"seed {args.seed}: {dict(c)}")
    for pos, cc in per_role.items():
        v = sorted(xs[pos])
        print(f"   {pos}: steered {cc['n']:4d}  dist-from-goal median "
              f"{v[len(v)//2]:5.1f}  min {v[0]:5.1f}  max {v[-1]:5.1f}")
    if c["targets"]:
        print(f"   mean distance to target "
              f"{c['dist_x10']/max(1, c['targets'])/10:5.1f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
