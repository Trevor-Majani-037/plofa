#!/usr/bin/env python
"""Per-tick trace of the box-occupation steer for the front three.

Answers, for ST/LW/RW only:
  * how many ticks the steer was ISSUED to them,
  * where they stood (distance from the attacking goal) while it was issued,
  * how long each trigger window lasted (consecutive ticks),
  * how far they travelled per window (i.e. is the jog fast enough?).

Run: python tools/diag/_diag_box_run.py --seed 123
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import match_engine as ME                        # noqa: E402
from duel_audit import build_match               # noqa: E402

ROLES = ("ST", "CF", "LW", "RW")
_ORIG = ME.MatchEngine.__dict__["_offball_move_player"]

# per (team, player): [n_triggered, dist_sum, n_in_box, windows, window_len,
#                      window_travel]
_TRACE = defaultdict(lambda: {"issued": 0, "dist": 0.0, "in_box": 0,
                              "windows": 0, "win_len": 0, "travel": 0.0,
                              "run": 0, "start_from_goal": None})
_TICK = [0]


def _wrapped(self, pname, team, ball_x, ball_y, has_ball, danger,
             cross_team, dt, include_on_ball=True):
    pe = self.position_engine
    st = pe.states.get(pname)
    right = pe.team_attacks_right.get(team, True)
    if st is None or st.position not in ROLES:
        return _ORIG(self, pname, team, ball_x, ball_y, has_ball, danger,
                     cross_team, dt, include_on_ball)
    bo = pe.box_occupation(team, ball_x, ball_y, has_ball, right)
    fired = pname in bo
    tr = _TRACE[(team, pname)]

    def from_goal(x):
        return (105.0 - x) if right else x

    before = from_goal(st.current_x)
    if fired:
        tr["issued"] += 1
        tr["dist"] += before
        if before <= 16.5:
            tr["in_box"] += 1
        if tr["run"] == 0:
            tr["windows"] += 1
            tr["start_from_goal"] = before
        tr["run"] += 1
    elif tr["run"] > 0:
        tr["win_len"] += tr["run"]
        if tr["start_from_goal"] is not None:
            tr["travel"] += tr["start_from_goal"] - before
        tr["run"] = 0
    out = _ORIG(self, pname, team, ball_x, ball_y, has_ball, danger,
                cross_team, dt, include_on_ball)
    return out


ME.MatchEngine._offball_move_player = _wrapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()
    engine, _sq = build_match(args.seed)
    engine.simulate()

    tot = Counter()
    for (team, pname), tr in sorted(_TRACE.items()):
        if tr["issued"] == 0:
            continue
        tot["issued"] += tr["issued"]
        tot["in_box"] += tr["in_box"]
        tot["windows"] += tr["windows"]
        tot["win_len"] += tr["win_len"]
        tot["travel"] += tr["travel"]
        print(f"  {team:9s} {pname:18s} issued {tr['issued']:5d}"
              f"  mean from-goal {tr['dist']/max(1, tr['issued']):5.1f}"
              f"  in-box {tr['in_box']:4d}"
              f"  windows {tr['windows']:4d}"
              f"  mean window {tr['win_len']/max(1, tr['windows']):4.1f} ticks"
              f"  travel/window "
              f"{tr['travel']/max(1, tr['windows']):5.1f} m")
    print(f"\n  TOTAL issued {tot['issued']}  in-box {tot['in_box']}"
          f"  windows {tot['windows']}"
          f"  mean window {tot['win_len']/max(1, tot['windows']):4.1f} ticks"
          f"  travel/window {tot['travel']/max(1, tot['windows']):5.1f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
