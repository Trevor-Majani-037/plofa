#!/usr/bin/env python
"""IS THE WINGER'S TARGET HIGH, OR IS HE JUST NOT ARRIVING? (plan 2026-12-07 §7)

`_diag_winger_shape_live.py` (seed 123) put the wide roles at a mean
attack-frame x of 63.3 in possession (45% of ticks above 65), but at DECISION
time they sit at 49.3 (16.3% above 65) -- level with the ball. The shape
target chain is supposed to build

    tx = home_x + (ball_x - home_x) * 0.14

with `home_x` = 82 for a LW, i.e. ~77 when the ball is on the halfway line.
So either the TARGET is being dragged down by a later layer of the ladder
(run target / CK35 / box occupation / a constraint), or the target is right
and the 1.8 m/s jog never gets there.

This measures the FINAL target, after every blend and every constraint, by
wrapping `PositionEngine.separated_target` -- the last call before the
integrator, so `(tx, ty)` there is exactly what the player is trying to reach.
It reports, per role, in and out of possession:

    home_x   mean formation post
    target   mean final target x (attack-frame)
    current  mean actual x
    gap      mean (target - current), signed, attack-frame
    tgt>65   share of ticks whose TARGET is above 65
    cur>65   share of ticks whose actual x is above 65

plus a possession-split by ball third so the deep-ball case is visible.

Costs ONE match (`tests/duel_audit.build_match`). No behaviour is touched.

Run: .venv\\Scripts\\python.exe tools/diag/_diag_winger_shape_target.py --seeds 123
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import match_engine as ME                            # noqa: E402
from duel_audit import build_match                   # noqa: E402

WIDE = ("LW", "RW")
ATT = ("LW", "RW", "ST")
BUCKET = defaultdict(list)      # (role, poss, ball_third) -> (home, tgt, cur, y)
FLAG = defaultdict(int)         # (role, flag) -> ticks


def _third(ax: float) -> str:
    if ax < 35.0:
        return "DEF"
    if ax < 70.0:
        return "MID"
    return "ATT"


_ORIG_MOVE = ME.MatchEngine._offball_move_player


def _move(self, pname, team, ball_x, ball_y, has_ball, danger_t, cross_team,
          DT, include_on_ball=False):
    # The context lives on the POSITION ENGINE, because that is `self` inside
    # `separated_target` (the last call before the integrator).
    pe = self.position_engine
    pe._probe_ctx = (team, has_ball, ball_x)
    try:
        return _ORIG_MOVE(self, pname, team, ball_x, ball_y, has_ball,
                          danger_t, cross_team, DT,
                          include_on_ball=include_on_ball)
    finally:
        pe._probe_ctx = None


ME.MatchEngine._offball_move_player = _move

import position_engine as PE                          # noqa: E402

_ORIG_SEP = PE.PositionEngine.separated_target


def _sep(self, team, pname, tx, ty):
    st = self.states.get(pname)
    ctx = getattr(self, "_probe_ctx", None)
    if st is not None and ctx is not None and ctx[0] == team:
        _, has_ball, ball_x = ctx
        if st.position in ATT:
            ar = self.team_attacks_right.get(team, True)
            ax_t = tx if ar else (105.0 - tx)
            ax_c = st.current_x if ar else (105.0 - st.current_x)
            ax_b = ball_x if ar else (105.0 - ball_x)
            hx = st.home_x if ar else (105.0 - st.home_x)
            bucket = "in" if has_ball else "out"
            BUCKET[(st.position, bucket, _third(ax_b))].append(
                (hx, ax_t, ax_c, ty))
            BUCKET[("ALL", bucket, _third(ax_b))].append((hx, ax_t, ax_c, ty))
            if has_ball and ax_t > 65.0:
                FLAG[(st.position, "tgt>65")] += 1
            if has_ball and ax_c > 65.0:
                FLAG[(st.position, "cur>65")] += 1
            if has_ball and abs(ax_t - ax_c) > 15.0:
                FLAG[(st.position, "gap>15")] += 1
    return _ORIG_SEP(self, team, pname, tx, ty)


PE.PositionEngine.separated_target = _sep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[123])
    args = ap.parse_args()

    os.environ.setdefault("PLOFA_CLEAR_CONC", "1")
    os.environ.setdefault("PLOFA_SECOND_BALL", "1")
    os.environ.setdefault("PLOFA_BOX_OCCUPY", "1")
    os.environ.setdefault("PLOFA_CROSS_OPTION", "1")

    for seed in args.seeds:
        engine, _ = build_match(seed)
        r = engine.simulate()
        print(f"  seed {seed} done: {int(r.home_goals)}-{int(r.away_goals)}",
              flush=True)

    print("\n  === FINAL SHAPE TARGET vs ACTUAL (attack-frame x) ===",
          flush=True)
    print(f"  {'role':5s} {'poss':4s} {'ball':4s} {'n':>7s} {'home':>6s} "
          f"{'target':>7s} {'actual':>7s} {'gap':>6s} {'tgt>65':>7s} "
          f"{'cur>65':>7s}", flush=True)
    for role in ATT:
        for poss in ("in", "out"):
            for third in ("DEF", "MID", "ATT"):
                rows = BUCKET.get((role, poss, third)) or []
                if len(rows) < 200:
                    continue
                n = len(rows)
                home = sum(r[0] for r in rows) / n
                tgt = sum(r[1] for r in rows) / n
                cur = sum(r[2] for r in rows) / n
                gap = sum(r[1] - r[2] for r in rows) / n
                t65 = 100.0 * sum(1 for r in rows if r[1] > 65.0) / n
                c65 = 100.0 * sum(1 for r in rows if r[2] > 65.0) / n
                print(f"  {role:5s} {poss:4s} {third:4s} {n:7d} {home:6.1f} "
                      f"{tgt:7.1f} {cur:7.1f} {gap:6.1f} {t65:6.1f}% "
                      f"{c65:6.1f}%", flush=True)

    print("\n  === IN-POSSESSION FLAGS (share of that role's ticks) ===",
          flush=True)
    for role in WIDE:
        tot = sum(len(v) for k, v in BUCKET.items()
                  if k[0] == role and k[1] == "in")
        if not tot:
            continue
        print(f"  {role:5s} ticks {tot:7d}  target>65 "
              f"{100.0*FLAG[(role, 'tgt>65')]/tot:5.1f}%  actual>65 "
              f"{100.0*FLAG[(role, 'cur>65')]/tot:5.1f}%  target-actual>15m "
              f"{100.0*FLAG[(role, 'gap>15')]/tot:5.1f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
