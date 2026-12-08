#!/usr/bin/env python
"""WHY ARE THE WINGERS DEEP IN POSSESSION? (plan 2026-12-07, Package C scout)

`_diag_penetration_census.py` (seed 123, 1337 decisions) found the attacking
roles DEEP at decision time:

    LW  high-wide 0.13  mean x 49.3      RW  high-wide 0.16  mean x 50.2
    ST  high-wide 0.03  mean x 53.9      carrier     mean x 49.1

That is the §6.B.2 row "wingers mostly DEEP (x <= 65)". Its named route is
`position_engine.py` (the winger forward anchor). TWO of the three anchors
there are DEAD: `drift_minute` (forward x-anchor at 2061-2088 and the
frontline tracking-back at 2090) is never called by MatchEngine
(`tools/diag/_diag_wide_depth_live.py`, `position_engine.py:2642`). The live
chain is `match_engine._offball_move_player` (3126).

Before changing anything, this measures the live chain at 10 Hz for the wide
roles, split by possession:

  * mean / p50 attack-frame depth, and the share at x > 65;
  * how often the tick is SKIPPED by the on-ball freeze
    (`_on_ball_this_minute` + no pending target) -- a man frozen at his last
    touch is a man who cannot hold a high anchor;
  * how often he is being pulled to a PENDING TOUCH target instead of shape;
  * how often a live RUN TARGET exists (and which mode);
  * at decision time: is the winger AHEAD of the ball? (mean x - ball x)

Costs ONE match (`tests/duel_audit.build_match`). No behaviour is touched.

Run: .venv\\Scripts\\python.exe tools/diag/_diag_winger_shape_live.py --seeds 123
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import attacking_matrix as AM                        # noqa: E402
import match_engine as ME                            # noqa: E402
from duel_audit import build_match                   # noqa: E402

WIDE = ("LW", "RW")
ATT = ("LW", "RW", "ST")
C = Counter()
TICK = defaultdict(list)          # (role, possession) -> depth samples
SKIP = Counter()
PENDING = Counter()
RUNMODE = Counter()
DEC = defaultdict(list)           # decision-time samples

_ORIG_MOVE = ME.MatchEngine._offball_move_player


def _move(self, pname, team, ball_x, ball_y, has_ball, danger_t, cross_team,
          DT, include_on_ball=False):
    st = self.position_engine.states.get(pname)
    if st is not None and st.position in WIDE:
        attacks_right = self.position_engine.team_attacks_right.get(team, True)
        ax = st.current_x if attacks_right else (105.0 - st.current_x)
        bx = ball_x if attacks_right else (105.0 - ball_x)
        hx = st.home_x if attacks_right else (105.0 - st.home_x)
        bucket = "in" if has_ball else "out"
        TICK[(st.position, bucket)].append(ax)
        TICK[("ALL", bucket)].append(ax)
        if has_ball:
            C["in_ticks"] += 1
            skipped = ((not include_on_ball)
                       and pname in self._on_ball_this_minute
                       and getattr(st, "pending_x", None) is None)
            if skipped:
                SKIP[st.position] += 1
            if getattr(st, "pending_x", None) is not None:
                PENDING[st.position] += 1
            try:
                runs = self._striker_runs(team, ball_x, ball_y, has_ball)
                ent = runs.get(pname)
            except Exception:
                ent = None
            if ent is not None:
                RUNMODE[(st.position, ent[3])] += 1
            if ax > 65.0:
                C["in_ticks_gt65"] += 1
            if bx < 65.0 and ax > 65.0:
                C["in_ticks_ahead_high"] += 1
        else:
            C["out_ticks"] += 1
    return _ORIG_MOVE(self, pname, team, ball_x, ball_y, has_ball, danger_t,
                      cross_team, DT, include_on_ball=include_on_ball)


ME.MatchEngine._offball_move_player = _move

_ORIG_BUILD = AM.AttackingMatrix.__dict__["_build_options"].__func__


def _build(carrier, teammates, defenders, x, y, position_engine,
           attacks_right, team_profile=None):
    opts = _ORIG_BUILD(carrier, teammates, defenders, x, y,
                       position_engine, attacks_right, team_profile)
    bx = x if attacks_right else (105.0 - x)
    for tm in teammates or []:
        if getattr(tm, "position", None) not in ATT:
            continue
        tx, ty = position_engine.get_position(tm.name)
        ax = tx if attacks_right else (105.0 - tx)
        DEC[tm.position].append((ax, bx, ty))
    return opts


AM.AttackingMatrix._build_options = staticmethod(_build)


def _stats(v):
    if not v:
        return None
    s = sorted(v)
    n = len(s)
    return {
        "n": n, "mean": sum(s) / n, "p50": s[n // 2],
        "p90": s[int(0.9 * (n - 1))], "gt65": sum(1 for x in s if x > 65.0) / n,
    }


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

    print("\n  === LIVE 10 Hz SHAPE: where the wide roles actually are ===",
          flush=True)
    print(f"  {'role':5s} {'poss':4s} {'n':>8s} {'mean':>7s} {'p50':>6s} "
          f"{'p90':>6s} {'>65':>6s}", flush=True)
    for role in WIDE:
        for b in ("in", "out"):
            s = _stats(TICK[(role, b)])
            if s:
                print(f"  {role:5s} {b:4s} {s['n']:8d} {s['mean']:7.1f} "
                      f"{s['p50']:6.1f} {s['p90']:6.1f} "
                      f"{100*s['gt65']:5.1f}%", flush=True)

    n_in = max(1, C["in_ticks"])
    print(f"\n  In-possession winger ticks: {C['in_ticks']}"
          f"  (x>65: {100*C['in_ticks_gt65']/n_in:.1f}%)"
          f"  (ball<x65 and winger>65: "
          f"{100*C['in_ticks_ahead_high']/n_in:.1f}%)", flush=True)
    print("  ... skipped by the on-ball freeze   "
          f"LW {SKIP['LW']}  RW {SKIP['RW']}", flush=True)
    print("  ... pulled to a pending touch target "
          f"LW {PENDING['LW']}  RW {PENDING['RW']}", flush=True)
    print("  ... live run-target modes: "
          + ", ".join(f"{p}/{m}={c}" for (p, m), c in
                      sorted(RUNMODE.items(), key=lambda kv: -kv[1])[:8]),
          flush=True)

    print("\n  === DECISION TIME: is the winger AHEAD of the ball? ===",
          flush=True)
    print(f"  {'role':5s} {'n':>7s} {'winger x':>9s} {'ball x':>8s} "
          f"{'x-ball':>8s} {'>65':>6s}", flush=True)
    for role in ATT:
        rows = DEC.get(role) or []
        if not rows:
            continue
        w = [a for a, _, _ in rows]
        b = [c for _, c, _ in rows]
        d = [a - c for a, c, _ in rows]
        print(f"  {role:5s} {len(rows):7d} {sum(w)/len(w):9.1f} "
              f"{sum(b)/len(b):8.1f} {sum(d)/len(d):8.1f} "
              f"{100*sum(1 for v in w if v > 65)/len(w):5.1f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
