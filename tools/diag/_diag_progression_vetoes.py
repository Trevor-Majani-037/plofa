#!/usr/bin/env python
"""WHY does the ball never reach the attacking third? (plan 2026-12-07, B')

`_diag_penetration_census.py` settled the penetration question in one match:

    carrier third at decision time:  own 16.9% | middle 73.4% | ATTACKING 9.7%
    winger mean attack-frame x:      49.3 (LW) / 50.2 (RW)  [home post is 82]
    CROSS intent sampled 28x/match,  0 of them at x > 65

So the blocker is not receiver valuation (the plan's §6 table assumed the
wingers were the missing piece). It is PROGRESSION: the ball circulates in the
middle third and never arrives. This probe asks why, with two candidates that
are cheap to separate:

  1. THE PHASE ENGINE VETOES FORWARD PLAY. `_tactical_phase_step` can order
     RECYCLE_BACKWARD / RELEASE_TO_GK / EMERGENCY_DROP_TO_GK / WING_SWITCH /
     SUSTAIN_CIRCULATION. Every one of those pushes the ball BACK. If they
     dominate, progression is being vetoed by design, not by valuation.
  2. POSSESSIONS ARE TOO SHORT TO TRAVEL. A chain that averages 4 steps
     cannot move the ball 30 m. Measured as the MAX attack-frame x each
     possession actually reaches.

It also reports the matrix's own `regression_mode` mix and how often a
possession gets into the wide final third at all, so the number the plan cares
about (15.5 wide touches) is decomposed rather than assumed.

Run: .venv\\Scripts\\python.exe tools/diag/_diag_progression_vetoes.py --seeds 123
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import attacking_matrix as AM                        # noqa: E402
import event_chain as EC                             # noqa: E402
from duel_audit import build_match                    # noqa: E402

DIRECTIVES = Counter()
PHASE_NONE = [0]
POS = {"n": 0, "max_x": 0.0, "steps": 0}
POS_MAX_X = []           # max attack-frame carrier x per possession
POS_STEPS = []           # decisions per possession

_ORIG_PHASE = EC.PossessionChain.__dict__["_tactical_phase_step"].__func__
_ORIG_BUILD = AM.AttackingMatrix.__dict__["_build_options"].__func__
_ORIG_GENERATE = EC.PossessionChain.__dict__["generate"].__func__


def _phase(cls, carrier, players, def_players, x, y, current_phase,
           under_pressure, attacks_right, team_profile, position_engine,
           **kw):
    out = _ORIG_PHASE(cls, carrier, players, def_players, x, y, current_phase,
                      under_pressure, attacks_right, team_profile,
                      position_engine, **kw)
    _cur, dec = out
    if dec is None:
        PHASE_NONE[0] += 1
    else:
        DIRECTIVES[getattr(dec.directive, "name", str(dec.directive))] += 1
    return out


def _build(carrier, teammates, defenders, x, y, position_engine,
           attacks_right, team_profile=None):
    opts = _ORIG_BUILD(carrier, teammates, defenders, x, y, position_engine,
                       attacks_right, team_profile)
    ax = x if attacks_right else (105.0 - x)
    if ax > POS["max_x"]:
        POS["max_x"] = ax
    POS["steps"] += 1
    return opts


def _generate(cls, *a, **kw):
    POS["n"] += 1
    POS["max_x"] = 0.0
    POS["steps"] = 0
    try:
        return _ORIG_GENERATE(cls, *a, **kw)
    finally:
        POS_MAX_X.append(POS["max_x"])
        POS_STEPS.append(POS["steps"])


EC.PossessionChain._tactical_phase_step = classmethod(_phase)
EC.PossessionChain.generate = classmethod(_generate)
AM.AttackingMatrix._build_options = staticmethod(_build)


def _pct(part, whole):
    return (100.0 * part / whole) if whole else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[123])
    args = ap.parse_args()

    for k, v in {"PLOFA_CLEAR_CONC": "1", "PLOFA_SECOND_BALL": "1",
                 "PLOFA_BOX_OCCUPY": "1", "PLOFA_CROSS_OPTION": "1",
                 "PLOFA_CROSS_ANY_STEP": "0"}.items():
        os.environ.setdefault(k, v)

    for seed in args.seeds:
        engine, _ = build_match(seed)
        r = engine.simulate()
        print(f"  seed {seed} done: {int(r.home_goals)}-{int(r.away_goals)}",
              flush=True)

    n = max(1, POS["n"])
    total_dec = sum(POS_STEPS)
    print("\n  === PHASE DIRECTIVES (the veto hypothesis) ===")
    tot_dir = sum(DIRECTIVES.values()) + PHASE_NONE[0]
    print(f"  phase steps                {tot_dir}")
    print(f"  ... no directive (None)    {PHASE_NONE[0]}"
          f"  ({_pct(PHASE_NONE[0], tot_dir):.1f}%)")
    backward = 0
    for k, v in DIRECTIVES.most_common():
        print(f"  {k:26s} {v:5d}  ({_pct(v, tot_dir):.1f}%)")
        if k in ("RECYCLE_BACKWARD", "RELEASE_TO_GK", "EMERGENCY_DROP_TO_GK",
                 "SUSTAIN_CIRCULATION", "WING_SWITCH"):
            backward += v
    print(f"  ---> BACKWARD/CIRCULATION directives {backward}"
          f"  ({_pct(backward, tot_dir):.1f}% of phase steps)")

    print("\n  === POSSESSION LENGTH AND REACH ===")
    print(f"  possessions                {n}")
    print(f"  decisions                  {total_dec}")
    print(f"  mean decisions/possession  {total_dec/n:.1f}")
    pos_max = sorted(POS_MAX_X)
    if pos_max:
        def q(f):
            return pos_max[min(len(pos_max) - 1, int(f * len(pos_max)))]
        print(f"  max attack-frame x reached per possession:")
        print(f"    p10 {q(0.10):5.1f}  p25 {q(0.25):5.1f}  median {q(0.50):5.1f}"
              f"  p75 {q(0.75):5.1f}  p90 {q(0.90):5.1f}")
        reach65 = sum(1 for x in pos_max if x > 65.0)
        reach80 = sum(1 for x in pos_max if x > 80.0)
        print(f"  ... reached x > 65         {reach65}"
              f"  ({_pct(reach65, n):.1f}% of possessions)")
        print(f"  ... reached x > 80         {reach80}"
              f"  ({_pct(reach80, n):.1f}% of possessions)")
    short = sum(1 for s in POS_STEPS if s <= 4)
    print(f"  possessions with <=4 decisions {short}  ({_pct(short, n):.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
