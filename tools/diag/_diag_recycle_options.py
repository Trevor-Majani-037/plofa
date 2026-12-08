#!/usr/bin/env python
"""Are attacking-third RECYCLE decisions a defect, or correct football?

`_diag_decision_use.py` measured the brain's policy in the attacking third:
RECYCLE 27.2%, SAFE_PASS 20.8%, PROGRESSIVE_PASS 17.9%, PROTECT 12.7%,
SHOOT 11.0%, CARRY 4.6%, CROSS 0%. The first choice is to go BACKWARDS.

That is only a defect if forward options were available when RECYCLE was
chosen. This probe answers exactly that, by pairing each decision with the
`AttackingMatrix._build_options` result computed for the SAME touch (the matrix
runs before the brain in the step, so the option set is the one the policy was
reacting to):

  * how many FORWARD options the matrix offered (target attack-frame x more
    than 5 m beyond the carrier);
  * how many of those had a CLEAR lane (`lane > 0.5`);
  * the best forward VALUE against the best overall VALUE;
  * the same statistics for PROGRESSIVE_PASS decisions at depth, as a control:
    if the two groups look alike, the policy is discarding open forward
    options and the defect is the policy. If RECYCLE decisions systematically
    have worse/shut options, the brain is doing its job and the fix belongs
    upstream in progression.

Run: .venv\\Scripts\\python.exe tools/diag/_diag_recycle_options.py --seeds 123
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
import event_chain as EC                            # noqa: E402
from brain_integration import NeuralDecisionBrain   # noqa: E402
from duel_audit import build_match                   # noqa: E402

BUILDS = []          # every _build_options result, in order
DECISIONS = []       # (intent, ax, carrier name, index into BUILDS)

_ORIG_DECIDE = NeuralDecisionBrain.__dict__["decide"].__func__
_ORIG_BUILD = AM.AttackingMatrix.__dict__["_build_options"].__func__


def _build(carrier, teammates, defenders, x, y, position_engine,
           attacks_right, team_profile=None):
    opts = _ORIG_BUILD(carrier, teammates, defenders, x, y, position_engine,
                       attacks_right, team_profile)
    BUILDS.append({
        "name": getattr(carrier, "name", "?"),
        "ax": x if attacks_right else (105.0 - x),
        "attacks_right": attacks_right,
        "opts": list(opts or []),
        "pe": position_engine,
    })
    return opts


def _decide(player, x, y, teammates, defenders, position_engine, team_profile,
            under_pressure, attacks_right, game_state, **kw):
    dec = _ORIG_DECIDE(player, x, y, teammates, defenders, position_engine,
                       team_profile, under_pressure, attacks_right,
                       game_state, **kw)
    ax = x if attacks_right else (105.0 - x)
    if ax > 65.0:
        DECISIONS.append({
            "intent": getattr(getattr(dec, "intent", None), "name", "?"),
            "ax": ax,
            "name": getattr(player, "name", "?"),
            "idx": len(BUILDS) - 1,
        })
    return dec


NeuralDecisionBrain.decide = staticmethod(_decide)
AM.AttackingMatrix._build_options = staticmethod(_build)


def _stats(decisions, label):
    n = len(decisions)
    if not n:
        return
    n_opt = 0.0
    n_fwd = 0.0
    with_fwd = 0
    with_open_fwd = 0
    best_fwd_vals, best_all_vals = [], []
    best_is_fwd = 0
    per_zone = Counter()
    for d in decisions:
        b = BUILDS[d["idx"]] if 0 <= d["idx"] < len(BUILDS) else None
        if b is None or b["name"] != d["name"]:
            continue
        opts = b["opts"]
        pe = b["pe"]
        n_opt += len(opts)
        fwd = []
        for o in opts:
            try:
                tx, ty = pe.get_position(o.target.name)
            except Exception:
                continue
            tax = tx if b["attacks_right"] else (105.0 - tx)
            if tax > d["ax"] + 5.0:
                fwd.append((o, tax))
        n_fwd += len(fwd)
        if fwd:
            with_fwd += 1
            if any(o.lane > 0.5 for o, _ in fwd):
                with_open_fwd += 1
            best_fwd_vals.append(max(o.value for o, _ in fwd))
        if opts:
            best_all = max(o.value for o in opts)
            best_all_vals.append(best_all)
            if fwd and max(o.value for o, _ in fwd) >= best_all - 1e-9:
                best_is_fwd += 1
        for o in opts:
            per_zone[o.zone] += 1
    m = len(best_all_vals)
    print(f"\n  --- {label}: n={n} (paired {m}) ---")
    print(f"  options per decision        {n_opt / max(1, m):.2f}")
    print(f"  forward options per decision {n_fwd / max(1, m):.2f}")
    print(f"  decisions with >=1 forward  {with_fwd}"
          f"  ({100.0 * with_fwd / max(1, m):.1f}%)")
    print(f"  ... with a CLEAR forward lane (lane>0.5) {with_open_fwd}"
          f"  ({100.0 * with_open_fwd / max(1, m):.1f}%)")
    if best_fwd_vals:
        print(f"  mean best FORWARD value     "
              f"{sum(best_fwd_vals) / len(best_fwd_vals):.3f}")
    if best_all_vals:
        print(f"  mean best OVERALL value     "
              f"{sum(best_all_vals) / len(best_all_vals):.3f}")
    print(f"  best option is forward      {best_is_fwd}"
          f"  ({100.0 * best_is_fwd / max(1, m):.1f}%)")
    if per_zone:
        print("  option zones: " + ", ".join(
            f"{z} {c}" for z, c in per_zone.most_common(6)))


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

    print("\n  === attacking-third decisions (carrier ax > 65) ===")
    print(f"  decisions {len(DECISIONS)}   option sets {len(BUILDS)}")
    dist = Counter(d["intent"] for d in DECISIONS)
    for k, c in dist.most_common():
        print(f"    {k:22s} {c:4d}  ({100.0 * c / max(1, len(DECISIONS)):4.1f}%)")

    rec = [d for d in DECISIONS if d["intent"] == "RECYCLE"]
    prog = [d for d in DECISIONS if d["intent"] == "PROGRESSIVE_PASS"]
    _stats(rec, "RECYCLE at depth")
    _stats(prog, "PROGRESSIVE_PASS at depth")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
