#!/usr/bin/env python
"""Is the on-ball decision STALE, or is CROSS just never sampled? (2026-12-08)

An earlier session recorded, in `AGENTS.md` and the penetration plan, that:

    `active_decision` is computed once per possession (`event_chain.py:2235`),
    so the intent is stale by the time the carrier arrives.

That claim is load-bearing: it is the stated reason `PLOFA_CROSS_ANY_STEP`
exists, and the stated reason the cross branch only ever fires from the role
fallback. This probe tests it directly instead of inheriting it.

It answers three things with ONE match:

  1. IS `decide` CALLED PER STEP? The decision is assigned inside
     `for step in range(sequence_length)` (`event_chain.py:1781`, call at
     `:2304`), so it should be. Measured as decide-calls vs option sets and vs
     possessions.
  2. WHAT DOES THE BRAIN WANT IN THE FINAL THIRD? Intent distribution split by
     the carrier's attack-frame third, because "no CROSS at x>65" is only
     meaningful next to what it chooses instead.
  3. WHEN THE BRAIN SAYS CROSS, WHAT ACTUALLY HAPPENS? Each decision is
     attributed to the events emitted before the next decision, so the fate of
     a CROSS intent is observable: did a CROSS_ATTEMPT come out, or was it
     pre-empted by a pass / carry / disposal, and by which?

If (1) is per-step, the "stale intent" premise is FALSE and the cross branch's
`policy` counter is 0 for a different reason: intent scarcity, not staleness.
That distinction decides whether the next fix belongs in the branch or in the
brain.

Run: .venv\\Scripts\\python.exe tools/diag/_diag_decision_use.py --seeds 123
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

EVENTS = []          # (event_type_name, minute) in emission order
DECISIONS = []       # one per decide() call
STEPS = [0]
POSSESSIONS = [0]

_ORIG_DECIDE = NeuralDecisionBrain.__dict__["decide"].__func__
_ORIG_ADD = EC.ChainResult.__dict__["add"]   # plain method, not a classmethod
_ORIG_BUILD = AM.AttackingMatrix.__dict__["_build_options"].__func__
_ORIG_GENERATE = EC.PossessionChain.__dict__["generate"].__func__


def _add(self, event):
    EVENTS.append(event.event_type.name)
    return _ORIG_ADD(self, event)


def _build(carrier, teammates, defenders, x, y, position_engine,
           attacks_right, team_profile=None):
    STEPS[0] += 1
    return _ORIG_BUILD(carrier, teammates, defenders, x, y, position_engine,
                       attacks_right, team_profile)


def _generate(cls, *a, **kw):
    POSSESSIONS[0] += 1
    return _ORIG_GENERATE(cls, *a, **kw)


def _decide(player, x, y, teammates, defenders, position_engine, team_profile,
            under_pressure, attacks_right, game_state, **kw):
    dec = _ORIG_DECIDE(player, x, y, teammates, defenders, position_engine,
                       team_profile, under_pressure, attacks_right,
                       game_state, **kw)
    ax = x if attacks_right else (105.0 - x)
    DECISIONS.append({
        "intent": getattr(getattr(dec, "intent", None), "name",
                          str(getattr(dec, "intent", "?"))),
        "ax": ax,
        "idx": len(EVENTS),
        "player": getattr(player, "name", "?"),
    })
    return dec


NeuralDecisionBrain.decide = staticmethod(_decide)
EC.ChainResult.add = _add
AM.AttackingMatrix._build_options = staticmethod(_build)
EC.PossessionChain.generate = classmethod(_generate)


def _third(ax: float) -> str:
    if ax < 35.0:
        return "own"
    if ax <= 65.0:
        return "middle"
    return "attacking"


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

    n_dec = max(1, len(DECISIONS))
    print("\n  === 1. IS THE DECISION PER STEP? ===", flush=True)
    print(f"  possessions (generate)     {POSSESSIONS[0]}")
    print(f"  steps (option sets)        {STEPS[0]}")
    print(f"  decide() calls             {n_dec}")
    print(f"  decisions per possession   {n_dec / max(1, POSSESSIONS[0]):.1f}")
    print(f"  events recorded            {len(EVENTS)}")
    no_event = 0
    for i, d in enumerate(DECISIONS):
        end = DECISIONS[i + 1]["idx"] if i + 1 < len(DECISIONS) else len(EVENTS)
        if end <= d["idx"]:
            no_event += 1
    print(f"  decisions followed by 0 events  {no_event}"
          f"  ({100.0 * no_event / n_dec:.1f}%)")
    print("  --> per-step if decisions/possession is well above 1.0")

    print("\n  === 2. INTENT BY CARRIER THIRD (attack frame) ===", flush=True)
    by_third = {t: Counter() for t in ("own", "middle", "attacking")}
    for d in DECISIONS:
        by_third[_third(d["ax"])][d["intent"]] += 1
    for t in ("own", "middle", "attacking"):
        tot = sum(by_third[t].values())
        if not tot:
            continue
        print(f"  {t:10s} n={tot:4d}", flush=True)
        for name, c in by_third[t].most_common(6):
            print(f"      {name:22s} {c:4d}  ({100.0 * c / tot:4.1f}%)")

    print("\n  === 3. WHAT HAPPENS TO A CROSS INTENT? ===", flush=True)
    fate = Counter()
    cross_windows = 0
    for i, d in enumerate(DECISIONS):
        if d["intent"] != "CROSS":
            continue
        cross_windows += 1
        end = DECISIONS[i + 1]["idx"] if i + 1 < len(DECISIONS) else len(EVENTS)
        window = EVENTS[d["idx"]:end]
        if not window:
            fate["<no event>"] += 1
            continue
        if "CROSS_ATTEMPT" in window:
            fate["CROSS_ATTEMPT"] += 1
        else:
            for ev in window:
                fate[f"pre-empted: {ev}"] += 1
                break
    print(f"  CROSS intents              {cross_windows}")
    if cross_windows:
        for k, v in fate.most_common(10):
            print(f"    {k:32s} {v:4d}"
                  f"  ({100.0 * v / cross_windows:4.1f}%)")
    print(f"  CROSS intents at x>65      "
          f"{sum(1 for d in DECISIONS if d['intent'] == 'CROSS' and d['ax'] > 65)}")

    print("\n  === cross funnel (event_chain) ===", flush=True)
    for k in ("wide", "w80", "w72", "w65", "zone", "policy", "roll", "emit",
              "intent"):
        print(f"  {k:8s} {EC._CROSS_PROBE.get(k, 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
