#!/usr/bin/env python
"""PENETRATION CENSUS (plan 2026-12-07, work package B).

The question: why is the ball never in the wide final third? §4 says
`_build_options` has NO distance filter (`attacking_matrix.py:658-676` iterates
every teammate unconditionally), so 0.38 high-wide options per decision means
the wide attackers are genuinely not there at decision time. This census
measures that directly and decides which of three mutually exclusive fixes
applies (§6.B.2):

    wingers DEEP      -> shape: the attacking anchor is not holding
    wingers HIGH+CENTRAL -> drift: flank discipline eaten by cut-inside
    wingers HIGH+WIDE -> valuation (and only then)

Measures exactly §6.B.1's three things, per decision:

  1. where LW/RW/LB/RB/ST are: attack-frame x and raw y, bucketed into
     high-wide (x>65 and y outside 24..44), high-central (x>65, 24<=y<=44),
     deep (x<=65) -- mean count per decision, PER ROLE;
  2. the CONDITIONAL selection rate: of decisions that offered >=1 high-wide
     option, what fraction actually CHOSE one (the §2 "5.0%" figure is
     unconditional and therefore misleading);
  3. carrier context: attack-frame x of the carrier, bucketed by third.

It also counts the decision brain's intents per depth bucket, because §5's
cross-any-step fix can only work if `PlayerIntent.CROSS` is ever selected at
all (the shipped funnel reads policy 0.00).

`_build_options` is a STATICMETHOD. The wrapper must not take `cls` (that bug
already cost one run).

Run: .venv\\Scripts\\python.exe tools/diag/_diag_penetration_census.py --seeds 123
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import attacking_matrix as AM                       # noqa: E402
import event_chain                                  # noqa: E402
from brain_integration import NeuralDecisionBrain   # noqa: E402
from duel_audit import build_match                  # noqa: E402

ROLES = ("LW", "RW", "LB", "RB", "ST")

C = Counter()
PER_ROLE = defaultdict(Counter)
INTENT = Counter()
INTENT_CROSS_X = Counter()

#: option set captured for the decision currently being built (single thread)
_LAST = {"opts": None, "hw_names": frozenset()}


def _bucket(x_att: float, y: float) -> str:
    if x_att <= 65.0:
        return "deep"
    if y < 24.0 or y > 44.0:
        return "high_wide"
    return "high_central"


def _third(x_att: float) -> str:
    if x_att < 35.0:
        return "own"
    if x_att <= 70.0:
        return "middle"
    return "attacking"


_ORIG_BUILD = AM.AttackingMatrix.__dict__["_build_options"].__func__


def _build(carrier, teammates, defenders, x, y, position_engine,
           attacks_right, team_profile=None):
    opts = _ORIG_BUILD(carrier, teammates, defenders, x, y,
                       position_engine, attacks_right, team_profile)
    C["decisions"] += 1

    cx_att = x if attacks_right else (105.0 - x)
    C[f"carrier_{_third(cx_att)}"] += 1
    C["carrier_x_x10"] += int(round(cx_att * 10))

    # ── 1. where are the attacking-role players? ─────────────────────
    seen = set()
    for tm in teammates or []:
        role = getattr(tm, "position", None)
        if role not in ROLES or role in seen or role == "GK":
            continue
        seen.add(role)
        tx, ty = position_engine.get_position(tm.name)
        tx_att = tx if attacks_right else (105.0 - tx)
        b = _bucket(tx_att, ty)
        PER_ROLE[role]["present"] += 1
        PER_ROLE[role][b] += 1
        PER_ROLE[role][b + "_x_x10"] += int(round(tx_att * 10))

    # ── 2. high-wide options offered by this option set ──────────────
    hw = []
    for o in opts:
        tx, ty = position_engine.get_position(o.target.name)
        tx_att = tx if attacks_right else (105.0 - tx)
        if tx_att > 65.0 and (ty < 24.0 or ty > 44.0):
            hw.append(o)
    if hw:
        C["decisions_with_hw"] += 1
        C["hw_options"] += len(hw)
    _LAST["opts"] = opts
    _LAST["hw_names"] = frozenset(o.target.name for o in hw)
    return opts


AM.AttackingMatrix._build_options = staticmethod(_build)

_ORIG_DECIDE = NeuralDecisionBrain.__dict__["decide"].__func__


def _decide(player, x, y, teammates, defenders, position_engine, team_profile,
            under_pressure, attacks_right, game_state, minute=45.0, soul=None,
            record_trace=False, coach_instructions=None):
    dec = _ORIG_DECIDE(
        player, x, y, teammates, defenders, position_engine, team_profile,
        under_pressure, attacks_right, game_state, minute=minute, soul=soul,
        record_trace=record_trace, coach_instructions=coach_instructions,
    )
    name = getattr(getattr(dec, "intent", None), "name", str(
        getattr(dec, "intent", "?")))
    cx_att = x if attacks_right else (105.0 - x)
    INTENT[name] += 1
    if name == "CROSS":
        INTENT_CROSS_X[_third(cx_att)] += 1
        INTENT_CROSS_X["n"] += 1
        INTENT_CROSS_X[f"gt80"] += 1 if cx_att > 80.0 else 0
        INTENT_CROSS_X[f"gt65"] += 1 if cx_att > 65.0 else 0

    hw_names = _LAST.get("hw_names") or frozenset()
    if hw_names:
        chosen = getattr(getattr(dec, "target", None), "name", None)
        if chosen in hw_names:
            C["chose_hw"] += 1
        else:
            C["chose_not_hw"] += 1
    return dec


NeuralDecisionBrain.decide = staticmethod(_decide)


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
        result = engine.simulate()
        print(f"  seed {seed} done: {int(result.home_goals)}-"
              f"{int(result.away_goals)}", flush=True)

    n = max(1, C["decisions"])
    print("\n  === B.1.1  WHERE ARE THE ATTACKING ROLES AT DECISION TIME? ===",
          flush=True)
    print(f"  decisions (option sets): {C['decisions']}", flush=True)
    print(f"  {'role':5s} {'present':>8s} {'high-wide':>10s} "
          f"{'high-cent':>10s} {'deep':>8s}   mean x (att frame)", flush=True)
    for role in ROLES:
        r = PER_ROLE[role]
        p = max(1, r["present"])
        mean_x = (r["high_wide_x_x10"] + r["high_central_x_x10"]
                  + r["deep_x_x10"]) / p / 10.0
        print(f"  {role:5s} {r['present']:8d} "
              f"{r['high_wide']/p:10.2f} {r['high_central']/p:10.2f} "
              f"{r['deep']/p:8.2f}   {mean_x:5.1f}", flush=True)
    tot = Counter()
    for role in ROLES:
        for b in ("high_wide", "high_central", "deep"):
            tot[b] += PER_ROLE[role][b]
    tot_p = max(1, sum(PER_ROLE[role]["present"] for role in ROLES))
    print(f"  {'ALL':5s} {tot_p:8d} {tot['high_wide']/tot_p:10.2f} "
          f"{tot['high_central']/tot_p:10.2f} {tot['deep']/tot_p:8.2f}",
          flush=True)

    print("\n  === B.1.2  CONDITIONAL SELECTION OF A HIGH-WIDE OPTION ===",
          flush=True)
    dhw = max(1, C["decisions_with_hw"])
    print(f"  decisions offering >=1 high-wide option: "
          f"{C['decisions_with_hw']} ({100*C['decisions_with_hw']/n:.1f}% of all)",
          flush=True)
    print(f"  ... chose a high-wide option:            {C['chose_hw']}"
          f"  ({100*C['chose_hw']/dhw:.1f}% conditional, "
          f"{100*C['chose_hw']/n:.1f}% unconditional)", flush=True)
    print(f"  ... chose something else:                {C['chose_not_hw']}",
          flush=True)
    if C["hw_options"]:
        print(f"  high-wide options per decision:          "
              f"{C['hw_options']/n:.2f}", flush=True)

    print("\n  === B.1.3  CARRIER CONTEXT (attack-frame third) ===", flush=True)
    print(f"  carrier x mean {C['carrier_x_x10']/n/10.0:.1f}", flush=True)
    for t in ("own", "middle", "attacking"):
        c = C[f"carrier_{t}"]
        print(f"  {t:10s} {c:6d}  ({100*c/n:5.1f}%)", flush=True)

    print("\n  === intent census (brain, per step) ===", flush=True)
    ni = max(1, sum(INTENT.values()))
    for name, c in INTENT.most_common():
        print(f"  {name:22s} {c:6d}  ({100*c/ni:5.1f}%)", flush=True)
    print(f"  CROSS intent total: {INTENT_CROSS_X['n']}"
          f"  at x>65: {INTENT_CROSS_X['gt65']}"
          f"  at x>80: {INTENT_CROSS_X['gt80']}", flush=True)

    print("\n  === _CROSS_PROBE (event_chain cross funnel) ===", flush=True)
    for k in ("wide", "w80", "w72", "w65", "any80", "any72", "any65",
              "zone", "policy", "roll", "emit"):
        print(f"  {k:8s} {event_chain._CROSS_PROBE.get(k, 0)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
