"""Why does the challenger take fewer shots in the full harness? (2026-12-17)

v9b (fixed teacher, 39-match corpus, 180 epochs) passes the wiring gate and
most §6.3 bands, but on the full harness (managers + subs) it reads
shots/match 20.9 vs the incumbent's 24.3, xG 2.78 vs 2.88, goals 2.29 vs 2.57.
On the bare harness shots are equal (27.3 vs 27.6).  The intent mix says the
student asks for SHOOT MORE often than the incumbent (13.8 % vs 10.3 %), so the
loss is in the CONVERSION of a SHOOT intent into a shot, not in how often the
verb is sampled.

The shot gate in `event_chain` is a geometry check
(`policy_shot_score >= 0.20`); a SHOOT intent that fails it is silently turned
into a pass.  This probe attributes every SHOOT decision to its zone and to
the event that followed, so the funnel is visible:

    SHOOT intent -> shot (SHOT_* event / shot_intent CARRY)   [gate passed]
                 -> vetoed by geometry (shot_gate.veto)       [pass fallback]
                 -> pre-empted by another event first

One process per arm: `PLOFA_BRAIN_DIR` must be set before `brain_integration`
is imported (the gate child does this with env).  It reuses
`gate_brain_dir.run_one` so the match setup is the gate's own.

Run:
    PLOFA_BRAIN_DIR=brains_v9 PLOFA_ONBALL_VISION=1 \
        .venv\\Scripts\\python.exe tools/diag/_diag_shot_funnel.py --seed 123
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "ops"))

import event_chain as EC                        # noqa: E402
import situational_decision as SD               # noqa: E402
import gate_brain_dir as GB                     # noqa: E402

EVENTS = []
DECISIONS = []

_ORIG_ADD = EC.ChainResult.__dict__["add"]
_ORIG_DECIDE = SD.SituationalDecisionBrain.__dict__["decide"].__func__


def _add(self, event):
    EVENTS.append((
        getattr(getattr(event, "event_type", None), "name", "?"),
        getattr(event, "team", "?"),
        getattr(event, "player", ""),
        dict(getattr(event, "metadata", None) or {}),
        bool(getattr(event, "outcome", False)),
        float(getattr(event, "location_x", 0.0) or 0.0),
    ))
    return _ORIG_ADD(self, event)


def _decide(player, x, y, teammates, defenders, position_engine, team_profile,
            under_pressure, attacks_right, game_state, *args, **kw):
    dec = _ORIG_DECIDE(player, x, y, teammates, defenders, position_engine,
                       team_profile, under_pressure, attacks_right,
                       game_state, *args, **kw)
    DECISIONS.append({
        "intent": getattr(getattr(dec, "intent", None), "name",
                          str(getattr(dec, "intent", "?"))),
        "ax": x if attacks_right else (105.0 - x),
        "idx": len(EVENTS),
        "player": getattr(player, "name", "?"),
        "team": getattr(player, "team", "?"),
        "position": getattr(player, "position", "?"),
    })
    return dec


EC.ChainResult.add = _add
SD.SituationalDecisionBrain.decide = staticmethod(_decide)

SHOT_EVENTS = {"SHOT_ON_TARGET", "SHOT_OFF_TARGET", "SHOT_BLOCKED",
               "SHOT_ATTEMPT", "GOAL"}


def _third(ax: float) -> str:
    if ax < 35.0:
        return "own"
    if ax <= 65.0:
        return "middle"
    return "attacking"


def _window(d):
    end = len(EVENTS)
    for nxt in DECISIONS:
        if nxt["idx"] > d["idx"]:
            end = nxt["idx"]
            break
    return EVENTS[d["idx"]:end]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--full", action="store_true", default=True)
    ap.add_argument("--bare", action="store_true")
    args = ap.parse_args()
    full = not args.bare
    arm = os.environ.get("PLOFA_BRAIN_DIR", "brains")

    row = GB.run_one(arm, args.seed, full=full)
    print(f"arm {arm}  seed {args.seed}  full={full}  "
          f"{row['home_goals']}-{row['away_goals']}  "
          f"shots home {row['home'].get('shots', 0):.0f} away "
          f"{row['away'].get('shots', 0):.0f}  decisions {len(DECISIONS)}  "
          f"events {len(EVENTS)}")

    shoot = [d for d in DECISIONS if d["intent"] == "SHOOT"]
    n = max(1, len(DECISIONS))
    print(f"\nSHOOT intents {len(shoot)} ({100.0 * len(shoot) / n:.1f}% of decisions)")
    z_all = Counter(_third(d["ax"]) for d in DECISIONS)
    z_sh = Counter(_third(d["ax"]) for d in shoot)
    for z in ("own", "middle", "attacking"):
        if z_all[z]:
            print(f"  {z:10s} {z_sh[z]:4d} / {z_all[z]:4d} decisions "
                  f"({100.0 * z_sh[z] / z_all[z]:5.1f}%)")

    # fate of each SHOOT decision
    fate = Counter()
    veto = Counter()
    passed_by_zone = Counter()
    for d in shoot:
        w = _window(d)
        names = [e[0] for e in w]
        sg = None
        for e in w:
            if "shot_gate" in e[3]:
                sg = e[3]["shot_gate"]
                break
        if any(nm in SHOT_EVENTS for nm in names) or any(
                e[0] == "CARRY" and e[3].get("shot_intent") for e in w):
            fate["shot"] += 1
            passed_by_zone[_third(d["ax"])] += 1
        elif sg is not None and sg.get("passed") is False:
            fate[f"vetoed:{sg.get('veto')}"] += 1
            veto[sg.get("veto")] += 1
        elif not w:
            fate["<no event>"] += 1
        else:
            fate[f"pre-empted:{names[0]}"] += 1
    print("\nFATE of a SHOOT intent:")
    for k, v in fate.most_common(12):
        print(f"  {k:26s} {v:4d}  ({100.0 * v / max(1, len(shoot)):5.1f}%)")
    print("  shots by zone:", dict(passed_by_zone))

    # shot events themselves: authority + where they came from
    shot_ev = [e for e in EVENTS if e[0] in SHOT_EVENTS]
    print(f"\nshot events total {len(shot_ev)}")
    print("  by type:", dict(Counter(e[0] for e in shot_ev)))
    auth = Counter()
    for e in shot_ev:
        m = e[3]
        auth[m.get("decision_authority", "?")] += 1
    print("  by decision_authority:", dict(auth))
    # shot gate metadata on all events
    gates = Counter()
    for e in EVENTS:
        sg = e[3].get("shot_gate")
        if isinstance(sg, dict):
            gates[(bool(sg.get("passed")), sg.get("veto"))] += 1
    print("  shot_gate stamps:", dict(gates))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
