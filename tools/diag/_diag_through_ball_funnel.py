#!/usr/bin/env python
"""Why does v9 play 45 through balls a match where v8 plays 4? (2026-12-16)

The §6.3 refusal (`tools/ops/gate_brain_dir.py`, 7 seeds) found the single
largest behavioural difference between the incumbent and v9:

    through balls / match   1.7 (0-4)  ->  13.7 (9-24)   [home team]
    plus the away team's own count, up to 33 in one arm

and the same run lost 5.4 points of pass completion and 27 % of its passes.
The census (`_diag_census_ci.py`) had already flagged CM THROUGH_BALL 33 % vs a
22 % teacher, so the direction is not a surprise. What is NOT measured is the
mechanism, and the funnel has four gates:

    1. the brain SAMPLES `PlayerIntent.THROUGH_BALL`          (policy)
    2. `through_zone`           x > 50 (or < 55)              (geometry)
    3. a receiver exists and `_through_ball_opportunity > 0`  (geometry)
    4. `random.random() < attempt`                            (the roll)

Two very different worlds produce the same event count, and they demand
opposite fixes:

    A. THE BRAIN SAMPLES THE VERB RARELY, BUT THE GATES ARE WIDE.
       Fix belongs in `event_chain` (the gates), not in the corpus.
    B. THE BRAIN SAMPLES THE VERB CONSTANTLY AND THE GATES ARE STRICT.
       Fix belongs in the corpus/teacher (`PLOFA_TB_ANY_STEP=1` made a sampled
       intent attempt unconditionally: `attempt = 1.0 if tb_opportunity > 0`),
       which is exactly the census's CM finding.

So this probe attributes every through-ball event to the gate that let it
through, using the stamp `event_chain` already writes:

    metadata["decision_authority"] == "player_policy"        -> gate 1 fired
                                    == "emergent_opportunity" -> non-TB intent
                                       exploited an obvious lane

and it pairs each decision with the events emitted before the next decision, so
the fate of a sampled THROUGH_BALL intent is observable (fired / no lane /
pre-empted by another event).

`PLOFA_TB_ANY_STEP` is read at IMPORT time (`event_chain.py:100`), so the arm
must be chosen before the import: this file reads `--arm` from `sys.argv` at
the top, before importing anything from the engine. One process per arm.

Run:
    .venv\\Scripts\\python.exe tools/diag/_diag_through_ball_funnel.py --seeds 123
    .venv\\Scripts\\python.exe tools/diag/_diag_through_ball_funnel.py --seeds 123 --arm final-step
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))


def _preparse() -> None:
    """Set the arm env BEFORE `event_chain` is imported.

    `PLOFA_TB_ANY_STEP` is a module-level constant, so setting it after the
    import is a no-op — the exact trap that makes an A/B silently measure the
    same engine twice.
    """
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--arm", choices=("any-step", "final-step"), default="any-step")
    known, _ = ap.parse_known_args()
    os.environ["PLOFA_TB_ANY_STEP"] = "1" if known.arm == "any-step" else "0"


_preparse()

import attacking_matrix as AM                        # noqa: E402
import event_chain as EC                             # noqa: E402
from brain_integration import NeuralDecisionBrain    # noqa: E402
from duel_audit import build_match                   # noqa: E402

EVENTS = []        # (event_type_name, team, player, metadata) emission order
DECISIONS = []     # one per decide() call, with the event index it started at
STEPS = [0]
POSSESSIONS = [0]

_ORIG_DECIDE = NeuralDecisionBrain.__dict__["decide"].__func__
_ORIG_ADD = EC.ChainResult.__dict__["add"]
_ORIG_BUILD = AM.AttackingMatrix.__dict__["_build_options"].__func__
_ORIG_GENERATE = EC.PossessionChain.__dict__["generate"].__func__


def _add(self, event):
    EVENTS.append((
        event.event_type.name,
        getattr(event, "team", "?"),
        getattr(event, "player", ""),
        dict(getattr(event, "metadata", None) or {}),
        bool(getattr(event, "outcome", False)),
        getattr(event, "secondary_player", "") or "",
        float(getattr(event, "location_x", 0.0) or 0.0),
    ))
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
        "team": getattr(player, "team", "?"),
        "position": getattr(player, "position", "?"),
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


def _distance_band(meta) -> str:
    d = meta.get("distance")
    try:
        d = float(d)
    except (TypeError, ValueError):
        return "unknown"
    for hi, label in ((10, "<10m"), (20, "10-20m"), (30, "20-30m")):
        if d < hi:
            return label
    return ">=30m"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[123])
    ap.add_argument("--arm", choices=("any-step", "final-step"), default="any-step")
    args = ap.parse_args()

    for seed in args.seeds:
        engine, _ = build_match(seed)
        r = engine.simulate()
        print(f"  seed {seed} done: {int(r.home_goals)}-{int(r.away_goals)}",
              flush=True)

    n_dec = max(1, len(DECISIONS))
    print(f"\n  arm: PLOFA_TB_ANY_STEP={os.environ['PLOFA_TB_ANY_STEP']}"
          f"   seeds {args.seeds}")

    # ── 1. the decision stream ────────────────────────────────────
    print("\n  === 1. DECISION STREAM ===", flush=True)
    print(f"  possessions (generate)     {POSSESSIONS[0]}")
    print(f"  steps (option sets)        {STEPS[0]}")
    print(f"  decide() calls             {n_dec}")
    print(f"  decisions per possession   {n_dec / max(1, POSSESSIONS[0]):.2f}")
    print(f"  events recorded            {len(EVENTS)}")

    # ── 2. how often the brain samples the verb ───────────────────
    tb_intents = [d for d in DECISIONS if d["intent"] == "THROUGH_BALL"]
    print("\n  === 2. GATE 1 — DOES THE BRAIN SAMPLE THROUGH_BALL? ===", flush=True)
    print(f"  THROUGH_BALL intents       {len(tb_intents)}"
          f"  ({100.0 * len(tb_intents) / n_dec:.2f}% of decisions)")
    by_third = Counter(_third(d["ax"]) for d in tb_intents)
    dec_by_third = Counter(_third(d["ax"]) for d in DECISIONS)
    for t in ("own", "middle", "attacking"):
        if not dec_by_third[t]:
            continue
        print(f"    {t:10s} {by_third[t]:4d} intents"
              f"  of {dec_by_third[t]:4d} decisions"
              f"  ({100.0 * by_third[t] / dec_by_third[t]:4.1f}%)")
    print(f"  intents outside the through zone (ax<=50): "
          f"{sum(1 for d in tb_intents if d['ax'] <= 50.0)}"
          f"  <- these cannot fire at all, gate 2 refuses them")

    # ── 3. the fate of each sampled intent ────────────────────────
    print("\n  === 3. THE FATE OF A SAMPLED THROUGH_BALL INTENT ===",
          flush=True)
    fate = Counter()
    for i, d in enumerate(tb_intents):
        end = None
        # window = events emitted until the next decision
        for nxt in DECISIONS:
            if nxt["idx"] > d["idx"]:
                end = nxt["idx"]
                break
        if end is None:
            end = len(EVENTS)
        window = EVENTS[d["idx"]:end]
        names = [e[0] for e in window]
        if "THROUGH_BALL" in names:
            fate["fired"] += 1
        elif not window:
            fate["<no event>"] += 1
        else:
            fate[f"pre-empted: {names[0]}"] += 1
    for k, v in fate.most_common(10):
        print(f"    {k:34s} {v:4d}"
              f"  ({100.0 * v / max(1, len(tb_intents)):5.1f}%)")

    # ── 4. where the EVENT came from ──────────────────────────────
    print("\n  === 4. GATE 4 — WHICH AUTHORITY EMITTED EACH THROUGH_BALL? ===",
          flush=True)
    tb_events = [e for e in EVENTS if e[0] == "THROUGH_BALL"]
    by_auth = Counter(e[3].get("decision_authority", "?") for e in tb_events)
    print(f"  THROUGH_BALL events        {len(tb_events)}")
    for k, v in by_auth.most_common():
        print(f"    {k:24s} {v:4d}"
              f"  ({100.0 * v / max(1, len(tb_events)):5.1f}%)")
    ok = sum(1 for e in tb_events if e[4])
    print(f"  completed                  {ok}"
          f"  ({100.0 * ok / max(1, len(tb_events)):.1f}%)")
    print("  by distance:")
    for k, v in Counter(_distance_band(e[3]) for e in tb_events).most_common():
        print(f"    {k:24s} {v:4d}")
    print("  by opening team:")
    for k, v in Counter(e[1] for e in tb_events).most_common():
        print(f"    {k:24s} {v:4d}")
    print("  by passer position:")
    pos_of = {}
    for d in DECISIONS:
        pos_of.setdefault(d["player"], d["position"])
    for k, v in Counter(pos_of.get(e[2], "?") for e in tb_events).most_common():
        print(f"    {k:24s} {v:4d}")

    # ── 5. the whole intent mix, for reference ────────────────────
    print("\n  === 5. INTENT MIX (all decisions) ===", flush=True)
    for name, c in Counter(d["intent"] for d in DECISIONS).most_common(12):
        print(f"    {name:26s} {c:4d}  ({100.0 * c / n_dec:5.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
