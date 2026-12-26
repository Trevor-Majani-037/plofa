#!/usr/bin/env python
"""Aggregate the defensive-ownership / contain gate JSONL.

Input lines: ``arm<TAB>json`` (or plain json with an ``arm`` field).
Reports per-arm means and PAIRED deltas vs ``base`` per seed.

Usage:
    .venv\\Scripts\\python.exe tools/diag/_gate_def_ownership_agg.py <path.jsonl>
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict


def _metrics(rec):
    ev = rec.get("events", {})
    score = rec.get("score", [0, 0])
    xg = rec.get("xg", [0.0, 0.0])
    own = rec.get("ownership", {})
    probe = own.get("probe", {})
    duel = rec.get("duel", {})
    zs = rec.get("zero_sum", {})
    teams = list(duel.values())
    return {
        "goals": score[0] + score[1],
        "gd_home": score[0] - score[1],
        "shots": rec.get("shots", 0),
        "xg": float(xg[0]) + float(xg[1]),
        "possession": rec.get("possession", 0.0),
        "press": ev.get("PRESS", 0),
        "tackle_won": ev.get("TACKLE_WON", 0),
        "tackle_lost": ev.get("TACKLE_LOST", 0),
        "interception": ev.get("INTERCEPTION", 0),
        "clearance": ev.get("CLEARANCE", 0),
        "block": ev.get("BLOCK", 0),
        "foul": ev.get("FOUL_COMMITTED", 0),
        "throw_in": ev.get("THROW_IN", 0),
        "corner": ev.get("CORNER_WON", 0),
        "save": ev.get("SAVE", 0),
        "own_goal": ev.get("OWN_GOAL", 0),
        "ground_duels": sum(t.get("ground_att", 0) for t in teams),
        "aerial_duels": sum(t.get("aerial_att", 0) for t in teams),
        "zs_abs": sum(abs(v) for v in zs.values()),
        "own_events": own.get("events_with_owner", 0),
        "own_mismatch": own.get("owner_mismatch", 0),
        "owner_selected": probe.get("owner_selected", 0),
        "owner_fallback": probe.get("owner_fallback", 0),
        "contain": probe.get("contain", 0),
    }


KEYS = ("goals", "gd_home", "shots", "xg", "possession", "press",
        "tackle_won", "tackle_lost", "interception", "clearance", "block",
        "foul", "throw_in", "corner", "save", "own_goal", "ground_duels",
        "aerial_duels", "zs_abs", "own_events", "own_mismatch",
        "owner_selected", "owner_fallback", "contain")


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: _gate_def_ownership_agg.py <jsonl>")
        return 2
    by_arm = defaultdict(dict)
    with open(sys.argv[1], encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            arm, _, raw = line.partition("\t")
            try:
                rec = json.loads(raw if raw else arm)
            except json.JSONDecodeError:
                continue
            if not raw:
                arm = rec.get("arm", "?")
            by_arm[arm][int(rec.get("seed", -1))] = _metrics(rec)
    if not by_arm:
        print("no rows")
        return 1

    print(f"{'arm':<9}{'n':>3}", end="")
    for k in KEYS:
        print(f"{k:>14}", end="")
    print()
    for arm in sorted(by_arm):
        seeds = by_arm[arm]
        n = len(seeds)
        print(f"{arm:<9}{n:>3}", end="")
        for k in KEYS:
            mean = sum(s[k] for s in seeds.values()) / max(1, n)
            print(f"{mean:>14.2f}", end="")
        print()

    base = by_arm.get("base", {})
    if base:
        print("\nPAIRED vs base (mean delta, better/worse/level by sign)")
        for arm in sorted(by_arm):
            if arm == "base":
                continue
            seeds = by_arm[arm]
            common = sorted(set(seeds) & set(base))
            if not common:
                continue
            print(f"\n{arm} (n={len(common)})")
            for k in KEYS:
                deltas = [seeds[s][k] - base[s][k] for s in common]
                mean = sum(deltas) / len(deltas)
                better = sum(1 for d in deltas if d > 0)
                worse = sum(1 for d in deltas if d < 0)
                level = len(deltas) - better - worse
                print(f"  {k:<14} {mean:>+10.2f}   {better} up / "
                      f"{worse} down / {level} level")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
