#!/usr/bin/env python
"""Aggregate the press / GK-read gate sweep.

Reads the JSONL written by the background sweep (one line per match:
``arm<TAB>json``) and reports per-arm means plus PAIRED deltas against
``base`` per seed -- paired, because the same seed under two arms is the only
comparison that cancels the match-level chaos.

Usage:
    .venv\\Scripts\\python.exe tools\\diag\\_gate_press_gk.py <path.jsonl>
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict


def _num(m, path, default=0.0):
    cur = m
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur if isinstance(cur, (int, float)) else default


def _metrics(rec):
    ev = rec.get("events", {})
    xg = rec.get("xg", [0.0, 0.0])
    return {
        "goals": rec.get("score", [0, 0])[0] + rec.get("score", [0, 0])[1],
        "gd_home": rec.get("score", [0, 0])[0] - rec.get("score", [0, 0])[1],
        "shots": rec.get("shots", 0),
        "xg": float(xg[0]) + float(xg[1]),
        "press": ev.get("PRESS", 0),
        "press_succ": ev.get("PRESS_SUCCESS", 0),
        "tackle_won": ev.get("TACKLE_WON", 0),
        "interception": ev.get("INTERCEPTION", 0),
        "block": ev.get("BLOCK", 0),
        "save": ev.get("SAVE", 0),
        "own_goal": ev.get("OWN_GOAL", 0),
        "throw_in": ev.get("THROW_IN", 0),
        "clearance": ev.get("CLEARANCE", 0),
        "possession": rec.get("possession", 0.0),
    }


KEYS = ("goals", "gd_home", "shots", "xg", "press", "press_succ",
        "tackle_won", "interception", "block", "save", "own_goal",
        "throw_in", "clearance", "possession")


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: _gate_press_gk.py <jsonl>")
        return 2
    by_arm = defaultdict(dict)        # arm -> seed -> metrics
    with open(sys.argv[1], encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            arm, _, raw = line.partition("\t")
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            by_arm[arm][int(rec.get("seed", -1))] = _metrics(rec)
    if not by_arm:
        print("no rows")
        return 1

    print(f"{'arm':<8}{'n':>3}", end="")
    for k in KEYS:
        print(f"{k:>12}", end="")
    print()
    for arm in sorted(by_arm):
        seeds = by_arm[arm]
        n = len(seeds)
        print(f"{arm:<8}{n:>3}", end="")
        for k in KEYS:
            mean = sum(s[k] for s in seeds.values()) / max(1, n)
            print(f"{mean:>12.2f}", end="")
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
                print(f"  {k:<12} {mean:>+9.2f}   {better} better / "
                      f"{worse} worse / {level} level")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
