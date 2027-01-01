#!/usr/bin/env python
"""Paired gate for offensive player authority (one match per process).

Arms:
    off         legacy (both new flags unset/OFF)
    shot_v2     PLOFA_SHOT_SELECTION_V2=1 only
    attack      PLOFA_ATTACK_AUTHORITY=1 PLOFA_SHOT_SELECTION_V2=1

Reports canonical shot accounting, pass/receiver ownership, and the
attacking_authority probe as one JSON line.

Run one arm/seed per child process, e.g.:
    .venv\\Scripts\\python.exe -X utf8 tools\\diag\\_gate_attack_authority.py --arm off --seed 123
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("off", "shot_v2", "attack"), default="off")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--no-learning", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.no_learning:
        os.environ["PLOFA_PLAYER_LEARNING"] = "0"
    if args.arm == "off":
        os.environ["PLOFA_ATTACK_AUTHORITY"] = "0"
        os.environ["PLOFA_SHOT_SELECTION_V2"] = "0"
    elif args.arm == "shot_v2":
        os.environ["PLOFA_ATTACK_AUTHORITY"] = "0"
        os.environ["PLOFA_SHOT_SELECTION_V2"] = "1"
    else:
        os.environ["PLOFA_ATTACK_AUTHORITY"] = "1"
        os.environ["PLOFA_SHOT_SELECTION_V2"] = "1"

    from duel_audit import build_match
    import shot_accounting as sa
    import attacking_authority as aa

    aa.reset_probe()
    engine, _ = build_match(args.seed)
    engine.quiet = True
    with contextlib.redirect_stdout(io.StringIO()):
        res = engine.simulate()
    tl = list(res.timeline)

    ev = Counter()
    target_auth = Counter()
    shot_gate = Counter()
    for e in tl:
        ev[e.event_type.name] += 1
        md = getattr(e, "metadata", None) or {}
        ta = md.get("target_authority")
        if ta:
            target_auth[ta] += 1
        sg = md.get("shot_gate")
        if isinstance(sg, dict):
            shot_gate["v2" if sg.get("selection_v2") else "legacy"] += 1

    sh = sa.summary(tl)
    out = {
        "arm": args.arm,
        "seed": args.seed,
        "score": [int(res.home_goals), int(res.away_goals)],
        "xg": [round(float(res.home_xg), 3), round(float(res.away_xg), 3)],
        "shots_raw": (ev["SHOT_ON_TARGET"] + ev["SHOT_OFF_TARGET"]
                      + ev["SHOT_BLOCKED"] + ev["HIT_WOODWORK"]),
        "shots_canonical": sh["shots"],
        "sot_canonical": sh["shots_on_target"],
        "inside_box": sh["inside_box"],
        "xg_canonical": sh["xg"],
        "invariant_failures": sh["invariant_failures"],
        "passes": ev["PASS"] + ev["PROGRESSIVE_PASS"],
        "turnovers": ev["TURNOVER"],
        "target_authority": dict(target_auth),
        "shot_gate": dict(shot_gate),
        "probe": aa.probe_snapshot(),
    }
    line = json.dumps(out, sort_keys=True)
    print(line)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(line + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
