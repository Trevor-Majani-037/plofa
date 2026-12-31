#!/usr/bin/env python
"""One-match wiring probe for the player-read shape layer (PLOFA_SHAPE_READ).

ONE MATCH PER PROCESS.  Arms:

    off   PLOFA_SHAPE_READ=0  (legacy byte-identical path)
    on    PLOFA_SHAPE_READ=1  (player-read shape discipline)

Prints one JSON line: score, xG, shots, event census, shape_read probe
counter breakdown and swallowed-exception count.

Run:
    .venv\\Scripts\\python.exe tools/diag/_diag_shape_read.py --arm on --seed 123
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

ARMS = {"off": "0", "on": "1"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=tuple(ARMS), default="off")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    if ARMS[args.arm] == "0":
        os.environ["PLOFA_SHAPE_READ"] = "0"
    else:
        os.environ.pop("PLOFA_SHAPE_READ", None)

    from duel_audit import build_match
    import shape_read as sr

    sr._SHAPE_PROBE["reads"] = 0
    sr._SHAPE_PROBE["read_none"] = 0
    sr._SHAPE_PROBE["decisions"] = {}
    sr._SHAPE_PROBE["errors"] = 0

    engine, _squads = build_match(args.seed)
    with contextlib.redirect_stdout(io.StringIO()):
        res = engine.simulate()
    tl = list(res.timeline)

    ev = Counter(e.event_type.name for e in tl)
    out = {
        "arm": args.arm,
        "seed": args.seed,
        "score": [int(res.home_goals), int(res.away_goals)],
        "xg": [round(float(res.home_xg), 2), round(float(res.away_xg), 2)],
        "shots": (ev["SHOT_ON_TARGET"] + ev["SHOT_OFF_TARGET"]
                  + ev["SHOT_BLOCKED"] + ev["GOAL"]),
        "possession": round(float(res.home_possession_pct), 1),
        "events": {
            "PASS": ev["PASS"],
            "TURNOVER": ev["TURNOVER"],
            "PRESS": ev["PRESS"],
            "TACKLE_WON": ev["TACKLE_WON"],
            "INTERCEPTION": ev["INTERCEPTION"],
            "CLEARANCE": ev["CLEARANCE"],
            "SHOT_ON_TARGET": ev["SHOT_ON_TARGET"],
            "SHOT_OFF_TARGET": ev["SHOT_OFF_TARGET"],
        },
        "shape_probe": {
            "reads": sr._SHAPE_PROBE["reads"],
            "read_none": sr._SHAPE_PROBE["read_none"],
            "errors": sr._SHAPE_PROBE["errors"],
            "decisions": dict(sr._SHAPE_PROBE["decisions"]),
        },
    }
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
