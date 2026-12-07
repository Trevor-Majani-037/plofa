#!/usr/bin/env python
"""Why does no PLOFA player ever reach ~18 clearances in a match?

Census of WHERE a CLEARANCE can come from, and how much of each source a
match actually produces. Uses tests/duel_audit.build_match (Oxton vs
Natrican) because Oxton is the 0-10 / 30-goals-conceded side: the siege
fixture that should look like Crystal Palace under pressure.

Arms (env-gated so the same process can be run twice by the shell):
  PLOFA_FLANK_BOX_SUPPRESS=0.12 (default) — shipped behaviour
  PLOFA_FLANK_BOX_SUPPRESS=1.0            — flank carrier may aim into the box

Run:  python tools/diag/_diag_clearance_volume.py --matches 3 --seed 123
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from match_engine import EventType          # noqa: E402
from duel_audit import build_match, HOME, AWAY  # noqa: E402


def run_one(seed: int) -> dict:
    engine, squads = build_match(seed)
    result = engine.simulate()
    tl = list(result.timeline)

    ev = Counter()
    cross_by_pos = Counter()
    # clearance attribution
    per_player = defaultdict(int)
    per_team = Counter()
    per_pos_team = defaultdict(Counter)
    clr_kind = Counter()
    clr_src = Counter()
    clr_top = defaultdict(int)

    pos_of = {}
    team_of = {}
    for team, sq in squads.items():
        for p in list(sq.get("starters", [])) + list(sq.get("substitutes", [])):
            pos_of[p.name] = p.position
            team_of[p.name] = team

    for e in tl:
        et = e.event_type
        ev[et.name] += 1
        if et in (EventType.CROSS_ATTEMPT, EventType.CROSS_SUCCESS):
            cross_by_pos[pos_of.get(e.player, "?")] += 1
        if et == EventType.CLEARANCE:
            md = e.metadata or {}
            per_player[e.player] += 1
            per_team[e.team] += 1
            per_pos_team[e.team][pos_of.get(e.player, "?")] += 1
            clr_kind[md.get("clearance_type", "?")] += 1
            if md.get("from_cross"):
                clr_src["open_play_cross"] += 1
            elif md.get("from_failed_clearance"):
                clr_src["corner"] += 1
            elif md.get("long_throw_box_scramble"):
                clr_src["long_throw"] += 1
            else:
                clr_src["set_piece/other"] += 1

    # top 3 clearance men per team
    tops = {}
    for team in (HOME, AWAY):
        men = sorted(((n, c) for n, c in per_player.items()
                      if team_of.get(n) == team), key=lambda kv: -kv[1])
        tops[team] = men[:3]

    return {
        "goals": (int(result.home_goals), int(result.away_goals)),
        "possession": float(result.home_possession_pct),
        "shots": ev["SHOT_ON_TARGET"] + ev["SHOT_OFF_TARGET"] + ev["SHOT_BLOCKED"] + ev["GOAL"],
        "cross": ev["CROSS_ATTEMPT"],
        "corner": ev["CORNER_WON"],
        "aerial": ev["AERIAL_DUEL"],
        "clear_total": ev["CLEARANCE"],
        "per_team": dict(per_team),
        "per_pos": {t: dict(c) for t, c in per_pos_team.items()},
        "kind": dict(clr_kind),
        "src": dict(clr_src),
        "tops": tops,
        "cross_by_pos": dict(cross_by_pos),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=3)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    arm = os.environ.get("PLOFA_FLANK_BOX_SUPPRESS", "0.12")
    print(f"\n=== ARM flank-box-suppress = {arm} | {args.matches} matches "
          f"| {HOME} (home) vs {AWAY} ===", flush=True)

    agg = Counter()
    rows = []
    for m in range(args.matches):
        sd = args.seed + m * 100
        r = run_one(sd)
        rows.append(r)
        for k in ("cross", "corner", "aerial", "clear_total", "shots"):
            agg[k] += r[k]
        print(f"  seed {sd}: {r['goals'][0]}-{r['goals'][1]}  "
              f"poss {r['possession']:.1f}%  shots {r['shots']}  "
              f"crosses {r['cross']}  corners {r['corner']}  "
              f"clear {r['clear_total']} {r['per_team']}")
        for t, men in r["tops"].items():
            print(f"      {t}: {men}")

    n = len(rows)
    print(f"\n  --- means per match ---")
    print(f"  shots {agg['shots']/n:.1f} | crosses {agg['cross']/n:.1f} | "
          f"corners {agg['corner']/n:.1f} | aerials {agg['aerial']/n:.1f} | "
          f"clearances {agg['clear_total']/n:.1f}")
    kind = Counter()
    src = Counter()
    px = Counter()
    for r in rows:
        kind.update(r["kind"])
        src.update(r["src"])
        px.update(r["cross_by_pos"])
    print(f"  clearance kind: {dict(kind)}")
    print(f"  clearance source: {dict(src)}")
    print(f"  crosses by position: {dict(px)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
