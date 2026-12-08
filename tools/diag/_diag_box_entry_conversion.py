#!/usr/bin/env python
"""Do box ENTRIES convert into CLEARANCES, or into something else?

The obvious objection to "attacks die in midfield": goals are scored in the
box, so the box IS entered. This script tests that directly on the stored
season (no simulation) by pairing each team's DEFENSIVE volume with the
OPPONENT's attacking volume in the same match:

    team A's clearances  vs  team B's touches_opp_box / passes_opp_box /
                             crosses / corners / shots_inside_box

If the box is entered often and clearances still do not follow, then the
engine is resolving box entries into shots/saves/blocks instead of a
defender's touch - which is a *conversion* problem, not a penetration one.

Also prints the same volume as a rate per 100 opponent box touches, so the
engine can be compared with the real-football ratio (~0.7-0.9 clearances per
opponent box touch for a side under normal pressure).

Run: .venv\\Scripts\\python.exe tools/diag/_diag_box_entry_conversion.py
"""
from __future__ import annotations

import json
import math
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "plofa_output")
MD_RE = re.compile(r"_MD(\d+)$")


def _num(p, key):
    try:
        return float(p.get(key, 0) or 0)
    except (TypeError, ValueError):
        return 0.0


def _team_totals(plist):
    return {
        "clearances": sum(_num(p, "clearances") for p in plist),
        "blocks": sum(_num(p, "blocks") for p in plist),
        "interceptions": sum(_num(p, "interceptions") for p in plist),
        "aerials": sum(_num(p, "aerial_duels_att") for p in plist),
        "aerials_won": sum(_num(p, "aerial_duels_won") for p in plist),
        "shots": sum(_num(p, "shots_on_target") + _num(p, "shots_off_target")
                     + _num(p, "shots_blocked_att") for p in plist),
        "shots_box": sum(_num(p, "shots_inside_box") for p in plist),
        "goals": sum(_num(p, "goals") for p in plist),
        "box_touches": sum(_num(p, "touches_opp_box") for p in plist),
        "box_passes": sum(_num(p, "passes_opp_box") for p in plist),
        "box_carries": sum(_num(p, "carries_opp_box") for p in plist),
        "crosses_op": sum(_num(p, "crosses_open_play_att") for p in plist),
        "crosses_corner": sum(_num(p, "crosses_corners_att") for p in plist),
        "crosses_box": sum(_num(p, "crosses_box_att") for p in plist),
        "saves_box": sum(_num(p, "saves_inside_box") for p in plist),
    }


def _pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def main() -> int:
    samples = []
    for name in sorted(os.listdir(OUT)):
        if not MD_RE.search(name):
            continue
        d = os.path.join(OUT, name)
        if not os.path.isdir(d):
            continue
        js = [f for f in os.listdir(d)
              if f.endswith(".json") and not f.endswith(("_brain_report.json",
                                                          "_brain_trace.json"))
              and f != "replay.json"]
        if not js:
            continue
        with open(os.path.join(d, js[0]), encoding="utf-8") as fh:
            data = json.load(fh)
        by_team = {}
        for p in (data.get("players") or {}).values():
            t = p.get("team")
            if t is None:
                continue
            by_team.setdefault(t, []).append(p)
        if len(by_team) != 2:
            continue
        teams = list(by_team)
        a, b = teams[0], teams[1]
        A, B = _team_totals(by_team[a]), _team_totals(by_team[b])
        # A defends against B's attacks
        samples.append({"atk": A, "def_": B})
        samples.append({"atk": B, "def_": A})

    n = len(samples)
    if not n:
        print("no stored matches")
        return 1

    print(f"  stored team-matches: {n}")

    def mean(key, side):
        return sum(s[side][key] for s in samples) / n

    keys = ["clearances", "blocks", "interceptions", "aerials", "aerials_won",
            "shots", "shots_box", "goals", "box_touches", "box_passes",
            "box_carries", "crosses_op", "crosses_corner", "crosses_box",
            "saves_box"]
    print("\n  === per team-match (both sides of the ledger) ===")
    print(f"  {'measure':16s} {'mean':>8}")
    for k in keys:
        print(f"  {k:16s} {mean(k, 'atk'):>8.2f}")

    print("\n  === what predicts a team's CLEARANCES? ===")
    print("  (correlated against the OPPONENT's attacking volume)")
    y = [s["def_"]["clearances"] for s in samples]
    for k in ["box_touches", "box_passes", "box_carries", "shots",
              "shots_box", "crosses_op", "crosses_corner", "crosses_box",
              "aerials", "saves_box"]:
        x = [s["atk"][k] for s in samples]
        print(f"  opponent {k:16s} r = {_pearson(x, y):+.3f}")

    print("\n  === conversion: per 100 OPPONENT box touches ===")
    bt = sum(s["atk"]["box_touches"] for s in samples) or 1
    for k in ["clearances", "blocks", "interceptions", "aerials", "shots",
              "shots_box", "goals", "saves_box", "crosses_box"]:
        v = sum(s["def_"][k] if k not in ("shots", "shots_box", "goals",
                                          "saves_box", "crosses_box")
                else s["atk"][k] for s in samples)
        print(f"  {k:16s} {100.0 * v / bt:>7.2f}")

    print("\n  === the same ratio per match, as a distribution ===")
    ratios = []
    for s in samples:
        bt2 = s["atk"]["box_touches"]
        if bt2 >= 5:
            ratios.append(s["def_"]["clearances"] / bt2)
    if ratios:
        ratios.sort()
        print(f"  clearances / opponent box touch: median {ratios[len(ratios)//2]:.2f}"
              f"  mean {sum(ratios)/len(ratios):.2f}"
              f"  n={len(ratios)}")

    print("\n  === how much headroom does the season actually have? ===")
    team_clr = sorted(s["def_"]["clearances"] for s in samples)
    n_t = len(team_clr)

    def pct(vals, q):
        return vals[min(len(vals) - 1, int(q * (len(vals) - 1)))]

    print(f"  team clearances  p50 {pct(team_clr, .5):.0f}  p90 "
          f"{pct(team_clr, .9):.0f}  p95 {pct(team_clr, .95):.0f}  max "
          f"{team_clr[-1]:.0f}")
    for cut in (20, 25, 30, 35):
        c = sum(1 for v in team_clr if v >= cut)
        print(f"  team-matches with >= {cut:2d} clearances: {c:3d} "
              f"({100.0 * c / n_t:.1f}%)")
    print(f"  team clearances needed for an individual 18 at 60% share: "
          f"{18 / 0.6:.0f}")
    print(f"  ... at 70% share: {18 / 0.7:.0f}"
          f"   at 80% share: {18 / 0.8:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
