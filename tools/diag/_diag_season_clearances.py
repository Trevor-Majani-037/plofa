#!/usr/bin/env python
"""Season clearance census by matchday, from the stored match outputs.

Answers a plain question with the real artefacts: as the season ran, did the
shipped clearance stack move team clearance volume, individual top-man volume,
or concentration - and on which matchdays could it have, given the levers were
developed on 2026-12-07/08?

Reads every ``plofa_output/<Home>_vs_<Away>_MD<N>/<...>.json`` and aggregates

  * clearances per team-match, and the distribution across matchdays
  * top man in each team-match, and his share of the team's clearances
  * the position mix of clearances (CB / FB / CDM-CM / other / GK)

by MATCHDAY, so a step change attributable to a flag shows up as a step change
between rows rather than as an average.

Run: .venv\\Scripts\\python.exe tools/diag/_diag_season_clearances.py
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "plofa_output")

MD_RE = re.compile(r"_MD(\d+)$")

POS_BUCKET = {
    "CB": "CB",
    "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB",
    "CDM": "CDM", "DM": "CDM", "CM": "CDM",
    "CAM": "other", "LM": "other", "RM": "other",
    "LW": "other", "RW": "other", "ST": "other", "CF": "other",
    "GK": "GK",
}


def _bucket(pos: str) -> str:
    return POS_BUCKET.get(pos, "other")


def _load_match(path: str):
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    players = d.get("players") or {}
    per_team = defaultdict(list)
    for p in players.values():
        team = p.get("team")
        if team is None or not p.get("is_starter", True) and p.get("minutes_played", 0) <= 0:
            continue
        per_team[team].append(p)
    return per_team


def main() -> int:
    rows = []
    for name in sorted(os.listdir(OUT)):
        m = MD_RE.search(name)
        if not m:
            continue
        md = int(m.group(1))
        d = os.path.join(OUT, name)
        if not os.path.isdir(d):
            continue
        js = [f for f in os.listdir(d)
              if f.endswith(".json") and not f.endswith(("_brain_report.json",
                                                          "_brain_trace.json"))
              and f != "replay.json"]
        if not js:
            continue
        # newest file in the dir = when the match was produced
        stamp = max(os.path.getmtime(os.path.join(d, f)) for f in os.listdir(d))
        for team, plist in _load_match(os.path.join(d, js[0])).items():
            tot = 0
            mix = Counter()
            best, best_c = None, -1
            for p in plist:
                c = int(p.get("clearances", 0) or 0)
                tot += c
                mix[_bucket(p.get("position", ""))] += c
                if c > best_c:
                    best, best_c = p, c
            if tot <= 0 or best is None:
                continue
            rows.append({
                "md": md,
                "match": name,
                "team": team,
                "total": tot,
                "top": best_c,
                "top_name": best.get("player", "?"),
                "top_pos": best.get("position", "?"),
                "share": 100.0 * best_c / tot,
                "mix": mix,
                "stamp": stamp,
            })

    if not rows:
        print("no stored matches found")
        return 1

    print(f"{'MD':>3} {'matches':>7} {'clr/team':>9} {'top mean':>9} "
          f"{'top max':>8} {'share%':>7} {'CB%':>6} {'FB%':>6} {'CDM%':>6} "
          f"{'other%':>7}")
    by_md = defaultdict(list)
    for r in rows:
        by_md[r["md"]].append(r)
    for md in sorted(by_md):
        rs = by_md[md]
        n = len(rs)
        tot = sum(r["total"] for r in rs) / n
        top = sum(r["top"] for r in rs) / n
        tmax = max(r["top"] for r in rs)
        share = sum(r["share"] for r in rs) / n
        mix = Counter()
        for r in rs:
            mix.update(r["mix"])
        s = sum(mix.values()) or 1
        print(f"{md:>3} {n:>7} {tot:>9.2f} {top:>9.2f} {tmax:>8} "
              f"{share:>7.1f} {100*mix['CB']/s:>6.1f} {100*mix['FB']/s:>6.1f} "
              f"{100*mix['CDM']/s:>6.1f} {100*mix['other']/s:>7.1f}")

    n = len(rows)
    print(f"\n  season: {n} team-matches")
    print(f"  clearances/team  {sum(r['total'] for r in rows)/n:.2f}")
    print(f"  top man mean/max {sum(r['top'] for r in rows)/n:.2f} / "
          f"{max(r['top'] for r in rows)}")
    print(f"  top share mean   {sum(r['share'] for r in rows)/n:.1f}%")
    season_best = max(rows, key=lambda r: r["top"])
    print(f"  best individual  {season_best['top']} - {season_best['top_name']} "
          f"({season_best['top_pos']}, {season_best['team']}, "
          f"MD{season_best['md']})")

    # Regime check: is the newest matchday inside the range the earlier ones
    # already spanned (noise), or outside it (a step change)?
    latest = max(by_md)
    old = [r for r in rows if r["md"] < latest]
    cur = by_md[latest]

    def _agg(rs):
        n = max(1, len(rs))
        mix = Counter()
        for r in rs:
            mix.update(r["mix"])
        tot = sum(mix.values()) or 1
        return {
            "n": len(rs),
            "clr": sum(r["total"] for r in rs) / n,
            "top": sum(r["top"] for r in rs) / n,
            "share": sum(r["share"] for r in rs) / n,
            "cb": 100.0 * mix["CB"] / tot,
        }

    a, b = _agg(old), _agg(cur)
    print(f"\n  === MD1-{latest-1} vs MD{latest} ===")
    print(f"  {'measure':18s} {'before':>9} {'MD' + str(latest):>9}")
    for k, label in (("clr", "clearances/team"), ("top", "top man mean"),
                     ("share", "top share %"), ("cb", "CB share %")):
        print(f"  {label:18s} {a[k]:>9.2f} {b[k]:>9.2f}")
    # per-matchday spread of the earlier regime, so 'noise' is defined
    for k, label in (("clr", "clearances/team"), ("top", "top man mean"),
                     ("share", "top share %"), ("cb", "CB share %")):
        vals = [_agg(by_md[md])[k] for md in sorted(by_md) if md < latest]
        print(f"  {label:18s} prior MD range {min(vals):.2f}..{max(vals):.2f}")

    # How do volume and concentration interact? A high-volume match is not
    # enough on its own if the clearances spread across the back line.
    print(f"\n  === volume vs concentration (all {len(rows)} team-matches) ===")
    buckets = [(0, 9), (10, 14), (15, 19), (20, 24), (25, 999)]
    print(f"  {'team clearances':16s} {'n':>4} {'top mean':>9} {'share%':>7} "
          f"{'CB%':>6}")
    for lo, hi in buckets:
        rs = [r for r in rows if lo <= r["total"] <= hi]
        if not rs:
            continue
        mix = Counter()
        for r in rs:
            mix.update(r["mix"])
        s = sum(mix.values()) or 1
        label = f"{lo}-{hi}" if hi < 999 else f"{lo}+"
        print(f"  {label:16s} {len(rs):>4} "
              f"{sum(r['top'] for r in rs)/len(rs):>9.2f} "
              f"{sum(r['share'] for r in rs)/len(rs):>7.1f} "
              f"{100*mix['CB']/s:>6.1f}")
    print("\n  === the joint tail: does volume ever meet share? ===")
    for tot_cut in (25, 30):
        for sh_cut in (30.0, 35.0):
            c = [r for r in rows
                 if r["total"] >= tot_cut and r["share"] >= sh_cut]
            print(f"  total >= {tot_cut} AND share >= {sh_cut:.0f}%: "
                  f"{len(c)} team-matches")
            for r in sorted(c, key=lambda r: -r["top"])[:3]:
                print(f"     {r['top']:2d} {r['top_name'][:20]:20s} "
                      f"({r['top_pos']:3s}) {r['team']:14s} MD{r['md']:<2d} "
                      f"{r['share']:.0f}% of {r['total']}")
    hi = [r for r in rows if r["total"] >= 25]
    if hi:
        print(f"  highest-volume games (n={len(hi)}): max top "
              f"{max(r['top'] for r in hi)}, max share "
              f"{max(r['share'] for r in hi):.1f}%")
        best_share = max(r["share"] for r in hi) / 100.0
        print(f"  best high-volume share applied to the season's max total "
              f"({max(r['total'] for r in rows)}): "
              f"{max(r['total'] for r in rows) * best_share:.1f}")

    post = [r for r in rows if r["md"] >= 13]
    pre = [r for r in rows if r["md"] < 13]
    hi_post = [r for r in post if r["total"] >= 20]
    if hi_post:
        print(f"\n  MD13+ team-matches with >=20 clearances: {len(hi_post)}")
        for r in sorted(hi_post, key=lambda r: -r["total"]):
            print(f"    {r['team']:14s} {r['total']:3d} clr, top "
                  f"{r['top']:2d} ({r['top_name'][:20]}, {r['share']:.0f}%)")
    print(f"\n  pre-stack (MD1-12): {len(pre)} team-matches, "
          f"top man mean {sum(r['top'] for r in pre)/max(1,len(pre)):.2f}, "
          f"share {sum(r['share'] for r in pre)/max(1,len(pre)):.1f}%")
    print(f"  post-stack (MD13+): {len(post)} team-matches, "
          f"top man mean {sum(r['top'] for r in post)/max(1,len(post)):.2f}, "
          f"share {sum(r['share'] for r in post)/max(1,len(post)):.1f}%")

    print("\n  === top 10 individual clearance performances ===")
    for r in sorted(rows, key=lambda r: -r["top"])[:10]:
        print(f"  {r['top']:2d}  {r['top_name'][:22]:22s} ({r['top_pos']:3s}) "
              f"{r['team']:14s} MD{r['md']:<2d} {r['share']:5.1f}% of {r['total']:2d}")

    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--detail", type=int, default=0,
                    help="print per-team rows for this matchday")
    ns, _ = ap.parse_known_args()
    if ns.detail:
        print(f"\n  --- MD{ns.detail} per team ---")
        import datetime as _dt
        for r in sorted(by_md.get(ns.detail, []), key=lambda r: r["match"]):
            when = _dt.datetime.fromtimestamp(r["stamp"]).strftime("%Y-%m-%d %H:%M")
            print(f"  {r['team']:14s} clr {r['total']:3d}  top {r['top']:2d} "
                  f"{r['top_name'][:22]:22s} ({r['top_pos']:3s}) "
                  f"{r['share']:5.1f}%  [{when}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
