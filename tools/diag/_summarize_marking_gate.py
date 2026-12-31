#!/usr/bin/env python
"""Summarize marking-system gate JSONs (one file per match/arm)."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict


def _load(path):
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                return json.loads(line)
    return None


def _f(v):
    try:
        return float(v)
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="brains_v9/_gate_marking")
    ap.add_argument("--seeds", default="123,223,323,423")
    ap.add_argument("--arms", default="off,zonal,man,hybrid")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    rows = []
    for s in seeds:
        for a in arms:
            p = os.path.join(args.dir, f"s{s}_{a}.json")
            if not os.path.exists(p):
                print(f"MISSING {p}")
                continue
            d = _load(p)
            if d:
                rows.append(d)

    by_arm = defaultdict(list)
    for r in rows:
        by_arm[r.get("arm")].append(r)

    metrics = [
        ("score_h", lambda r: r["score"][0]),
        ("score_a", lambda r: r["score"][1]),
        ("goals", lambda r: r["score"][0] + r["score"][1]),
        ("xg", lambda r: sum(r.get("xg", [0, 0]))),
        ("shots", lambda r: sum(r.get("shots", [0, 0]))),
        ("pos_home", lambda r: r.get("possession_home")),
        ("PASS", lambda r: r.get("events", {}).get("PASS")),
        ("TURNOVER", lambda r: r.get("events", {}).get("TURNOVER")),
        ("PRESS", lambda r: r.get("events", {}).get("PRESS")),
        ("TACKLE_WON", lambda r: r.get("events", {}).get("TACKLE_WON")),
        ("INTERCEPTION", lambda r: r.get("events", {}).get("INTERCEPTION")),
        ("CLEARANCE", lambda r: r.get("events", {}).get("CLEARANCE")),
        ("FOUL", lambda r: r.get("events", {}).get("FOUL_COMMITTED")),
        ("mark_nearest_dist", lambda r: r.get("marking", {}).get("mark_nearest_dist")),
        ("mark_tight_frac", lambda r: r.get("marking", {}).get("mark_tight_frac")),
        ("mark_goalside_frac", lambda r: r.get("marking", {}).get("mark_goalside_frac")),
        ("mark_goalside_m", lambda r: r.get("marking", {}).get("mark_goalside_m")),
        ("mark_pair_count", lambda r: r.get("marking", {}).get("mark_pair_count")),
        ("m_reads", lambda r: r.get("marking_probe", {}).get("reads")),
        ("m_errors", lambda r: r.get("marking_probe", {}).get("errors")),
        ("m_resolves", lambda r: r.get("marking_probe", {}).get("resolves")),
        ("m_claims", lambda r: r.get("marking_probe", {}).get("claims")),
        ("m_handovers", lambda r: r.get("marking_probe", {}).get("handovers")),
        ("m_refresh_missed", lambda r: r.get("marking_probe", {}).get("refresh_missed")),
    ]

    print(f"n_seeds={len(seeds)} seeds={seeds}")
    header = ["arm", "n"] + [m[0] for m in metrics]
    print("\t".join(header))
    for a in arms:
        rs = by_arm.get(a, [])
        row = [a, str(len(rs))]
        for _, fn in metrics:
            vals = [_f(fn(r)) for r in rs]
            vals = [v for v in vals if v is not None]
            row.append("" if not vals else f"{sum(vals)/len(vals):.3f}")
        print("\t".join(row))

    # per-seed scores
    print("\nPER-SEED SCORES")
    for s in seeds:
        parts = [f"seed {s}"]
        for a in arms:
            r = next((x for x in by_arm.get(a, []) if x.get("seed") == s), None)
            if r:
                parts.append(f"{a}={r['score'][0]}-{r['score'][1]}(xg {sum(r.get('xg',[0,0])):.2f} sh {sum(r.get('shots',[0,0]))})")
            else:
                parts.append(f"{a}=MISSING")
        print("  ".join(parts))

    # probe states
    print("\nPROBE STATES (sum over matches)")
    for a in arms:
        rs = by_arm.get(a, [])
        states = defaultdict(int)
        schemes = defaultdict(int)
        for r in rs:
            for k, v in (r.get("marking_probe", {}).get("states") or {}).items():
                states[k] += int(v)
            for k, v in (r.get("marking_probe", {}).get("schemes") or {}).items():
                schemes[k] += int(v)
        print(f"  {a}: schemes={dict(schemes)} states={dict(states)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
