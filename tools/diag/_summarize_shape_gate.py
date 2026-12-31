#!/usr/bin/env python
"""Summarise the paired PLOFA_SHAPE_READ gate output files.

Reads ``brains_v9/_gate_shape_read/s<seed>_<arm>.json`` and prints per-seed
paired values plus OFF/ON means, shape deltas and the decision probe totals.
Read-only; nothing here changes the engine.

Run:
    .venv\\Scripts\\python.exe tools\\diag\\_summarize_shape_gate.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "brains_v9", "_gate_shape_read")


def _load():
    runs = {}
    for path in sorted(glob.glob(os.path.join(DATA, "s*_*.json"))):
        with open(path, encoding="utf-8") as fh:
            rec = json.loads(fh.readline())
        runs[(int(rec["seed"]), rec["arm"])] = rec
    return runs


def _get(rec, dotted):
    cur = rec
    for part in dotted.split("."):
        if cur is None:
            return None
        cur = cur.get(part) if isinstance(cur, dict) else None
    return cur


def _num(v):
    return isinstance(v, (int, float))


def main() -> int:
    runs = _load()
    seeds = sorted({s for (s, a) in runs if (s, "off") in runs and (s, "on") in runs})
    if not seeds:
        print("no paired runs found in", DATA)
        return 1

    metrics = [
        ("score_for_home", lambda r: r["score"][0]),
        ("score_for_away", lambda r: r["score"][1]),
        ("goals_total", lambda r: sum(r["score"])),
        ("xg_home", lambda r: r["xg"][0]),
        ("xg_away", lambda r: r["xg"][1]),
        ("xg_total", lambda r: sum(r["xg"])),
        ("shots_total", lambda r: sum(r["shots"])),
        ("possession_home", lambda r: r["possession_home"]),
        ("PASS", lambda r: r["events"]["PASS"]),
        ("TURNOVER", lambda r: r["events"]["TURNOVER"]),
        ("PRESS", lambda r: r["events"]["PRESS"]),
        ("TACKLE_WON", lambda r: r["events"]["TACKLE_WON"]),
        ("INTERCEPTION", lambda r: r["events"]["INTERCEPTION"]),
        ("CLEARANCE", lambda r: r["events"]["CLEARANCE"]),
        ("BLOCK", lambda r: r["events"]["BLOCK"]),
        ("FOUL_COMMITTED", lambda r: r["events"]["FOUL_COMMITTED"]),
        ("THROW_IN", lambda r: r["events"]["THROW_IN"]),
        ("CORNER_WON", lambda r: r["events"]["CORNER_WON"]),
        ("shot_on_target", lambda r: r["events"]["SHOT_ON_TARGET"]),
        ("shot_off_target", lambda r: r["events"]["SHOT_OFF_TARGET"]),
        ("att_cb_split", lambda r: _get(r, "shape.att_cb_split")),
        ("att_cb_split_ge9", lambda r: _get(r, "shape.att_cb_split_ge9")),
        ("att_fb_touch", lambda r: _get(r, "shape.att_fb_touch")),
        ("att_fb_wide_frac", lambda r: _get(r, "shape.att_fb_wide_frac")),
        ("att_winger_touch", lambda r: _get(r, "shape.att_winger_touch")),
        ("att_winger_wide_frac", lambda r: _get(r, "shape.att_winger_wide_frac")),
        ("def_goalside_frac", lambda r: _get(r, "shape.def_goalside_frac")),
        ("def_goalside_margin_frac", lambda r: _get(r, "shape.def_goalside_margin_frac")),
        ("def_depth_nx", lambda r: _get(r, "shape.def_depth_nx")),
        ("def_level_std", lambda r: _get(r, "shape.def_level_std")),
        ("def_line_width", lambda r: _get(r, "shape.def_line_width")),
        ("shape_errors", lambda r: r.get("shape_errors")),
        ("probe_errors", lambda r: _get(r, "shape_probe.errors")),
        ("probe_read_none", lambda r: _get(r, "shape_probe.read_none")),
    ]

    print(f"paired seeds: {seeds}  (n={len(seeds)})")
    header = f"{'metric':26s} {'OFF':>10s} {'ON':>10s} {'delta':>10s} {'ON better/worse/level':>24s}"
    print(header)
    print("-" * len(header))
    for name, fn in metrics:
        offs, ons = [], []
        up = down = level = 0
        for s in seeds:
            ov, nv = fn(runs[(s, "off")]), fn(runs[(s, "on")])
            if _num(ov):
                offs.append(float(ov))
            if _num(nv):
                ons.append(float(nv))
            if _num(ov) and _num(nv):
                if nv > ov + 1e-9:
                    up += 1
                elif nv < ov - 1e-9:
                    down += 1
                else:
                    level += 1
        if not offs or not ons:
            continue
        om = sum(offs) / len(offs)
        nm = sum(ons) / len(ons)
        print(f"{name:26s} {om:10.3f} {nm:10.3f} {nm - om:+10.3f} {up:>8d}/{down:<8d}/{level:<6d}")

    print("\nper-seed outcomes (off -> on):")
    for s in seeds:
        o, n = runs[(s, "off")], runs[(s, "on")]
        print(
            f"  seed {s}: {o['score'][0]}-{o['score'][1]} -> {n['score'][0]}-{n['score'][1]}"
            f"  xG {o['xg'][0]:.2f}/{o['xg'][1]:.2f} -> {n['xg'][0]:.2f}/{n['xg'][1]:.2f}"
            f"  shots {sum(o['shots'])} -> {sum(n['shots'])}"
        )

    # required HTML attribute name
    probe_keys = ["reads", "read_none", "errors", "cover_opp", "cover_fired",
                  "recover_arrived", "recover_reset"]
    print("\nprobe totals ON:")
    totals = defaultdict(int)
    decisions = defaultdict(int)
    for s in seeds:
        r = runs[(s, "on")]
        for k in probe_keys:
            totals[k] += int(_get(r, f"shape_probe.{k}") or 0)
        for k, v in (_get(r, "shape_probe.decisions") or {}).items():
            decisions[k] += int(v)
    print("  " + ", ".join(f"{k}={totals[k]}" for k in probe_keys))
    print("  decisions: " + ", ".join(f"{k}={v}" for k, v in sorted(decisions.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
