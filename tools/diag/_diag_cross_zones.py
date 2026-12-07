#!/usr/bin/env python
"""Why are open-play crosses ~1 per team per match?

Counts, per match:
  * on-ball decisions inside the ATTACKING-THIRD WIDE CHANNEL (the only zone
    a geometric cross can originate from),
  * of those, how many had ANY teammate-in-the-box option offered by the
    attacking matrix, and how often the chosen target was in the box,
  * the box-entry pass mix (origin wide vs central, airborne) so we can see
    whether the ball reaches the box on the ground instead.

Run: python tools/diag/_diag_cross_zones.py --matches 1 --seed 123
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import attacking_matrix as AM                     # noqa: E402
from duel_audit import build_match, HOME, AWAY    # noqa: E402
from match_engine import EventType                # noqa: E402

_LOG = []
_ORIG_BUILD = AM.AttackingMatrix.__dict__["_build_options"].__func__
_ORIG_DECIDE = AM.AttackingMatrix.__dict__["decide"].__func__


def _build_options(cls, carrier, teammates, defenders, x, y, position_engine,
                   attacks_right, **kw):
    opts = _ORIG_BUILD(carrier, teammates, defenders, x, y,
                       position_engine, attacks_right, **kw)
    _LOG.append({"carrier": carrier, "x": x, "y": y, "right": attacks_right,
                 "opts": opts, "pe": position_engine, "decision": None,
                 "teammates": teammates})
    return opts


def _decide(cls, carrier, teammates, defenders, x, y, *a, **kw):
    d = _ORIG_DECIDE(cls, carrier, teammates, defenders, x, y, *a, **kw)
    if _LOG and _LOG[-1]["carrier"] is carrier:
        _LOG[-1]["decision"] = d
    return d


AM.AttackingMatrix._build_options = classmethod(_build_options)
AM.AttackingMatrix.decide = classmethod(_decide)


def _in_box(tx, ty, right):
    lo, hi = (88.5, 105.0) if right else (0.0, 16.5)
    return lo <= tx <= hi and 13.85 <= ty <= 54.15


def _wide_channel(y):
    return y <= 68.0 / 3.0 or y >= 68.0 * 2.0 / 3.0


def _pos(pe, p):
    try:
        return pe.get_position(p.name)
    except Exception:
        return None


def run_one(seed):
    _LOG.clear()
    engine, squads = build_match(seed)
    result = engine.simulate()
    tl = list(result.timeline)

    c = Counter()
    debug = []
    for ctx in _LOG:
        cr = ctx["carrier"]
        if cr is None:
            continue
        x, y, right, pe = ctx["x"], ctx["y"], ctx["right"], ctx["pe"]
        in_att_half = x > 52.5 if right else x < 52.5
        in_final_third = x > 70.0 if right else x < 35.0
        wide = _wide_channel(y)
        if in_att_half and wide:
            c["touches_wide_att_half"] += 1
            c["opts_wide"] += len(ctx["opts"])
            if in_final_third:
                c["touches_wide_final_third"] += 1
                # Box occupation: how many teammates are ALREADY inside the
                # true box at the moment the pass is chosen? The cross
                # detector can only fire if there is a body to aim at.
                occ = 0
                for tm in (ctx.get("teammates") or []):
                    pp = _pos(pe, tm)
                    if pp and _in_box(pp[0], pp[1], right):
                        occ += 1
                c["box_occupants_total"] += occ
                c[f"occ_{min(occ, 4)}"] += 1
                # How far up the pitch is the furthest teammate? A cross needs
                # the forward line ALREADY ahead of the ball, not arriving.
                xs = [pp[0] for pp in (_pos(pe, tm) for tm in
                                       (ctx.get("teammates") or [])) if pp]
                if xs:
                    c["team_max_x_x10"] += int(10 * max(xs))
                    c["team_mean_x_x10"] += int(10 * sum(xs) / len(xs))
                box_opts = []
                for o in ctx["opts"]:
                    pp = _pos(pe, o.target)
                    if pp and _in_box(pp[0], pp[1], right):
                        box_opts.append(o)
                c["box_targets_offered"] += len(box_opts)
                if box_opts:
                    c["with_box_option"] += 1
                    if any(o.lane > 0.0 for o in box_opts):
                        c["box_option_lane_open"] += 1
                    else:
                        c["box_option_lane_zero"] += 1
                    c["box_opt_best_val_x100"] += int(100 * max(o.value for o in box_opts))
                    d = ctx["decision"]
                    if d is not None and d.target is not None:
                        pp = _pos(pe, d.target)
                        if pp and _in_box(pp[0], pp[1], right):
                            c["chose_box_target"] += 1
                if len(debug) < 6:
                    best = sorted(ctx["opts"], key=lambda o: -o.value)[:3]
                    debug.append((cr.position, round(x, 1), round(y, 1),
                                  len(ctx["opts"]),
                                  [(o.target.position,
                                    tuple(round(v, 1) for v in _pos(pe, o.target)),
                                    round(o.value, 2)) for o in best]))
        if in_att_half and in_final_third and not wide:
            c["touches_central_final_third"] += 1

    for ev in tl:
        if ev.event_type not in (EventType.PASS, EventType.PROGRESSIVE_PASS,
                                 EventType.CROSS_ATTEMPT, EventType.CROSS_SUCCESS,
                                 EventType.SWITCH_OF_PLAY, EventType.THROUGH_BALL):
            continue
        if ev.end_x is None or ev.end_y is None:
            continue
        right = ev.team == HOME
        if not _in_box(ev.end_x, ev.end_y, right):
            continue
        c["box_entries"] += 1
        oy = ev.location_y or 34.0
        c["box_entry_wide"] += 1 if _wide_channel(oy) else 0
        md = ev.metadata or {}
        air = md.get("is_airborne", md.get("airborne"))
        c["box_entry_airborne"] += 1 if air else 0
        c["box_entry_cross"] += 1 if md.get("cross") else 0

    # How often is a player actually IN the true penalty box when the ball
    # is there? A cross needs a body to aim at.
    pos_of = {}
    for team, sq in squads.items():
        for p in list(sq.get("starters", [])) + list(sq.get("substitutes", [])):
            pos_of[p.name] = p.position
    for ev in tl:
        if ev.location_x is None or ev.location_y is None:
            continue
        right = ev.team == HOME
        if _in_box(ev.location_x, ev.location_y, right):
            c["touches_in_true_box"] += 1
            if pos_of.get(ev.player) in ("ST", "CF", "LW", "RW", "CAM"):
                c["box_touches_by_attacker"] += 1

    return c, debug


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=1)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()
    tot = Counter()
    for m in range(args.matches):
        sd = args.seed + m * 100
        c, debug = run_one(sd)
        tot.update(c)
        print(f"seed {sd}: {dict(c)}", flush=True)
        for row in debug:
            print("   wide-final-third decision:", row)
    print("\nTOTAL:", dict(tot))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
