#!/usr/bin/env python
"""Paired multi-seed gate for the own-eyes marking system (PLOFA_MARKING_SYSTEM).

ONE MATCH PER PROCESS.  Arms:

    off      PLOFA_MARKING_SYSTEM unset / 0 (legacy true-coordinate + shape)
    auto     PLOFA_MARKING_SYSTEM=1        (profile/style picks scheme)
    zonal    PLOFA_MARKING_SYSTEM=zonal
    man      PLOFA_MARKING_SYSTEM=man
    hybrid   PLOFA_MARKING_SYSTEM=hybrid

Samples the live defensive shape at ~1 s of the off-ball clock and reports
marking geometry + outcome metrics as one JSON line (also written with --out).

Marking metrics (defending side, out of possession):
  mark_nearest_dist   mean distance from each defender (CB/LB/RB/CDM/CM) to
                      the nearest opponent (true positions: geometry census)
  mark_tight_frac     share of defenders within 3 m of their nearest opponent
  mark_goalside_frac  share of defenders goal-side of their nearest opponent
  mark_goalside_m     mean goal-side margin (negative = beaten)
  mark_pair_count     mean number of distinct defender->nearest-opponent pairs
                      (a crude assignment count, not from the layer)

Run:
    .venv\\Scripts\\python.exe tools\\diag\\_gate_marking_system.py --arm hybrid --seed 123
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))


def _reset_probe(ms):
    ms._MARK_PROBE["reads"] = 0
    ms._MARK_PROBE["read_none"] = 0
    ms._MARK_PROBE["errors"] = 0
    ms._MARK_PROBE["resolves"] = 0
    ms._MARK_PROBE["claims"] = 0
    ms._MARK_PROBE["no_claims"] = 0
    ms._MARK_PROBE["handovers"] = 0
    ms._MARK_PROBE["refreshes"] = 0
    ms._MARK_PROBE["refresh_missed"] = 0
    ms._MARK_PROBE["schemes"] = {}
    ms._MARK_PROBE["states"] = {}


class _MarkingSampler:
    def __init__(self):
        self.last_seq = -1
        self.samples = 0
        self.errors = 0
        self.vals = defaultdict(list)

    def _team_players(self, pe, team):
        out = []
        for n in pe.team_rosters.get(team, []):
            st = pe.states.get(n)
            if st is None:
                continue
            out.append((n, getattr(st, "position", ""),
                        float(st.current_x), float(st.current_y)))
        return out

    def sample(self, eng, team, ball_x, ball_y, has_ball):
        pe = eng.position_engine
        if pe.setpiece_active():
            return
        home = eng.config.home_team
        away = eng.config.away_team
        other = away if team == home else home
        att = team if has_ball else other
        deff = other if has_ball else team
        att_ps = self._team_players(pe, att)
        def_ps = self._team_players(pe, deff)
        self.samples += 1

        def _nx(x, t):
            return x if pe.team_attacks_right.get(t, True) else 105.0 - x

        outfield_att = [p for p in att_ps if p[1] != "GK"]
        markers = [p for p in def_ps if p[1] in ("CB", "LB", "RB", "CDM", "CM")]
        if not outfield_att or not markers:
            return
        nearest_d = []
        gs_vals = []
        tight = 0
        gs_ok = 0
        pairs = set()
        for (_n, _pos, x, y) in markers:
            best = None
            for (an, _ap, ax, ay) in outfield_att:
                d = ((ax - x) ** 2 + (ay - y) ** 2) ** 0.5
                if best is None or d < best[0]:
                    best = (d, an, ax, ay)
            if best is None:
                continue
            d, an, ax, ay = best
            nearest_d.append(d)
            pairs.add((_n, an))
            if d <= 3.0:
                tight += 1
            # Goal-side in defence's attack frame: smaller nx is closer to
            # own goal; defender is goal-side if his nx <= attacker's nx.
            dnx = _nx(x, deff)
            anx = _nx(ax, deff)
            margin = anx - dnx
            gs_vals.append(margin)
            if margin >= -0.5:
                gs_ok += 1
        if nearest_d:
            self.vals["mark_nearest_dist"].append(
                sum(nearest_d) / len(nearest_d))
            self.vals["mark_tight_frac"].append(tight / len(nearest_d))
            self.vals["mark_goalside_frac"].append(gs_ok / len(gs_vals))
            self.vals["mark_goalside_m"].append(
                sum(gs_vals) / len(gs_vals))
            self.vals["mark_pair_count"].append(len(pairs))

    def summary(self):
        out = {"samples": self.samples}
        for k, vs in sorted(self.vals.items()):
            out[k] = round(sum(vs) / len(vs), 3) if vs else None
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("off", "auto", "zonal", "man", "hybrid"),
                    default="hybrid")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.arm == "off":
        os.environ["PLOFA_MARKING_SYSTEM"] = "0"
    elif args.arm == "auto":
        os.environ["PLOFA_MARKING_SYSTEM"] = "1"
    else:
        os.environ["PLOFA_MARKING_SYSTEM"] = args.arm
    os.environ.pop("PLOFA_MARKING_SCHEME", None)

    import match_engine as me
    import marking_system as ms
    from duel_audit import build_match

    _reset_probe(ms)

    engine, squads = build_match(args.seed)
    sampler = _MarkingSampler()
    _orig = me.MatchEngine._offball_move_player

    def _wrapped(self, pname, team, ball_x, ball_y, has_ball, danger_t,
                 cross_team, DT, include_on_ball=False):
        seq = getattr(self, "_offball_tick_seq", 0)
        if seq != sampler.last_seq and seq % 10 == 0:
            sampler.last_seq = seq
            try:
                sampler.sample(self, team, ball_x, ball_y, has_ball)
            except Exception:
                sampler.errors += 1
        return _orig(self, pname, team, ball_x, ball_y, has_ball, danger_t,
                     cross_team, DT, include_on_ball)

    me.MatchEngine._offball_move_player = _wrapped
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = engine.simulate()
    finally:
        me.MatchEngine._offball_move_player = _orig

    tl = list(res.timeline)
    home, away = engine.config.home_team, engine.config.away_team
    ev = Counter()
    team_ev = {home: Counter(), away: Counter()}
    for e in tl:
        nm = e.event_type.name
        ev[nm] += 1
        team_ev[e.team][nm] += 1

    def _shots(tc):
        return (tc.get("SHOT_ON_TARGET", 0) + tc.get("SHOT_OFF_TARGET", 0)
                + tc.get("SHOT_BLOCKED", 0) + tc.get("GOAL", 0))

    out = {
        "arm": args.arm,
        "seed": args.seed,
        "score": [int(res.home_goals), int(res.away_goals)],
        "xg": [round(float(res.home_xg), 3), round(float(res.away_xg), 3)],
        "possession_home": round(float(res.home_possession_pct), 2),
        "shots": [_shots(team_ev[home]), _shots(team_ev[away])],
        "events": {
            "PASS": ev["PASS"],
            "TURNOVER": ev["TURNOVER"],
            "PRESS": ev["PRESS"],
            "TACKLE_WON": ev["TACKLE_WON"],
            "TACKLE_LOST": ev["TACKLE_LOST"],
            "INTERCEPTION": ev["INTERCEPTION"],
            "CLEARANCE": ev["CLEARANCE"],
            "BLOCK": ev["BLOCK"],
            "FOUL_COMMITTED": ev["FOUL_COMMITTED"],
            "THROW_IN": ev["THROW_IN"],
            "CORNER_WON": ev["CORNER_WON"],
            "SHOT_ON_TARGET": ev["SHOT_ON_TARGET"],
            "SHOT_OFF_TARGET": ev["SHOT_OFF_TARGET"],
            "GOAL": ev["GOAL"],
        },
        "marking": sampler.summary(),
        "marking_errors": sampler.errors,
        "marking_probe": {
            "reads": ms._MARK_PROBE.get("reads", 0),
            "read_none": ms._MARK_PROBE.get("read_none", 0),
            "errors": ms._MARK_PROBE.get("errors", 0),
            "resolves": ms._MARK_PROBE.get("resolves", 0),
            "claims": ms._MARK_PROBE.get("claims", 0),
            "no_claims": ms._MARK_PROBE.get("no_claims", 0),
            "handovers": ms._MARK_PROBE.get("handovers", 0),
            "refreshes": ms._MARK_PROBE.get("refreshes", 0),
            "refresh_missed": ms._MARK_PROBE.get("refresh_missed", 0),
            "velocity_claims": ms._MARK_PROBE.get("velocity_claims", 0),
            "schemes": dict(ms._MARK_PROBE.get("schemes", {})),
            "states": dict(ms._MARK_PROBE.get("states", {})),
        },
    }
    line = json.dumps(out, sort_keys=True)
    print(line)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(line + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
