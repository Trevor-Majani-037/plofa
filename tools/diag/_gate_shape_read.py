#!/usr/bin/env python
"""Paired multi-seed gate for player-read shape discipline (PLOFA_SHAPE_READ).

ONE MATCH PER PROCESS.  Arms:

    off   PLOFA_SHAPE_READ=0   (legacy byte-identical shape chain)
    on    default (ON by owner decision 2026-12-28; env left untouched)

Samples the live shape at ~1 s of the off-ball clock and reports per-match
shape + outcome metrics as one JSON line (also written with --out).

Shape metrics are FOOTBALL SHAPE, not outcome optimisation:
  att_cb_split       mean distance between the CBs while in possession (m)
  att_cb_split_ge9   share of possession ticks with CBs >= 9 m apart
  att_fb_touch       mean LB/RB distance from nearest touchline in possession
  att_fb_wide_frac   share of FB possession ticks within 8 m of touchline
  att_winger_touch   mean LW/RW distance from nearest touchline in possession
  att_winger_wide_frac share within 6 m of touchline
  def_goalside_frac  share of CB/LB/RB goal-side (or level) of the ball OOP
  def_goalside_margin_frac share at least 2.5 m goal-side of the ball OOP
  def_depth_nx       mean back-line attack-frame x OOP (0 = own goal)
  def_level_std      std of back-line attack-frame x OOP (lower = flatter)
  def_line_width     mean CB/LB/RB y-span OOP

Run:
    .venv\\Scripts\\python.exe tools\\diag\\_gate_shape_read.py --arm on --seed 123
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


def _reset_probe(sr):
    sr._SHAPE_PROBE["reads"] = 0
    sr._SHAPE_PROBE["read_none"] = 0
    sr._SHAPE_PROBE["decisions"] = {}
    sr._SHAPE_PROBE["errors"] = 0
    for k in ("cover_opp", "cover_fired", "recover_arrived", "recover_reset"):
        sr._SHAPE_PROBE[k] = 0


class _ShapeSampler:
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

        def _nx(x, t):
            return x if pe.team_attacks_right.get(t, True) else 105.0 - x

        att_ps = self._team_players(pe, att)
        def_ps = self._team_players(pe, deff)
        self.samples += 1

        # ---- in possession (attacking side) ----------------------------
        cbs = [p for p in att_ps if p[1] == "CB"]
        if len(cbs) >= 2:
            ys = [p[3] for p in cbs]
            split = max(ys) - min(ys)
            self.vals["att_cb_split"].append(split)
            self.vals["att_cb_split_ge9"].append(1.0 if split >= 9.0 else 0.0)
        fbs = [min(p[3], 68.0 - p[3]) for p in att_ps if p[1] in ("LB", "RB")]
        if fbs:
            self.vals["att_fb_touch"].append(sum(fbs) / len(fbs))
            self.vals["att_fb_wide_frac"].append(
                sum(1.0 for d in fbs if d <= 8.0) / len(fbs))
        wgs = [min(p[3], 68.0 - p[3]) for p in att_ps if p[1] in ("LW", "RW")]
        if wgs:
            self.vals["att_winger_touch"].append(sum(wgs) / len(wgs))
            self.vals["att_winger_wide_frac"].append(
                sum(1.0 for d in wgs if d <= 6.0) / len(wgs))

        # ---- out of possession (defending side) ------------------------
        backs = [(p[0], p[1], _nx(p[2], deff), p[3])
                 for p in def_ps if p[1] in ("CB", "LB", "RB")]
        if backs:
            bnx = _nx(float(ball_x), deff)
            xs = [b[2] for b in backs]
            ys = [b[3] for b in backs]
            self.vals["def_goalside_frac"].append(
                sum(1.0 for x in xs if x <= bnx + 0.5) / len(xs))
            self.vals["def_goalside_margin_frac"].append(
                sum(1.0 for x in xs if x <= bnx - 2.5 + 0.5) / len(xs))
            self.vals["def_depth_nx"].append(sum(xs) / len(xs))
            if len(xs) >= 2:
                mean_x = sum(xs) / len(xs)
                var = sum((x - mean_x) ** 2 for x in xs) / len(xs)
                self.vals["def_level_std"].append(var ** 0.5)
            self.vals["def_line_width"].append(max(ys) - min(ys))

    def summary(self):
        out = {"samples": self.samples}
        for k, vs in sorted(self.vals.items()):
            out[k] = round(sum(vs) / len(vs), 3) if vs else None
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("off", "on"), default="on")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.arm == "off":
        os.environ["PLOFA_SHAPE_READ"] = "0"
    else:
        os.environ.pop("PLOFA_SHAPE_READ", None)

    import match_engine as me
    import shape_read as sr
    from duel_audit import build_match

    _reset_probe(sr)

    engine, squads = build_match(args.seed)
    sampler = _ShapeSampler()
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
        "shape": sampler.summary(),
        "shape_errors": sampler.errors,
        "shape_probe": {
            "reads": sr._SHAPE_PROBE["reads"],
            "read_none": sr._SHAPE_PROBE["read_none"],
            "errors": sr._SHAPE_PROBE["errors"],
            "decisions": dict(sr._SHAPE_PROBE["decisions"]),
            "cover_opp": sr._SHAPE_PROBE["cover_opp"],
            "cover_fired": sr._SHAPE_PROBE["cover_fired"],
            "recover_arrived": sr._SHAPE_PROBE["recover_arrived"],
            "recover_reset": sr._SHAPE_PROBE["recover_reset"],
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
