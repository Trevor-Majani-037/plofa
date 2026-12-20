"""Brain-dir gate — incumbent vs challenger, one match per process, N seeds.

This is §6.2 of ``docs/RETRAIN_PLAN_2026-12-14.md`` as a runnable instrument.
It answers the question the promotion gate cannot: does the challenger brain
change the *wiring* (how many men the decision sees), or only the *football*?

WHY ONE PROCESS PER MATCH
-------------------------
The repo's own determinism notes (``tests/test_determinism.py``) claim
in-process replay is byte-identical, but a 2026-12-16 probe found two disarmed
runs of the same seed diverging at event 33 of 2,284.  Whatever the cause, an
arm that runs its matches back-to-back in one process is not provably the same
instrument as an arm that starts cold — so every match here is a fresh
interpreter with ``PLOFA_BRAIN_DIR`` set before anything is imported.

WHAT IT REPORTS (per arm, over the seeds)
-----------------------------------------
wiring invariants (§6.2 says THREE, and the verdict uses only those three):
    men/decision mean + max      (corpus band: mean 4.76, v8 era 3.75, v9 feed 5.67)
    zero-token decisions %       (bar <= 8 %)
    blind receiver %             (bar == 0 %, read from ``onball_vision.chosen_seen``)
football (§6.3 bands; a SEPARATE verdict, not a wiring failure):
    empty-sight / valve touches %, record, goals, possession, passes, completion,
    progressive, through balls, switches, carries, turnovers, shots, xG, chances.

Two corrections to the first version of this file, both found by using it:

1. **Empty-sight was folded into the wiring verdict.**  It is a §6.3 band, and
   it measures the CARRIER'S GEOMETRY (was his seen list empty?), which is the
   same code with the same near-field band in both arms — only the match
   trajectory differs.  Reporting it beside men/decision and blind is honest;
   letting it fail "the wiring gate" is not.  The two verdicts are now printed
   separately and the exit code follows the wiring one.
2. **The bare harness cannot reach the §6.3 football bands.**  `auto_run_match`
   does four more things before kickoff than the bare path does (manager brains,
   a stamina controller, minds hydrated from the season store, the soul wiring);
   AGENTS.md records the consequence as "a bare `MatchEngine.simulate()` reads
   6-9 shots/team where the season runner reads ~12".  `--full` adds the two
   that need no season state (managers + substitution controller) so the
   harness can be validated against the band before any challenger number is
   believed.  Default is the bare path, so archived runs stay comparable.

Usage:
    .venv/Scripts/python.exe tools/ops/gate_brain_dir.py --seeds 123,223
    .venv/Scripts/python.exe tools/ops/gate_brain_dir.py --full --seeds 123
    .venv/Scripts/python.exe tools/ops/gate_brain_dir.py --report-only --out brains_v9/_gate_brain_dir
    .venv/Scripts/python.exe tools/ops/gate_brain_dir.py --arm brains_v9 --seed 123 --dump x.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from collections import Counter
from datetime import date
from statistics import median
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

HOME, AWAY = "Oxton", "Natrican"
HOME_STYLE, AWAY_STYLE = "fluid_counter", "attacking"

SEED_LIST = "123,223,323,423,523,623,723"


# ─────────────────────────────────────────────────────────────
# instrumentation (same two hooks gate_token_source uses)
# ─────────────────────────────────────────────────────────────

class Probe:
    def __init__(self) -> None:
        self.token_counts: List[int] = []
        self.intents: Counter = Counter()
        self._orig_tokens = None
        self._orig_decide = None

    def install(self) -> None:
        import situation_tokens
        import situational_decision

        orig_tokens = situation_tokens.entity_tokens
        orig_decide = situational_decision.SituationalDecisionBrain.decide
        probe = self

        def counted_entity_tokens(player, x, y, teammates, defenders,
                                  position_engine, attacks_right):
            tokens, mask = orig_tokens(
                player, x, y, teammates, defenders, position_engine,
                attacks_right)
            probe.token_counts.append(int(mask.sum()))
            return tokens, mask

        def counted_decide(player, *args, **kwargs):
            decision = orig_decide(player, *args, **kwargs)
            intent = getattr(getattr(decision, "intent", None), "value", None)
            probe.intents[str(intent)] += 1
            return decision

        situation_tokens.entity_tokens = counted_entity_tokens
        situational_decision.SituationalDecisionBrain.decide = staticmethod(
            counted_decide)
        self._orig_tokens = orig_tokens
        self._orig_decide = orig_decide

    def uninstall(self) -> None:
        import situation_tokens
        import situational_decision

        if self._orig_tokens is not None:
            situation_tokens.entity_tokens = self._orig_tokens
        if self._orig_decide is not None:
            situational_decision.SituationalDecisionBrain.decide = (
                staticmethod(self._orig_decide))


def _build_squad(name: str) -> Dict[str, Any]:
    import auto_run_match
    from player_dna import SquadBuilder

    loader = auto_run_match.get_loader()
    raw = loader.build_matchday_squad(name, availability=None)
    squad = SquadBuilder.build(
        team_name=name,
        starters=raw["starters"],
        substitutes=raw["substitutes"],
        team_superstars=raw["superstars"],
        set_piece_takers=raw["sp_takers"],
        soul_assignments=auto_run_match.SOUL_PLAYERS,
    )
    return {"raw": raw, "squad": squad}


def _event_name(event) -> str:
    return getattr(getattr(event, "event_type", None), "name", "")


def _tally(events, team: str) -> Dict[str, float]:
    out = Counter()
    for e in events:
        if getattr(e, "team", None) != team:
            continue
        name = _event_name(e)
        ok = bool(getattr(e, "outcome", False))
        if name == "PASS":
            out["passes"] += 1
            out["passes_ok"] += int(ok)
        elif name == "PROGRESSIVE_PASS":
            out["prog_passes"] += 1
            out["prog_ok"] += int(ok)
        elif name == "THROUGH_BALL":
            out["through_balls"] += 1
            out["through_ok"] += int(ok)
        elif name == "SWITCH_OF_PLAY":
            out["switches"] += 1
        elif name == "CROSS_ATTEMPT":
            out["crosses"] += 1
        elif name == "CARRY":
            out["carries"] += 1
        elif name == "DRIBBLE_ATTEMPT":
            out["dribbles"] += 1
        elif name == "TURNOVER":
            out["turnovers"] += 1
        elif name == "INTERCEPTION":
            out["interceptions_won"] += 1
        elif name in ("SHOT_ATTEMPT", "SHOT_ON_TARGET", "SHOT_OFF_TARGET",
                      "SHOT_BLOCKED", "GOAL"):
            out["shots"] += 1
            out["xg"] += float(getattr(e, "xg", 0.0) or 0.0)
            if name in ("SHOT_ON_TARGET", "GOAL"):
                out["shots_on_target"] += 1
        elif name == "CHANCE_CREATED":
            out["chances"] += 1
    return {k: float(v) for k, v in out.items()}


def _vision_tally(events) -> Dict[str, float]:
    """The on-ball vision invariants, straight off the event metadata."""
    stamped = 0
    blind = 0
    no_sight = 0
    valve = 0
    for e in events:
        meta = (getattr(e, "metadata", None) or {})
        ov = meta.get("onball_vision")
        if not isinstance(ov, dict):
            continue
        stamped += 1
        if ov.get("chosen_seen") is False:
            blind += 1
        if not ov.get("seen"):
            no_sight += 1
        if ov.get("fallback"):
            valve += 1
    return {"stamped": float(stamped), "blind": float(blind),
            "no_sight": float(no_sight), "valve": float(valve)}


def run_one(arm: str, seed: int, full: bool = False) -> Dict[str, Any]:
    """Play one match in THIS process.  PLOFA_BRAIN_DIR is already set by env."""
    from match_engine import MatchConfig, MatchEngine, MatchPhase, MatchState

    probe = Probe()
    probe.install()
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass

    home = _build_squad(HOME)
    away = _build_squad(AWAY)

    import auto_run_match
    home_style = auto_run_match._resolve_team_profile(
        HOME, home["raw"]["formation"], True, None, HOME_STYLE)
    away_style = auto_run_match._resolve_team_profile(
        AWAY, away["raw"]["formation"], False, None, AWAY_STYLE)

    config = MatchConfig(
        home_team=HOME, away_team=AWAY,
        match_date=date(2026, 9, 6), matchday=3, season="26/27",
    )
    state = MatchState()
    state.phase = MatchPhase.OPENING
    state.minute = 0
    state.match_clock_s = 0.0

    engine = MatchEngine(config, home_style, away_style)
    engine.state = state
    engine.set_squad(HOME, home["squad"]["starters"], home["squad"]["substitutes"])
    engine.set_squad(AWAY, away["squad"]["starters"], away["squad"]["substitutes"])

    if full:
        # ── the two production pre-kickoff steps that need no season state ──
        # (minds hydrated from a season store and the soul wiring are the other
        # two; with no season to read they would be fresh either way, and no
        # soul player starts for these clubs.)
        from manager_profile import brain_manager_for, ManagerPool
        from squad_manager import SubstitutionController
        from roster_loader import get_loader

        home_mgr = brain_manager_for(HOME)
        away_mgr = brain_manager_for(AWAY)
        engine.set_managers(home_manager=home_mgr, away_manager=away_mgr)

        # Production reads substitution patience from the ManagerPool's
        # ManagerProfile (`auto_run_match.py:1027`), which is a DIFFERENT
        # object from the Phase-6 brain `brain_manager_for` returns.  A
        # `Manager` has no `stubbornness()`, so using it here crashed the
        # first `--full` run at seed 123 -- keep the pool.
        style_lookup = {}
        for name, entry in auto_run_match.TEAM_CATALOG.items():
            style_obj = entry.get("style") if hasattr(entry, "get") else getattr(
                entry, "style", None)
            if style_obj is not None and hasattr(style_obj, "value"):
                style_lookup[name] = style_obj.value
            elif isinstance(style_obj, str):
                style_lookup[name] = style_obj
            else:
                style_lookup[name] = ""
        mgr_pool = ManagerPool(clubs=get_loader().get_all_clubs(),
                               style_lookup=style_lookup)
        home_profile = mgr_pool.manager_for(HOME)
        away_profile = mgr_pool.manager_for(AWAY)

        sub_controller = SubstitutionController(
            home_team=HOME, away_team=AWAY,
            home_subs_bench=home["squad"]["substitutes"],
            away_subs_bench=away["squad"]["substitutes"],
            home_style=home_style.style.value,
            away_style=away_style.style.value,
            manager_stubbornness=auto_run_match.MANAGER_STUBBORNNESS,
        )
        # Same four settings production applies, so the substitution
        # behaviour is the season runner's and not a default:
        sub_controller.MAX_SUBS = auto_run_match.MAX_SUBS
        if home_profile is not None and away_profile is not None:
            sub_controller.set_manager_stubbornness(
                HOME, home_profile.stubbornness())
            sub_controller.set_manager_stubbornness(
                AWAY, away_profile.stubbornness())
        else:
            print(f"  [full] no manager profile for {HOME}/{AWAY}; using the "
                  f"flat stubbornness {auto_run_match.MANAGER_STUBBORNNESS}",
                  file=__import__("sys").stderr)
        tactical_schedule: Dict[str, int] = {}
        for p in home["squad"]["starters"] + away["squad"]["starters"]:
            if getattr(p, "sub_out_minute", None):
                tactical_schedule[p.name] = p.sub_out_minute
        for bench, starters in (
            (home["squad"]["substitutes"], home["squad"]["starters"]),
            (away["squad"]["substitutes"], away["squad"]["starters"]),
        ):
            for sub_p in bench:
                sm = getattr(sub_p, "sub_in_minute", None)
                if sm is None and hasattr(sub_p, "dna"):
                    sm = getattr(sub_p.dna, "sub_in_minute", None)
                if not sm:
                    continue
                sub_pos = getattr(sub_p, "position",
                                  getattr(getattr(sub_p, "dna", None),
                                          "position", "CM"))
                adj = {
                    "ST": ["CF", "LW", "RW", "CAM"],
                    "CF": ["ST", "CAM", "LW", "RW"],
                    "LW": ["RW", "CAM", "ST", "LB"],
                    "RW": ["LW", "CAM", "ST", "RB"],
                    "CAM": ["CM", "LW", "RW", "ST"],
                    "CM": ["CAM", "CDM", "LW", "RW"],
                    "CDM": ["CM", "CB"], "LB": ["RB", "CB", "LW"],
                    "RB": ["LB", "CB", "RW"], "CB": ["CDM", "LB", "RB"],
                    "GK": ["GK"],
                }.get(sub_pos, [])
                candidates = [
                    s for s in starters
                    if getattr(s, "position",
                               getattr(getattr(s, "dna", None), "position", "CM"))
                    in ([sub_pos] + adj) and s.name not in tactical_schedule
                ]
                if candidates:
                    tactical_schedule[candidates[0].name] = sm
        sub_controller.register_tactical_schedule(tactical_schedule)

        engine.set_stamina_controller(sub_controller)

    from cognition_brain import engage_mind_observer, disengage_mind_observer
    from cognition.mind import clear_minds, register_mind, PlayerMind
    from brain_integration import set_cognition, clear_registry

    clear_registry()
    clear_minds()
    positions: Dict[str, str] = {}
    for side in (home, away):
        for p in side["squad"]["starters"]:
            register_mind(p.name, PlayerMind())
            positions[p.name] = getattr(p, "position", "") or ""
    for side in (home, away):
        for p in side["squad"].get("substitutes") or []:
            positions.setdefault(p.name, getattr(p, "position", "") or "")
    set_cognition(True)
    engage_mind_observer()

    result = engine.simulate()
    disengage_mind_observer()
    probe.uninstall()

    import match_engine as _me
    ladder_probe = {k: round(float(v), 1) for k, v in _me._LADDER_PROBE.items()}

    # Per-position standing x, one value per player-minute frame, in the
    # ATTACKING frame.  Receive x says where the ball found a man; this says
    # where the ladder actually held him, so "the steer is live but the pass
    # still goes elsewhere" is separable from "he never moved".
    _standing: Dict[str, List[float]] = {}
    for frame in (result.position_log or []):
        for side in ("home", "away"):
            for r in frame.get(side, []) or []:
                x = float(r.get("x", 0.0) or 0.0)
                if side == "away":
                    x = 105.0 - x
                _standing.setdefault(r.get("position") or "?", []).append(x)
    standing_x = {p: round(median(v), 1) for p, v in _standing.items() if v}

    events = list(result.timeline)
    # Pass-level stream for the signature-stability metric (rung 2): the
    # aggregates below cannot answer "is his receiver choice a stable style",
    # so every completed pass records who played it, who received it, the
    # forward displacement in the ATTACKING frame, the end point and the
    # distance.  Compact (4 floats per pass), and read offline by
    # tools/diag/_diag_signature_stability.py's binning.
    passes = []
    blend = {"n": 0, "applied": 0, "needed_w": []}
    for e in events:
        if _event_name(e) != "PASS":
            continue
        # The blend tally covers EVERY pass, completed or not: a changed
        # receiver on a failed pass still changes the match, and counting
        # only completions under-reports the difference rate.
        md = getattr(e, "metadata", None) or {}
        td = md.get("target_deference") or {}
        if isinstance(td, dict) and td.get("mode") == "preference_blend":
            blend["n"] += 1
            if td.get("applied"):
                blend["applied"] += 1
            if td.get("needed_w") is not None:
                blend["needed_w"].append(td["needed_w"])
        if not getattr(e, "outcome", False):
            continue
        recv = getattr(e, "secondary_player", None)
        sx, sy = getattr(e, "location_x", None), getattr(e, "location_y", None)
        ex, ey = getattr(e, "end_x", None), getattr(e, "end_y", None)
        if not recv or None in (sx, sy, ex, ey):
            continue
        dx = float(ex) - float(sx)
        if getattr(e, "team", "") != HOME:
            dx = -dx          # the away side attacks left: mirror the frame
        # Index 6 is the RECEIVER'S end x in the attacking frame -- the number
        # the ladder gate reads (receive x median per position).  Appended, so
        # every existing consumer of indices 0-5 keeps working.
        ex_att = float(ex) if getattr(e, "team", "") == HOME \
            else 105.0 - float(ex)
        passes.append([
            getattr(e, "team", ""), getattr(e, "player", ""), recv,
            round(dx, 2), round(float(ey), 2),
            round(float(((float(ex) - float(sx)) ** 2
                         + (float(ey) - float(sy)) ** 2) ** 0.5), 2),
            round(ex_att, 2),
        ])
    return {
        "arm": arm,
        "seed": seed,
        "harness": "full" if full else "bare",
        "home_goals": int(result.home_goals),
        "away_goals": int(result.away_goals),
        "home_possession": float(result.home_possession_pct),
        "events": len(events),
        "tokens": {
            "n": len(probe.token_counts),
            "sum": int(sum(probe.token_counts)),
            "max": int(max(probe.token_counts)) if probe.token_counts else 0,
            "zero": int(sum(1 for t in probe.token_counts if t == 0)),
        },
        "vision": _vision_tally(events),
        "home": _tally(events, HOME),
        "away": _tally(events, AWAY),
        "intents": dict(probe.intents.most_common()),
        "passes": passes,
        "blend": blend,
        "ladder_probe": ladder_probe,
        "standing_x": standing_x,
        "positions": positions,
    }


# ─────────────────────────────────────────────────────────────
# parent
# ─────────────────────────────────────────────────────────────

def _child_cmd(arm: str, seed: int, dump: str, full: bool = False) -> List[str]:
    cmd = [sys.executable, os.path.abspath(__file__),
           "--arm", arm, "--seed", str(seed), "--dump", dump]
    if full:
        cmd.append("--full")
    return cmd


def _parse_arms(spec: str):
    """`--arms` accepts `dir` (label = dir) or `label=dir`.

    The second form is what a KNOB A/B needs: two arms that differ only in an
    environment variable (e.g. PLOFA_RECEIVER_BLEND_W) over the SAME brain
    directory.  Without a distinct label the two runs would share one dump
    file name and the second would silently overwrite the first.
    """
    labels: List[str] = []
    dirs: Dict[str, str] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        label, _, d = part.partition("=")
        labels.append(label)
        dirs[label] = d or label
    return labels, dirs


def _parse_arm_env(spec: str) -> Dict[str, Dict[str, str]]:
    """`label:ENV=VAL;label:ENV=VAL`, or the same thing as JSON.

    The plain form exists because PowerShell strips the double quotes out of a
    JSON argument passed to a native command (`{\"a\": 1}` arrives as `{a: 1}`)
    - a gate command that only works from one shell is a trap.
    """
    if not spec:
        return {}
    spec = spec.strip()
    if spec.startswith("{"):
        return json.loads(spec)
    out: Dict[str, Dict[str, str]] = {}
    for part in spec.split(";"):
        part = part.strip()
        if not part:
            continue
        label, _, kv = part.partition(":")
        key, _, val = kv.partition("=")
        out.setdefault(label.strip(), {})[key.strip()] = val.strip()
    return out


def _run_grid(arms: List[str], seeds: List[int], out_dir: str,
              jobs: int, full: bool = False,
              arm_dirs: Dict[str, str] = None,
              arm_env: Dict[str, Dict[str, str]] = None,
              ) -> Dict[str, List[Dict[str, Any]]]:
    os.makedirs(out_dir, exist_ok=True)
    todo = [(a, s) for s in seeds for a in arms]
    results: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    running: List[tuple] = []   # (proc, arm, seed, dump_path)
    arm_dirs = arm_dirs or {}
    arm_env = arm_env or {}

    def _spawn(arm: str, seed: int):
        dump = os.path.join(out_dir, f"_{arm.replace(os.sep, '_')}_{seed}.json")
        env = dict(os.environ)
        env["PLOFA_BRAIN_DIR"] = arm_dirs.get(arm, arm)
        for k, v in arm_env.get(arm, {}).items():
            env[str(k)] = str(v)
        env["PLOFA_ONBALL_VISION"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        # The habit layer is ON by default since 2026-12-19; this gate
        # compares BRAIN DIRS, so disarm it explicitly (popping would arm it).
        env["PLOFA_PLAYER_LEARNING"] = "0"
        proc = subprocess.Popen(_child_cmd(arm_dirs.get(arm, arm), seed, dump,
                                           full),
                                env=env,
                                cwd=os.path.dirname(os.path.dirname(
                                    os.path.dirname(os.path.abspath(__file__)))),
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE)
        print(f"  -> {arm:<12} seed {seed}  (pid {proc.pid})", flush=True)
        running.append((proc, arm, seed, dump))

    while todo or running:
        while todo and len(running) < jobs:
            _spawn(*todo.pop(0))
        proc, arm, seed, dump = running.pop(0)
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise SystemExit(f"{arm} seed {seed} failed:\n"
                             f"{err.decode('utf-8', 'replace')[-4000:]}")
        with open(dump, encoding="utf-8") as fh:
            results[arm].append(json.load(fh))
        print(f"  <- {arm:<12} seed {seed}  done", flush=True)
    for arm in arms:
        results[arm].sort(key=lambda r: r["seed"])
    return results


def _mean(vals) -> float:
    return float(sum(vals) / len(vals)) if vals else 0.0


def _pct(ok: float, of: float) -> float:
    return 100.0 * ok / of if of else 0.0


def _arm_summary(arm: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    tok_n = sum(r["tokens"]["n"] for r in rows)
    tok_sum = sum(r["tokens"]["sum"] for r in rows)
    tok_zero = sum(r["tokens"]["zero"] for r in rows)
    v_stamped = sum(r["vision"]["stamped"] for r in rows)
    v_blind = sum(r["vision"]["blind"] for r in rows)
    v_nosight = sum(r["vision"]["no_sight"] for r in rows)
    v_valve = sum(r["vision"]["valve"] for r in rows)

    def per(field: str) -> float:
        return _mean([r["home"].get(field, 0.0) for r in rows])

    summary = {
        "arm": arm,
        "matches": n,
        "harness": sorted({r.get("harness", "bare") for r in rows}),
        "record": f"{sum(1 for r in rows if r['home_goals'] > r['away_goals'])}"
                  f"W-{sum(1 for r in rows if r['home_goals'] == r['away_goals'])}D-"
                  f"{sum(1 for r in rows if r['away_goals'] > r['home_goals'])}L",
        "gf": sum(r["home_goals"] for r in rows),
        "ga": sum(r["away_goals"] for r in rows),
        # ── both-team metrics: the §6.3 bands were sourced from the stored
        # feeds' per-MATCH figures (28.8 shots, 2.66 xG, 3.28 goals across both
        # teams), so comparing the home team alone to those bands is off by a
        # factor of two.  Both are reported; the bands use these.
        "goals_both": round(_mean([r["home_goals"] + r["away_goals"]
                                   for r in rows]), 2),
        "shots_both": round(_mean([r["home"].get("shots", 0.0)
                                   + r["away"].get("shots", 0.0)
                                   for r in rows]), 1),
        "xg_both": round(_mean([r["home"].get("xg", 0.0)
                                + r["away"].get("xg", 0.0) for r in rows]), 2),
        "possession": round(_mean([r["home_possession"] for r in rows]), 1),
        "men_mean": round(tok_sum / tok_n, 3) if tok_n else 0.0,
        "men_max": max((r["tokens"]["max"] for r in rows), default=0),
        "zero_pct": round(_pct(tok_zero, tok_n), 2),
        "blind_pct": round(_pct(v_blind, v_stamped), 2),
        "blind_n": int(v_blind),
        "stamped": int(v_stamped),
        "empty_sight_pct": round(_pct(v_nosight, v_stamped), 2),
        "valve_pct": round(_pct(v_valve, v_stamped), 2),
        "passes": round(per("passes"), 1),
        "pass_pct": round(_pct(per("passes_ok"), per("passes")), 1),
        "prog": round(per("prog_passes"), 1),
        "through": round(per("through_balls"), 1),
        "switches": round(per("switches"), 1),
        "carries": round(per("carries"), 1),
        "turnovers": round(per("turnovers"), 1),
        "interceptions": round(per("interceptions_won"), 1),
        "shots": round(per("shots"), 1),
        "on_target": round(per("shots_on_target"), 1),
        "xg": round(per("xg"), 2),
        "chances": round(per("chances"), 1),
        "per_seed": [(r["seed"], f"{r['home_goals']}-{r['away_goals']}")
                     for r in rows],
    }
    # per-seed spreads for the metrics whose MATCH-LEVEL variance decides
    # whether a mean difference is a regression or trajectory noise
    # ── receive x per position, in the ATTACKING frame ────────────────
    # The ladder gate's decisive table.  A completed pass's end x is where the
    # receiver took the ball; grouped by the receiver's position it is the
    # vertical occupation the design measures (stored feeds: CB 45.0, ST 53.4,
    # everything inside ~15 m of halfway).
    by_pos: Dict[str, List[float]] = {}
    for r in rows:
        pos_of = r.get("positions") or {}
        for p in r.get("passes") or []:
            if len(p) < 7:
                continue
            by_pos.setdefault(pos_of.get(p[2], "?"), []).append(float(p[6]))
    summary["receive_x"] = {
        pos: round(median(v), 1)
        for pos, v in sorted(by_pos.items()) if len(v) >= 5
    }
    summary["receive_x_n"] = {pos: len(v) for pos, v in sorted(by_pos.items())}
    # Ladder funnel: how many player-ticks the band engaged and how far from it
    # they were.  A lever that never fires cannot have moved anything.
    _lf = sum(int((r.get("ladder_probe") or {}).get("fires", 0)) for r in rows)
    _lm = sum(float((r.get("ladder_probe") or {}).get("metres", 0.0))
              for r in rows)
    summary["ladder_fires"] = _lf
    summary["ladder_mean_m"] = round(_lm / _lf, 1) if _lf else 0.0
    # Standing x per position: median of the per-seed match medians.
    _stand: Dict[str, List[float]] = {}
    for r in rows:
        for pos, v in (r.get("standing_x") or {}).items():
            _stand.setdefault(pos, []).append(float(v))
    summary["standing_x"] = {pos: round(median(v), 1)
                             for pos, v in _stand.items() if v}
    # Spread of the chain: the design wants (ST - CB) >= 25 m, ~8 today.
    rx = summary["receive_x"]
    if "ST" in rx and "CB" in rx:
        summary["receive_x_spread"] = round(rx["ST"] - rx["CB"], 1)
    else:
        summary["receive_x_spread"] = None
    # ── per-seed spread ───────────────────────────────────────────────
    summary["spread"] = {
        "empty_sight": [round(_pct(r["vision"]["no_sight"], r["vision"]["stamped"]), 2)
                        for r in rows],
        "zero_token": [round(_pct(r["tokens"]["zero"], r["tokens"]["n"]), 2)
                       for r in rows],
        "men": [round(r["tokens"]["sum"] / r["tokens"]["n"], 2)
                if r["tokens"]["n"] else 0.0 for r in rows],
        "pass_pct": [round(_pct(r["home"].get("passes_ok", 0.0),
                                r["home"].get("passes", 0.0)), 1) for r in rows],
        "through": [r["home"].get("through_balls", 0.0) for r in rows],
    }
    return summary


def _print_gate(inc: Dict[str, Any], cha: Dict[str, Any]) -> bool:
    harness = ",".join(inc.get("harness") or ["bare"])
    wiring_rows = [
        ("men per decision (mean)", inc["men_mean"], cha["men_mean"], "4.5-6.0"),
        ("men per decision (max)", inc["men_max"], cha["men_max"], ">= 8"),
        ("zero-token decisions %", inc["zero_pct"], cha["zero_pct"], "<= 8"),
        ("blind receiver %", inc["blind_pct"], cha["blind_pct"], "== 0"),
    ]
    football_rows = [
        ("empty-sight touches %", inc["empty_sight_pct"], cha["empty_sight_pct"], "<= 8"),
        ("valve touches %", inc["valve_pct"], cha["valve_pct"], "informational"),
        ("goals / match (both)", inc["goals_both"], cha["goals_both"], "2.3-3.4"),
        ("shots / match (both)", inc["shots_both"], cha["shots_both"], "22-32"),
        ("xG / match (both)", inc["xg_both"], cha["xg_both"], "2.2-3.2"),
        ("pass completion %", inc["pass_pct"], cha["pass_pct"], "84-90"),
        ("through balls / match", inc["through"], cha["through"], "informational"),
        ("switches / match", inc["switches"], cha["switches"], "34-57"),
        ("goals home / away", f"{inc['gf']} / {inc['ga']}",
         f"{cha['gf']} / {cha['ga']}", "informational"),
        ("passes / match (home)", inc["passes"], cha["passes"], "informational"),
        ("progressive / match", inc["prog"], cha["prog"], "informational"),
        ("carries / match", inc["carries"], cha["carries"], "informational"),
        ("turnovers / match", inc["turnovers"], cha["turnovers"], "informational"),
        ("chances created / match", inc["chances"], cha["chances"], "informational"),
        ("possession %", inc["possession"], cha["possession"], "informational"),
    ]

    def _print_block(title: str, rows, note: str) -> None:
        width = max(len(r[0]) for r in rows)
        print(f"\n{title}")
        if note:
            print(f"  {note}")
        print(f"{'':<{width}}  {'INCUMBENT':>10} {'CHALLENGER':>11}   {'BAND':<14}")
        print("-" * (width + 42))
        for name, a, b, band in rows:
            mark = ""
            if name == "men per decision (mean)":
                mark = "  OK" if 4.5 <= float(b) <= 6.0 else "  <-- OUT OF BAND"
            elif name == "zero-token decisions %":
                mark = "  OK" if float(b) <= 8.0 else "  <-- FAIL"
            elif name == "blind receiver %":
                mark = "  OK" if float(b) == 0.0 else "  <-- FAIL"
            elif name == "empty-sight touches %":
                mark = "  OK" if float(b) <= 8.0 else "  <-- OUT OF BAND"
            print(f"{name:<{width}}  {str(a):>10} {str(b):>11}   {band:<14}{mark}")

    _print_block("WIRING INVARIANTS (§6.2 — these three, and only these three, "
                 "decide the verdict)", wiring_rows,
                 f"harness: {harness}")

    wiring_ok = (4.5 <= float(cha["men_mean"]) <= 6.0
                 and float(cha["zero_pct"]) <= 8.0
                 and float(cha["blind_pct"]) == 0.0)

    # ---- per-seed spread: is a mean difference a regression or trajectory? ---
    print("\nPER-SEED SPREAD (a single-seed band miss is not a finding until "
          "the within-arm spread is shown)")
    labels = [("empty-sight %", "empty_sight"), ("zero-token %", "zero_token"),
              ("men/decision", "men"), ("completion %", "pass_pct"),
              ("through balls", "through")]
    for label, key in labels:
        a_vals = inc.get("spread", {}).get(key, [])
        b_vals = cha.get("spread", {}).get(key, [])
        if not a_vals or not b_vals:
            continue
        print(f"  {label:<14} incumbent {[round(v, 1) for v in a_vals]}"
              f"  range {min(a_vals):.1f}-{max(a_vals):.1f}")
        print(f"  {'':<14} challenger {[round(v, 1) for v in b_vals]}"
              f"  range {min(b_vals):.1f}-{max(b_vals):.1f}")

    _print_block("FOOTBALL (§6.3 bands — reported here, decided by the "
                 "real-match gate)", football_rows,
                 "bands are per MATCH across both teams (stored feeds: 28.8 "
                 "shots, 2.66 xG, 3.28 goals); validate the INCUMBENT against "
                 "them before reading the challenger" if harness == "bare"
                 else "production pre-kickoff wiring (managers + subs)")

    # ---- receive x per position: the possession ladder's decisive table ----
    inc_rx = inc.get("receive_x") or {}
    cha_rx = cha.get("receive_x") or {}
    if inc_rx or cha_rx:
        print("\nRECEIVE X PER POSITION (attacking frame; median over the seeds)")
        print(f"  {'pos':<5} {'INCUMBENT':>10} {'CHALLENGER':>11} {'delta':>8}")
        for pos in ("GK", "CB", "LB", "RB", "CDM", "CM", "CAM",
                    "LW", "RW", "ST", "CF"):
            if pos not in inc_rx and pos not in cha_rx:
                continue
            a = inc_rx.get(pos)
            b = cha_rx.get(pos)
            d = (f"{b - a:+.1f}" if a is not None and b is not None else "-")
            print(f"  {pos:<5} {str(a):>10} {str(b):>11} {d:>8}")
        print(f"  {'ST-CB':<5} {str(inc.get('receive_x_spread')):>10} "
              f"{str(cha.get('receive_x_spread')):>11}   (target >= 25 m)")
        isx = inc.get("standing_x") or {}
        csx = cha.get("standing_x") or {}
        print("  standing x (all minutes, attacking frame):")
        for pos in ("GK", "CB", "LB", "RB", "CDM", "CM", "CAM",
                    "LW", "RW", "ST", "CF"):
            if pos not in isx and pos not in csx:
                continue
            a, b = isx.get(pos), csx.get(pos)
            d = f"{b - a:+.1f}" if a is not None and b is not None else "-"
            print(f"    {pos:<4} {str(a):>8} {str(b):>9} {d:>7}")
    if cha.get("ladder_fires"):
        print(f"\nLADDER PROBE  incumbent fires {inc.get('ladder_fires', 0)} "
              f"(mean dist {inc.get('ladder_mean_m', 0)} m)   "
              f"challenger fires {cha.get('ladder_fires', 0)} "
              f"(mean dist {cha.get('ladder_mean_m', 0)} m)")

    # ---- the paired rule the repo uses: better on most seeds, none worse ---
    print()
    print("PAIRED, PER SEED (the repo's promotion rule: better on the majority, "
          "none worse)")
    print(f"{'seed':>6}  {'incumbent':>12}  {'challenger':>12}  {'gd swing':>9}")
    swings = 0
    for (sa, ga), (sb, gb) in zip(inc["per_seed"], cha["per_seed"]):
        a_h, a_a = (int(x) for x in ga.split("-"))
        b_h, b_a = (int(x) for x in gb.split("-"))
        swing = (b_h - b_a) - (a_h - a_a)
        swings += int(swing > 0) - int(swing < 0)
        print(f"{sa:>6}  {ga:>12}  {gb:>12}  {swing:>+9d}")
    print(f"{'':6}  net goal-difference swing for the challenger: {swings:+d}")

    print()
    if wiring_ok:
        print("WIRING GATE PASSES: the challenger decision sees the same kind of "
              "world the incumbent does.")
        if float(cha["empty_sight_pct"]) > 8.0:
            print(f"  NOTE: empty-sight is {cha['empty_sight_pct']:.2f} % against a "
                  f"{inc['empty_sight_pct']:.2f} % incumbent.")
            print("  That is a §6.3 band, not a §6.2 invariant: the vision code, "
                  "the near-field band and the cone are identical in both arms,\n"
                  "  so it cannot be a feed regression. It is still SYSTEMATIC — "
                  "check the PER-SEED SPREAD above before calling it noise; when "
                  "every challenger seed\n  exceeds every incumbent seed it is a "
                  "consequence of the style the brain plays, and the mechanism "
                  "has to be identified before promotion.")
        print("Next: §6.3 on the production harness (--full) — this instrument "
              "does not decide football.")
    else:
        print("WIRING GATE FAILS: fix the feed before reading any football number.")
    return wiring_ok


def _load_dumps(out_dir: str, arms: List[str], seeds: List[int]
                ) -> Dict[str, List[Dict[str, Any]]]:
    """Read a previous run's per-seed dumps — no simulation, no new RNG."""
    results: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    missing: List[str] = []
    for s in seeds:
        for a in arms:
            path = os.path.join(out_dir, f"_{a.replace(os.sep, '_')}_{s}.json")
            if not os.path.exists(path):
                missing.append(path)
                continue
            with open(path, encoding="utf-8") as fh:
                results[a].append(json.load(fh))
    if missing:
        raise SystemExit("missing dumps:\n  " + "\n  ".join(missing))
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", default="brains,brains_v9",
                    help="comma list of brain dirs, or label=dir to run the "
                         "same dir twice with different env (see --arm-env)")
    ap.add_argument("--arm-env", default=None,
                    help="per-arm env for the knob A/B: "
                         "'label:ENV=VAL;label:ENV=VAL' (or the same as JSON) "
                         "e.g. 'blend0:PLOFA_RECEIVER_BLEND_W=0.0;"
                         "blend10:PLOFA_RECEIVER_BLEND_W=0.1'")
    ap.add_argument("--seeds", default=SEED_LIST)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", default="brains_v9/_gate_brain_dir")
    ap.add_argument("--arm", default=None, help="child mode: one match")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--full", action="store_true",
                    help="add the production pre-kickoff wiring (manager brains "
                         "+ substitution controller)")
    ap.add_argument("--report-only", action="store_true",
                    help="re-report an existing --out without playing anything")
    a = ap.parse_args()

    if a.arm:
        row = run_one(a.arm, int(a.seed), full=a.full)
        blob = json.dumps(row)
        if a.dump:
            with open(a.dump, "w", encoding="utf-8") as fh:
                fh.write(blob)
        print(f"{a.arm} seed {a.seed}: {row['home_goals']}-{row['away_goals']}")
        return 0

    arms, arm_dirs = _parse_arms(a.arms)
    arm_env = _parse_arm_env(a.arm_env)
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]

    if a.report_only:
        print(f"re-reporting {a.out} (no matches played)")
        results = _load_dumps(a.out, arms, seeds)
    else:
        print(f"brain dirs {arms}  seeds {seeds}  jobs {a.jobs}  "
              f"harness {'full' if a.full else 'bare'}\n")
        results = _run_grid(arms, seeds, a.out, a.jobs, full=a.full,
                            arm_dirs=arm_dirs, arm_env=arm_env)

    summaries = {arm: _arm_summary(arm, results[arm]) for arm in arms}
    with open(os.path.join(a.out, "_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summaries, fh, indent=1)

    print("\nper-seed scorelines")
    for arm in arms:
        print(f"  {arm:<14}" + "  ".join(f"{s}:{r}"
                                         for s, r in summaries[arm]["per_seed"]))

    ok = True
    if len(arms) == 2:
        ok = _print_gate(summaries[arms[0]], summaries[arms[1]])
    print(f"\nsummary -> {os.path.join(a.out, '_summary.json')}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
