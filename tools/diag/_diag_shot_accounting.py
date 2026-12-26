"""
PLOFA 26/27 - SHOT ACCOUNTING DIAGNOSTIC (Phase 0)
===================================================
tools/diag/_diag_shot_accounting.py

READ-ONLY. Loads every stored match feed under `plofa_output/`, rebuilds the
timeline as plain event objects and reports, per team-match:

  1. RAW vs CANONICAL shot totals - what the stored player rows say against
     what `shot_accounting.canonical_shots` says for the same timeline.
  2. Invariants - one bucket per shot, xG = penalty + open play + set piece,
     npxg = open play + set piece, one shot-map row per shot.
  3. Pairing exceptions - orphan goals, paired / unpaired direct free-kick
     markers, penalties on / off target.
  4. Situation stamps - shot rows by type x situation, and the outcome of
     every direct free-kick marker (the rows that read "open_play" today).
  5. Ledger vs canonical - `ChanceCreationLedger` under
     PLOFA_SHOT_ACCOUNTING_V2 must see exactly the canonical shot count.
  6. Pass population parity - which event types feed `passes_attempted` in
     the exporter vs the battlefield benchmark's PLOFA definition, so a pass
     target is only set after the populations are compared.

Nothing is written anywhere: no `plofa_output/` file, no season state.

Usage:
    .venv\\Scripts\\python.exe tools/diag/_diag_shot_accounting.py
    .venv\\Scripts\\python.exe tools/diag/_diag_shot_accounting.py --path plofa_output/<dir>/<match>.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from match_engine import EventType, SituationType   # noqa: E402
import shot_accounting                              # noqa: E402
from chance_creation import ChanceCreationLedger    # noqa: E402


#: Event types the exporter's StatAccumulator turns into `passes_attempted`.
EXPORTER_PASS_EVENTS = (
    EventType.PASS, EventType.PROGRESSIVE_PASS, EventType.THROUGH_BALL,
    EventType.SWITCH_OF_PLAY, EventType.GOAL_KICK,
)
#: The battlefield report's PLOFA pass definition (crosses once, corners in).
BATTLEFIELD_PLOFA_PASS_EVENTS = (
    EventType.PASS, EventType.PROGRESSIVE_PASS, EventType.THROUGH_BALL,
    EventType.SWITCH_OF_PLAY, EventType.CROSS_ATTEMPT, EventType.CORNER_TAKEN,
)


def _event_from_row(row: dict):
    etype = EventType.__members__.get(row.get("type") or "")
    if etype is None:
        return None
    sit = row.get("situation")
    situation = SituationType.__members__.get(str(sit).upper()) if sit else None
    return SimpleNamespace(
        event_type=etype,
        team=row.get("team") or "",
        player=row.get("player") or "",
        secondary_player=row.get("secondary_player") or "",
        situation=situation,
        xg=float(row.get("xg") or 0.0),
        xa=float(row.get("xa") or 0.0),
        location_x=row.get("x"),
        location_y=row.get("y"),
        end_x=row.get("end_x"),
        end_y=row.get("end_y"),
        outcome=bool(row.get("outcome")),
        body_part="",
        metadata={},
        minute=int(row.get("minute") or 0),
        second=int(row.get("second") or 0),
    )


def _match_files(path: str | None):
    pattern = path or os.path.join("plofa_output", "*", "*.json")
    for p in sorted(glob.glob(pattern)):
        try:
            with open(p, encoding="utf-8") as f:
                doc = json.load(f)
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        rows = doc.get("timeline") or []
        if not rows:
            continue
        yield p, doc, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--path", default=None,
                    help="one stored match JSON (default: every plofa_output feed)")
    args = ap.parse_args()

    # The ledger arm this diagnostic audits is the canonical one. Process-local
    # env only - nothing on disk changes.
    os.environ["PLOFA_SHOT_ACCOUNTING_V2"] = "1"

    files = 0
    team_matches = 0
    player_rows = 0
    raw = Counter()
    canon = Counter()
    raw_xg = 0.0
    canon_xg = 0.0
    counters: Counter = Counter()
    invariant_failures = []
    ledger_mismatches = []
    shot_rows_by_type_situation = Counter()
    fk_marker_outcomes = Counter()
    pass_counts = Counter()

    for path, doc, rows in _match_files(args.path):
        files += 1
        players = doc.get("players") or {}
        teams = {p.get("team") for p in players.values() if isinstance(p, dict)}
        team_matches += max(1, len(teams))
        player_rows += len(players)

        # ── 1. raw player rows ───────────────────────────────────
        for p in players.values():
            if not isinstance(p, dict):
                continue
            raw["shots_on_target"] += p.get("shots_on_target", 0) or 0
            raw["shots_off_target"] += p.get("shots_off_target", 0) or 0
            raw["shots_blocked_att"] += p.get("shots_blocked_att", 0) or 0
            raw["hit_woodwork"] += p.get("hit_woodwork", 0) or 0
            raw["shots_inside_box"] += p.get("shots_inside_box", 0) or 0
            raw["shot_map_rows"] += len(p.get("shot_map") or [])
            raw_xg += float(p.get("xg") or 0.0)

        events = [e for e in (_event_from_row(r) for r in rows) if e is not None]
        for idx, r in enumerate(rows):
            pass_counts[r.get("type")] += 1
            if r.get("type") in ("SHOT_ON_TARGET", "SHOT_OFF_TARGET",
                                 "SHOT_BLOCKED", "HIT_WOODWORK", "GOAL"):
                shot_rows_by_type_situation[
                    (r.get("type"), r.get("situation") or "")] += 1
            if r.get("type") == "FREEKICK_DIRECT":
                nxt = rows[idx + 1] if idx + 1 < len(rows) else {}
                fk_marker_outcomes[(nxt.get("type"), nxt.get("situation"))] += 1

        # ── 2-3. canonical records ───────────────────────────────
        local: Counter = Counter()
        records = shot_accounting.canonical_shots(events, local)
        counters.update(local)
        totals = shot_accounting.summarize_by_player(records)
        invariant_failures.extend(
            f"{os.path.basename(path)}: {f}"
            for f in shot_accounting.check_invariants(totals))
        by = shot_accounting.summary(events)
        canon["shots"] += by["shots"]
        canon["goals"] += by["goals"]
        canon["shots_on_target"] += by["shots_on_target"]
        canon["inside_box"] += by["inside_box"]
        canon_xg += by["xg"]

        # ── 5. ledger must see the same shots ───────────────────
        ledger = ChanceCreationLedger(events).compute()
        if len(ledger.records) != len(records):
            ledger_mismatches.append(
                (os.path.basename(path), len(ledger.records), len(records)))

    if not files:
        print("no stored match feeds found")
        return 1

    tm = float(team_matches)
    raw_shots = (raw["shots_on_target"] + raw["shots_off_target"]
                 + raw["shots_blocked_att"] + raw["hit_woodwork"])
    raw_sot = raw["shots_on_target"]
    print(f"corpus: {files} feeds, {team_matches} team-matches, {player_rows} player rows")
    print()
    print("RAW stored player rows vs CANONICAL records (per team-match)")
    print(f"  {'metric':<22}{'raw':>12}{'canonical':>12}")
    print(f"  {'shots (4 parts)':<22}{raw_shots / tm:>12.3f}{canon['shots'] / tm:>12.3f}")
    print(f"  {'shots on target':<22}{raw_sot / tm:>12.3f}{canon['shots_on_target'] / tm:>12.3f}")
    print(f"  {'goals':<22}{'-':>12}{canon['goals'] / tm:>12.3f}")
    print(f"  {'xG':<22}{raw_xg / tm:>12.3f}{canon_xg / tm:>12.3f}")
    print(f"  {'xG / shot':<22}-{'-':>11}{canon_xg / max(1, canon['shots']):>12.4f}")
    print(f"  {'SOT share %':<22}{100 * raw_sot / max(1, raw_shots):>12.2f}"
          f"{100 * canon['shots_on_target'] / max(1, canon['shots']):>12.2f}")
    print(f"  {'inside-box share %':<22}{100 * raw['shots_inside_box'] / max(1, raw_shots):>12.2f}"
          f"{100 * canon['inside_box'] / max(1, canon['shots']):>12.2f}")
    print(f"  {'conversion %':<22}{'-':>12}"
          f"{100 * canon['goals'] / max(1, canon['shots']):>12.2f}")
    print(f"  {'shot-map rows':<22}{'(not stored)':>12}"
          f"{canon['shots'] / tm:>12.3f}   (canonical = one row per shot)")
    print()
    print("pairing counters:", dict(counters))
    print(f"invariant failures: {len(invariant_failures)}"
          + (f"  e.g. {invariant_failures[:3]}" if invariant_failures else ""))
    print(f"ledger != canonical matches: {len(ledger_mismatches)}"
          + (f"  e.g. {ledger_mismatches[:3]}" if ledger_mismatches else ""))
    print()
    print("shot rows by type x situation (stored):")
    for (t, s), n in sorted(shot_rows_by_type_situation.items()):
        print(f"  {t:<16}{s or '(none)':<18}{n:>6}")
    print("direct free-kick marker -> next row (stored):")
    for (t, s), n in sorted(fk_marker_outcomes.items(), key=lambda kv: -kv[1]):
        print(f"  {str(t):<16}{str(s or '(none)'):<18}{n:>6}")
    print()
    print("pass population parity (events over the corpus)")
    exp = sum(pass_counts.get(e.name, 0) for e in EXPORTER_PASS_EVENTS)
    bf = sum(pass_counts.get(e.name, 0) for e in BATTLEFIELD_PLOFA_PASS_EVENTS)
    for e in sorted(set(EXPORTER_PASS_EVENTS) | set(BATTLEFIELD_PLOFA_PASS_EVENTS),
                    key=lambda ev: ev.name):
        marks = ("E" if e in EXPORTER_PASS_EVENTS else " ") + \
                ("B" if e in BATTLEFIELD_PLOFA_PASS_EVENTS else " ")
        print(f"  {marks} {e.name:<18}{pass_counts.get(e.name, 0):>8}"
              f"  ({pass_counts.get(e.name, 0) / tm:.3f}/team-match)")
    print(f"  exporter population:    {exp} ({exp / tm:.3f}/team-match)")
    print(f"  battlefield PLOFA:      {bf} ({bf / tm:.3f}/team-match)")
    print("  (E = exporter counts it, B = battlefield PLOFA definition)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
