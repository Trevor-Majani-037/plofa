"""Read-only tracker for the promoted through-ball rule. Costs ZERO sim CPU:
reads match JSONs the season runner already wrote.

Reports through-ball volume, whether through balls actually lead to shots,
team chances created and the top creator, grouped by file date so the
pre/post PLOFA_TB_ANY_STEP era is visible without a rerun.

    .venv\\Scripts\\python.exe tools\\diag\\_track_creative_outcomes.py [season]

Run after each matchday and compare the LAST table rows against the earlier
ones. Nothing is written; no engine code is imported.
"""
import glob
import json
import os
import statistics
import sys
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SEASON = sys.argv[1] if len(sys.argv) > 1 else "26/27"

SHOTS = {"SHOT_ON_TARGET", "SHOT_OFF_TARGET", "SHOT_BLOCKED", "HIT_WOODWORK",
         "GOAL", "PENALTY_SCORED", "PENALTY_MISSED", "FREEKICK_DIRECT"}
TB = "THROUGH_BALL"

files = []
for f in glob.glob("plofa_output/*/*.json"):
    try:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
    except Exception:
        continue
    if (d.get("match") or {}).get("season") != SEASON:
        continue
    files.append((f, d))

print("TRACKER — season %s, %d match files" % (SEASON, len(files)))
print("Reading exported timelines only; no matches are simulated.\n")

by_date = defaultdict(list)

for f, d in sorted(files, key=lambda kv: os.path.getmtime(kv[0])):
    m = d["match"]
    tl = d.get("timeline") or []
    date = os.path.basename(f).split("_")[-1][:10]
    mdate = os.path.basename(f).split("_")[-1][:10]
    stamp = __import__("datetime").datetime.fromtimestamp(os.path.getmtime(f)).strftime("%Y-%m-%d")

    tbs = [(i, e) for i, e in enumerate(tl) if e.get("type") == TB]
    # Did the TB reach a shot? Look forward for the named receiver first,
    # then for any shot by the same team within 12 events.
    reached = 0
    receiver_shot = 0
    for i, e in tbs:
        receiver = e.get("secondary_player") or ""
        team = e.get("team") or ""
        found = False
        for j in range(i + 1, min(len(tl), i + 13)):
            nxt = tl[j]
            if nxt.get("type") in SHOTS and nxt.get("team") == team:
                found = True
                if receiver and nxt.get("player") == receiver:
                    receiver_shot += 1
                break
        reached += int(found)

    per_team = {}
    for t in (m.get("home_team"), m.get("away_team")):
        pp = [(p.get("chances_created", 0) or 0, name) for name, p in d.get("players", {}).items()
              if p.get("team") == t]
        tc = sum(c for c, _ in pp)
        top = max(pp) if pp else (0, "-")
        per_team[t] = (tc, top[0], top[1])
    cc_total = sum(v[0] for v in per_team.values())
    best_top = max(v[1] for v in per_team.values())
    rows = by_date[stamp]
    rows.append((m.get("matchday"), m.get("home_team"), m.get("away_team"),
                 len(tbs), reached, receiver_shot, cc_total, best_top))

print("PER FILE DATE  (TB = through balls both teams; conv = TB followed by a shot)")
for stamp in sorted(by_date):
    rows = by_date[stamp]
    print("\n  %s   files=%d" % (stamp, len(rows)))
    for md, h, a, tb, conv, rconv, cc, top in rows:
        print("    MD%-2s %-18s v %-18s TB=%2d conv=%2d to_receiver=%2d teamCC=%2d top=%d"
              % (md or "?", h[:18], a[:18], tb, conv, rconv, cc, top))
    print("    --- mean TB/match %.2f  TB->shot %.1f%%  teamCC/match %.2f  best top %.2f" % (
        statistics.mean(r[3] for r in rows),
        100 * sum(r[4] for r in rows) / sum(r[3] for r in rows) if sum(r[3] for r in rows) else 0,
        statistics.mean(r[6] for r in rows),
        statistics.mean(r[7] for r in rows)))

print("\nHOW TO READ THIS GOING FORWARD")
print("  Rows dated 2026-11-26 or later are under PLOFA_TB_ANY_STEP=1.")
print("  Watch TB/match, TB->shot%% and teamCC/match in the LAST block.")
print("  If teamCC rises over several matchdays, the slow-burn effect is real.")
