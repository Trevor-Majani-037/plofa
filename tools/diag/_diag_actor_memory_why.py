"""Why did the actor-memory gate show zero recalls? One-match probe."""
import os, sys
os.environ["PLOFA_ACTOR_MEMORY"] = "1"
sys.path.insert(0, r"D:\PLOFA\plofa")
sys.path.insert(0, r"D:\PLOFA\plofa\tools\diag")

import contextlib, io, random
from collections import Counter

import perception
from brain_integration import set_cognition
from cognition.mind import PlayerMind, clear_minds, register_mind
from cognition_brain import engage_mind_observer
from roster_loader import get_loader
from _diag_chance_coords import XLSX, build_pair

STATS = Counter()
ORIG = perception._actor_memory_update_and_inject


def probe(pe, observer, minute, input_lists, seen_lists, engine, seed, sigma):
    mates_in, defs_in = input_lists
    mates_seen, defs_seen = seen_lists
    seen_names = {getattr(a, "name", "") for a in mates_seen + defs_seen}
    unseen = [a for a in (mates_in or []) + (defs_in or [])
              if getattr(a, "name", "") not in seen_names]
    STATS["calls"] += 1
    STATS["unseen_total"] += len(unseen)
    mem = perception._recall_for(pe, observer)
    STATS["mem_total"] += len(mem)
    STATS["unseen_with_mem"] += sum(1 for a in unseen
                                    if getattr(a, "name", "") in mem)
    for a in unseen:
        rec = mem.get(getattr(a, "name", ""))
        if rec is not None:
            age = float(minute) * 60.0 - rec.t
            STATS["age_le_0"] += int(age <= 0.0)
            STATS["age_0_4"] += int(0.0 < age <= 4.0)
            STATS["age_gt_4"] += int(age > 4.0)
    STATS["minute_zero"] += int(float(minute) == 0.0)
    STATS["minute_45"] += int(abs(float(minute) - 45.0) < 1e-9)
    if STATS["calls"] <= 5:
        print("CALL minute=%s observer=%s in=%d seen=%d unseen=%d mem=%d" % (
            minute, observer, len((mates_in or []) + (defs_in or [])),
            len(seen_names), len(unseen), len(mem)))
    out = ORIG(pe, observer, float(minute) * 60.0,
               input_lists, seen_lists, engine, seed, sigma)
    if out[2]:
        STATS["with_recall"] += 1
    return out


perception._actor_memory_update_and_inject = probe

OP = perception.perceive


def pprobe(*args, **kwargs):
    if STATS["perceive_calls"] < 4:
        gs = args[8] if len(args) > 8 else None
        print("GS type=%s minute_arg=%s clock=%s" % (
            type(gs).__name__, args[9] if len(args) > 9 else "?",
            getattr(gs, "match_clock_s", "NA")), file=sys.stderr)
    STATS["perceive_calls"] += 1
    return OP(*args, **kwargs)


perception.perceive = pprobe

random.seed(123)
clear_minds()
loader = get_loader(XLSX)
for club in ("Oxton", "Natrican"):
    squad = loader.build_matchday_squad(club)
    for t in squad["starters"] + squad["substitutes"]:
        register_mind(t[0], PlayerMind())
set_cognition(True)
engage_mind_observer()
with contextlib.redirect_stdout(io.StringIO()):
    build_pair("Oxton", "Natrican").simulate()
print(dict(STATS))
