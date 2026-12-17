"""Determinism bisect — is a second match in the same process the same match?

WHAT THIS ANSWERS (measured, not argued)
----------------------------------------
``tests/test_determinism.py`` records that three runs of one seed in ONE process
and in THREE separate processes all produced a byte-identical 3,283-event
timeline (2026-10-04).  On 2026-12-16 the learning identity probe ran the same
match twice, disarmed, and got two different matches, diverging at event 33 of
2,284 — with the strengthened fingerprint (``MatchEvent.player``, plus
``second``, the one field ``make_event`` draws from the shared RNG).

This probe separates the three possible causes:

  BUILD      ``_build_match_components`` consumes a different number of draws
             the second time it is called in a process (a first-call-only
             initialiser eating RNG).
  SIMULATE   the build is identical but ``simulate()`` branches on something
             that is not the RNG stream (a module-level cache, an object
             identity, a set/dict iteration order).
  PROCESS    in-process replay is broken but a COLD process is reproducible —
             which is the only regime the gates actually use.

MODES
-----
  --one-shot            build + simulate once, print the hash (child)
  --matches N           play N matches in THIS process, re-seeding each time
                        (child), and report the hash of each
  (no mode)             the parent: spawns 3 cold children and one warm child

Match narration is suppressed: only the JSON summary is printed.

Usage:
    .venv/Scripts/python.exe tools/diag/_diag_determinism.py
    .venv/Scripts/python.exe tools/diag/_diag_determinism.py --one-shot
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import random
import subprocess
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

os.environ.setdefault("PLOFA_ONBALL_VISION", "1")

import surrogate_collect as sc  # noqa: E402

TEMPLATES = {"ATT": sc.TEMPLATE_ATT, "CAM": sc.TEMPLATE_CAM,
             "base": sc.TEMPLATE_BASE}
HERE = os.path.abspath(__file__)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


def _build(template: str, seed: int):
    random.seed(seed)
    return sc._build_match_components(
        "Probe FC", "Rival FC", "balanced", "fluid_counter",
        template=TEMPLATES[template],
    )


def _hash(result) -> str:
    h = hashlib.sha256()
    for e in result.timeline:
        h.update(f"{e.minute}|{e.second}|{e.event_type}|{e.team}|{e.player}|"
                 f"{e.secondary_player}|{round(e.location_x, 3)}|"
                 f"{round(e.location_y, 3)}|{e.outcome}|{round(e.xg, 5)}|"
                 f"{round(e.xa, 5)};".encode())
    return h.hexdigest()[:16]


def _rng() -> str:
    return hashlib.sha256(repr(random.getstate()).encode()).hexdigest()[:16]


def _play(template: str, seed: int) -> Dict[str, Any]:
    """seed -> build -> simulate, with the narration silenced."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        eng = _build(template, seed)
        after_build = _rng()
        result = eng.simulate()
    return {
        "hash": _hash(result),
        "events": len(result.timeline),
        "goals": f"{result.home_goals}-{result.away_goals}",
        "rng_after_build": after_build,
        "rng_after_sim": _rng(),
    }


def _child(template: str, seed: int, matches: int) -> None:
    rows = [_play(template, seed) for _ in range(max(1, matches))]
    print(json.dumps(rows))


def _spawn(template: str, seed: int, matches: int) -> List[Dict[str, Any]]:
    proc = subprocess.run(
        [sys.executable, HERE, "--seed", str(seed), "--template", template,
         "--matches", str(matches)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if proc.returncode != 0:
        raise SystemExit(f"child failed:\n{proc.stderr[-3000:]}")
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("[")]
    if not line:
        raise SystemExit(f"child produced no JSON:\n{proc.stdout[-2000:]}")
    return json.loads(line[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--template", default="ATT", choices=list(TEMPLATES))
    ap.add_argument("--matches", type=int, default=1)
    ap.add_argument("--one-shot", action="store_true")
    a = ap.parse_args()

    if a.matches > 1 or a.one_shot:
        _child(a.template, a.seed, 1 if a.one_shot else a.matches)
        return 0

    print(f"seed {a.seed}  template {a.template}  python "
          f"{sys.version.split()[0]}  PYTHONHASHSEED="
          f"{os.environ.get('PYTHONHASHSEED', '(unset)')}\n")

    print("A. COLD processes (one match each, three separate interpreters)")
    cold: List[Dict[str, Any]] = []
    for i in range(3):
        row = _spawn(a.template, a.seed, 1)[0]
        cold.append(row)
        print(f"   [{i}] events {row['events']:>4}  hash {row['hash']}  "
              f"goals {row['goals']}")
    cold_ok = len({r["hash"] for r in cold}) == 1
    print(f"   identical across cold processes: {cold_ok}")

    print("\nB. WARM process (three matches, re-seeded each time, ONE interpreter)")
    warm = _spawn(a.template, a.seed, 3)
    for i, row in enumerate(warm):
        print(f"   [{i}] events {row['events']:>4}  hash {row['hash']}  "
              f"goals {row['goals']}  rng_after_build {row['rng_after_build']}")
    warm_ok = len({r["hash"] for r in warm}) == 1
    print(f"   identical within one process: {warm_ok}")
    print(f"   build consumes the same draws every time: "
          f"{len({r['rng_after_build'] for r in warm}) == 1}")

    print("\nC. cold vs the first warm run")
    print(f"   same hash: {cold[0]['hash'] == warm[0]['hash']}")

    print("\nVERDICT")
    if cold_ok and warm_ok:
        print("   the engine is deterministic in both regimes — the identity "
              "probe's control failure came from somewhere else (its own "
              "in-process state, not the match).")
    elif cold_ok and not warm_ok:
        print("   COLD is reproducible; a SECOND match in one process is not.")
        print("   -> every gate is still valid (one process per match), but any")
        print("      in-process A/B or multi-match replay (season runner, "
              "auto_run_match loops) is not reproducible across runs.")
        print("   -> the cause is in-process state that survives simulate(): a "
              "module-level cache/registry, or build drawing a different "
              "number of RNG values on a warm call.")
    else:
        print("   even COLD processes disagree — this is not warm state, it is")
        print("   an ambient source of entropy. Nothing in this repo can be "
              "replayed until it is found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
