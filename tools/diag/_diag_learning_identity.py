"""Identity probe — is the armed layer byte-identical when it cannot learn?

The seam is designed so that an armed layer with a zero adapter changes
nothing: ``logits' = logits + gain * (theta @ phi)`` with ``theta = 0`` is
``logits``.  That is an argument, not a measurement, and the whole opt-in
promise rests on it: if arming the layer perturbs a single decision, every A/B
against it is confounded by the RNG stream, not by learning.

FOUR ARMS, ONE SEED
-------------------
  OFF          ``PLOFA_PLAYER_LEARNING`` unset
  OFF-REPEAT   the same, run a second time — the HARNESS CONTROL
  ARMED-ETA0   armed, every learner built with ``eta = 0``
  ARMED        armed, production eta

OFF, OFF-REPEAT and ARMED-ETA0 must produce the same full-timeline fingerprint.
ARMED is expected to diverge: a player who learns then decides differently is
the layer doing its job.

WHY EACH ARM IS A SEPARATE PROCESS (2026-12-16)
-----------------------------------------------
The first version ran all four arms in ONE process.  OFF vs OFF-REPEAT then
diverged at event 33 of 2,284 — the control failed, so the probe could say
nothing about the layer, and the earlier "the float64 logit copy caused it"
diagnosis was unsupported (it compared a cold run to a warm one).

The repo's own ``tests/test_determinism.py`` records that in-process replay was
byte-identical as of 2026-10-04.  Something added since then makes a second
match in the same process differ, and that is a finding in its own right —
but it must not be allowed to masquerade as a learning effect.  Running each
arm cold is also how the real gates work (two processes, never one), so the
identity claim is then tested in the same conditions it will be relied on.

Usage:
    .venv/Scripts/python.exe tools/diag/_diag_learning_identity.py --seed 777
    # one arm in this process, for debugging:
    .venv/Scripts/python.exe tools/diag/_diag_learning_identity.py --arm off
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

os.environ.setdefault("PLOFA_ONBALL_VISION", "1")

import player_learning as pl  # noqa: E402
import surrogate_collect as sc  # noqa: E402

TEMPLATES = {"ATT": sc.TEMPLATE_ATT, "CAM": sc.TEMPLATE_CAM,
             "base": sc.TEMPLATE_BASE}

#: arm name -> the environment that defines it
ARM_ENV = {
    "off":        {},
    "off2":       {},
    "eta0":       {"PLOFA_PLAYER_LEARNING": "1", "PLOFA_LEARNING_ETA_SCALE": "0"},
    "armed":      {"PLOFA_PLAYER_LEARNING": "1"},
}


def _play(template: str, seed: int):
    random.seed(seed)
    eng = sc._build_match_components(
        "Probe FC", "Rival FC", "balanced", "fluid_counter",
        template=TEMPLATES[template],
    )
    pl.reset_pending()
    pl.reset_stats()
    return eng.simulate()


def _fingerprint(result) -> list:
    """Everything that can differ between two runs of the same seed.

    Two corrections after the first run (2026-12-15):

    * The primary actor is ``MatchEvent.player``, NOT ``primary_player``.  The
      first version read the wrong attribute, so every event compared an empty
      string and a difference in WHO acted was invisible.
    * ``second`` is INCLUDED.  ``event_chain.make_event`` stamps it with
      ``random.randint(0, 59)`` from the SHARED stream, so it is the first place
      a shifted RNG stream shows up — excluding it (as the first version did)
      makes the probe blind to exactly the failure it exists to catch.
    """
    rows = []
    for e in result.timeline:
        rows.append([
            int(getattr(e, "minute", 0)),
            int(getattr(e, "second", 0)),
            str(getattr(e, "event_type", "")),
            str(getattr(e, "team", "")),
            str(getattr(e, "player", "")),
            str(getattr(e, "secondary_player", "")),
            round(float(getattr(e, "location_x", 0.0)), 3),
            round(float(getattr(e, "location_y", 0.0)), 3),
            bool(getattr(e, "outcome", True)),
            round(float(getattr(e, "xg", 0.0)), 5),
            round(float(getattr(e, "xa", 0.0)), 5),
        ])
    return rows


def _run_arm(arm: str, template: str, seed: int) -> dict:
    """Play one arm IN THIS PROCESS.  Returns a JSON-safe summary."""
    # The layer is ON by default since 2026-12-19, so the OFF arms must set
    # the variable explicitly to 0 -- popping it would now ARM the learner.
    os.environ["PLOFA_PLAYER_LEARNING"] = "0"
    os.environ["PLOFA_LEARNING_ETA_SCALE"] = "1"
    os.environ.update(ARM_ENV[arm])
    pl.clear_learners()
    pl.reset_stats()
    result = _play(template, seed)
    rows = _fingerprint(result)
    blob = json.dumps(rows, separators=(",", ":")).encode()
    return {
        "arm": arm,
        "goals": f"{result.home_goals}-{result.away_goals}",
        "events": len(rows),
        "hash": hashlib.sha256(blob).hexdigest()[:16],
        "staged": pl.stats().get("staged", 0),
        "learned": pl.stats().get("learned", 0),
        "rows": rows,
    }


def _compare(name_a, a, name_b, b) -> bool:
    rows_a, rows_b = a["rows"], b["rows"]
    first = next((i for i, (x, y) in enumerate(zip(rows_a, rows_b)) if x != y),
                 None)
    if first is None and len(rows_a) != len(rows_b):
        first = min(len(rows_a), len(rows_b))
    if first is None:
        print(f"{name_a:<12} vs {name_b:<12} IDENTICAL  ({len(rows_a)} events, "
              f"{a['hash']})")
        return True
    print(f"{name_a:<12} vs {name_b:<12} DIVERGES at event {first} "
          f"of {len(rows_a)}/{len(rows_b)}")
    for row_a, row_b in zip(rows_a[first:first + 3], rows_b[first:first + 3]):
        print(f"    {name_a}: {row_a}\n    {name_b}: {row_b}")
    return False


def _run_child(arm: str, template: str, seed: int) -> dict:
    """Play one arm in a FRESH interpreter and return its summary."""
    fd, path = tempfile.mkstemp(suffix=".json", prefix=f"identity_{arm}_")
    os.close(fd)
    env = dict(os.environ)
    for var in ("PLOFA_PLAYER_LEARNING", "PLOFA_LEARNING_ETA_SCALE"):
        env.pop(var, None)
    env.update(ARM_ENV[arm])
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [sys.executable, os.path.abspath(__file__),
           "--arm", arm, "--seed", str(seed), "--template", template,
           "--dump", path]
    proc = subprocess.run(cmd, env=env, cwd=os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise SystemExit(f"arm {arm} failed:\n{proc.stdout}\n{proc.stderr}")
    with open(path, encoding="utf-8") as fh:
        summary = json.load(fh)
    os.unlink(path)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--template", default="ATT", choices=list(TEMPLATES))
    ap.add_argument("--arm", default=None, choices=list(ARM_ENV),
                    help="play ONE arm in this process (child mode)")
    ap.add_argument("--dump", default=None,
                    help="with --arm: write the summary JSON here")
    ap.add_argument("--in-process", action="store_true",
                    help="run all four arms in one process (the OLD way, kept "
                         "so the in-process determinism question stays "
                         "measurable)")
    a = ap.parse_args()

    if a.arm:
        summary = _run_arm(a.arm, a.template, a.seed)
        if a.dump:
            with open(a.dump, "w", encoding="utf-8") as fh:
                json.dump(summary, fh)
        print(f"{a.arm:<12} goals {summary['goals']}  "
              f"events {summary['events']}  hash {summary['hash']}  "
              f"staged {summary['staged']}  learned {summary['learned']}")
        return 0

    mode = "one process" if a.in_process else "one process per arm"
    print(f"seed {a.seed}  template {a.template}  ({mode})\n")
    outs = {}
    for arm in ("off", "off2", "eta0", "armed"):
        if a.in_process:
            outs[arm] = _run_arm(arm, a.template, a.seed)
        else:
            outs[arm] = _run_child(arm, a.template, a.seed)
        s = outs[arm]
        print(f"{arm:<12} goals {s['goals']}  events {s['events']}  "
              f"hash {s['hash']}  staged {s['staged']}  learned {s['learned']}")

    print()
    print("harness control (OFF twice — any difference here is not the layer):")
    control = _compare("OFF", outs["off"], "OFF-REPEAT", outs["off2"])
    print()
    if not control:
        print("HARNESS CONTROL FAILED.  Two identical disarmed runs of the same "
              "seed produced different matches, so this instrument cannot "
              "separate the layer from the engine.\n"
              "  Do NOT read the ARMED-ETA0 row as a verdict.\n"
              "  tests/test_determinism.py records in-process replay as "
              "byte-identical on 2026-10-04; something added since then has "
              "broken that.  Find it before any A/B.")
        _compare("OFF", outs["off"], "ARMED-ETA0", outs["eta0"])
        _compare("OFF", outs["off"], "ARMED", outs["armed"])
        return 1

    ok = _compare("OFF", outs["off"], "ARMED-ETA0", outs["eta0"])
    _compare("OFF", outs["off"], "ARMED", outs["armed"])
    print()
    if ok:
        print("PASS: arming the layer with eta = 0 changes nothing — every "
              "A/B against 'off' measures learning, not the RNG stream.")
        return 0
    print("FAIL: the armed-but-zero layer perturbs the match.  Every A/B is "
          "confounded until the seam is fixed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
