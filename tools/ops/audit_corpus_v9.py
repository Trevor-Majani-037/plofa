"""Audit a situational corpus against the v9 collection targets.

The v8 corpus starved the attacking third (AM 34 steps, WING 101 of 6,032) and
that is the strongest single explanation for weak chance creation.  A retrain
on another lopsided corpus would reproduce it, so the corpus is AUDITED before
a single weight is trained.

Two profiles:

``--profile full``  (default) the real targets (revised 2026-12-14 to the
                    measured engine touch diet — see TARGETS): every family
                    >= 350 steps and >= 3 % of steps, AM + WING >= 1,000
                    combined, attacking roles >= 15 %, direction-aware
                    final third >= 15 %, >= 80 % touch coverage.
``--profile smoke`` structural only (loads, widths, plan input, goal geometry).
                    Use it on a 2-match smoke corpus, where volume targets
                    cannot be met by definition and are not the question.

Exit code is 0 when every checked target passes, 1 otherwise.  A FAIL is a
hard refusal ("do not train on this"); a WARN is context that does not block.

Usage:
    python tools/ops/audit_corpus_v9.py --corpus brains_trainer/corpus_v9_a.sequences.json
    python tools/ops/audit_corpus_v9.py --corpus brains_trainer/smoke_v9.sequences.json \
        --raw brains_trainer/smoke_v9.raw.json --profile smoke
    python tools/ops/audit_corpus_v9.py --corpus ... --json brains_trainer/audit_v9.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import numpy as np  # noqa: E402

from situational_brain import ROLE_D, STATE_D  # noqa: E402
from situational_distill import load_sequences  # noqa: E402

#: The role families, in the order a coach would read them.
FAMILIES = ("GK", "CB", "FB", "DM", "CM", "AM", "WING", "ST")

TARGETS = {
    "min_family_steps": 350,
    "min_family_share": 0.03,
    "min_am_wing_steps": 1000,      # AM + WING combined
    "min_attacking_share": 0.15,    # AM + WING + ST
    "min_final_third": 0.15,
    "min_coverage": 0.80,
    "min_goal_geometry": 0.50,
    "min_plan_unique": 2,
}

# REVISED TARGETS (2026-12-14, after the first v9 collection + diagnostics)
# ---------------------------------------------------------------------------
# The plan's original volume table asked for every family >= 1,200 steps,
# AM and WING >= 2,000 EACH, no family < 8 %, attacking >= 20 %, final third
# >= 40 %.  Three measurements showed those numbers were not grounded in the
# engine's own touch diet:
#
# 1. INCONSISTENT ARITHMETIC.  2,000 steps for AM at 8 % share needs a
#    corpus of >= 25,000 steps; the plan's own volume target is 12,000.
#    AM 8 % + WING 8 % + ST 8 % = 24 % already exceeds "attacking >= 20 %".
# 2. THE ENGINE'S TOUCH DIET.  Measured on the first 4-match v9 chunk
#    (raw decisions, i.e. before any sequence grouping): CB 30.7 %,
#    CM 20.1 %, FB 16.1 %, GK 15.0 %, DM 8.3 %, ST 5.6 %, WING 3.3 %,
#    AM 1.0 % -> attacking roles 9.8 %.  One-match diagnostics
#    (tools/diag/_diag_v9_template.py, seed 700) with an attacker-rich
#    template: ATT (5 attackers) -> attacking 20.3 %, AM 3.3 %, WING 8.0 %,
#    ST 9.0 %, CM 5.2 %; CAM -> attacking 14.4 %, AM 3.9 %, CM 13.7 %.
#    AM is structurally ~3.5 % of touches with one CAM on the pitch; 8 %
#    is unreachable without stacking two CAMs on one home position.
# 3. THE FINAL-THIRD NUMBER WAS MIRRORED.  `state[0]` is ABSOLUTE ball x.
#    The v8 figure of 43.7 % counted the away side's OWN third as its final
#    third.  Direction-aware: v8 = 29.3 %, first v9 chunk = 16.7 % (the
#    current engine, vision ON, plays less in the final third than the
#    Oct-22 v8 corpus did).
#
# The targets below are the honest floors for 20-30 matches under the
# [ATT, CAM] rotation: every family gets enough steps to train its brain
# (>= 350; v8 AM was 34), AM + WING >= 1,000 combined (v8: 135), attacking
# roles >= 15 % (v8: 6.9 %), direction-aware final third >= 15 %.  The
# audit still refuses a corpus that repeats v8's starvation.

#: The engine's phase constants (``possession_phases``), copied so the audit
#: does not import the engine and cannot drift from it silently: the numbers
#: are printed next to the measured shares.
THIRD_DEPTH = 35.0
FINAL_THIRD_X = 70.0


class Audit:
    """Collects (check, value, target, verdict) rows and prints a table."""

    def __init__(self) -> None:
        self.rows = []

    def add(self, check: str, value: str, target: str, verdict: str) -> None:
        self.rows.append({"check": check, "value": value, "target": target,
                          "verdict": verdict})

    def ok(self, check, value, target):
        self.add(check, value, target, "PASS")

    def fail(self, check, value, target):
        self.add(check, value, target, "FAIL")

    def warn(self, check, value, target):
        self.add(check, value, target, "WARN")

    def inf(self, check, value, target=""):
        self.add(check, value, target, "INFO")

    @property
    def failed(self) -> bool:
        return any(r["verdict"] == "FAIL" for r in self.rows)

    def render(self) -> str:
        widths = [max(len(str(r[k])) for r in self.rows)
                  for k in ("check", "value", "target", "verdict")]
        widths = [max(w, len(h)) for w, h in
                  zip(widths, ("check", "value", "target", "verdict"))]
        line = "  ".join("{:<%d}" % w for w in widths)
        out = [line.format("check", "value", "target", "verdict"),
               line.format(*("-" * w for w in widths))]
        for r in self.rows:
            out.append(line.format(r["check"], r["value"], r["target"],
                                   r["verdict"]))
        return "\n".join(out)

    def to_dict(self) -> dict:
        return {"rows": self.rows, "failed": self.failed}


def _pct(v: float) -> str:
    return f"{v:.1%}"


def _family_steps(seqs) -> "collections.OrderedDict[str, int]":
    counts: "collections.OrderedDict[str, int]" = collections.OrderedDict(
        (f, 0) for f in FAMILIES)
    for s in seqs:
        fam = s.position or "?"
        counts[fam] = counts.get(fam, 0) + len(s)
    return counts


def _raw_steps_per_family(path: str) -> dict:
    """Decisions per family in the RAW pairs, keyed by family.

    APPROXIMATE, and labelled as such: the raw corpus holds the DECISIONS THAT
    WERE REWARDED, so it is a denominator of the same order as the collected
    touches, not an exact one.  It is still the only way to see the singleton
    loss: a CAM whose touches are always isolated never reaches a 2-step
    sequence, and the sequence file alone cannot show that they existed.
    """
    from role_features import _role_family

    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    counts: dict = collections.Counter()
    for row in data.get("pairs", []):
        raw = row.get("position", "") or ""
        counts[_role_family(raw) or raw] += 1
    return dict(counts)


def _attacks_right_flags(corpus_path: str):
    """Per-step attacking direction, aligned with ``load_sequences`` order.

    ``state[0]`` is the ABSOLUTE ball x / 105 (see ``brain_sensors.py``),
    so the final third is x >= 70 for a side attacking right and x <= 35
    for a side attacking left.  The collector records ``attacks_right`` on
    every step since 2026-12-14.  A corpus that predates the field returns
    None: the audit then refuses to trust the ball-x column instead of
    silently mis-reading half the rows (which is what happened on the
    first v9 chunk: 79.8 % "agreement" with phase, 100 % for the home
    side, 61 % for the away side).
    """
    with open(corpus_path, encoding="utf-8") as fh:
        raw = json.load(fh)
    flags = []
    for entry in raw.get("sequences", []):
        steps = entry.get("steps") or []
        if not steps:
            continue
        for s in steps:
            if "attacks_right" not in s:
                return None
            flags.append(bool(s["attacks_right"]))
    return np.asarray(flags, dtype=bool)


def audit(corpus_path: str, raw_path: str | None, profile: str) -> Audit:
    a = Audit()

    try:
        seqs = load_sequences(corpus_path)
    except Exception as exc:            # noqa: BLE001 - the failure IS the report
        a.fail("corpus loads", f"{type(exc).__name__}: {exc}", "loadable")
        return a

    steps = sum(len(s) for s in seqs)
    a.ok("corpus loads", f"{len(seqs)} sequences, {steps} steps", "loadable")
    a.ok("role width", str(sorted({s.role.shape[1] for s in seqs})),
         f"{{{ROLE_D}}}")
    a.ok("state width", str(sorted({s.state.shape[1] for s in seqs})),
         f"{{{STATE_D}}}")

    # ---- family diet -------------------------------------------------------
    counts = _family_steps(seqs)
    for fam, n in counts.items():
        share = (n / steps) if steps else 0.0
        label = f"family {fam}"
        shown = f"{n} steps ({_pct(share)})"
        if profile == "smoke":
            a.inf(label, shown)
            continue
        if n < TARGETS["min_family_steps"]:
            a.fail(label, shown, f">= {TARGETS['min_family_steps']} steps")
        else:
            a.ok(label, shown, f">= {TARGETS['min_family_steps']} steps")
        if share < TARGETS["min_family_share"]:
            a.fail(label + " share", shown, f">= {_pct(TARGETS['min_family_share'])}")
        else:
            a.ok(label + " share", shown, f">= {_pct(TARGETS['min_family_share'])}")

    amw = counts.get("AM", 0) + counts.get("WING", 0)
    if profile != "smoke":
        if amw >= TARGETS["min_am_wing_steps"]:
            a.ok("AM + WING steps", str(amw),
                 f">= {TARGETS['min_am_wing_steps']} steps")
        else:
            a.fail("AM + WING steps", str(amw),
                   f">= {TARGETS['min_am_wing_steps']} steps")
    else:
        a.inf("AM + WING steps", str(amw))

    attack = sum(counts.get(f, 0) for f in ("AM", "WING", "ST"))
    att_share = (attack / steps) if steps else 0.0
    shown_att = f"{attack} steps ({_pct(att_share)})"
    if profile == "smoke":
        a.inf("attacking roles (AM+WING+ST)", shown_att)
    elif att_share >= TARGETS["min_attacking_share"]:
        a.ok("attacking roles (AM+WING+ST)", shown_att,
             f">= {_pct(TARGETS['min_attacking_share'])}")
    else:
        a.fail("attacking roles (AM+WING+ST)", shown_att,
               f">= {_pct(TARGETS['min_attacking_share'])}")

    # ---- the final third ---------------------------------------------------
    phases = np.concatenate([s.phase for s in seqs]) if seqs else np.zeros(0)
    state = np.concatenate([s.state for s in seqs]) if seqs else np.zeros((0, STATE_D))
    p_upper = float(np.mean(np.isin(phases, (2, 3)))) if len(phases) else 0.0
    p_box = float(np.mean(phases == 3)) if len(phases) else 0.0

    # `state[0]` is the ABSOLUTE ball x / 105.  Normalise it by the team's
    # attacking direction before asking where the final third is; the
    # per-step `attacks_right` flag is recorded by the collector.  That is
    # testable: REGROUP_BUILD_UP is exactly `nx < THIRD_DEPTH`, so the two
    # must agree.
    agree = None
    x_frac = None
    if len(phases):
        ar = _attacks_right_flags(corpus_path)
        nx_raw = state[:, 0] * 105.0
        if ar is not None and len(ar) == len(nx_raw):
            nx = np.where(ar, nx_raw, 105.0 - nx_raw)
        else:
            nx = nx_raw
            a.warn("attacks_right recorded", "no", "per-step flag (v9)")
        agree = float(np.mean((nx < THIRD_DEPTH) == (phases == 0)))
        x_frac = float(np.mean(nx >= FINAL_THIRD_X))
        a.inf("slot-0 agrees with phase", _pct(agree), "> 90% to be trusted")
    a.inf("final third (phase upper bound)", _pct(p_upper), "phases 2+3")
    a.inf("final third (BOX only)", _pct(p_box), "phase 3")
    if x_frac is not None:
        a.inf("final third (x >= 70 m, direction-aware)", _pct(x_frac), "ball x")

    use_x = agree is not None and agree >= 0.90
    final = x_frac if use_x else p_upper
    source = "ball x" if use_x else "phase upper bound"
    if profile != "smoke":
        shown = f"{_pct(final)} ({source})"
        if final >= TARGETS["min_final_third"]:
            a.ok("final third", shown, f">= {_pct(TARGETS['min_final_third'])}")
        else:
            a.fail("final third", shown, f">= {_pct(TARGETS['min_final_third'])}")

    # ---- plan input: runtime, not teacher-forced ---------------------------
    plan = np.concatenate([s.plan for s in seqs])
    uniq = int(len(np.unique(np.round(plan, 3), axis=0)))
    conf = plan[:, 4]
    zero_rows = float(np.mean(np.all(np.abs(plan) < 1e-9, axis=1)))
    if uniq >= TARGETS["min_plan_unique"]:
        a.ok("plan rows are not constant", f"{uniq} unique", f">= {TARGETS['min_plan_unique']}")
    else:
        a.fail("plan rows are not constant", f"{uniq} unique",
               f">= {TARGETS['min_plan_unique']} (teacher-forced?)")
    if float(np.mean(conf < 1.0)) > 0.0:
        a.ok("plan confidence varies", f"min {conf.min():.3f}, "
             f"{_pct(float(np.mean(conf < 1.0)))} below 1.0", "< 1.0 somewhere")
    else:
        a.fail("plan confidence varies", f"min {conf.min():.3f}",
               "< 1.0 somewhere (teacher-forced?)")
    a.inf("plan all-zero rows", _pct(zero_rows), "first touch of a possession")

    # ---- goal geometry in state slots 2-3 ----------------------------------
    same = np.isclose(state[:, 2], state[:, 0]) & np.isclose(state[:, 3], state[:, 1])
    geom = float(np.mean(~same))
    if geom >= TARGETS["min_goal_geometry"]:
        a.ok("goal geometry in slots 2-3", _pct(geom),
             f">= {_pct(TARGETS['min_goal_geometry'])}")
    else:
        a.fail("goal geometry in slots 2-3", _pct(geom),
               f">= {_pct(TARGETS['min_goal_geometry'])} (duplicates slots 0-1?)")

    # ---- duplicates --------------------------------------------------------
    # A duplicate here means two IDENTICAL training samples (same player, same
    # state, same role block, same touch) — that would double-count a step.
    # An earlier key used (team, player, ball x, length, minute), which
    # collided on genuinely different touches: at 18 matches it reported 7,
    # and 6 of them had different state/role/probs payloads (two touches in
    # the same clock minute at the same x).  A false integrity warning is
    # worse than no warning, so the key is the sample itself.
    keys = collections.Counter(
        (s.team, s.player,
         tuple(np.round(s.state[0], 4).tolist()),
         tuple(np.round(s.role[0], 4).tolist()))
        for s in seqs)
    dupes = sum(n - 1 for n in keys.values() if n > 1)
    if dupes:
        a.warn("duplicate sequence starts", str(dupes), "0 (would double-count)")
    else:
        a.ok("duplicate sequence starts", "0", "0")

    # ---- touch coverage from the raw pairs ---------------------------------
    if raw_path and os.path.exists(raw_path):
        raw = _raw_steps_per_family(raw_path)
        for fam in FAMILIES:
            got, seen = counts.get(fam, 0), raw.get(fam, 0)
            if not seen:
                continue
            cov = got / seen
            shown = f"{got}/{seen} ({_pct(cov)})"
            if profile == "smoke":
                a.inf(f"coverage {fam}", shown)
            elif cov >= TARGETS["min_coverage"]:
                a.ok(f"coverage {fam}", shown, f">= {_pct(TARGETS['min_coverage'])}")
            else:
                a.fail(f"coverage {fam}", shown,
                       f">= {_pct(TARGETS['min_coverage'])} (singleton loss)")
        a.inf("coverage is approximate", "raw pairs = rewarded decisions",
              "same order of magnitude")

    return a


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--corpus", required=True)
    p.add_argument("--raw", default=None,
                   help="the .raw.json from the same collection (coverage)")
    p.add_argument("--profile", choices=("full", "smoke"), default="full")
    p.add_argument("--json", default=None, help="write the audit as JSON here")
    A = p.parse_args()

    a = audit(A.corpus, A.raw, A.profile)
    print(f"corpus: {A.corpus}   profile: {A.profile}\n")
    print(a.render())
    print()
    if a.failed:
        print("AUDIT FAILS — do not train on this corpus.")
    else:
        print("AUDIT PASSES.")
    if A.json:
        with open(A.json, "w", encoding="utf-8") as fh:
            json.dump({"corpus": A.corpus, "profile": A.profile,
                       **a.to_dict()}, fh, indent=2)
    return 1 if a.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
