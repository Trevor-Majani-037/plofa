# THE HUMAN TRACK — from engine decisions to player decisions

**Status:** plan only, nothing here is implemented. Companion to
`docs/RETRAIN_PLAN_2026-12-14.md`, which it does **not** modify.
**Written:** 2026-12-14, after reading the v9 plan and re-scanning every prior
plan in the repo.
**Question it answers:** v9 makes the brain read the world correctly. What
makes the *player* the one deciding, instead of the engine deciding and the
brain choosing a verb?

---

## 0. The short answer

Today the individual player owns **one** thing: the verb (which of ten
intents). Everything else — who receives, which direction, where to run,
whether to run, how long to hold — is engine. The measured split on a live
match is **1178 matrix / 296 phase / 225 wide-combo / 13 heuristic / 1 policy**
(`tests/test_policy_deference.py` header). The player names **0.06 %** of
receivers.

So "shift from engine to player" is not a tuning exercise. It is three missing
nouns, in this order of value per unit of risk:

1. **who** receives (the player's own pick is already computed and thrown
   away — `brain_integration._find_target` at `:756`, discarded by the matrix);
2. **whether to go** off the ball (`position_engine.striker_run_targets`
   `:3750`, `offball_run_targets` `:3906` — no player decides to make a run);
3. **how long to hold** (there is no commitment; the brain re-decides on every
   touch with no latency — `reaction_time` exists only for the GK and for
   movement geometry).

**The pace is the point.** Do not transfer 100 %. The matrix owning the noun is
a deliberate architectural decision (`AGENTS.md:894`) and it is load-bearing:
with the deciders off, median pass length goes 9.7 m → 23.9 m and GK
receptions fall 34 % (`DECIDER_BOUNDARY.md`). The target is **the player
chooses among the coach's options, not instead of them**, and the share moves
on gates, not on ambition:

| rung | authority the player gains | share of decisions, target |
|---|---|---|
| 1 | none — counterfactual recorded | 0.06 % (unchanged) |
| 2 | who receives | 15-40 % of passes differ from the matrix |
| 3 | whether to run | ~50 % of off-ball run *choices*, engine keeps legality |
| 4 | how long to hold | commitment replaces per-tick re-evaluation |
| 5 | what he was told | plan becomes an instruction, not a phase |
| 6 | stakes, voice | last; no scaffolding exists |

**Nothing on this track goes into the v9-A run.** That is the v9 plan's own
non-negotiable #3 (one variable at a time) and the 11-08 plan already argued
the same split (`RETRAIN_PLAN_2026-11-08.md` §7: "do the geometry retrain
first, the human dimensions second"). Rung 1 is the exception: it is
*recording only*, behaviour-neutral, and it must be in the v9-A collection
because the corpus is being rebuilt anyway and this data cannot be recovered
later.

---

## 1. Why this needs saying again — the plan already existed and was dropped

`docs/RETRAIN_PLAN_2026-11-08.md` §6 ("What a real player has that PLOFA does
not"), §7 (two generations) and §9 (four properties) are the human layer,
researched with citations, written five weeks ago. **None of it shipped.** The
11-08 retrain plan then became the 12-14 retrain plan, and the human sections
did not survive the rewrite.

This document is not a new idea. It is that section, re-anchored to today's
code and turned into rungs with gates, because a human-layer section buried
inside a retrain plan gets dropped the moment the retrain is rewritten.

What the 11-08 section got **right and is now partly done** (do not rebuild):

* **vision without looking** — the carrier had no facing state. Fixed
  2026-12-11/12: `onball_vision.py` gives him a body cone, a check permission
  gated on flight time and pressure, and a `chosen_seen` audit. Blind passes
  are **0.0 %**.
* **actor memory** — `PLOFA_ACTOR_MEMORY` exists (`perception.py:346`), still
  **off** by default, deliberately deferred to v9-B.

What it got **right and is still missing** — and this is the whole of §2 below.

---

## 2. The authority audit (measured, 2026-12-14)

### 2.1 On the ball

| decision | who decides today | anchor |
|---|---|---|
| which of 10 intents | **neural brain** | `situational_decision.py:456` |
| shot vs pass, final call | matrix `shot_score` threshold; soul nudges ±25 % | `attacking_matrix.py:628` |
| whether the shot head fires | `PLOFA_SHOT_HEAD=1`, **off** | `situational_decision.py:207` |
| **who receives** | matrix 69 %, phase 17 %, wide-combo 13 %, heuristic 0.8 %, **policy 0.06 %** | `test_policy_deference.py` header |
| pass direction | 100 % hand-coded (`_pass_destination`, `pos_fwd_bias` 0.55-0.80) | `event_chain.py:6105` |
| pass distance | `_pass_distance`, keyed on `is_prog` | `event_chain.py` |
| execution variance | DNA `decisions`/`composure` → sampling temperature | `brain_integration.py:242` |
| temperament (the scar) | `_apply_temper`, **off** (`PLOFA_TEMPER`) | `situational_decision.py:116` |
| creator preference | `w_creator`, **default 0.0**, `_creator_form` never written | `attacking_matrix.py:96,228` |

### 2.2 Off the ball

| decision | who decides today | anchor |
|---|---|---|
| striker run (behind / hold / box) | engine, blend 0.30, coin keyed on `(team, striker, minute)` | `position_engine.py:3750` |
| every other run (wide / CM / CAM pocket) | engine, blends 0.30 / 0.28 | `position_engine.py:3906` |
| press or not | **neural**, but only CM / LW / RW, one scalar `p(press)` | `offball_brain_wiring.py:122`, `brains_offball/` |
| support position, shape | engine | `position_engine` |
| run classification for analytics | `run_tracking.py` — a **logger**, not a generator | — |

**The off-ball brain is one binary decision for three players.** Eight of
eleven have no learned off-ball agency at all.

### 2.3 What is carried into a match, and what is not

| element | state | consequence |
|---|---|---|
| **plan** | 4-phase one-hot + conf + has_plan (`PLAN_D = 6`, `PLAN_COUNT = 4`) | it is a *team phase classifier*, not an instruction. Nothing says "press their left back", "shoot on sight" |
| **personality** | 7 traits, live effect = **card risk only** | `event_chain.py:10505` |
| **soul** | archetypes, live effect = **shot threshold** + attribute ceilings | `attacking_matrix.py:628` |
| **stakes** | absent | no derby, no six-pointer, no dead rubber |
| **communication** | absent | no "man on", no "time" |
| **opponent identity** | absent | duel ratios, not "he's beaten me twice" |
| **reaction latency** | GK only; movement only | no commitment, no 300-700 ms choice cost |
| **body orientation on receive** | facing state exists (12-11), not an input | v9-B |

### 2.4 The symptom this produces

From the season census (`RETRAIN_PLAN_2026-12-14.md` §13.1): team chances
**7.23**/match vs ~10 real; CAM **1.14**/90 vs 2.5-3.0; the league's best
creator (passing 99, vision 86) had **four zero-chance games in fourteen**.

That is not a volume bug. A 91.6-rated creator cannot see zero chances because
the ball never reached him — and it never reached him because **no individual
prefers him**. The matrix scores openness; openness is not reputation, and it
is not the passer's opinion. Rung 2 is the mechanism that fixes this at the
individual level. The v10 scalar (`w_creator`) is the same intervention at
lower fidelity, at the same code site.

---

## 3. Rung 1 — record the counterfactual — IMPLEMENTED 2026-12-14

**No behaviour change. Recording only.** This is the only item in this document
that belongs in the v9-A collection.

The player's own receiver is **already computed every touch and then
discarded**: `_build_decision` calls `_find_target` (`brain_integration.py:756`)
and returns it as `PlayerDecision.target`; the matrix then names the receiver
instead, and the export records `target_authority` — 1178 matrix against 1
policy. The datum exists. It is thrown away.

### What shipped

* `event_chain.PossessionChain._target_counterfactual(...)` — pure, no RNG, no
  mutation, never raises. Stamped on every open-play pass as
  `metadata["target_counterfactual"]`.
* Fields: `policy_intent`, `policy_target`, `policy_no_target`,
  `policy_target_score`, `policy_target_rank`, `policy_target_seen`,
  `matrix_target`, `matrix_value`, `policy_gap_frac`, `scored_candidates`,
  `chosen`, `authority`, `policy_agrees`.
* `plofa_export._decision` carries it into the exported feed; `_index` adds a
  `target_counterfactual` aggregate (`n`, `n_with_target`, `n_no_target`,
  `rank`, `n_agrees`).
* `tests/test_target_counterfactual.py` pins the contract; run with
  `.venv/Scripts/python.exe -m pytest tests/test_target_counterfactual.py -q`.
* `tools/diag/_diag_target_counterfactual.py [seed]` — one fixture match, prints
  coverage and the rank distribution.

### MEASURED — two seeds, one fixture match each (Oxton v Natrican)

| | seed 777 | seed 778 |
|---|---|---|
| pass events | 861 | 774 |
| covered by `target_counterfactual` | 818 (95.0 %) | 780 (100 % of open-play) |
| policy **has** a target | 210 (25.7 %) | 212 (27.2 %) |
| `no_candidate` | 324 | 349 |
| `intent_not_a_pass` | 284 | 219 |
| rank 1 among targets | 34.8 % | 39.6 % |
| rank 2 | 16.2 % | 17.9 % |
| rank 3 | 14.8 % | 14.6 % |
| rank >= 4 | 33.3 % | 30.7 % |
| `policy_agrees` | 70/818 (8.6 %) | 80/780 (10.3 %) |
| `policy_target_seen` | 210/210 (100 %) | 212/212 (100 %) |

Coverage is 100 % of open-play passes; the remaining 5 % are through balls (9),
crosses (3) and dead-ball chains (31) that never reach the open-play site.

### The finding the recorder produced before any rung 2 work

**`_find_target` returns no target on ~74 % of passes.** It is a geometric
lookup, not a preference: `_best_forward` needs a man >= 4 m ahead,
`_wide_teammate` a man >= 22 m wider, and non-pass intents return None by
construction. So the policy's "opinion" exists on only ~26 % of passes, and
where it exists it is the matrix's best man ~35-40 % of the time.

That is not a bug in the recorder and must not be "fixed" by inventing a target.
It means rung 2's `pref` cannot simply be `_find_target` — on three quarters of
passes there is nothing there to blend toward. The pointer head (option 2 in
§4) is therefore the likely source of a real preference, and rung 2's first
question is whether the existing 26 % is good enough to justify building it.

### Corrections to this document's earlier draft

* **The corpus does not read event metadata.** `surrogate_collect` /
  `DecisionRecord` never look at pass metadata, so the counterfactual lives in
  the pass event -> `plofa_export` -> stored feed, and the analysis is run
  offline over the feed. No corpus change was made.
* **`dwell_s` and `redecisions` were not recorded.** No carrier timestamp
  exists in the engine, and there is one `decide()` call per touch — there is no
  re-decision stream to count. Both belong to rung 4 (commitment), not rung 1.

**Exit (met):** the field is stamped on every open-play pass (95 % of all pass
events); the distribution above is the first report. A 7-seed arm with the
completion / xG delta of the counterfactual is still owed before rung 2.

**Falsifier:** if `policy_target_seen` is false on most passes, the player is
choosing from a smaller world than the matrix and rung 2 must wait for the
vision gate to widen first. Measured: 100 % seen — not triggered.

---

## 4. Rung 2 — the player names the receiver (the real transfer)

**This is the rung that makes an individual.** Everything above is
instrumentation; this is the first place a player's opinion changes the ball.

Do **not** do `DECIDER_BOUNDARY.md` Option 2 as written ("the network picks the
target itself"). That was measured and it collapses: with the deciders off,
median pass 9.7 → 23.9 m, GK receptions −34 %, and the distribution gets wider
without getting more forward. A net choosing freely among 22 men from a 32-d
GRU is the "structural collapse" `AGENTS.md:894` warns about.

Do it as a **bounded blend at the matrix's own site**:

```
score(receiver) = matrix_score(receiver) * (1 + w * pref(receiver))
```

* `pref` is a per-player preference over **seen, unpressed** receivers only
  (the 12-11 gate already produces that list; no new perception).
* `w` starts at **0.0** and moves in steps of 0.10 — the A/B arm is `w`, so
  every step is a gate, not a leap.
* hard cap **1.6×** the receiver's base score (the v10 cap, reused);
* hard cap **24 %** of team completed passes for any one player;
* zero outside the attacking third — build-up is not a popularity contest;
* a clear shooting chance still vetoes the extra pass.

**Where `pref` comes from, in order (cheapest first):**

1. **the player's own `_find_target`** — already computed, already free. Blend
   the matrix toward it. This alone answers "does the individual's opinion
   help?" without a single new parameter.
2. **a pointer head** over the same 16 entity tokens, output = one weight per
   candidate receiver, trained against the v9 corpus. Only if (1) shows a
   positive signal.

Start with (1). It is a one-line change at a site that already exists, it is
falsifiable in a day, and if it fails the head would have failed too.

**Why this subsumes v10.** `w_creator` / `_creator_form` (`attacking_matrix.py`
:96, :228) is the same term with a season-reputation scalar in place of a
learned preference. Build the *site* once (it exists), and let rung 2's `pref`
be the thing that writes it. Then v10's gates (§13.4 of the retrain plan)
become rung 2's acceptance test for free — including the anti-glazing cap,
which is already specified there at 24 %.

**Gate (7 seeds, two processes, incumbent vs challenger):**

| metric | pass |
|---|---|
| passes where the pick differs from the matrix | **15-40 %** (< 15 %: `w` too low, no transfer; > 60 %: the matrix is being ignored, expect shape collapse) |
| pass completion | not worse than incumbent |
| xG / goals | not lower (the §6.3 bands) |
| one player's share of team passes | ≤ 24 % |
| **signature stability** (below) | **> 0.4** |
| CDM median pass, CAM touches, switches | inside the existing bands |

**Signature stability — the metric this whole track lives or dies on.** For
each player, build a receiver-choice profile (forward vs back, wide vs central,
near vs far, to-higher-rated vs to-lower-rated team-mate) and correlate his
profile in the first half of a season against the second half. A human has a
stable style; a sampler does not. Baseline this **before** rung 2 — with
temperature sampling and no preference term it should be near zero, and if it
is not, the "humanization" is already coming from somewhere else and needs
finding.

**Baseline MEASURED (2026-12-17, `tools/diag/_diag_signature_stability.py`,
127 stored matches, 75,756 completed passes, 292 players with >= 20 passes in
each half):** the raw split-half Pearson is **median 0.667** (mean 0.642,
p10 0.406, p90 0.847) and **91.1 % of players clear 0.4** — the raw profile is
already stable, so the raw gate would be passed by the engine as it stands,
exactly the confound this paragraph anticipated. Subtracting each position's
half-specific mean profile: **median 0.281**, mean 0.234, p10 -0.240,
p90 0.651, **33.9 % clear 0.4**. Reading: most of the apparent "style" is the
POSITION (a CB passes short and square because he is a CB), and a third of
players carry a genuinely individual signature beyond it. **The rung-2 gate
must therefore use the role-residual correlation, not the raw one**; the raw
number is a sanity check only. The rating dimension is not used (the stored
feeds carry no rating in the profile; 3 of the plan's 4 dims).

**2a IMPLEMENTED (2026-12-17), UNGATED.** `attacking_matrix.blend_scores` is
the formula as a pure function (identity at `w <= 0`, hard cap 1.6, never
mutates the caller's dict). `PossessionChain._policy_target_deference` runs it
when `RECEIVER_BLEND_W` (`PLOFA_RECEIVER_BLEND_W`, default **0.0** = the
identity arm) is armed, inheriting the near-tie rule's exclusions (phase
directive, wide combination, keeper release, policy target not scored) plus
the two specified here (attacking third only - `ATTACKING_THIRD_X = 70` in the
attacking frame; never under pressure). Pinned by 7 new tests in
`tests/test_policy_deference.py` (28 total green). **The 24 % team-pass share
cap is NOT implemented** - it needs a match-level pass tally the seam does not
have - so the rung-2 gate must carry the share row and the cap is added only
if that row shows glazing. The 7-seed x 2-arm gate (w = 0.10 first step) is
still owed; the armed path has never been match-gated.

**Gate result (2026-12-17, 7 seeds x 2 arms, w = 0 vs 0.10,
`brains_v9/_gate_rung2_w010`): INERT at the first step - do NOT raise w.**
99 blend-eligible passes, **2 applied (2.0 %)** against the 15-40 % target.
Completion 85.97 % vs 85.31 %, xG 2.65 vs 2.78, goals 2.00 vs 2.29 (both arms
under the goal floor), top passer share 15.3 % (cap 24 % - no glazing),
paired GD 1 better / 2 worse / 4 level. Signature: raw 0.861 vs 0.813,
role-residual 0.230 vs 0.145 - BOTH under the 0.281 season baseline, and with
two changed receivers the arm difference is cascade noise, not style. Read
against the pre-registered rules: < 15 % means "w too low" by one rule, but
the falsifier says do not raise w when xG does not improve and stability stays
under the baseline. The two agree on the diagnosis: `_find_target` is rarely
within 1/(1+w) of the matrix's best option, so the PREFERENCE SOURCE is the
lever, not the weight - the pointer head (option 2) is next.

**Falsifier:** if completion and xG are flat but signature stability stays
~0, the players are not becoming individuals — the average is just moving. Stop
and diagnose the preference term; do not raise `w`.

---

## 5. Rung 3 — the player decides to go

`AGENTS.md` Appendix D.1 states it plainly: *no player decides to make a run.*
The engine moves him along a role target and the carrier sees only geometry.
This is the largest remaining "engine decides, player obeys" surface — eleven
players, every second of the match.

**Do not invent coordinates.** The engine already owns the noun (where the
space is): `striker_run_targets` returns `(blend, tx, ty, mode)` with mode
`behind` / `hold` / `box` and applies Law-11 offside; `offball_run_targets`
returns the wide / CM / CAM-pocket targets. The player should choose **among
those**, which is exactly the verb/noun seam:

* extend `brains_offball/` from 3 positions × 1 scalar to all outfield ×
  `(run_desire, mode_preference)`;
* `run_desire` gates whether he goes at all (today: always, at blend 0.30);
* `mode_preference` picks among the engine's existing candidate targets;
* the engine keeps legality: offside, shape, rest-defence, and the
  `OFFBALL_RUN_BLEND_*` weights become a **ceiling on engine authority**, not a
  fixed pull.

**Gate:** run volume and final-third entries not lower; **runs per player must
vary** (a player who never runs and a player who always runs must both exist —
measure the per-player run-rate variance, it is currently engine-uniform by
construction); pass completion and goals inside the bands.

**Falsifier, and it is already written:** `PLAN_2026-12-07_ATTACK_PENETRATION.md`
§6.5 measured that **the decision point, not the winger, is binding** — the
final third is empty because the carrier does not choose the penetration, not
because nobody runs into it. If rung 3 raises runs and final-third entries do
not follow, runs were never the lever and rung 3 must not be promoted on
"it looks livelier".

---

## 6. Rung 4 — commitment (this is what makes a signature visible)

There is no decision latency. `reaction_time` exists for the goalkeeper and for
movement geometry (`geometry_engine.py`), and for nobody's choice. The brain
re-evaluates on every touch with perfect timing.

The consequence is not "too fast football". It is that **a player who
re-decides constantly has no style, only a distribution** — which is why
signature stability is the rung-2 gate and why rung 4 makes it possible to
hold.

Cheapest honest form: a decision is committed for `k` ticks **or** until the
situation materially changes (pressure crosses a threshold, a new receiver
becomes visible, the ball moves > 3 m). One timer plus a change detector, no
new parameters.

**Gate:** pass count and pass completion must not fall > 10 %; turnovers not up
> 10 %; signature stability up. If commitment makes the sim stiffer without
raising stability, the change detector is too loose and `k` is too long.

---

## 7. Rung 5 — the plan becomes an instruction

`PLAN_D` is already 6, but the six floats are `[one_hot(4 phases), confidence,
has_plan]` — a **team phase classifier**. The 11-08 plan proposed a different
six (`RETRAIN_PLAN_2026-11-08.md` §6.2):

| slot | meaning |
|---|---|
| 0 | directness — build short vs go long |
| 1 | press height — engage high vs sit in |
| 2 | shot appetite — shoot on sight vs work it in |
| 3 | width — stay wide vs overload central |
| 4 | risk — take the risky pass vs keep it |
| 5 | confidence — 1.0 at kick-off, decaying with each contradiction |

Slot 5 is what makes it a plan rather than a setting. The shape already fits;
only the semantics and the source change.

This also makes v9's **D4** fix semantically meaningful. D4 (feed runtime
`TeamPlan.summary()` instead of the teacher-forced one-hot) is correct
regardless — but it is currently making the brain read a *phase classifier*
honestly instead of dishonestly. Rung 5 turns that channel into something worth
reading: an instruction the individual carries, that decays when the game
contradicts it.

**Do not do this in the v9-A run.** D4's numeric fix stays; the vocabulary
change is a separate schema (v9-B / v10) because it changes the meaning of six
input floats.

---

## 8. Rung 6 — stakes and voice (last, no scaffolding)

* **Stakes.** `score_diff` and `minute` exist; fixture importance does not. The
  model is *not* "−10 % skill when nervous" — it is **shift weight from the
  learned policy toward a low-entropy prior** under stakes, which produces the
  observable signature (fewer risks, more square passes, worse execution)
  instead of a uniform penalty.
* **Communication.** "Man on", "time". Needs a teammate-signal channel; it is
  how a back line shares information and it has no representation at all.
* **Opponent identity.** Per-opponent memory key ("he's beaten me twice, show
  him inside"). `memory_features` has duel ratios, not identity.

Both are additive mechanics. They go last because they add surfaces, not
authority.

---

## 9. What must NOT be done in the name of "humanizing"

1. **Noise is not humanity.** The repo has already measured this exact mistake:
   removing a damper added variance to a distribution whose mean was set by a
   lookup table, and the result was wider, not more human
   (`DECIDER_BOUNDARY.md`, point 3). Every rung must add a **stable per-player
   preference**, never extra randomness. A humanization term that is
   player-independent is a uniform multiplier and cannot change any preference
   at all.
2. **Do not bundle rungs into the retrain.** The 11-08 plan argued two
   generations; the 12-14 plan's non-negotiable #3 says one variable at a time.
   A rung that lands with a retrain is a rung nobody can attribute.
3. **Do not put reputation in the tensor.** v10 §13.5 already forbids a learned
   teammate vector inside a 32-d GRU. A scalar (or a `pref` that writes one) is
   auditable; a vector is not.
4. **Do not remove the 24 % cap** when a rung raises chances. Lower `w`
   instead.
5. **Do not promote on "it looks livelier".** The 12-07 finding is the standing
   warning: more activity in the wrong place moved nothing.

---

## 10. Sequence and cost

| rung | work | gate cost | blocks |
|---|---|---|---|
| 1 counterfactual | 2-3 h, recording only | 1 arm, offline analysis | nothing — do inside v9-A collection |
| 2 receiver preference | 1 day (`_find_target` blend), +1 day for a pointer head if needed | 7 seeds × 2 arms | after v9-A promoted |
| 3 run desire | 2-3 days (4 → 11 off-ball brains) | 7 seeds × 2 arms | after rung 2 |
| 4 commitment | 0.5 day | 7 seeds × 2 arms | after rung 2 (it is the stability test) |
| 5 plan as instruction | 1-2 days + schema | 7 seeds × 2 arms | separate generation |
| 6 stakes / voice | 3-5 days | — | last |

Rung 1 is the only one that costs nothing and cannot be done later.

---

## 11. What would falsify this document

* **If `policy_target` is worse than the matrix on most passes**, the individual
  has no opinion worth honouring and the correct answer is Option 3 of
  `DECIDER_BOUNDARY.md` — write the rule down on purpose. That is a legitimate
  outcome, not a failure.
* **If signature stability cannot exceed ~0.2 after rungs 2 and 4**, "individual
  players" is not reachable through preference terms and the honest conclusion
  is that the individuality lives in the attributes, not the policy.
* **If the gates all pass but the census does not move** (chances 7.23, CAM
  1.14/90, four zero-games), the bottleneck is upstream of the individual — the
  final third is empty for a structural reason, and rung 3 is the wrong lever.
  `PLAN_2026-12-07` §6.5 already says where to look.
* **If rung 2 raises the leader's pass share past 24 %**, the preference is
  becoming glazing. The cap is the design, not an obstacle.

---

## 12. Rung 7 — continuous learning / plasticity (added 2026-12-15)

A player should not only *be* an individual; he should *become* one.  The
shared brain stays what the system teaches (frozen, per position family); a
per-player habit layer (`player_learning.py`, `PLOFA_PLAYER_LEARNING=1`,
default off) learns a bounded residual preference over the ten intents from
the threat-return reward of his own decisions, during the match, at a
learning rate that is a stable DNA trait (age + attention).  Full design,
math and first measurements: `docs/CONTINUOUS_LEARNING_2026-12-15.md`.
