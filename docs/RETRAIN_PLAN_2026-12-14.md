# RETRAIN PLAN — v9 SITUATIONAL BRAINS (2026-12-14)

**Status:** plan only, nothing below is implemented yet.
**Branch/HEAD when written:** `main` @ `1635959` (*On-ball vision: the carrier
can only pass to men he can see*).
**Handoff:** this file is written to be read cold, by an agent with no memory of
the conversation that produced it. Every claim that matters is either a file
path + line anchor, a command, or a measured number with its source.

---

## 0. What this document is for

v8 is the shipped brain set. It was distilled on a corpus that no longer
matches the world the engine feeds it:

* its 24-d state was recorded **before** slots 2-3 became goal geometry;
* its role block is **9 floats**, so every role feature after the ninth is
  computed at runtime and then silently sliced off;
* its attention tokens were built before the on-ball vision gate existed;
* its plan input was **teacher-forced** (one-hot, confidence 1.0) while runtime
  feeds the hysteretic `TeamPlan` (0.5-0.99, all zeros on a first touch);
* it was collected through a decode bug that hardcoded `attacks_right=True` and
  scoreline 0-0, so away-team frames are mirrored (the fix's own docstring,
  `surrogate_collect.py:348-357`, records it);
* its shot read-outs are a **sidecar** fitted against synthetic states, and its
  plan head has never been measured against the engine phase it is trying to
  predict.

Retraining without fixing those things would produce another model that is
correct in the lab and wrong on the pitch.

### 0.1 Minimum path to a first training run (re-assessed 2026-12-14)

An earlier reading of the code overstated the work. The collector and the live
path share the same `perceive()` call over the same gated list (see D3), so
there is **no scene parity work blocking a first run**. What genuinely blocks:

| # | change | cost | why it is required |
|---|---|---|---|
| 1 | schema bump: `SCHEMA = "v6_situational"` in both places, `SENSOR_SCHEMAS`, `ARCH_BY_KIND[(3,"situational")] = (57,89,32,14)`, load-width assertion | ~30 min | a 57-wide brain today declares itself v5 and the registry expects 47 |
| 2 | plan input: collector records `situational_context.plan_tail(...)` instead of `_teacher_forced_plan(...)`; keep `phase` as the target | ~1 h | D4 is a real train/serve skew |
| 3 | collect a fresh, balanced corpus (vision ON) | 2-6 h | the v8 corpus cannot be loaded (`role width 9 != 19`) and is mirrored |
| 4 | surrogate refit on the fresh raw pairs | 1-2 h | the shipped surrogate was fitted on the mirrored corpus |
| 5 | distill → `brains_v9/` | 1-3 h | — |
| 6 | the §6 gates | ~1 day | never skipped |

**That is ~1.5-2 days, not 4-6.** The Phase 1 refactor (§4) is still the right
engineering — one gate, one scene, recorded tensors — but it is **no longer a
prerequisite**, and doing it first would delay a measurement that can settle
the question. The plan keeps the refactor as Phase 1b (post-first-run) and the
gates as non-negotiable.

**Non-negotiables (carried from the repo's own rules):**

1. Do not regenerate existing fixtures or season files. No exporter, no
   `--force-replay`, no `build_match_feeds.py`, no `auto_run_match.py` season
   run as part of this work.
2. Never write into `brains/` until a real-match gate has passed. All work goes
   to `brains_v9/` and `brains_trainer/*_v9_*`.
3. One variable at a time. Data-path changes ship behind behaviour-neutral
   seams and a parity test; architecture changes are a separate experiment.
4. Measure, don't guess. Every phase has an exit criterion with a number.
5. `PLOFA_ONBALL_VISION=1` is the new default. `=0` must stay byte-identical to
   the pre-2026-12-11 engine for every A/B.

---

## 1. Verified current state (read this before touching anything)

### 1.1 What ships today

| item | value | where |
|---|---|---|
| production dir | `brains/` (override `PLOFA_BRAIN_DIR`) | `brain_integration.py:121` |
| brain type | `SituationalBrain` for all 11 positions | `brains/_manifest_all.json` |
| architecture | attention (16 × 12 token) → GRU(32) → intent(10) + plan(4) | `situational_brain.py:173-300` |
| shipped `input_size` | **47** = state 24 + role **9** + memory 8 + plan 6 | `_manifest_all.json`; `brains/CM.json` `w_q` = 47 |
| current declared role width | `ROLE_D = 19` | `situational_brain.py:82` |
| per-family role menus | GK 7, CB 9, FB 8, DM 7, CM 7, AM 8, **WING 19**, ST 8 | `role_features.V2_ROLE_D` |
| live role block | `role_tail` pads/truncates to **19**, then `forward_logits` slices to the brain's 9 | `situational_context.py:36-52`; `situational_brain.py:319-326` |
| plan vocabulary | 4 phases (`REGROUP_BUILD_UP`, `MIDFIELD_CIRCULATION`, `WING_ISOLATION`, `BOX_PENETRATION`) | `possession_phases.py`; `player_state.PLAN_COUNT` = 4 |
| on-ball vision default | **ON** (`PLOFA_ONBALL_VISION`, default `"1"`) | `onball_vision.py:70` |
| test state | 16 vision tests, 20 deference tests, 74 across vision/deference/matrix/ellipse | last run, 2026-12-12 |

### 1.2 The v8 corpus, measured

`brains/surrogate_pos_v8_situational.sequences.json`:

* **1,687 sequences / 6,032 steps**
* role block width **9** (every sequence)
* `sense` vectors have **slot 2 == slot 0 and slot 3 == slot 1** — i.e. the
  duplicate-position era, not goal geometry. Verified directly from
  `brains/surrogate_pos_v8_situational.raw.json` (first pair:
  `[0.950667, 0.602794, 0.950667, 0.602794, ...]`).
* header says `matches_completed: 0` (stale; the data predates that counter)

**The diet by family — this is the reason the creators create nothing:**

| family | sequences | steps | share |
|---|---:|---:|---:|
| CB | 430 | 1,696 | 28.1 % |
| GK | 287 | 1,346 | 22.3 % |
| CM | 413 | 1,319 | 21.9 % |
| FB | 269 | 783 | 13.0 % |
| DM | 146 | 474 | 7.9 % |
| ST | 81 | 279 | 4.6 % |
| WING | 47 | 101 | 1.7 % |
| **AM** | **14** | **34** | **0.6 %** |

Defenders + keeper are **63 %** of the training set; the **attacking roles
(AM + WING + ST together) are 6.9 %**. The CAM brain — the role the engine
relies on to create — was trained on **34 touches**, and the WING brain on 101.
No hub behaviour, no creation volume, no "feed the best creator" can be learned
from that.

**CORRECTED 2026-12-14:** an earlier version of this paragraph called 6.9 % "the
whole attacking third". That conflated two different measurements, and the
difference matters for the collection targets:

| measure | v8 | an older 10/24 v9 corpus | what it means |
|---|---:|---:|---|
| **attacking roles** (steps by AM+WING+ST players) | **6.9 %** | 6.8 % | *who touches the ball* — this is the starvation |
| **final third** (ball x ≥ 70 m, direction-agnostic) | 43.7 % | 44.0 % | *where the ball is* — already healthy |
| final third by phase (WING_ISOLATION + BOX_PENETRATION) | 53.5 % | 53.5 % | an upper bound: mid-third wide counts too |

So the corpus is not starved of *final-third touches*; it is starved of
**final-third players**. `tools/ops/audit_corpus_v9.py` measures both, and the
v9 targets are stated in both (see §5.2). Trusting the ball-position number
alone would pass a corpus in which the only players in the final third are
full-backs and centre-backs chasing a clearance — which is close to what v8
actually is.

The argmax mixes confirm the roles *are* learned, and confirm the thin ones are
thin: CB `PROTECT_POSSESSION` 41.7 % / `THROUGH_BALL` 26.0 % (n=1,696); LB
`PROGRESSIVE_PASS` 42.1 % / `CROSS` 16.2 % (n=390); ST `SHOOT` 17.2 % (n=267);
CAM `SHOOT` 32.4 % (**n=34**). The CB's 26 % `THROUGH_BALL` deserves a look
before v9 trains on the same distribution.

**The v8 corpus can no longer be loaded.** `situational_distill.load_sequences`
→ `Sequence.check()` rejects `role width 9 != ROLE_D (19)`. This is a second,
independent confirmation of D2: the shipping corpus and the shipping loader have
already drifted apart. A retrain must regenerate the corpus; there is no
"just re-run distill on v8" escape hatch.

### 1.3 The on-ball vision result that makes this urgent

From `AGENTS.md` (2026-12-11/12) and the seed-500 audit:

* 117 stored feeds, **32,047** midfield passes: **64.5 %** outside any
  goal-facing cone, **57.5 %** played behind the carrier.
* Seed 500, vision ON, 1-1: `chosen_seen` **False on 0.0 %** of stamped passes
  (CDM 0/108, CM 0/151, CAM 0/120); valve passes 3/21/1; **13.7 % of CM
  touches see no outfield team-mate** and use the named nearest-man valve.
* n=3 A/B: goals/match 6.0 → 2.0, shots 33 → 24. Stored feeds: 3.28 goals,
  2.66 xG, 28.8 shots.

The direction is right, but the brain is now reading a world it was not trained
on, through a gate it has never seen.

### 1.4 The five concrete defects (each one is a retrain requirement)

**D1 — sensor drift.** v8 was trained with duplicated position in slots 2-3;
runtime now feeds goal bearing and goal-mouth width there
(`brain_sensors.py:9-19`, change dated 2026-10-31). Measured consequence in
`AGENTS.md`: mean |ΔP| 0.115, **11.5 % of intents flip** on states where only
slots 2-3 change.

**D2 — role-block truncation.** v8 `w_q` is 47 → role width 9. `role_tail`
produces 19. The WING menu has **19** features, so features 10-19 (Neymar /
Messi defender-prediction and efficiency blocks, `role_features.py:155-160`)
are computed on every touch and thrown away. This is not a tuning loss; it is
10 of 19 inputs missing for the most explosive role.

**D3 — two gates in the live path, but the collector mirrors them.**
CORRECTED 2026-12-14 after reading the call sites (the earlier version of this
document said the collector used the full squad; it does not).

* `event_chain` gates to `vision_targets` (`onball_vision.view_for_scene`) and
  passes them as `teammates` (`event_chain.py:2416-2422`).
* `situational_decision` calls `perceive()` **again** on that list with the
  role FOV cone and `facing=None` by default (`situational_decision.py:329-334`),
  so the net sees the *intersection* of the gate and the cone. That is the
  "two filters, one pair of eyes" note in `AGENTS.md`.
* The collector patches `NeuralDecisionBrain.decide`, so `args[2]` is that
  **same gated list**, and it calls the **same** `perceive()` with the same
  config, the same `_player_score_diff`, the same `team_possession=True`, and
  the same `facing=None` (`surrogate_collect.py:405-413`). Tokens, role,
  memory and the 24-d state therefore match the live ones.

So D3 is **not** a training/serving skew. It is a modelling flaw (two cones)
that both paths share. The one real divergence: if `PLOFA_CARRIER_FACING` is
armed, the live path passes that facing and the collector does not.

Consequence: Phase 1 (§4) is **hygiene and a design fix, not a correctness
gate**. It can be deferred. See §0.1.

**D4 — plan exposure gap.** `_situational_blocks` teacher-forces the plan block
to `one_hot(engine_phase)` with confidence 1.0 and `has_plan = 1.0`
(`:540-560`). Runtime feeds `TeamPlan.summary()`: 0.5-0.99 confidence and all
zeros on every first touch. Measured in `AGENTS.md`: zeroing the block moves
the chosen intent by **18.1 pts mean / 61.8 max**, on 18 of 22 first touches.
The channel is live and mis-fed.

**D5 — heads are unvalidated.** The plan head is trained (PLAN_LOSS_W = 0.35,
`situational_distill.py:70,254-280`) but its agreement with the engine phase
is never reported. The shot head (`shot_head.py`) is fitted offline against
synthetic states, accepts only AM/ST/WING, and is armed by `PLOFA_SHOT_HEAD=1`;
it has never been fitted against the v8 (or v9) hidden states and gated on a
real match. `brains/shot_heads/_report.json` shows the current tiers.

### 1.5 What is already correct (do not "fix" it again)

* Vision-target plumbing on the live path is complete and audited: matrix, both
  wide-combo sites, `_pick_receiver`, policy fallback, Soul, through balls, GK
  distribution, phase engine. The only remaining selector exception is the
  **named** valve (`fallback`/`fallback_target`), and it is counted in the seen
  set.
* Rule 1's backward `far_val` shot veto is fixed under `MID_VERTICALITY`
  (`attacking_matrix.py`, default on).
* `ball_vision.set_held_facing()` is called from the gate.
* The phase target veto compares names, and `PossessionDecision.target` is an
  `Optional[str]`.
* `_tactical_phase_step` now takes `gk_anchor`; a hidden keeper closes only the
  keeper lane, it does not kill the phase engine.

---

## 2. Definition of v9 (the target)

**v9-A (the main job): same architecture, correct data.**

| field | v8 | v9-A |
|---|---|---|
| `sensor_schema` | `v5_situational` | **`v6_situational`** |
| `input_size` | 47 | **57** = 24 + 19 + 8 + 6 |
| role width | 9 (truncated) | **19** (full `ROLE_D`, padded per family) |
| U_D | 79 | **89** |
| tokens | 16 × 12 | 16 × 12 (same features) |
| hidden | 32 | 32 |
| heads | intent 10 + plan 4 | intent 10 + plan 4 |
| state | duplicated position in 2-3 | goal geometry in 2-3 |
| scene | forward cone, full squad | **the on-ball gate's seen set** |
| plan input | teacher-forced one-hot, conf 1.0 | **runtime `TeamPlan.summary()`** |
| scan/facing | forward constant | the on-ball facing that produced the seen set |

**v9-B (only if v9-A passes but the scan data says it is needed): schema v7.**
Add scan channels — e.g. two token dims (signed bearing of the man relative to
gaze, and `known_from_check` vs peripheral) or a small state block (gaze
bearing, checked flag, seconds since check). This is a **separate** experiment
because it changes shapes and cannot be evaluated against v9-A on the same
corpus. Do not do it in the same run.

**Architecture is deliberately unchanged.** The measured failures are data
failures. Changing capacity and data together makes every result uninterpretable,
which is the mistake the repo has already paid for elsewhere.

---

## 3. Phase 0 — freeze and baseline (half a day)

**Goal:** a reproducible "before" that the retrain must beat, and a safety net.

1. Tag the tree: `git tag -a pre-v9-2026-12-14 -m "v8 situational + on-ball vision default ON"`.
2. Record the baseline numbers in `docs/RETRAIN_BASELINE_v8.md`:
   * the four suite results (`test_onball_vision`, `test_policy_deference`,
     `test_attacking_matrix`, `test_ball_centric_ellipse`);
   * the seed-500 audit (`fallback`, `chosen_seen`, men/decision, empty-sight %);
   * a 7-seed real-match arm with the current `brains/` (goals, shots, xG,
     possession, completion, pass maps). 7 seeds × 1 match is ~1 hour.
3. Confirm `PLOFA_ONBALL_VISION=0` still gives a byte-identical match timeline
   on one seed (hash the event list). If not, stop: a leak was introduced.
4. Do **not** modify `brains/`, `brains_trainer/corpus*.json`, or any
   `*sequences.json` that v8 was trained on. Read-only.

**Exit:** a baseline file exists, the OFF hash matches, and `git status` shows
only the planning docs.

---

## 4. Phase 1 — one gate, one scene (post-first-run refactor; 1-2 days)

**Sequencing changed 2026-12-14:** this phase is no longer a prerequisite for
training (see §0.1). Do it after the first v9-A run has been gated, or before
the *second* retrain. It is still the correct end state — one gate, one scene,
tensors recorded rather than reconstructed — because the double cone is a
modelling flaw, and because a collector that copies the live tensors cannot
drift again.

This phase changes **no weights** and must be provably behaviour-neutral when
the vision kwarg is absent. That property is what lets it land independently.

### 1a. A `VisionContext` passed from the chain to the brain

Today `NeuralDecisionBrain.decide` receives `vision_targets` as `teammates`
and nothing else. Add an optional keyword, default `None`:

```
NeuralDecisionBrain.decide(..., vision=None)
  -> _maybe_situational(..., vision=vision)
    -> SituationalDecisionBrain.decide(..., vision=vision)
```

`vision` is a small dict (or dataclass) built in `event_chain` at the point
where the gate already runs (`event_chain.py` ~2061-2135), and contains:

```python
{
  "targets": vision_targets,          # seen outfielders (+ named valve)
  "seen_names": vision_seen_names,    # includes passer recall + valve
  "facing_rad": _carrier_facing,      # the exact bearing the gate used
  "checked": bool, "check_side": ..., "check_fov_deg": ...,
  "engine": vision_pe,                # the noisy perceived engine
  "meta": vision_meta,                # enabled/seen/hidden/fallback/...
}
```

When `vision is None` (old callers, tests, vision OFF), the situational path
keeps its current behaviour byte-for-byte.

**Acceptance:** `tests/test_situational_routing.py` and
`tests/test_onball_vision.py` pass unchanged; a new unit test proves `vision=None`
produces the same `PlayerDecision` as before on 50 fixed states.

### 1b. The brain must not re-gate

In `situational_decision.decide`:

* replace the `perceive()` call with the **identity** mode over the context:
  pass `vision["targets"]` as `teammates`, `vision["engine"]` as
  `position_engine`, and a copy of the perception config with
  `enabled=False` (`dataclasses.replace(get_perception_config(), enabled=False)`).
  Identity mode returns `extract_sensors(...)` over exactly those lists and a
  `scene` dict (`perception.py:692-708`), so the 24-d block is computed from the
  same world the gate produced — no second cone.
* set `team_possession` from the game state, not the hardcoded `True`
  (`situational_decision.py:~331`). This is a real drift: the collector passes
  the actual value (`surrogate_collect.py:426`).
* `seen_teammates/seen_defenders/seen_engine` come from the context, not from a
  second `perceive`.
* delete the `legacy`/`mind.perceive` fork from the on-ball path, or keep it
  strictly behind `PLOFA_TOKEN_SOURCE=legacy` for A/B only. There must be one
  gate in the shipped path.
* **one facing, not two.** `situational_decision` has its own facing arm,
  `PLOFA_CARRIER_FACING` (`situational_decision.py:103`), which defaults to
  **off** — so today the brain looks at the legacy forward cone while the
  gate looks along the true body bearing. When `vision` is present, the brain
  must use `vision["facing_rad"]` and skip its own facing computation entirely.
  Keep the env arm only to reproduce the old A/B (note: the `raw` arm was
  measured and failed — xG 1.38 → 0.83, chances 3.25 → 2.00 — because a ball
  arriving from behind left no forward receivers; `clamp` is the repaired
  form and the one the gate uses).

**Acceptance:** new test `tests/test_one_scene.py`:
for 200 fixed on-ball states, assert `tokens`, `role`, `memory`, `plan`, and
the 24-d state fed to the brain are identical to the ones the gate produced,
and that `len(targets) == seen + 1 (valve)`.

### 1c. The collector must record what the brain consumed

Do not re-derive the scene in the collector; copy the tensors.

* Add an optional `record_arrays` path: when `record_trace` is on and the
  caller asks, put the exact arrays the forward pass consumed under
  `decision.trace["situation_arrays"]` (`tokens`, `token_mask`, `state`,
  `role`, `memory`, `plan`, plus `facing_deg`, `checked`, `fallback`).
* `surrogate_collect._snapshot_decide` reads that trace instead of calling
  `perceive` and `_situational_blocks` again. This makes training-time and
  runtime data equal **by construction**, not by a duplicated implementation.
* Keep `_situational_blocks` only as the fallback for non-situational brains.

**Acceptance:** new `tests/test_corpus_parity.py` (the keystone):
replay 3 fixed-seed matches with `record_trace=True`; for every situational
touch, assert the recorded corpus arrays are `array_equal` to the arrays the
live decision used, and that plan input equals `TeamPlan.summary()` at that
touch (not `_teacher_forced_plan`). Today this test fails; when it passes,
Phase 1 is done.

### 1d. Full role block

* `situational_context.role_tail` already pads to `ROLE_D = 19`; keep it.
* `situational_distill.distill_all` must stop taking the default
  `input_size=57` by accident: compute it as
  `STATE_D + ROLE_D + MEMORY_D + PLAN_D` and assert it equals the corpus's
  role width + 38.
* `brain_schema`:
  * add `"v6_situational"` to `SENSOR_SCHEMAS`;
  * change `ARCH_BY_KIND[(3, "situational")]` to `(57, 89, 32, 14)`;
  * `situational_brain.SCHEMA`/save metadata to `v6_situational`;
  * update `brains/_manifest_all.json` only in `brains_v9/`.
* Add a load-time assertion in `SituationalBrain.load`: `w_q.shape[0]` must
  equal `24 + role_width + 8 + 6` where `role_width = w_q.shape[0]-38`, and it
  must be 9 (v5) or 19 (v6). A mismatch is a crash, not a slice.

**Why this matters:** the current code silently slices. That is how 10 WING
features went missing without anyone noticing.

**Acceptance:** `tests/test_brain_schema.py` and
`tests/test_brain_schema_alignment.py` pass; a new test asserts a v8 (47) file
still loads and a v9 (57) file loads, and a 53-wide file is rejected.

### 1e. Plan block: record runtime, not truth

* Corpus plan input = the live `TeamPlan.summary()` at that touch (which
  `trace["plan"]` already exposes).
* Keep the **target** = the engine's true phase (`seq.phase`), because that is
  the label the plan head is trying to learn; only the input is un-forced.
* Report plan-head agreement with the engine phase in the distill report
  (`agree_plan` over held-out sequences) and in the real-match trace.
* If v9-A plan agreement is below 55 %, run v9-B scheduled sampling: for a
  fraction of steps feed the head's own argmax plan instead of the engine's
  adopted one. Record the schedule in the report.

**Acceptance:** on the parity replay, plan input equals `TeamPlan.summary()`
on 100 % of touches, including the first touch of each possession (the
all-zeros case).

### 1f. Scan state is recorded, not modelled

Record `facing_deg`, `checked`, `check_side`, `check_fov_deg`, `seen`,
`hidden`, `fallback` in the sequence metadata. **Do not add them to the input
tensor yet.** The gate has already turned them into the seen set; adding raw
angles is v9-B, and only if a measured decision difference says the *history*
of the look matters (e.g. a pass that is only good if it was just checked).

`PLOFA_ACTOR_MEMORY` stays **off** for the v9-A collection. Turning it on
changes the scene and the corpus at the same time. If desired, it becomes a
separate arm after v9-A is gated.

**Phase 1 exit:** all of the above plus `pytest -q` on the four core suites and
the new parity test; `PLOFA_ONBALL_VISION=0` hash unchanged; no file under
`brains/` modified.

---

## 5. Phase 2 — collect the v9 corpus (the long pole; ~1 day wall)

### 5.1 Collection policy

* Vision ON (`PLOFA_ONBALL_VISION=1`, now the default).
* **The gate parameters are frozen** for the whole collection. Do not tune
  near-field/check cadence in the middle: that would confound data with policy.
* Policy: `--policy neural` (the incumbent v8 acts) with situational
  exploration, so the corpus contains actions the incumbent avoids. Use
  `--explore-situational` **and** `--explore 0.12` (the flag alone adds
  phase-weighted exploration but keeps the base rate at 0.0); 0.10-0.15 is the
  working range. Record the rate in the corpus header.
* If the per-family census comes back thin for a role, add a small
  `--policy heuristic` arm **and tag the rows**, rather than raising
  exploration until the whole distribution is noise.

### 5.2 Seeds, volume, coverage

* Collection seeds: **700-739** (disjoint from every gate seed).
* Target: **20-30 matches**, chunked (the collector resumes; never restart a
  crashed chunk — `surrogate_collect.py:1192,2275`).
* Volume target: **≥ 12,000 steps** (2× v8), **≥ 1,200 steps for every
  family**, and **≥ 2,000 for AM and WING** (v8 had 34 and 101 — the roles
  that create are the roles the old corpus starved). No family may be under
  **8 %** of the total; if it is, the collection is extended, not the bar
  lowered. Every role's signature action (SHOOT for ST/CF, THROUGH_BALL /
  PROGRESSIVE for AM, CROSS for WING/FB) ≥ 8 real samples.
* Write to `brains_trainer/corpus_v9_a.sequences.json` and
  `brains_trainer/corpus_v9_a.raw.json`. Never the v8 files.

> **SUPERSEDED TARGETS — MEASURED 2026-12-14.** The volume numbers above were
> written from real-football intuition and are not reachable in PLOFA's own
> touch diet. Measured on the first 4-match v9 chunk (raw decisions, before
> sequence grouping): CB 30.7 %, CM 20.1 %, FB 16.1 %, GK 15.0 %, DM 8.3 %,
> ST 5.6 %, WING 3.3 %, AM 1.0 % → attacking roles 9.8 %. One-match
> diagnostics (`tools/diag/_diag_v9_template.py`, seed 700):
>
> | template | policy | attacking | AM | WING | ST | CM |
> |---|---|---:|---:|---:|---:|---:|
> | CAM | heuristic | 18.1 % | 2.1 % | 6.7 % | 9.2 % | 14.4 % |
> | CAM | neural | 14.4 % | 3.9 % | 4.8 % | 5.8 % | 13.7 % |
> | ATT (5 attackers, no CM) | neural | **20.3 %** | 3.3 % | 8.0 % | 9.0 % | 5.2 % |
>
> AM is structurally ~3.5 % of touches with ONE CAM on the pitch; 8 % needs
> two CAMs stacked on the same home position (FormationEngine only spreads CB
> and CM). The old arithmetic was also inconsistent: 2,000 steps at 8 % needs
> 25,000 steps, not 12,000. And the v8 "final third 43.7 %" was mirrored —
> `state[0]` is ABSOLUTE ball x, so the away side's own third was counted as
> its final third; direction-aware v8 = 29.3 %, first v9 chunk = 16.7 %.
>
> **Revised floors (in `tools/ops/audit_corpus_v9.py`):** every family ≥ 350
> steps and ≥ 3 % of steps; AM + WING ≥ 1,000 combined; attacking roles
> ≥ 15 %; direction-aware final third ≥ 15 %; coverage ≥ 80 %. These are the
> floors for 20-30 matches under the new `[TEMPLATE_ATT, TEMPLATE_CAM]`
> rotation (every match has a CAM on the pitch; ATT gives 5 attackers).
>
> **Also fixed 2026-12-14 (both measured before the change):**
> * `_emit_sequence` now keeps 1-step sequences. The old `< 2 steps` drop
>   cost 76 % of WING touches (17/72), 55 % of AM (10/22), 47 % of ST (65/123)
>   against 6 % of CB.
> * every corpus step records `attacks_right`; the audit normalises ball x by
>   it (agreement with phase becomes exact, 100 %).

Commands (PowerShell; run one chunk per process so a crash is resumable):

```powershell
cd D:\PLOFA\plofa
$env:PYTHONIOENCODING='utf-8'
$env:PLOFA_ONBALL_VISION='1'
.\.venv\Scripts\python.exe surrogate_collect.py `
  --matches 4 --seed 700 --policy neural --explore-situational `
  --explore 0.12 `
  --situational-out brains_trainer/corpus_v9_a.sequences.json `
  --raw-out brains_trainer/corpus_v9_a.raw.json
```

**Chunking (corrected):** the resume counter is `completed_matches(file)` and
the loop skips `m < resume_from`. A second chunk with a NEW seed and
`--matches 4` would skip four matches and do nothing. Keep the base seed 700
and RAISE `--matches`: 4 → 8 → 12 → ... → 20 (or run `--matches 20 --seed 700`
once; it resumes from whatever is on disk and writes after every match).
The old instruction "repeat with seeds 704, 708" was wrong.

### 5.3 Corpus audit (before a single epoch)

**The tool exists: `tools/ops/audit_corpus_v9.py`** (written 2026-12-14). It
refuses a corpus instead of warning about one, and exits non-zero on any FAIL.

```
python tools/ops/audit_corpus_v9.py --corpus brains_trainer/corpus_v9_a.sequences.json
python tools/ops/audit_corpus_v9.py --corpus ... --raw ... --json audit_v9.json
python tools/ops/audit_corpus_v9.py --corpus ... --profile smoke   # 2-match smoke
```

It already refuses the two old corpora, which is the point:

| corpus | verdict |
|---|---|
| `brains/surrogate_pos_v8_situational.sequences.json` | **FAIL** — role width 9 != 19 |
| `brains/surrogate_pos_v9_situational.sequences.json` (10/24) | **FAIL** — role width **13** != 19; plan confidence min **1.000** (teacher-forced); goal geometry in slots 2-3 = **0 %** |

That third width (13) is worth knowing: the role block has now drifted through
9, 13 and 19 floats. Every one of those was silent at load time.

| check | pass |
|---|---|
| role width | 19 on every sequence |
| state | slots 2-3 differ from 0-1 on ≥ 95 % of rows (goal geometry present) |
| steps / family | ≥ 1,200 every family; AM and WING ≥ 2,000; no family < 8 % |
| **attacking roles** | AM + WING + ST together **≥ 20 %** of steps (v8: 6.9 %) |
| **final third** | ball x ≥ 70 m on **≥ 45 %** of steps (v8: 43.7 % — already met) |
| empty token set | ≤ 8 % (v8: 6.9 %; current live CM empty-sight 13.7 %) |
| men per decision | mean 4-7, max ≤ 16 |
| intent coverage | every action in each family's `ROLE_INTENTS` appears; `SHOOT` present for AM/ST/WING |
| plan input | confidence < 1.0 on ≥ 50 % of rows; all-zero plan on first touches |
| facing spread | `facing_deg` not constant; `checked` true on 15-45 % of touches |
| singleton loss | touches lost to the `< 2 steps` rule, per family, ≤ 20 % |
| duplicates | no sequence key collision across chunks |

> **Revised target, and why.** This table used to ask for AM + WING + ST ≥ 35 %
> of steps. That is above real football: in a possession side the split by group
> is roughly GK 8 %, defence 35 %, midfield 35 %, attack 20-25 %. Asking for
> 35 % would either fail forever or force the collector to oversample the
> attacking roles — which would train the brain on a world the engine does not
> play. **20 % is the honest floor**; the per-family 8 % floors already do most
> of the work (AM 8 + WING 8 + ST 8 = 24 %).
>
> Both numbers are now measured separately (§1.2) because they answer different
> questions: *final third* is where the ball is, *attacking roles* is who has
> it. v8 already passes the first and fails the second by 3x.

**Exit:** audit passes, or the collection is extended/fixed. Do not train on a
corpus that fails this.

> **A second cause of the creator starvation (found 2026-12-14).**
> `_emit_sequence` returns early when `len(chunk) < 2`
> (`surrogate_collect.py:~2262`), so **every isolated touch is discarded**. The
> grouping gap is `SEQUENCE_ORDER_GAP = 20` *global* decisions. A CAM or winger
> who touches the ball once every ~25 decisions therefore produces only
> singletons and contributes **zero** training steps — while a centre-back
> strings touches together and contributes many. The v8 diet (AM 34 steps,
> WING 101) is partly this rule, not just match volume.
>
> For v9, either count the dropped touches per family in the audit and require
> ≤ 20 %, or let 1-step sequences through (BPTT handles length 1; the GRU starts
> from zeros). Do not change both this and the collection volume in the same
> run without recording both numbers.

---

## 6. Phase 3 — refit the surrogate

Intent targets come from the surrogate, so it must be in-distribution.

1. Fit on the v9 raw pairs:
   `FitnessSurrogate().fit(load_raw_corpus("brains_trainer/corpus_v9_a.raw.json"))`
   (or the `--matches 0 --merge` route in `surrogate_rebuild.py` after copying
   the raw to the matching `.raw.json` name).
2. Save as `brains_v9/surrogate_pos_v9_situational.json` (never `brains/`,
   per non-negotiable 2); keep the v8 surrogate untouched.
3. Census it with `surrogate_rebuild`'s per-position audit (clear-chance,
   signature situations, per-bucket spread). Require:
   * every signature situation ≥ 8 samples;
   * the top-two intent margin is not degenerate: < 60 % of decisions inside
     0.001 raw units (the v5 pilot found 60.8 % — the failure mode that makes
     the gap between #1 and #2 meaningless);
   * `SHOOT` has positive value in the striker's clear-chance cell.

**Exit:** the surrogate report is saved next to the model and its clear-chance
census passes. If not, collect more, do not lower the bar.

### The census is now a probe, not a paragraph

`tools/diag/_diag_surrogate_census.py` checks the three requirements above on a
saved table and exits non-zero on failure. Before it existed, only the first
(signature samples) was ever printed, and only as a side effect of COLLECTING —
so a degenerate margin or an unpriced SHOOT cell could reach the distillation
and only be visible in the trained weights.

Measured on the 20-match v9 corpus (`brains_v9/surrogate_pos_v9_situational.json`,
11,313 raw pairs, 1,538 position-buckets, `stakes_mode=differential`):

| check | result |
|---|---|
| signature situations >= 8 | **CDM 7 — THIN**; every other position passes (GK 152, CM 82, RB 72, LB 57, ST 26, CB 20, CAM 16, RW 10, CF 10, LW 9) |
| top-two margin < 60 % degenerate | PASS everywhere; worst is RW 39.7 %, CM 35.1 %, CF 35.0 % |
| SHOOT positive in ST/CF clear-chance | PASS — ST 3/4 priced cells positive (best +0.0584), CF 4/4 (+0.0578) |

The CDM miss is one sample, and it is the *right* one to be thin: the signature
is RECYCLE/SAFE_PASS in the attacking clear-chance family, i.e. a defensive
midfielder standing in the final third with space — the rarest thing a CDM does.
CDM is otherwise the best-fed family in the corpus (911 steps). The bar is not
lowered: collection is extended until CDM clears 8.

### A collection silently overwrote the SHIPPED surrogate (2026-12-15)

Resuming a collection without `--out` takes the argparse default
`brains/surrogate.json`, fits on the new corpus, and saves — over the shipped
table. The run reported it as an ordinary success line, and `brains/surrogate.json`
went from 0.2 MB (v8, no stakes keys) to 0.8 MB (v9, `stakes_pair` + urgency).

No data was lost (the table is regenerable from the raw pairs, and the fit was
kept as the `brains_v9/` candidate), and `git checkout` restored the shipped
file. The hole was an argparse default, so the guard is in the code:
`surrogate_collect._is_production_surrogate()` refuses any `surrogate*` path
whose directory is `PLOFA_BRAIN_DIR` (default `brains/`) unless
`--allow-production-write` is passed. It is checked before the first match is
simulated, so a wrong `--out` costs zero minutes; `build_surrogate()` raises for
library callers; `tests/test_surrogate_production_guard.py` pins all seven
cases, including that the refusal happens BEFORE the write.

---

## 7. Phase 4 — distill v9 (BPTT)

```powershell
.\.venv\Scripts\python.exe situational_distill.py `
  --corpus brains_trainer/corpus_v9_a.sequences.json `
  --surrogate brains_v9/surrogate_pos_v9_situational.json `
  --out brains_v9 --epochs 60 --seed 123
```

Rules:

* Split **by sequence**, never by step (`split_sequences`).
* Use the full 57-wide role block; assert the corpus and `input_size` agree.
* The plan loss stays `PLAN_LOSS_W = 0.35` for v9-A.
* Report per family: loss, held-out intent agreement, **held-out plan
  agreement with the engine phase**, and the held-out intent mix.
* Stop conditions:
  * held-out agreement collapses to a single action (census flags) → the
    corpus or the surrogate is wrong; do not tune hyperparameters around it;
  * plan agreement < 55 % → note it and proceed; the plan head is advisory.
    If it is < 40 %, consider v9-B scheduled sampling before the gate.
* Keep the v8 brains loadable for the A/B. `PLOFA_BRAIN_DIR=brains_v9` is the
  only switch used by the gate.

**Exit:** 8 family brains written to `brains_v9/`, manifest stamped
`v6_situational` / `bptt_situational`, each with a family report; no census
collapse.

### Result (2026-12-16) — the census had to be baselined before it meant anything

Ran exactly as specified (60 epochs, seed 123, `PLAN_LOSS_W = 0.35`). Eleven
files written to `brains_v9/`, `_distill_report.json` alongside.

| family | steps (train) | loss | held-out intent agreement |
|---|---|---|---|
| GK | 1,870 | 0.704 | 78.9 % |
| CB | 3,881 | 1.057 | 74.9 % |
| FB | 1,926 | 1.207 | 69.8 % |
| DM | 919 | 0.913 | 79.7 % |
| CM | 1,174 | 1.312 | 60.3 % |
| AM | 496 | 0.750 | 85.5 % |
| WING | 734 | 1.407 | 64.3 % |
| ST | 866 | 1.304 | 62.5 % |

**The census flagged four families** (the 40 % / five-intent rule):

    GK   PROTECT_POSSESSION 47 %
    CB   only 4 intents
    WING SHOOT 54 %   (LW and RW)
    ST   SHOOT 62-64 %  (ST and CF)

Before that is read as a training defect, the probe
`tools/diag/_diag_brain_baseline.py` (new) measures **three things on the same
held-out steps**: the teacher's own argmax mix, the SHIPPED v8 brain's mix, and
the v9 mix. The measure is `_mix_over`'s: per-step argmax, zero hidden state.

| family | steps | teacher top-3 | v8 mix (flags) | v9 mix (flags) | TV v8/v9 |
|---|---|---|---|---|---|
| GK | 462 | PROTECT 39, SAFE 31, SWITCH 11 | RECYCLE **87**, CARRY 13 *(2 intents, 87 %)* | PROTECT 47, SAFE 33, DRIBBLE 12 *(47 %)* | 0.99 |
| CB | 1,062 | TB 29, RECYCLE 27, DRIBBLE 22 | PROTECT 36, PROG 22, TB 21 | RECYCLE 34, TB 28, DRIBBLE 20 *(4 intents)* | 0.59 |
| FB | 470 | DRIBBLE 20, SWITCH 19, CROSS 14 | PROG 31, CROSS 24, RECYCLE 23 | DRIBBLE 22, PROG 21, SWITCH 20 | 0.50 |
| DM | 240 | TB 35, DRIBBLE 18, CARRY 17 | SAFE **51**, PROG 30 *(51 %)* | TB 34, DRIBBLE 23, CARRY 21 | 0.82 |
| CM | 323 | TB 22, SWITCH 21, PROG 14 | RECYCLE 34, SWITCH 17, CARRY 13 | TB 33, SWITCH 19, RECYCLE 14 | 0.30 |
| AM | 120 | SHOOT 24, DRIBBLE 22, SAFE 18 | SHOOT **45**, PROTECT 28 *(45 %)* | DRIBBLE 28, SHOOT 27, SAFE 17 | 0.57 |
| WING | 173 | SHOOT 33, PROTECT 14, CARRY 14 | CARRY 34, RECYCLE 24, CROSS 20 | SHOOT **54**, SAFE 14, CARRY 12 *(54 %)* | 0.72 |
| ST | 239 | SHOOT 41, SAFE 24, RECYCLE 19 | SHOOT 29, PROG 28, SWITCH 20 | SHOOT **62**, SAFE 23, RECYCLE 8 *(62 %)* | 0.59 |

1. **The incumbent fails the census in three roles, one of them worse than
   anything v9 does** — a goalkeeper whose entire vocabulary is RECYCLE 87 % /
   CARRY 13 %, a CDM on SAFE_PASS 51 %, a CAM on SHOOT 45 %. So "the census
   flags" is not by itself a v9 regression: this is a set of roles where the
   football (and the teacher) is not spread across five actions.
2. **The teacher fails its own census for ST** (SHOOT 41 % > 40 %). A student
   that faithfully matches that teacher cannot pass. The bar has to be read
   against the teacher, not against an ideal.
3. **Two flags are genuine v9 amplification and are NOT inherited** — WING
   SHOOT 33 % → 54 % and ST 41 % → 62 %. Both families have the smallest
   held-out samples and the lowest agreements, which is the signature of
   over-fitting the majority class rather than of a collapsed teacher.
4. **CB's "only 4 intents" is tail pruning**: the teacher's 5th-7th intents are
   each under 3 %, and the student's four all carry ≥ 18 % share.

**And the gaps are not sampling noise** (`tools/diag/_diag_census_ci.py`, new:
Wilson 95 % intervals on each student share, teacher's share of the same intent
tested against the interval):

| family | held-out | v9 top share | 95 % | teacher | teacher inside? |
|---|---|---|---|---|---|
| GK | 462 | 46.8 % | 42.2-51.3 | 39.0 % | **no** |
| CB | 1,062 | 33.5 % | 30.7-36.4 | 27.5 % | **no** |
| FB | 470 | 22.1 % | 18.6-26.1 | 19.8 % | yes |
| DM | 240 | 34.2 % | 28.5-40.4 | 34.6 % | yes |
| CM | 323 | 32.8 % | 27.9-38.1 | 21.7 % | **no** |
| AM | 120 | 28.3 % | 21.0-37.0 | 21.7 % | yes |
| WING | 173 | 54.3 % | 46.9-61.6 | 32.9 % | **no** |
| ST | 239 | 61.5 % | 55.2-67.4 | 41.0 % | **no** |

This corrects point 1 for GK: at ±4.5 points, v9's 46.8 % against a 39.0 %
teacher is a real over-weighting, so the keeper is "inherited in shape" (the
teacher also concentrates) AND amplified. It also sharpens point 3 — even the
optimistic end of WING's interval (46.9 %) is over the 40 % line against a
32.9 % teacher, so more data will confirm these gaps rather than dissolve them.
And it adds a family to watch that no flag named: **CM over-uses THROUGH_BALL
(32.8 % vs 21.7 %, beyond error)** — the held-out view of the smoke's 0 → 12
through balls per match.

**Exit criterion, honestly stated:** no family collapses to a single action
(the smoke's 2-epoch "CB 98 % RECYCLE" is gone, and the highest single share is
62 %). The 40 % rule is violated in four families, two of them because the
teacher is nearly there too, two because of real amplification. Per the rule in
this plan, hyperparameters were **not** tuned around it: the amplification goes
into the §6.3 gate as a hypothesis (WING/ST should shoot too much, CM should
play too many through balls), and if the gate agrees, the answer is more
WING/ST data — not a lower bar.

**Data ask, quantified** (held-out is ~19 % of a family's corpus, target ±3
points): WING needs 276 held-out steps, has 173 → **~13 more matches of WING
touches**; ST needs 264, has 239 → **~5 more**. FB, DM and AM are already inside
sampling error and need nothing.

### Is the teacher worth copying? (measured before believing the census)

Everything above measures the STUDENT. Two probes measure the TEACHER against
the only ground truth the project has — the action the engine took and the
reward it earned in that state.

**`_diag_teacher_fidelity.py`** — does the table's argmax agree with what the
engine actually did, on the 14,955 raw pairs?

| family | n | teacher == engine | majority class | lift | priced cells / role actions |
|---|---|---|---|---|---|
| GK | 2,332 | 11.8 % | 51.8 % | **−40.0** | 6.0 / 7 |
| CB | 4,943 | 14.8 % | 32.6 % | −17.8 | 7.0 / 8 |
| FB | 2,396 | 9.1 % | 30.6 % | −21.5 | 8.0 / 9 |
| DM | 1,159 | 8.7 % | 39.9 % | −31.1 | 8.0 / 8 |
| CM | 1,497 | 10.8 % | 37.7 % | −26.9 | 7.0 / 8 |
| AM | 616 | 20.3 % | 47.6 % | −27.3 | 8.0 / 9 |
| WING | 907 | 7.5 % | 20.9 % | −13.5 | 9.0 / 9 |
| ST | 1,105 | 13.1 % | 34.2 % | −21.1 | 8.0 / 9 |

In every family the teacher agrees with the engine LESS often than a constant
rule that always says the commonest action. Read naively that is damning.

**`_diag_teacher_heldout.py`** — so fit the table on half the pairs and ask the
two questions that actually matter on the other half:

1. does the value assigned to the action taken predict the reward it earned?
   Spearman **+0.14 to +0.35 in all eight families** (CB +0.352, AM +0.351,
   DM +0.343, ST +0.248, CM +0.138). The table predicts.
2. within one situation (position + bucket), does the table's ARGMAX action
   earn more than the alternatives in that same group?

| family | groups | pairs | teacher − rest | groups where better |
|---|---|---|---|---|
| GK | 14 | 2,021 | +0.0018 | 64.3 % |
| CB | 56 | 7,127 | +0.0020 | 55.4 % |
| FB | 50 | 2,538 | +0.0020 | 48.0 % |
| DM | 21 | 1,086 | +0.0018 | 61.9 % |
| CM | 27 | 1,286 | +0.0003 | 51.9 % |
| AM | 24 | 623 | **+0.0083** | **87.5 %** |
| WING | 21 | 718 | +0.0016 | 61.9 % |
| **ST** | 15 | 868 | **−0.0000** | **33.3 %** |

**Verdict: a critic, not an imitator — and ST is the exception.** Disagreeing
with the engine is the job (the engine's own biases are what a critic exists to
correct), and the critic out-earns the alternatives in seven families. The
effect is small: +0.002 on cells that span about 0.26, i.e. under 1 % of the
range, so it is a nudge and not an oracle.

**ST fails all three instruments at once**, which is why its numbers must not
be tuned away:
* census: 62 % SHOOT against a 41 % teacher (amplification);
* shot head: refused because the brain is already at 100 % SHOOT on shootable
  states;
* held out, in the striker's own buckets: the teacher's pick earns slightly
  LESS than the alternatives (33 % of groups better, the only family below
  chance).
The earlier observation that ST's highest-sample clear-chance cell prices
`SHOOT` at −0.021 (n=20) is the same fact from a fourth direction.

---

## 8. Phase 5 — the heads

### 5a. Shot head on v9 hidden states

```powershell
.\.venv\Scripts\python.exe tools/ops/fit_shot_heads.py `
  --brains brains_v9 --out brains_v9/shot_heads --states 2000 --seed 4242
```

* Only AM/ST/WING can accept a head (`ROLE_ONLY_INTENTS["SHOOT"]`); GK/CB/FB/
  DM/CM refusals are expected and must stay refusals.
* Read `_report.json`: only `ACCEPTED` heads are candidates. `PROVISIONAL` is
  not promotable without a real-match gate; `REFUSED` means no shot bias for
  that role, and the intent head remains the only shot authority.
* The head must be evaluated **with the v9 hidden states**, not v8's. A head
  fitted on one hidden distribution and applied to another is a different
  mechanism.

#### Result (2026-12-16): 0 of 11 written, and the ST refusal is downstream of the census

| role | tier | probe AUC | SHOOT on shootable states | overrule |
|---|---|---|---|---|
| ST / CF | REFUSED | 0.956 / 0.953 | **100 %** (v8: 2.4 %) | 36-55 % (cap 15 %) |
| CAM | REFUSED | 0.912 / 0.916 | — | — |
| LW / RW | REFUSED | 0.966 / 0.973 | — | — |
| GK, CB, LB, RB, CDM, CM | REFUSED | — | — | vocabulary (correct refusal) |

The six vocabulary refusals are the mechanism working (a keeper has no SHOOT).
The four attacking refusals are not a weak head: the v9 ST head's probe AUC is
0.956 and it leaves 96-98 % of untouched states alone, but the **v9 ST brain
already names SHOOT on 100 % of shootable states** (v8: 2.4 %), so the head can
only disagree downwards — it silences 35-55 % of states against a 10 % cap.
That is the same SHOOT amplification the census found, surfacing a second time
in a different instrument. Two independent measurements agreeing is the reason
to believe it.

No head is written, so **both arms of the §6.2/6.3 gates run headless** — the
A/B is the brains, not the read-outs. `brains/shot_heads/` also holds no head
(v8's own fit refused for the same reason), so the comparison stays symmetric.

### 5b. Plan head

* Already trained in Phase 4 (PLAN_LOSS_W). The gate asks two questions:
  1. **Agreement**: on held-out sequences, how often does the head's argmax
     equal the engine phase? Report the baseline from v8 first (same measure)
     so the comparison is honest.
  2. **Effect**: under `PLOFA_TEMPER`/plan trace, does adoption change the
     intent distribution in the direction the phase implies? This is measured
     by the real-match gate, not by the loss.

#### Result (2026-12-16): the v8 baseline, measured on the v9 held-out steps

Same measure for both, only the brain file differs:

| family | v8 plan agreement | v9 plan agreement | Δ |
|---|---|---|---|
| GK | 94.2 % | 93.1 % | −1.1 |
| CB | 52.3 % | 78.8 % | +26.5 |
| FB | 31.9 % | 54.9 % | +23.0 |
| DM | 36.7 % | 70.8 % | +34.1 |
| CM | 43.3 % | 74.3 % | +31.0 |
| AM | 36.7 % | 78.3 % | +41.6 |
| WING | 32.4 % | **53.2 %** | +20.8 |
| ST | 40.6 % | 69.0 % | +28.4 |

v9 is worse only for the keeper (by 1 point, against a 94 % ceiling) and better
everywhere else, by 21-42 points. **WING is 53.2 %, under the 55 % line this
plan sets** — so per the rule: note it and proceed. It is also the family with
the smallest held-out sample (173 steps) and the worst intent agreement, which
is the same small-sample story the census told.

### 5c. Temperament

`PLOFA_TEMPER` stays **off** for the v9-A gate. It is a post-hoc distortion of
the distribution, not a head, and turning it on in the same run confounds
model quality with scar effects. It gets its own arm after v9-A ships.

**Exit:** a written head report in `docs/`, with every accepted/refused tier
and the plan-agreement baseline.

---

## 9. Phase 6 — gates (do not skip; this is the expensive honesty)

### 6.1 Unit / integration

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests/test_situational_brain.py tests/test_situational_context.py `
  tests/test_brain_schema.py tests/test_brain_schema_alignment.py `
  tests/test_onball_vision.py tests/test_policy_deference.py `
  tests/test_attacking_matrix.py tests/test_ball_centric_ellipse.py `
  tests/test_corpus_parity.py tests/test_one_scene.py
```

### 6.2 Wiring gate (`tests/gate_token_source.py` is the template)

Run two processes, never one:

* `PLOFA_BRAIN_DIR=brains` (incumbent), `PLOFA_ONBALL_VISION=1`
* `PLOFA_BRAIN_DIR=brains_v9` (challenger), same
* 7 seeds (123, 223, 323, 423, 523, 623, 723), same squads/styles.

Report: men/decision, max, zero-token %, passes, completion, progressive,
through balls, switches, carries, turnovers, interceptions, goals, shots, xG,
possession, and **blind receiver %** (`chosen_seen`). The challenger must not
be worse on any of the three wiring invariants (men/decision in the corpus
band, zero-token ≤ 8 %, blind = 0 %).

#### Result (2026-12-16): the wiring gate PASSES on all three invariants

7 seeds × 2 arms, one process per match, bare harness.
`brains_v9/_gate_brain_dir/_summary.json`.

| invariant | incumbent | challenger | band | verdict |
|---|---|---|---|---|
| men / decision (mean) | 5.42 | 5.25 | 4.5-6.0 | **PASS** |
| men / decision (max) | 12 | 12 | ≥ 8 | PASS |
| zero-token decisions | 3.14 % | 4.77 % | ≤ 8 % | PASS |
| blind receiver | 0.00 % | 0.00 % | = 0 | **PASS** |

The feed is not the problem: the v9 decision sees the same kind of world the
incumbent does, on every seed (men/decision 5.0-5.6 vs 5.0-5.5 — the arms are
interleaved, not separated).

**Two instrument corrections, both found by using it:**

1. **Empty-sight does not belong in this verdict.** It is a §6.3 band, and the
   first version of the tool folded it into the 6.2 boolean, which printed
   "WIRING GATE FAILS" while all three real invariants were green. The verdicts
   are now separate: 6.2 is the wiring, 6.3 is the football.
2. **Empty-sight is nonetheless systematic, not noise.** The per-seed spread
   (now printed by the tool) shows incumbent 6.7-7.8 % against challenger
   8.1-11.2 % — **every challenger seed exceeds every incumbent seed**, so the
   +2.1 points is a property of the style v9 plays, not of the seed. The vision
   code, near-field band and cone are byte-identical in both arms, so the
   mechanism must run through the match state the vision is asked about
   (through balls 1.7 → 13.7/match, passes 419 → 308, turnovers 65.0 → 72.6).
   Which of those it is has NOT been measured; do not name a cause.

**What the football columns say — corrected to both-team units:**

| | incumbent | challenger | §6.3 band |
|---|---|---|---|
| shots / match (both) | 27.6 | **25.4** | 22-32 ✓ both |
| goals / match (both) | 3.71 | 3.71 | 2.3-3.4 — both above |
| xG / match (both) | 3.24 | **3.60** | 2.2-3.2 — both above |
| conversion (goals/shots) | 13.4 % | 14.6 % | 8-12 — both above |
| pass completion | 86.2 % (82.7-90.3) | **80.8 % (75.6-83.0)** | 84-90 — **challenger FAILS 7/7** |
| passes / match (home) | 419.4 | **308.3** | informational |
| through balls / match | 1.7 (0-4) | **13.7 (9-24)** | informational |
| turnovers / match | 65.0 | 72.6 | informational |
| switches / match | 9.4 | 10.3 | 34-57 — both far below (definition/harness difference, not a differential) |
| goals for / against | 4 / 22 | 4 / 22 | conceded ≤ incumbent: **pass** (equal) |
| paired GD swing | — | **−2** (2 better, 4 worse, 1 level) | better on majority: **FAIL** |

Completion is below the 84-90 band on **7 of 7 seeds** — the clearest systematic
signal in the run, and the same story the census told from the other side (CM
THROUGH_BALL 33 % vs a 22 % teacher). v9 plays 8× the through balls, loses 27 %
of its passes, turns the ball over more often, and converts that into **no goals
and no goal difference** (in fact −2 net). Its xG rises while its goals do not,
which is the striker-profile worry of §6.1 arriving on the pitch.

**Read: wiring green, football unconvincing, promotion refused** — see the §6.3
result for the line-by-line verdict.

### 6.3 Real-match gate (the promotion gate)

> **Instrument correction (2026-12-16), because the first version of this note
> was wrong.** The claim "the bare harness cannot reach §6.3's bands" was an
> artifact of comparing the HOME team alone to bands sourced from BOTH teams
> (stored feeds: 28.8 shots, 2.66 xG, 3.28 goals per match). Corrected, the same
> 7-seed run reads:
>
> | | incumbent | challenger | band (both teams) |
> |---|---|---|---|
> | shots / match | **27.6** | **25.4** | 22-32 — both inside |
> | goals / match | 3.71 | 3.71 | 2.3-3.4 — both slightly above |
> | xG / match | 3.24 | 3.60 | 2.2-3.2 — incumbent at the edge, challenger above |
>
> So an engine with **minds, cognition and on-ball vision registered** (which is
> what this instrument builds) is season-faithful on volume, and AGENTS.md's
> "6-9 shots/team" trap is about a *naked* `MatchEngine.simulate()` with no
> minds registered — the same distinction `gate_token_source.py` documents. The
> bare-harness caveat therefore does **not** apply here, and §6.3 can be read on
> this instrument. It already has been: see the result below.
>
> What genuinely differs from the season runner is `set_managers`,
> `set_stamina_controller`, minds hydrated from the season store and the soul
> wiring (the last is irrelevant here — no soul player starts for Oxton or
> Natrican, verified). `--full` adds the two that need no season state, so the
> difference can be measured rather than assumed; the 1-seed smoke of it is
> reported under the 6.3 result.

7 matches per arm, seeds 123/223/…/723, challenger vs incumbent, same squads.
Promotion requires **all** of:

| metric | pass band | source |
|---|---|---|
| goals/match | 2.3-3.4 | stored feeds 3.28; vision-ON probe 2.0 |
| shots/match | 22-32 | stored 28.8; probe 24 |
| xG/match | 2.2-3.2 | stored 2.66 |
| conversion | 8-12 % | probe 8 % |
| pass completion | 84-90 % | probe 86-89 % |
| CDM median pass | 6-10 m | probe 7.8 |
| CAM touches | ≥ 120 | probe 134 |
| CAM forward share | 35-50 % | probe 45 % |
| switches/match | 34-57 | probe 34-57 |
| blind receiver | 0 % | audit |
| empty-sight touches | ≤ 8 % | audit (currently 13.7 % CM) |
| goals conceded | ≤ incumbent | promotion rule |
| xG | ≥ incumbent | promotion rule |

And the paired rule the repo already uses: challenger better on the majority of
seeds, none worse. A single 4-3 is not a gate (`trainer_log.jsonl` has the
scar: a 1-match smoke promoted a random 2-gen challenger and had to be rolled
back).

#### Result (2026-12-16): **PROMOTION REFUSED** — 7 seeds, both arms

Ran on the instrument above (minds + cognition + on-ball vision, one process per
match). Line by line against the table:

| metric | incumbent | challenger | verdict |
|---|---|---|---|
| goals/match (both) | 3.71 | 3.71 | both slightly above the 2.3-3.4 band, equally |
| shots/match (both) | 27.6 | 25.4 | **PASS** (inside 22-32) |
| xG/match (both) | 3.24 | 3.60 | **PASS on the promotion rule** (≥ incumbent) but above the band |
| conversion | 13.4 % | 14.6 % | both above the 8-12 band; challenger converts more |
| **pass completion** | 86.2 % | **80.8 %** | **FAIL — under 84 % on 7 of 7 seeds** |
| **empty-sight touches** | 7.29 % | **9.40 %** | **FAIL** — and systematic (every challenger seed worse) |
| blind receiver | 0.00 % | 0.00 % | PASS |
| goals conceded | 22 | 22 | PASS (≤ incumbent) |
| **paired GD rule** | — | 2 better / 4 worse / 1 level | **FAIL — not better on the majority** |
| switches/match | 9.4 | 10.3 | both far below 34-57 → the column is not comparable here (definition/harness), no differential |
| CDM median pass, CAM touches, CAM forward share | — | — | **NOT MEASURED** — this instrument does not stamp them yet (§6.5) |

**Verdict: refused on three independent grounds** — completion (7/7 seeds),
empty-sight (7/7 seeds), and the paired goal-difference rule. It is not a close
call and no band was moved to reach it.

**What the refusal actually says.** v9 is not a worse *reader* of the game: its
wiring is identical, its shots are in band, its xG is higher and its goals
conceded are equal. It is a worse *possession side*: 8× the through balls
(1.7 → 13.7), 27 % fewer passes, more turnovers, five points of completion, and
no goal difference to show for the extra xG. That is exactly the census's
CM THROUGH_BALL 33 % vs 22 % surfacing on the pitch, and exactly the ST
over-shoot the shot-head refusal predicted. The teacher prefers a riskier game
than the engine plays; a faithful student inherits the risk.

**Therefore the next candidate is not "v9 with tuned weights"** (this plan
forbids tuning around the census): it is either more WING/ST/CM data so the
student stops over-weighting the majority action (§6.1, quantified: ~13 more
WING matches, ~5 ST), or a distillation target that is not the teacher's argmax
(the out-of-sample probe showed the argmax is a *weak* critic: +0.0019, under
1 % of the value range).

#### Re-run (2026-12-17): the v9b candidate, 12 seeds - STILL REFUSED, by two narrow rules

The table above is the ORIGINAL v9. After the teacher fix (faithful-only
THROUGH_BALL + the no-evidence rule), the 39-match corpus and a 180-epoch
re-distill (v9b), the same `--full` instrument was run on 12 seeds
(123..1223, one process per match; `brains_v9/_gate_full_v9b_12`):

| metric | incumbent | challenger | verdict |
|---|---|---|---|
| goals/match (both) | 3.25 | **2.25** | **FAIL - 0.05 under the 2.3 floor** |
| shots/match (both) | 23.2 | 22.2 | PASS (inside 22-32) |
| xG/match (both) | 2.50 | 2.93 | **PASS** (in band AND >= incumbent) |
| conversion | 14.2 % | 10.4 % | challenger in band; incumbent above it |
| pass completion | 85.4 % | 84.8 % | PASS (84-90) |
| empty-sight touches | 7.29 % | 7.68 % | PASS (<= 8) |
| goals conceded (12 matches) | 36 | 20 | PASS (<= incumbent) |
| paired GD | - | **8 better / 2 worse / 2 level, net +6** | **FAIL - "none worse"** |

Wiring PASS again (men 5.215 vs 5.404, zero-token 4.01 % vs 3.01 %, blind 0).
The challenger is now better on the majority (8/12) and its xG is higher, but
the rule also demands NONE worse, and two seeds are. Every other 6.3 row is
green. No band was moved and no weights were tuned: same refusal, now with the
remaining losses precisely named. The 7-seed v9b run read goals 2.29, shots
20.9, xG 2.78 vs incumbent 2.88 - the shots and xG rows moved with more seeds,
the goals row did not (2.29 -> 2.25).

### 6.4 Shot / xG volume gate (the one still owed)

Do this **before** calling calibration done, and before flipping the default
for a season:

* ≥ 10 seeds, one match each, per arm (incumbent v8 vs v9, both with vision
  ON), plus the OFF arm for context;
* report goals, shots, on-target, xG, conversion, saves, woodwork, big chances;
* pass if the v9 distribution sits inside the same bands as 6.3 and its
  seed-to-seed spread is not wilder than the incumbent's (variance ratio
  < 1.5).

**Result (2026-12-17, the same 12-seed v9b run): the SPREAD half PASSES.** Per
seed, both teams: shots 22.25 +/- 5.05 vs 23.17 +/- 4.78 (variance ratio 1.11),
xG 2.93 +/- 0.98 vs 2.51 +/- 1.05 (0.87), conversion 10.4 +/- 4.7 vs 14.2 +/- 8.4
(0.32), goals 2.25 +/- 0.87 vs 3.25 +/- 2.05 (0.18). All ratios < 1.5; the
challenger is TIGHTER, not wilder. The band half fails only on goals (above).

This is the gate that answers "did retraining make the scoreline realistic, or
just different".

### 6.5 Pass-map / football reading

On the same matches, audit by role: forward/back/level share, median and tail
pass distance, receiver mix, and `chosen_seen`. Compare against the v8 numbers
in `AGENTS.md` and the stored-feed baseline. The retrain should **keep** the
gains (CDM short build-up, CAM on the ball) and **reduce** the two known
losses (CM 13.7 % empty-sight valve, CAM 48 % backward) if the data can.

**Exit:** every 6.3 row green. If not, do not promote; write a one-page
diagnosis naming which row failed and why (corpus, surrogate, distill, or
gate), and stop.

---

## 10. Phase 7 — promotion and rollback

1. Copy `brains_v9/*.json` → `brains/` only after 6.3 and 6.4 pass. Keep
   `brains_v8/` as the rollback (or a git tag).
2. Update `brains/_manifest_all.json` to `v6_situational`, input 57, U_D 89,
   with `timestamp`, `corpus`, `surrogate`, `epochs`, `seed`.
3. Update `AGENTS.md` with a new dated section: what changed, the three gate
   tables, and the remaining losses.
4. Rollback is one line: `git checkout pre-v9-2026-12-14 -- brains/` (or
   `PLOFA_BRAIN_DIR=brains_v8`).
5. Do **not** regenerate fixtures/season files as part of promotion.

---

## 11. Budget and sequencing

| phase | wall clock | notes |
|---|---|---|
| 0 baseline | 0.5 day | 7 matches + hashes |
| 1 one gate | 1-2 days | code + parity tests; no weights |
| 2 collect | ~1 day | 24 matches ≈ 3-4 h + audits, chunked |
| 3 surrogate | 1-2 h | CPU fit |
| 4 distill | 1-3 h | 8 families × 60 epochs on 12k steps |
| 5 heads | 1 h | shot fits are seconds-minutes |
| 6 gates | 1 day | 7-seed wiring + 7-seed promotion + 10-seed volume |
| 7 promote | 1 h | copy + manifest + docs |

**Total: 4-6 working days**, dominated by matches and gates. If time is short,
cut the heuristic arm and the v9-B plan experiment, never the parity test or
the 7-seed gate.

---

## 12. What would falsify this plan (read before improvising)

* **If `test_corpus_parity` cannot be made to pass**, the live decision path and
  the collector still disagree; fix that first. Every weight fitted before it
  is fitted to a fiction.
* **If the corpus audit shows empty-token > 15 %,** the gate's near-field band
  is too tight for the population, and you are training on a world where the
  carrier is blind. Tune the gate **first**, re-collect, then train. Do not
  teach the brain to live with a broken eye.
* **If the surrogate's clear-chance cell has no SHOOT,** the objective still
  cannot say "shoot" and no amount of BPTT will fix it. Add targeted
  collection (the repo already has `--targeted` and exploration for exactly
  this).
* **If v9 wins the loss but loses the real-match gate,** the corpus is
  in-distribution for the *incumbent's* choices, not for the challenger's.
  That is what exploration and the counterfactual surrogate are for; raising
  exploration is the next experiment, not more epochs.
* **If the only gain is a lower scoreline,** that is not automatically a
  success. The 6.4 volume gate exists to tell "more realistic" from "more
  passive".

---

## 13. After v9 — the teammate model (v10, not part of the retrain)

**Status: design + baseline, deliberately NOT bundled into v9.** It changes the
objective the corpus is judged against, so running it in the same window as the
retrain would make the result unattributable. v9 answers "can the brain read the
world it is fed"; v10 answers "does the team know who its creator is".

### 13.1 The honest baseline (measured, 2026-12-14, `season_stats.json`)

26/27 season, 126 matches (14 per team), 373 players. Chances created =
shot assists + goal assists (`chance_creation.py`).

| metric | sim | real reference |
|---|---:|---|
| chances created per **team-match** | **7.23** | ~10 (Opta key passes + assists) |
| best team (Lige-8) per team-match | 13.6 | 13-15 for an elite side |
| CAM per 90 | 1.14 | 2.5-3.0 for an elite creator |
| WING per 90 | 0.80 | 1.2-1.8 |
| **ST per 90** | **0.56** | 1.0-1.5 |
| **FB per 90** | **0.82** | 0.5-0.9 |
| league leader | 30 in 1,001 min (2.70/90) | ~1.1-1.3/90 (40-45 a season) |
| top-1 share of team chances | 11-16 % | 10-15 % |
| top-3 share | 31-39 % | 30-40 % |

Read that carefully: the **leader is not under-producing per 90** — he is on
pace for ~73 over 34 games, well above the real record. The failures are
elsewhere:

1. **Team volume is ~30 % low** (7.23 vs ~10).
2. **The role order is inverted**: full-backs create as much as wingers, and
   the striker is 8th of 10 outfield roles.
3. **No floor for the creator.** The league's best creator (CAM, passing 99,
   vision 86, overall 91.6) game by game: `0, 5, 2, 0, 3, 7, 6, 0, 1, 1, 2, 0,
   1, 2`. **Four zeros in fourteen** (29 %), three games of 5+. A 91.6-rated
   creator with a 99 passing rating should not be able to see 0 chances because
   the ball never reached him. That is the "nobody knows Bruno is the creator"
   fingerprint, and it is a *distribution* problem, not a volume problem.

### 13.2 What already exists (do not rebuild it)

`attacking_matrix.py` already contains the exact hook:

* `w_creator` (`MATRIX_WEIGHTS`, line 96) — a receiver-side hub term, applied
  only in the attacking third, `PLOFA_CREATOR_BIAS`, **default 0.0**.
* `_creator_weight(tm)` (line 218) — today: receiver's own `mental.vision` DNA
  × a position factor (`_CREATOR_ROLE_FACTOR`). It is a **scaffold**, and the
  docstring says so.
* `_creator_form` (line 228) — if anything writes that attribute on a player,
  it wins outright. **Nothing writes it today.** That is the missing piece.
* `creator_probe()` / `reset_creator_probe()` (lines 197-215) — options,
  biased options, mean/max weight. The measurement harness is already there.

So the job is not "add a hub weight". The job is **give `_creator_form` a real,
persisted value and gate it**.

### 13.3 The design (bounded, learned, not glazed)

A three-part loop, all outside the neural brain:

1. **Observation.** The season layer already computes per-player chances created
   (`chance_creation.py` → `season_stats.json`). Add a rolling per-90 over the
   last N matches (N=6), shrunk toward a role prior
   (`ROLE_INTENTS`-derived: AM/WING > CM > FB > CB) with a pseudo-count of ~3
   matches. That is `_creator_form` ∈ [0,1].
2. **Reputation.** Persist the team's ranking in `season_state.json` (the
   `players` block already exists), so it survives the match and improves
   across a season — "the team has learned who creates". In-match, blend 70 %
   season reputation / 30 % this-match output so a hot game is recognised
   without whiplash.
3. **Routing.** `w_creator * f(reputation)` in the matrix's existing
   attacking-third term, where `f(r) = r^0.7` (diminishing) and the bonus is
   **capped at 1.6× the receiver's base score**. Only over **seen, unpressed**
   receivers. A clear shooting chance still vetoes the extra pass.

**Anti-glazing rules (these are the point, not an afterthought):**

* hard cap: no player may receive more than **24 %** of his team's completed
  passes (measured today: leaders sit at ~16 %);
* the bonus is **zero outside the attacking third** — build-up is not a
  popularity contest;
* reputation **decays** (×0.98 per match) and is rebuilt from output, so it
  cannot ratchet;
* a player who is marked out of the game does not get forced the ball: the
  freedom term still has veto power through the cap.

### 13.4 Gates (run exactly like §6; two processes, 7 seeds)

First, **measure the incumbent**: `PLOFA_CREATOR_BIAS=0` vs `=0.15` vs `=0.25`,
3 arms, 7 seeds, with `creator_probe()` wired into the match summary. Promote
only if **all** of:

| metric | pass |
|---|---|
| team chances / team-match | 7.2 → **9.0-11.0** |
| best creator's zero-chance games | 29 % → **≤ 15 %** |
| best creator chances / 90 | 2.7 → **2.8-3.4** (not 5+) |
| top-1 share of team chances | 16 % → **19-24 %** |
| top-1 share of team passes | ≤ **24 %** (the anti-glaze cap) |
| FB share of team chances | 21 % → **12-16 %** |
| ST share of team chances | 10 % → **17-22 %** |
| goals, xG, shots | inside the §6.3 bands, **not lower** |

If the bonus raises chances but the leader's pass share breaks 24 %, the weight
is too high — lower it, do not remove the cap.

### 13.5 Explicitly out of scope

* **No teammate model inside the neural net in v10.** Feeding "who is the
  creator" as a tensor feature is v11, and only if the scalar version is gated
  and measured. A scalar is auditable; a learned reputation vector inside a
  32-d GRU is not.
* **No per-pair chemistry as a pass score.** `squad_chemistry.py` already
  produces multipliers for pass success and composure; stacking a second
  chemistry term onto receiver choice would double-count it.
* **Do not touch `manager_perception.perceive_key_player_available`.** It
  identifies a designated key player for *manager* decisions (marking, game
  management). It is not a teammate model and must not become one.

---

## 14. The human track — what v9 does not do (pointer, added 2026-12-14)

**v9 answers "can the brain read the world it is fed". It does not answer "is
the player the one deciding".** Those are separate jobs and this plan should
not absorb the second one (non-negotiable 3).

The authority audit, the rungs, and their gates live in
**`docs/HUMAN_LAYER_PLAN_2026-12-14.md`**. Read it before touching
`_find_target`, `striker_run_targets`, `offball_run_targets`, or the plan
vocabulary.

The one item that belongs **inside** this retrain is rung 1 of that document:
record the counterfactual receiver (`policy_target`, its matrix score and rank,
and whether it was even visible) on every pass. **IMPLEMENTED 2026-12-14**
(`event_chain._target_counterfactual`, stamped as
`metadata["target_counterfactual"]`, carried by `plofa_export`). Recording only,
no behaviour change. Measured on one fixture match: `_find_target` has a target
on only ~26 % of passes (`no_candidate` on ~40 %, `intent_not_a_pass` on ~35 %),
and where it exists it ranks 1st in the matrix's scores ~35-40 % of the time.
Note: the corpus (`surrogate_collect` / `DecisionRecord`) does not read event
metadata — the counterfactual lives in the exported feed, not the corpus rows.

Two things already measured that constrain the human track, so nobody re-derives
them:

* the receiver is named by the matrix on **1178** passes against **1** by the
  policy (`tests/test_policy_deference.py` header) — the player currently names
  0.06 % of receivers, which is the number the human track exists to move;
* with the deciders off, median pass 9.7 → 23.9 m and GK receptions −34 %
  (`DECIDER_BOUNDARY.md`) — a free-choosing net is not the target state. The
  target is the player choosing *among* the coach's options.

---

## Appendix A — file map (line anchors as of 2026-12-14)

| concern | file | anchor |
|---|---|---|
| the gate | `onball_vision.py` | `view_for_scene`, `enabled`, `clear_state` |
| chain gate + kwargs | `event_chain.py` | ~2061-2135 (seen set, facing, valve), ~2416 (`NeuralDecisionBrain.decide`) |
| brain router | `brain_integration.py` | `_maybe_situational` 428, `decide` 313 |
| situational pipeline | `situational_decision.py` | `decide` 245, `perceive` 329, plan 422-439, trace 466-474 |
| brain constants | `situational_brain.py` | 82-93 (`ROLE_D 19`, `STATE_D 24`, `PLAN_D 6`, `SITUATION_D`), `forward_logits` 308 |
| schema registry | `brain_schema.py` | 47 (`SENSOR_SCHEMAS`), 81 (`ARCH_BY_KIND`) |
| role menus | `role_features.py` | `V2_ROLE_D` |
| role tail | `situational_context.py` | `role_tail` 36, `plan_tail` 65 |
| token features | `situation_tokens.py` | 12-feature table |
| collector | `surrogate_collect.py` | `_snapshot_decide` 378, `_situational_blocks` 477, `_teacher_forced_plan` ~540, sequence grouping 2167, write 2272 |
| distill | `situational_distill.py` | `distill_situational` 203, plan loss 254-280, `distill_all` 427 |
| shot head | `shot_head.py` | fit 401, thresholds 101-147; tool `tools/ops/fit_shot_heads.py` |
| plan state | `player_state.py` | `TeamPlan` 127, `summary` 210 |
| phase vocabulary | `possession_phases.py` | `PossessionPhase` (4) |
| existing gate template | `tests/gate_token_source.py` | two-process arm runner |

## Appendix B — the environment

* Python: `D:\PLOFA\plofa\.venv\Scripts\python.exe`
* Always `$env:PYTHONIOENCODING='utf-8'`.
* PowerShell here has **no heredocs**; write a temp `.py` and run it.
* `Tee-Object` writes UTF-16 and buffers; prefer `> file` or read the shell's
  own output file.
* One full match in the probe harness ≈ 5-15 min wall; a 2-arm 7-seed gate is
  ~2-4 hours. Plan around it; do not run two gates on the same cores.
* `state.match_clock_s` is the only monotonic clock; `episode.elapsed` resets
  per possession.
* The on-ball meta fields are `seen`, `hidden`, `checked`, `check_side`,
  `facing_deg`, `fallback`, `fallback_target`, `passer_recalled`,
  `chosen_seen`.

## Appendix C — exact commands, in order

```powershell
cd D:\PLOFA\plofa
$env:PYTHONIOENCODING='utf-8'

# 0. baseline (vision ON, incumbent)
$env:PLOFA_ONBALL_VISION='1'
.\.venv\Scripts\python.exe -m tests.gate_token_source --arm scene

# 1. after the parity work: unit suites
.\.venv\Scripts\python.exe -m pytest -q tests/test_corpus_parity.py tests/test_one_scene.py `
  tests/test_onball_vision.py tests/test_situational_brain.py tests/test_brain_schema.py

# 2. collect (one process per chunk; resume by rerunning with the next seed)
.\.venv\Scripts\python.exe surrogate_collect.py --matches 4 --seed 700 `
  --policy neural --explore-situational --explore 0.12 `
  --situational-out brains_trainer/corpus_v9_a.sequences.json `
  --raw-out brains_trainer/corpus_v9_a.raw.json

# 3. surrogate (raw pairs already on disk)
.\.venv\Scripts\python.exe -c "from surrogate_collect import FitnessSurrogate, load_raw_corpus; d=load_raw_corpus('brains_trainer/corpus_v9_a.raw.json'); s=FitnessSurrogate().fit(d); s.save('brains_v9/surrogate_pos_v9_situational.json'); print(s.report())"

# 4. distill
.\.venv\Scripts\python.exe situational_distill.py `
  --corpus brains_trainer/corpus_v9_a.sequences.json `
  --surrogate brains_v9/surrogate_pos_v9_situational.json `
  --out brains_v9 --epochs 60 --seed 123

# 5. heads
.\.venv\Scripts\python.exe tools/ops/fit_shot_heads.py `
  --brains brains_v9 --out brains_v9/shot_heads --states 2000 --seed 4242

# 6. gates (each arm in its own process; never one interpreter)
$env:PLOFA_BRAIN_DIR='brains';    .\.venv\Scripts\python.exe -m tests.gate_token_source --arm scene
$env:PLOFA_BRAIN_DIR='brains_v9'; .\.venv\Scripts\python.exe -m tests.gate_token_source --arm scene
```

*(The exact CLI of `gate_token_source`/`real_match_gate` takes `--arm`; read the
header of each before running. `real_match_gate.py` is the defensive-brain gate
and may need a brain-kind argument; use `tests/gate_token_source.py` as the
copy-paste template for the situational A/B.)*

## Appendix D — how runs and roles actually work today

Written because "are runs generated by the engine or by the players" has a
precise answer, and guessing it leads to rebuilding something that already
exists (or to a mechanic that fights the engine).

### D.1 Runs are generated by the engine, per role

* `position_engine.striker_run_targets` (line 3750) — ST/CF only, returns
  `(blend, tx, ty, mode)` with mode `behind` / `hold` / `box`, applies Law-11
  offside, and keys its coin on `(team, striker, minute)` so it is reproducible.
* `position_engine.offball_run_targets` (line 3906) — every non-striker run:
  wide (including full-back advance), CM, and the CAM pocket roam.
* Steering weights: `STRIKER_RUN_BLEND = 0.30`, `OFFBALL_RUN_BLEND_WIDE = 0.30`,
  `OFFBALL_RUN_BLEND_MID = 0.28`, CAM pocket pull used as-is.
  `STRIKER_RUNS_LIVE` and `OFFBALL_RUNS_LIVE` are both `True`.
* `run_tracking.py` is a **logger**, not a generator: it classifies 10 Hz
  segments post hoc into advance / overlap / underlap / far_side / forward /
  support for analytics.
* **No player decides to make a run.** The engine moves him along a role
  target; the carrier sees only geometry (`entity_tokens`), never "he is making
  a run for me". So "runs are generated by the engine from role + ball
  geometry, not by player understanding" — and a teammate model would not
  create runs unless it also fed the run engines.

### D.2 Roles exist, are learned, and are not enforced

* Position → family (`ROLE_FAMILY`), per-family sensor menu (`MENU_NAMES`,
  `V2_ROLE_D`), intent vocabulary (`ROLE_INTENTS`, `ROLE_ONLY_INTENTS`), plus
  role behaviour engines wired into `event_chain`/`position_engine`
  (winger / fullback / midfielder / striker).
* The v8 argmax mixes (§1.2) prove the vocabulary is learned: CB never picks
  CROSS or SHOOT, LB picks CROSS 16 %, ST picks SHOOT 17 %.
* **But the live sampler is unmasked**: `situational_decision` calls
  `_sample_from_probs(probs, temperature)` over all 10 intents, and
  `situational_brain.py` imports `ROLE_INTENTS`/`ROLE_ONLY_INTENTS` (lines
  48-49) without ever using them. Role discipline in the shipped net comes from
  the corpus, not from a runtime guard. If a v9 brain ever puts mass on an
  impossible action, nothing stops it. Add the mask as part of Phase 1
  (§4.1b) if the audit shows any out-of-role argmax on held-out data.
