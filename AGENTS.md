## CARRIER VISION REALISM + ONE PERCEPT, TWO READERS (2027-01-01)

Two follow-ups to `attacking_authority.py` (now default ON):
close the remaining "cleaner than real vision" gaps in the carrier's
on-ball percept, and stop the neural brain and the player authority reading
two DIFFERENT worlds on the same touch.

### Recommendation: ONE percept, TWO readers (not merge, not delete)

Options considered:
* **Merge their reads** (authority averages brain scene + onball scene):
  rejected.  The brain's `perceive` re-applies the role FOV (130-200 deg),
  range, top-k and its own noise/memory; merging would let a pass target be
  chosen from a man the carrier's own cone/check did not include, and would
  add two noise draws to one decision.
* **Use one and delete the other**: rejected.  The neural brain owns the VERB
  (10-intent distribution trained on the v9 corpus); the authority owns the
  NOUN (perceived target / shot assessment).  Removing either breaks the
  established architecture (`AGENTS.md` "the brain owns the verb, the matrix
  owns the noun").
* **Chosen: one percept, two consumers.** `onball_vision.view_for_scene` is
  the single authoritative carrier world for a touch (body cone + shoulder
  check + near-field + range + memory + motion cues).  Both the brain and
  `attacking_authority` read that same world; the brain no longer runs a
  second `perception.perceive` gate.  Gated by `PLOFA_UNIFIED_PERCEPTION`
  (default **OFF**): the v9 weights were distilled on role-cone `perceive`
  scenes (`surrogate_collect._situational_blocks`), so feeding the narrower
  clear cone + check + near-field changes the brain's input distribution and
  needs its own paired gate before becoming default.  OFF is byte-identical.

Wiring: `PossessionChain.generate` builds `scene_hint = {teammates: seen,
defenders: known_opponents, position_engine: vision_pe}` and passes it to
`NeuralDecisionBrain.decide(..., scene_hint=...)` -> `_maybe_situational` ->
`SituationalDecisionBrain.decide(..., pre_scene=...)`.  When present (and not
legacy token source), `_adopt_pre_scene` builds the sense vector from those
lists and that perceived engine and `perceive` is skipped entirely; tokens and
situation blocks use the same `seen_*`/`feed_*`.

### `PLOFA_VISION_REALISM` (default ON; `=0` = legacy)

Closes three caveats in `onball_vision.view_for_scene`:
* **Seen opponents are read, not copied** - the same deterministic
  attribute/distance positional noise as teammates (`_reading_noise`), with a
  wider floor when the cue comes from near-field awareness out of the cone
  (`clarity 0.62` instead of `0.85`).
* **Near-field awareness is fuzzy** - peripheral presence gets clarity 0.72
  (teammates) / 0.62 (opponents) and a positional sigma floor even for an
  elite reader; you know someone is beside you, not his exact studs position.
* **Working-memory recall is velocity-predicted** - `_recall_point`
  extrapolates the last-seen velocity with an exponential turn decay
  (`tau = 0.90 + 0.75*acc`) and adds age/attribute-scaled reading noise, for
  teammates and opponents alike; memory cue confidence still decays by age.

### Motion cues + clarity in `attacking_authority.py`

`_motion_of` / `_clarity_of` read the perceived engine's `motion_cue` and
`clarity_for` (observer's own sighting history, never engine velocity):
* `build_attack_read`: runner lead (`vx_attack * t_arrival * confidence`) is
  added to effective progress for scoring; known opponents are projected over
  lane flight / arrival when scoring lane and openness; near-carrier distance
  is projected 0.25 s ahead; fuzzy memory (`clarity < 1`) pulls lane and
  openness toward neutral 0.5 rather than trusting a crisp read.
* `assess_shot(..., position_pe=...)`: closing defenders are projected over
  shot flight for the lane block; a moving keeper reduces `keeper_factor` by
  his lateral (y) motion; near pressure uses projected 0.25 s distance;
  metadata carries `motion_used`.

### Pins

`tests/test_vision_realism.py` (11 tests): both flags default OFF; OFF keeps a
seen opponent exact; ON reads him with noise; near-field teammate fuzzy even
for an elite reader; memory recall extrapolated vs frozen; runner motion lead
in attack read; fuzzy-memory lane discount raises a fully-blocked pass score;
moving keeper / closing defender in shot assessment; `_adopt_pre_scene`
returns the scene vector + lists and `scene_hint` reaches `_maybe_situational`; `SituationalDecisionBrain.decide` skips `perceive` entirely with a pre_scene and still runs it without one.
Combined with the existing suites: 120 passed (`test_vision_realism`,
`test_attacking_authority`, `test_onball_vision`, `test_shape_read`,
`test_defensive_authority`, `test_scanning`).

### What is NOT claimed

* `PLOFA_VISION_REALISM` / `PLOFA_UNIFIED_PERCEPTION` are ON by owner
  decision (2027-01-01); no match-level gain is claimed yet. `=0` restores legacy.
* The unified-mode change to brain input distribution is unmeasured until the
  paired gate runs.
* Off-ball perception (`perceive_offball_scene`) and physical resolution
  (contest/press/keeper geometry) keep their own paths by design; only the
  on-ball carrier world is unified.
* Motion is perceived from consecutive sightings (displacement over time), then
  noised by observer accuracy/distance/dt into a direction+rate cue (not true m/s);
  memory carries that perceived cue forward with decaying confidence.

## SHOT ORIGIN: THE 30% RANGE SETTLEMENT WAS OVERWRITING THE REAL FOOT (2026-12-21)

`AttackChain.generate()` computes the shot origin from the shooter's live
tracked position, then a hard-coded 30 % branch ("range settlement",
CALIBRATION 2026-09-17) OVERWRITES it with a synthetic point 20-28 m from goal
and FORCES `"shoot"` - so `_select_action_from_position`, the geometry gate
that decides whether a shot from there is allowed, never saw those shots.
That is how the shot table ended up with too many long shots, too few box
shots and low xG per shot while the origin looked state-bound.

`PLOFA_SHOT_ORIGIN_V2` (default OFF) suppresses the settlement whenever the
shooter has a live tracked position: the real origin (plus the 0.5-2.5 m
strike pocket) stands and the selector decides shoot / cross / pass as usual.
The settlement remains the fallback for an untracked shooter. OFF is
byte-identical (same draws, same forced shot).

Paired 2-seed gate (123/223, Oxton v Natrican, no souls, one process per
match, both teams per match):

| metric | OFF | ON |
|---|---:|---:|
| shots | 26.0 | **8.0** |
| inside-box share | 38.8 % | **54.8 %** |
| xG / shot | 0.100 | **0.131** |
| SOT share | 36.8 % | 27.0 % |
| xG | 2.61 | 1.05 |
| chances created | 14.0 | 7.0 |
| goals | 2.5 | 0.5 |

Verdict: **quality up, volume collapsed** - 4 shots per team against a 10.8
floor. Lever A alone is not shippable; it is the precondition for Lever B
(shot selection), which has to re-open volume from genuinely viable
positions. The flag stays OFF.

### What is NOT claimed

* That this improves matches today. Shots fall by 69 %, and only the
  inside-box and xG/shot columns move in the right direction.
* That the selector's distance propensity is right. It was calibrated while
  the settlement bypassed it ~30 % of the time; that is what Lever B must
  re-audit.

### Funnel probe (Lever B's first step, seed 123, ORIGIN_V2=1)

25 attack chances in the whole match, 12 shoot verdicts. By origin distance:
<=11 m 9 chances (9 shoot), 11-19 m 6 (3), 19-22 m 0, 22-26 m 2 (0),
26-30 m 1 (0), >30 m 7 (0). So the selector is not where volume dies - it
already refuses almost nothing it should take and takes nothing it should
refuse. There are simply only ~12.5 chances per team, and the mid/long-range
ones never convert. Raising a propensity beyond 19 m would add long shots,
not good ones; restoring volume needs more chances and more box entries
upstream (the penetration knot), which is a bigger lever than the selector.

### Files

`event_chain.py` (`_shot_origin_v2_on`, the settlement branch, the hoisted
`_tracked_shooter_origin`), `tests/test_shot_origin.py` (2 tests: default OFF,
and a 25-seed sweep where the legacy arm settles at 77-85 m while the ON arm
never leaves the tracked origin).

## POSSESSION SHAPE: THE SEQUENCE CAP IS NOT THE LIMIT - ATTRITION IS (2026-12-21)

Why only 40 % of shots have a chance-creating pass behind them (AGENTS.md,
shot accounting): possessions die early. Measured, then one lever fixed.

### What a possession actually does (one cold-process match, seed 31, read-only probe)

| | measured |
|---|---:|
| nominal sequence cap the engine asks for | mean **11.94** (8-16 by style) |
| possessions that reach the cap | **4 of 286** |
| passes per possession | **2.67** (1.95 completed) |
| possessions ending with the ball lost | **94.4 %** |
| possessions handing off to a shot | 4.5 % |

How 286 possessions ended: failed pass (`TURNOVER`) 121, **miscontrol 75**,
dispossessed 49, shot hand-off 13, dribble fail 7, offside 7, duels 10, cap 4.

The arithmetic that makes this a defect rather than taste: at the measured
84 % pass completion, a possession that could ONLY die on a failed pass would
last **~6.25 passes** (geometric mean). It lasts 2.67. More than half of all
possessions end on something that is not a failed pass. The stored corpus
agrees on the shape: 165.8 sequences per team-match, 8.6 % shot-ending, and
only **0.31 build-up attacks** per team-match.

### Two ceilings, and they are different problems

1. **Attrition** (the defect): miscontrol, dispossession, duels.
2. **The cap** (a design ceiling): `PossessionEngine.sequence_length` literally
   draws a per-possession maximum of 8-16 passes (13-28 tiki-taka, 1-4 route
   one). Even with perfect survival a BALANCED side can never have a 20-pass
   possession. Longest continuous pass run in the stored corpus: mean 11.3 per
   match, p90 16, max 28; runs of 10+ are 296 of 51,717 (0.57 %, ~2.2 per
   match); runs of 20+ are 8 in 135 matches.

### The lever: `PLOFA_CONTROL_V2` (ON by owner decision)

`PossessionEpisode.resolve_loose_ball` already exists and its docstring says
it resolves "saved, blocked, **miscontrolled**" balls by racing nearby players
on the shared 0.1 s clock. The miscontrol path never called it - it emitted
`MISCONTROL` and set `possession_lost`. With the flag ON a miscontrol becomes a
real loose-ball race: the attack may recover (`BALL_RECOVERY`, play continues)
or the defence may win it (turnover, as before). The miscontrol PROBABILITY is
untouched, so the A/B isolates exactly one thing.

Paired 4-seed gate (123/223/323/423, Oxton v Natrican, no souls, one process per
match, only the flag differing; both teams per match):

| metric | OFF | ON |
|---|---:|---:|
| passes | 769.0 | **1004.8** (per team 384.5 -> 502.4) |
| pass accuracy | 84.7 % | 87.4 % |
| shots | 19.75 | 25.5 (per team 9.9 -> 12.75) |
| shots on target | 5.5 | 10.5 |
| SOT share | 28.5 % | **39.6 %** |
| inside-box share | 45.6 % | 43.7 % |
| xG | 1.81 | **3.09** (per team 0.91 -> 1.54) |
| xG / shot | 0.090 | 0.119 |
| corners | 6.25 | 8.75 |
| chances created | 9.75 | **13.5** |
| big chances created | 1.75 | 2.75 |
| progressive passes | 36.25 | 52.25 |
| final-third passes | 59.25 | 62.75 |
| box passes | 32.0 | 30.25 |
| goals | 2.25 | 3.25 |

Pass counts rose on all four seeds (+28 to +30 %), and the one-match possession
probe moved 2.67 -> 3.39 passes per possession, miscontrol enders 75 -> 1,
possessions reaching the cap 4 -> 22.

**Owner decision 2026-12-21: ON by default.** Recorded caveats: pass accuracy
rose further above the 80.5-84.5 % band (a separate `PLOFA_PASS_DIFFICULTY_V2`
lever), inside-box share did not improve, and seed 423 produced an 8-goal 4-4
(35 shots, 18 SOT, 5.33 xG) - a blowout tail the OFF arm never showed. `=0`
restores the legacy turnover byte-for-byte.

### What is NOT claimed

* That the possession tail is fixed. The cap still truncates it; the next
  lever is making possession length a survival process with a style-scaled
  tail instead of a hard per-possession maximum.
* That pass accuracy is solved - it is now further from the band.
* That the 8-goal match is noise or signal - one seed, unexamined.

### Files

`event_chain.py` (`_control_v2_on`, `_loose_ball_recoverer`, the miscontrol
branch), `tests/test_control_v2.py` (4 tests).

## THROUGH BALLS, PHASE 0 OF THE CREATOR: THE VERB GETS ITS STEP, CREATION STILL DOES NOT MOVE (2026-12-21)

Question: can the creator's THROUGH_BALL intent become a real through ball,
and does that raise chances created? Built, measured at 4 seeds, answered
NO for creation. `PLOFA_CREATOR_THROUGH_V2` (default OFF) is the recorded
negative.

### The measured funnel before any change (seed 123, creator arm on)

29 THROUGH intents -> 28 ordinary PASS + 1 PROGRESSIVE_PASS, **0 through
balls**. The through-ball section is step 5 of the touch and the generic
pass branch is step 3, so the pass consumes the verb first. Whenever the
section DID run (on other intents' final steps) the lane opportunity was
positive: 21 calls, 0 zeros, mean 0.79. The geometry is not the blocker;
the ordering is.

### The lever

`PLOFA_CREATOR_THROUGH_V2`:
* a THROUGH intent in the through zone **defers the generic pass** for its
  step, so section 5 owns the action; if section 5 does not fire the step
  ends (no dribble fallback), so nothing else changes;
* the through ball's receiver must be **genuinely ahead of the ball**
  (`TB_MIN_AHEAD_M = 2 m`, mirror-invariant) and not the carrier himself.

### The A/B (4 seeds 123/223/323/423, creator wired in BOTH arms, one process per match, only the flag differing)

| mean per match | OFF | v2 (deferral) | v2 (+ honest target) |
|---|---:|---:|---:|
| through balls att / comp | 0.75 / 0.75 | **7.75 / 6.75** | 3.25 / 3.00 |
| chances created | **2.50** | 1.50 | 1.00 |
| xA | **0.2545** | 0.1605 | 0.0720 |

### Why the through ball creates nothing (probe, seed 123, deferral arm)

Of 28 through balls: most receivers were BEHIND or level with the passer
(e.g. 52 -> 34.9 m), one was played by the receiver to HIMSELF (this
section runs after a pass in the same step, so `last_player` had changed
but `vision_targets` had not), and only **1 of 28** was followed by a shot
within 8 events. The event was labelled THROUGH_BALL, not played as one.
The honest-target rule removes the fake ones - and creation falls further,
because an ordinary pass into the final third is a better chance-creator
in this engine than a through ball is.

### What is NOT claimed

* That the flag improves anything. It does not; keep it OFF.
* That the through-ball section is now correct. It is now honest about
  direction; the RECEIVER's shot decision after a through ball is still
  untouched, and that is where the creation dies (next lever: Phase 1B,
  shot selection).
* Per-seed results are noisy (the matches diverge), so only the paired
  means above are read.

### Files

`event_chain.py` (`_creator_through_v2_on`, `_through_v2_defers`,
`_through_target_ahead`, the deferral branch and the honest-target check),
`tests/test_danso_creator.py` (3 pins: default OFF, the deferral truth
table, the ahead rule including the mirror).

## SHOT ACCOUNTING, PHASE 0: ONE ATTEMPT IS ONE SHOT (2026-12-21)

Phase 0 of `docs/CHANCE_CREATION_REALISM_PLAN.md`. No gameplay changed: this
is the accounting and labelling layer the later shot/creation levers are
measured on.

### The defect

A shot is several timeline rows. `SHOT_ON_TARGET` (or `HIT_WOODWORK`) is
followed by `GOAL`; `FREEKICK_DIRECT` is a marker followed by a `SHOT_*`;
a penalty is one `PENALTY_*` plus an optional `SAVE`. Each consumer counted
them its own way:

* `exporter` counted the shot AND the goal - the GOAL branch added a second
  `shots_on_target`, a second `_add_xg()`, and direct `npxg`/`xg_*` adds.
* A missed penalty always charged 0.79 xG, counted a SOT and wrote shot-map
  outcome `"saved"`.
* `ChanceCreationLedger` counted the 68 `FREEKICK_DIRECT` markers as shots.
* `AttackChain`'s blocked/off-target branches omitted `situation`, so every
  fast-break miss read as open play.

### The canonical layer

`shot_accounting.py` (new, pure, read-only) returns one `ShotRecord` per real
attempt: a following same-player GOAL is the shot's outcome, a free-kick
marker pairs to its outcome (which inherits `DIRECT_FREEKICK`), a penalty is
one shot whose on-target flag comes from its physics point (never from a
following SAVE - the legacy chain emitted one after every miss). Unpaired
rows are REPORTED (`orphan_goal`, `orphan_freekick_marker`), never counted.
`summarize_by_player` assigns each shot to exactly one of SOT / off-target /
blocked / non-goal woodwork, so the bucket invariant is structural.

Two flags, both default OFF, both byte-identical when off (same events, same
random draws):

* `PLOFA_SHOT_ACCOUNTING_V2` - `ChanceCreationLedger` consumes canonical
  records; the exporter's GOAL/penalty branches stop double counting; the
  canonical per-player shot/xG/SOT/box/shot-map fields are overlaid LAST
  (after OptaAnalytics, the ledger, the Opta stats and the run taxonomies,
  immediately before `_finalise`); `_finalise` conversion divides by the
  canonical shot count; the team-summary "Total Shots" reads the canonical
  column.
* `PLOFA_SHOT_SITUATION_STAMP` - blocked/off-target rows carry their real
  `situation`; direct free-kick outcomes carry `DIRECT_FREEKICK`; penalty
  metadata gains `penalty_outcome` (scored / saved only when the keeper plan
  decided it / missed).

### Measured

Stored corpus, 135 feeds / 270 team-matches (`tools/diag/_diag_shot_accounting.py`,
read-only):

| metric (per team-match) | raw player rows | canonical |
|---|---:|---:|
| shots | 14.644 (4 parts) | **13.233** |
| shots on target | 5.959 | **4.567** |
| xG | 1.899 | **1.649** |
| SOT share | 40.69% | **34.51%** |
| inside-box share (16.5 m) | 67.27% | **55.70%** |
| conversion | - | **11.42%** |

Zero invariant failures across all 135 feeds; `ChanceCreationLedger` (V2) and
canonical shots agree on every feed (0 mismatches). Pairing: 381 goals attached
to their shot, 68 free-kick markers paired, 7 penalty misses off target (old
rows have no physics metadata, so none is promoted to "saved").

One cold-process match (Oxton v Natrican, seed 31), only the stamp flag
differing: identical timeline fingerprint `a521140bcdf7c64d`, identical score
2-3, identical 2,671 events; 7 of 22 shot rows relabelled (5 off-target +
2 blocked -> `fast_break`). The same result exported twice, OFF vs ON:
SOT 12 -> 9, xG 2.825 -> **2.165** (= canonical), woodwork 1 -> 0 (a woodwork
goal), inside box 15 -> 9, timeline byte-identical.

### What is NOT claimed

* Neither flag is ON by default. The exit evidence passes, but the defaults
  stay OFF until the combined arm is chosen - Phase 1 gates set them
  explicitly.
* Canonical SOT share (34.5%) and inside-box share (55.7%) are still outside
  the realism bands (StatsBomb 39.75% / 66.4%): that gap is real and is what
  Phase 1 (shot origin and selection) exists to close. Phase 0 only makes it
  measurable.
* Stored fast-break/goal splits from old feeds cannot be repaired - the labels
  were never written. Old feeds stay diagnostic for totals only.
* Two failures were confirmed PRE-EXISTING at HEAD 9a3842f in a clean
  worktree: `tests/test_export_timeline_clock.py::test_the_timeline_FLOWS`
  (identical 3 backward timestamps) and
  `tests/test_chance_truth.py::test_chance_origin_is_the_creators_position_not_an_offset_off_the_shot`.

### Files

`shot_accounting.py` (new), `chance_creation.py`, `exporter.py`,
`event_chain.py`, `tests/test_shot_accounting.py` (24 tests),
`tools/diag/_diag_shot_accounting.py`.

## BELIEF STATE: ACTOR MEMORY ARMED, CLOCK FIXED - AND WHAT IT MEASURED (2026-12-21)

Owner directive: wire what the player KNOWS, not just where his head points. A
per-player, time-stamped perception state used by the whole decision pipeline.

### What was already there

`perception._ActorRecall` stores per-observer, per-target last sightings
`(x, y, t, sigma)`, ages them and re-serves a man who left the cone at his
LAST-SEEN position with error `sigma + 0.75 * age_s`. It was OFF, and its clock
was `minute * 60` on the live path (the decision layer receives an integer
minute), so ages were 0 s or 60 s and the window had been inflated to 65 s to
match. Receiver selection (`AttackingMatrix._build_options`, both
`_pick_receiver` sites) was already fed `vision_pe` - `onball_vision`'s
perceived engine with its own 0.70-1.75 s working memory - so that half of the
pipeline was already belief-based and needed no change.

### What changed

* `perception.actor_memory_armed()` is ON by default; `PLOFA_ACTOR_MEMORY=0`
  disarms. `_ACTOR_MEMORY_WINDOW_S` 65 -> **5 s**: with real seconds, a man
  last seen 5 s ago has moved 4-10 m and the growing error already says so.
* The seconds clock is plumbed: `event_chain` passes
  `state.match_clock_s` into `NeuralDecisionBrain.decide`, through
  `_maybe_situational`, into `situational_decision.decide` and `perceive`'s
  new `now_s`. Without it the minute fallback keeps the old coarse behaviour
  rather than inventing precision.
* Recall only ever serves remembered coordinates (through `_PerceivedEngine`
  overrides), and the scene's perceived engine is what tokens, the 24-d state,
  role, memory and plan all read - no separate path.

### Measured (one match, seed 123, probe counters)

`ACTOR_MEMORY_PROBE`: **4503 sightings recorded, 43 recalled**, 7465 refused
as stale, in the shipped pre-gated feed. Before the predictive model it was 3
recalled (fixed 5 s window, frozen last-seen position). Two defects had to be
fixed before any recall happened at all:

* **Memory was keyed on the perceived-engine wrapper**, which `onball_vision`
  rebuilds on every touch, so the store was garbage-collected between
  decisions (0 recalls measured). It is now keyed on the unwrapped real
  `PositionEngine` (`_memory_key`).
* **A sighting served from memory refreshed that memory** (the timestamp would
  never age). `_served_from_memory` skips recording those.

The belief is now PREDICTIVE, not frozen: a recall is
`last_seen + v * tau * (1 - exp(-age/tau))` (`tau = 1.5 s`, velocity from the
tracked state at the sighting), so a runner is remembered where he was going
and the extrapolation decays because a footballer turns. Residual error grows
`0.30 m/s` when the velocity was known (vs the old `0.75` random walk), and the
memory horizon is per-observer: `5 + 6 * mean(vision, anticipation)/100`
seconds, so a sharp reader keeps the map longer than a poor one.

Effect, seed 123, n=1: score 1-1 -> 1-0, shots 32 -> 20, xG 0.07/1.77 ->
0.18/1.52, clearances 23 -> 15. Memory now demonstrably matters; whether the
football is better is NOT measured.

3-seed paired gate (seeds 123/223/323, only `PLOFA_ACTOR_MEMORY` differing,
learning held off): home GD -1.67 -> **-1.00** (2 better / 1 worse), shots
25.0 -> 20.7, xG 1.36 -> 1.35, PRESS 371 -> 310 (all 3 seeds lower), possession
-1.1. n=3: no quality gate is passed; the owner has decided realism comes
first and the layer stays ON.

`PLOFA_BELIEF_FEED` hands `perceive` the FULL squad so it is the one vision
gate. Owner decision 2026-12-21: **ON by default** (`=0` restores the
pre-gated feed). It is a watched experiment, not a validated gain: on seed 123
it moved the score 1-1 -> 1-4 while the memory recalls themselves flipped no
decision, and unifying the two cones (onball clear 74% vs actor FOV) remains
the retrain question `AGENTS.md` already flagged.

`PLOFA_PERCEIVED_STATES` is also **ON by owner decision** (`=0` disarms): the
perceived-engine proxy now exposes the spatial-state store, so the WING
marker/velocity role slots receive real values instead of constant zeros.
Their weights were never trained on non-zero inputs (8 of 19 slots were zero
in the corpus), so this changes behaviour with untrained weights - measured
cost is owed, and the owner chose realism over it.

### 8. Opponents and time ordering (2026-12-21)

* **Opponents are believed, not hidden** (`onball_vision.view_for_scene` takes
  `opponents`): the block stays in every list -- lane clearance must still
  face it -- but the positions served through the perceived engine are seen
  now or remembered at the last-seen spot for the working-memory window.
  Meta records `opp_seen` / `opp_memory`. A pass into a blind-side block is
  now possible; the physical resolution still uses true positions, so it is
  still intercepted. That is the point: the DECISION can be wrong.
* **Time-ordered belief** (`ball_vision`, `PLOFA_SCAN_COMMIT_DELAY` ON; `=0`
  restores immediate use): a scan sweep takes `scan_duration` (~0.35 s), so
  its finding is held in `pending_found` / `pending_facing` and only becomes
  usable once the sweep has completed. A decision at the instant the sweep
  starts cannot already know what it found. Same for the head heading it
  publishes to the carrier-facing seam.
* Same match, same config: recalls 62 (was 28 before these two changes),
  10,338 stale refused. Score 1-2, shots 33, xG 0.49/4.47, 13 saves, one own
  goal. n=1: no quality claim; the keeper's xG-faced jumped and that is worth
  watching, not celebrating.

Pins: `tests/test_onball_vision.py::test_opponent_position_is_a_belief_not_truth`,
`tests/test_scanning.py::test_scan_finding_is_usable_only_after_the_sweep_completes`,
`...::test_scan_commit_delay_can_be_disabled`.

### Steps 3-4 status

* Step 3 (all decision inputs from the belief view): the situational decision's
  tokens, 24-d state, role, memory and plan all read `scene["position_engine"]`
  (the perceived engine with memory overrides) - verified in
  `situational_decision.decide`. Receiver selection was already belief-based
  (`vision_pe`) at both `_pick_receiver` sites and in
  `AttackingMatrix._build_options`. Opponent positions are now believed too
  (section 8); what still reads true coordinates is PHYSICAL proximity
  (contest distance, press engagement, keeper positioning), where a player
  in contact genuinely knows who is on him.
* Step 4 (timing): the carrier's cone at reception is his held heading from
  before the ball arrived (`PLOFA_CARRIER_FACING`, clamp arm, ON by owner
  decision) and actor memory uses the continuous `match_clock_s`. Scan
  duration/cadence already live in `ball_vision`.

### What is NOT claimed

* That arming actor memory changes matches. It does not measurably, and that
  is the finding, not a hidden success.
* That the decision pipeline has no true-position leaks. Opponents are
  deliberately ungated in `onball_vision` (lane clearance must see the block),
  and physical distances (contest, press engagement, GK positioning) still
  read true coordinates.
* That the 5 s window is optimal. It is a documented working-memory horizon.

The next honest lever is a predictive belief (recall = last seen + expected
motion, so error grows slower than the current 0.75 m/s), or gate unification
with its own gate. Both are larger than this slice.

### Files

`perception.py` (`actor_memory_armed`, window, `now_s`, probe counters),
`situational_decision.py`, `brain_integration.py`, `event_chain.py` (clock
plumbing), `tests/test_actor_memory.py` (6 tests incl. the seconds-clock test),
`tools/diag/_diag_def_vision_probe.py` (probe counters).

## THE CREATOR IDENTITY: THE BRAIN FINDS TEAM-MATES, THE ENGINE CONSUMES THE VERB (2026-12-21)

Ask: train a CAM the way a real creator is trained. Zachery Worth got the
Neymar recipe, so a creator gets the KDB/Bruno one - start with Danso Potwemi
(CAM, Natrican, CREATIVE_ORACLE soul), because he and Duane Rokariĉ were
expected to top the creation charts and do not.

### What the stored season actually says

Every CAM line in `plofa_output/` aggregated (16-22 matches each): the best
CAM is Jovan Codi with 31 chances created, then Rokariĉ 21, Lingĺ 20,
Parkinson 17, Aăntrope 16 - **Danso 12 (xa 0.48)**. Danso's DNA is already
maxed by his soul (vision 99, short passing 99, through balls 99, decisions
99) and Jovan Codi's is ordinary (vision 87.3, through 84.7, finishing 75.5),
so the difference is not the character sheet. Two things are:

* **team volume** - Jovan plays for Lige-8 (17.1 shots/match), Danso for
  Natrican (**9.1**, second-lowest). A chance created is a pass a team-mate
  then shoots; a CAM on a 9-shot team is capped by his team.
* **the policy** - the shared CAM brain SHOOTS on 47.3 % of its steps
  (measured on the v9 corpus; the v9 teacher itself is 37.6 %). There is no
  creator policy in the shared set at all: every CAM plays a striker's mix.
  `THROUGH_BALL`, in the AM vocabulary, is sampled 0 % of the time.

### The brain (`danso_the_chosen.py`)

AM family only, 57-d v6_situational, fixed v9 teacher at CAM + creator bias
(THROUGH +0.20, PROGRESSIVE +0.15, CARRY +0.12, SWITCH +0.08, SHOOT -0.30,
RECYCLE -0.08, PROTECT -0.05), 180 epochs, seed 123. Held-out AM agreement
**0.683**, mix **PROGRESSIVE 55.7 / THROUGH 24.0 / SHOOT 13.1 / CARRY 4.4 /
SWITCH 1.6** - the through ball, 0 % in the shared brain, becomes his second
choice. Wired by exact name in `auto_run_match.py` and `run_match.py` next to
Percy and Zachery; DNA is deliberately untouched (the soul already lifted it).

AM+CM was tried first and REJECTED: the CM corpus (2,298 steps, 51 %
progressive teacher) swamped the 932 AM steps - at half bias the held-out AM
mix was PROGRESSIVE 82 % / SHOOT 18 %, agreement 0.536, versus AM-only's five
intents and 0.699.

### The paired A/B - progression moves, creation does not

4 seeds (123/223/323/423), one process per match, Oxton v Natrican with
production souls, `tools/diag/_gate_danso_creator.py`. Means per match:

| metric | off | on |
|---|---|---|
| chances created | 1.00 | **1.00** |
| xA | 0.052 | 0.047 |
| progressive passes | 3.5 | **7.5** |
| passes final third | 5.75 | **7.5** |
| passes into box | 1.75 | **2.25** |
| shots | 2.5 | 2.75 |
| through balls attempted | 0.25 | 0 |
| turnovers | 14.5 | **9.0** |
| THROUGH intents / match | 0 | **27.5** |
| SHOOT intents / match | 25 | 4 |
| RECYCLE intents / match | 16.75 | 1 |

The identity does exactly what it was trained to do at the decision level,
and it roughly halves turnovers while doubling progression - but chances
created are flat at n=4. This is a direction, not a gate.

### Why the through ball never materialises (structural, measured)

The THROUGH_BALL section (step 5 of the touch) sits **after** the generic
pass branch, and a completed pass does not end the touch - the pass branch
already emitted the ball. In the seed-123 creator match: 16 THROUGH intents
-> 15 ordinary PASS + 1 SWITCH, 0 through balls; 13 of those passes were
received at x > 50 (the through zone), so the zone is not the blocker. The
through-ball section was entered 16 times in that match, with a receiver
every time and a mean lane opportunity of 0.76 - but every entry came from a
**final-step decision of another intent** (for a THROUGH intent the attempt
is 1.0 whenever a lane exists, so a single entry would have emitted an
event). `PLOFA_TB_ANY_STEP` is ON, but "any step" only helps a touch that
does not pass. The brain owns the verb; the pass branch consumes it first.

Next lever if creation is to move: let a THROUGH intent defer the generic
pass branch for its step (a gated ordering change, then the same 4-seed
table), or raise team shot volume - the two halves the current result
cannot separate.

### What is NOT claimed

* That the creator identity improves creation. It does not, measured at
  n=4; it improves progression and ball security.
* That the through-ball ordering is safe to change. It is a finding, not a
  fix.
* That Danso's team context explains the whole chart gap - it is one of two
  measured factors.

### Files

`danso_the_chosen.py`, `brains/danso_v9.json`,
`brains_v9/_danso_v9_report.json`, `tools/diag/_gate_danso_creator.py`,
`tests/test_danso_creator.py` (7 tests), `auto_run_match.py`,
`run_match.py`, `brain_schema.py` (`bptt_situational_creator`).

## LINE-BREAK DELIVERY: THE BALL NOW GOES OVER THE LINE (2026-12-20)

The first lever after six shape/valuation arms that acts on the BALL rather
than on standing positions. `attacking_matrix` rule 7b (`LINE_BREAK`, default
ON, `PLOFA_LINE_BREAK=0` restores the old path): once rules 1-7 have declined
the ball, a final-third receiver (ax >= 70) at least 15 m ahead of the carrier,
with real separation (`freedom >= 0.30`) and a clean DELIVERY lane
(`_delivery_lane >= 0.55`, i.e. no defender within 5 m to charge the kick
down) is played to. Selection is delivery quality x forwardness x freedom.

Why it works where the earlier arms did not: rule 8 measures every candidate on
the GROUND lane, and one defender standing on the segment zeroes it, so the
recycle rule could never see a runner who must be reached by a lofted ball.
The calibration match (seed 123) sized it before it was written: 193 of 1,155
decisions had a final-third receiver, 75 with a >= 15 m lead (35 of them the
striker), and in every one the short game had no accepted forward option.

`event_chain` treats it as a deliberate delivery: the wide-combination short
game may not swallow it (`_is_line_break` guard) and it is forced to a lofted
ball (`long_intent = True`) so the aerial race resolves it instead of a
defender standing on the ground segment intercepting it.

One-match wiring check (not a gate; seed 123, Hartwell/Oxton, `--full`
equivalent, one process):

| arm | score | ST receptions | ST median receive x | line-break passes |
|---|---|---|---|---|
| LINE_BREAK=0, PIN=0 | 0-3 | 91 | 51.4 | 0 |
| LINE_BREAK=1, PIN=1 | 2-2 | 134 | 50.7 | 67 (25 to ST) |

Honest reading: the rule fires (67 of 1,155 decisions, 5.8 %) and gets the ball
to the striker 47 % more often, but the MEDIAN receive x did not move in that
match (51.4 -> 50.7) - most ST receptions are still other passes, so depth of
reception is NOT demonstrated at n=1. What is demonstrated is that the rule is
live, bounded and not spam. Pinned by
`tests/test_attacking_matrix.py::test_line_break_delivery_over_a_blocked_ground_lane`
(fires over a blocked ground lane; flag off restores the old choice).

`PLOFA_STRIKER_PIN` is now ON by owner decision (2026-12-20) so there is a
striker on the last line for the delivery to find; the pin's own 7-seed gate
below still stands as its measured cost (goals 3.86 -> 2.0), and
`PLOFA_STRIKER_PIN=0` reverts it.

### The link drop is bounded by the ball's reach (same day)

`striker_behavior.hold_up_target` returned `ball_x - 6` unconditionally, so the
striker was steered to the halfway line all match and became the team's main
passing hub - the user's observation on a stored match: Lige-8 ST Lee Jordan
103 passes (208 touches), median pass origin x 55.8, 51 backward vs 8 forward,
60 of them a two-man bounce with one midfielder. That is role logic, not the
neural brain learning anything: `should_hold_up` fires with
`hold_up_instinct * 0.6` whenever the ball is outside the final third, and the
drop target ignores whether the ball is reachable.

Fix (`HOLD_UP_TIGHT`, ON; `PLOFA_HOLD_UP_TIGHT=0` restores): `hold_up_target`
takes the striker's x and only checks toward the ball when it is within
`HOLD_UP_LINK_M = 18 m`; otherwise he keeps his current depth and never
retreats. Probed on the same teams (Lige-8 v Natrican, seed 123, no season
state or stats written, only the flag differing): Lee Jordan 60 -> **26**
passes (match high -> out of the top list), top passer becomes the CM (59),
score 5-6 -> 4-2. 5 pins in `tests/test_hold_up.py`.

## THE STRIKER PIN: THE STRIKER HELD THE LINE, THE BALL DID NOT FOLLOW (2026-12-20)

Sixth and last shape/valuation attempt at the ST-CB receive spread (target
>= 25 m; base 2.1 m). `PLOFA_STRIKER_PIN` (gate verdict: OFF; now ON by owner
decision, see above) floors the striker's
in-possession target at the second-last opponent minus 1 m, after the
hold-up/drop-to-link steer (`hold_up_target = ball_x - 6`) and before the
constraints, with a run-speed floor (`STRIKER_PIN_SPEED_FLOOR = 0.72`) so he
actually arrives. Out of possession untouched; y untouched; 12 pins in
`tests/test_striker_pin.py`.

The target-only version did nothing (binding 37 % of ST ticks, but receive x
51.0 -> 51.1) because the role jog (~1.8 m/s) covers ~20 m in a possession.
With the speed floor the body obeys: in-possession median x **81.6 m**, 53 %
of ticks within 3 m of the line, binding 70 %. The BALL still does not:

| 7 seeds, `--full`, one process/match | pin0 | pin1 |
|---|---|---|
| ST receive x | 51.0 | 51.7 |
| ST-CB receive spread | 2.1 | **2.7** (target >= 25) |
| CB / LB receive x | 48.9 / 52.6 | 49.0 / **37.3** |
| goals per match (both) | 3.86 | **2.0** |
| shots / xG | 23.9 / 2.77 | 22.9 / 2.58 |
| paired GD | - | 5 up / 2 down, net +3 |

In the same pinned match, 85 % of the striker's completed receptions end below
x = 70 (median 53.2): the team does not pass to a man 30 m from the carrier.
The lever also costs the short build-up (LB receive x -15.3 m, CB standing x
-5.4 m) and takes goals below the band, so **keep OFF**. Recorded:
`docs/STRIKER_PIN_2026-12-20.md`, gate `brains_v9/_gate_striker_pin_speed`.

Conclusion after six arms (ladder additive, ladder base-target, three lines
v1/v2, striker pin, forward delivery lane): the ST-CB receive spread is a
DELIVERY / progression problem. Standing shape moves standing positions and
can move goals conceded, but the ball keeps being distributed among the men
near it; any next attempt must act on the far forward ball (or on progression)
and be gated on the same receive-x table.

## LEADING GAME-STATE SUBS FELL THROUGH INTO THE LEVEL BRANCH (2026-12-20)

Question: why did Pearls substitute Perćy Luka at 55' while leading 2-1 vs
Club Chovers (`reason: game_state`)? The substitution branch chain in
`squad_manager.SubstitutionController.process_minute` was:

    if goal_diff < 0: ...
    elif goal_diff > 0 and minute >= SUB_PROTECT_LEAD_MINUTE: ...
    else:  # LEVEL ON THE SCORE

A leading team before `SUB_PROTECT_LEAD_MINUTE` (60') failed the `elif` on the
MINUTE term and fell into the LEVEL branch, so the explicit "no protective
change before 60'" gate was bypassed. The level branch picked the most drained
non-GK (`_pick_most_drained`) - at 55' that was Luka (63.2% at exit, after a
goal and 32 passes) - and `_pick_fresh_sub` brought on Ashton Bee.

Measured over all 131 stored `plofa_output` matches (891 substitution rows):

| leading game_state subs | count |
|---|---|
| before 60' (bug path) | **47** |
| at/after 60' | 10 (57 leading total) |

Pearls' 46', 55' and 56' game_state changes were all leading-before-60, spending
all three windows by 56'. Fix: `lead_gate_open = (goal_diff <= 0 or minute >=
SUB_PROTECT_LEAD_MINUTE)` moved into the outer condition and the branch is now
`elif goal_diff > 0` (no minute clause), so `else` is truly level.
`tests/test_sub_quality.py::TestProtectLeadGate` pins: leading 55' refused even
when the upgrade trigger is true, leading 60' still acts, level 55' still acts.
`tests/test_sub_quality.py`: 81 passed.

## DEFENDERS AND KEEPERS NOW READ THE GAME WITH THEIR OWN EYES (2026-12-18)

The on-ball seam got honest eyes first (`ball_vision`, `onball_vision`). The
defensive side still had an omniscient shortcut: `ThreatEngine.danger_at(team)`
knows the TRUE ball x/y, so a 67-rated centre-back and a 90-rated one read the
same number, and the threat engine effectively chose when they panicked and
hacked the ball away. `defensive_vision.py` replaces that with a per-player
read.

### 1. The read (`defensive_vision.perceive_defensive_threat`)

* **Own eyes** via the existing `ball_vision.perceive_ball` stack: role FOV
  cone, scan cadence, head turn toward the LAST-KNOWN ball, peripheral
  glimpse, fatigue. The defender's own team direction is passed
  (`position_engine.team_attacks_right`), so facing and threat mirror for both
  ends.
* **Own football brain**: `read_rating(player)` = 65% defending group
  (tackling/marking/interceptions/blocking/clearances), 27% mental reading
  (anticipation/decisions/positioning/composure/concentration/geometric
  awareness/vision), 8% aerial dominance. Keepers: 65% keeper group
  (positioning/sweeping/reflexes/handling/communication/diving/aerial) + 35%
  mental. This rating sets the read error (`dna_sigma`), the panic multiplier
  and the calibration of uncertain danger, so 90/80/67-rated men genuinely
  read differently.
* **Contact knowledge**: a ball within 2 m of the defender is known exactly
  (the same guard `_facing_angle` uses). Without it a man clearing a ball
  behind his shoulder was modelled blind and under-reacted in his own box.
* Graceful degradation to the true ball whenever geometry/DNA is missing.

`PLOFA_DEF_VISION=0` restores the byte-identical legacy engine (verified: seed
123 reproduces the old timeline exactly, clearance counts and metadata alike).

### 2. Where it is wired (`match_engine.py`)

`_perceived_danger` feeds the contest, direct-clearance, deep-recovery and
second-ball sites. The defender's believed danger now drives

* the action weights (`_def_action_choice`), and the action-brain sensors'
  ball coordinates are the PERCEIVED ones;
* the panic multiplier the clearance outcome formulas already consumed.

The ATTEMPT is deliberately not belief-gated (owner's split, 2026-12-18):
`_attempt_danger` keys the deep-recovery and second-ball attempt
probabilities to the MATERIAL situation, because an attacking side creating a
real chance must really force a response. The belief still chooses WHICH act
and how well it is executed. `PLOFA_DEF_MATERIAL_ATTEMPT=0` restores the pure
own-eyes attempt arm for A/B work. A calm read also withdraws the hardcoded
`"clearance"` fallback. Each clearance carries `def_read_rating`,
`def_read_quality`, `def_seen`, `def_certainty`, `def_perceived_x/y`,
`def_danger`, `def_panic_mult`.

### 3. Mental clearance zones and throw-ins (`event_chain.py`)

`clearance_target(player, own_goal_x, danger, ball_y)` turns the read into a
chosen zone: high danger -> the nearest touchline (a throw-in relieves the box
and there is no second ball in Zone 14); low danger -> upfield, steered into
the channels for a counter. `_clearance_destination` consumes it for the
landing point and metadata (`zone_target`, `touchline_y`, `touchline_prob`,
`read_rating`), and a hurried clearance under real pressure can slice
straight into touch.

### 4. Keeper

`_gk_danger_level` now takes the keeper's own read (eyes + keeper DNA) when a
match clock is available; `GoalkeeperEngine._get_gk_positioning` was written
for the right-hand goal only and is now mirrored for the left one
(`evaluate_save(..., attacks_right=...)`, gated so the legacy call is
unchanged). `_is_shot_savable` was already orientation-free.

### 5. Individual press decision (`PLOFA_PRESS_READ`, default ON)

`defensive_vision.press_readiness(player)` turns DNA into a 0-1 press
propensity: work rate and aggression (the will), anticipation / decisions /
concentration (the timing), stamina and acceleration (the legs), high-press
tendency (the habit). It is wired at the two places where the team used to roll
ONE coin for eleven:

* `match_engine._offball_move_player` - the chase burst probability is the
  role prior x team commitment x the individual's readiness (the evolved
  off-ball brain still wins when it is wired);
* `event_chain` possession press - `_individual_press` gives each defender his
  own propensity from his real distance to the carrier, his readiness, how
  DANGEROUS the carrier actually is (`threat_engine.assess` against the
  defending team's own goal), his RESPONSIBILITY (the nearest man leads; a
  second man contains at 0.40 unless the carrier is dangerous, then 0.65) and
  a goal-side bonus (pressing from behind the play is a foul risk). The
  team's zone and press-intensity commitment still scale everyone, and the
  presser is drawn by those weights rather than a role table. The team owns
  the VOLUME; the weights only choose WHO commits.

  Measured ledger for this lever: the first readiness-only version raised
  presses 350 -> 402 over 7 seeds with tackles +5.7 and throw-ins +2.3, but no
  outcome gain. Adding danger/responsibility to the volume as well then cut
  presses 357 -> 319 and worsened home GD -1.80 -> -3.20 (5 seeds, 4/5 worse),
  so the weights were normalized back to a WHO-only role: over 3 seeds the
  press count is now level (363 -> 366) with tackles won +4.3, interceptions
  -7.3, clearances -3.0, throw-ins -1.3 and home GD -0.33 (2 better / 1 worse).
  No outcome gain is demonstrated at n=3; the volume defect is fixed.

### 6. Keeper shot read (`PLOFA_GK_READ`, default ON)

`_gk_read_skill(gk)` = anticipation 35%, keeper positioning 25%, composure
20%, concentration 20%. It replaces the keeper's fixed 0.65 m commitment error
in `_gk_shot_motion` with `0.30 + 1.25 * (1 - skill)` (elite ~0.4 m, weak ~0.8
m), and in `evaluate_save` the save multiplier is computed on the shot target
the keeper READ, with error `0.25 + 1.10 * (1 - skill)`, instead of the true
target. The same read error is passed into `resolve_shot` (optional
`read_error_y`, default 0.0) for open-play and direct free kicks, so the
keeper's in-flight shading toward the shot is a read, not the true target.
`_is_shot_savable` itself is unchanged.

### 7. Penalty keeper plan (`PLOFA_GK_PENALTY_PLAN`, default ON)

`_penalty_chain` used to be one flat roll: `0.60 + 0.30 * penalty_taking -
0.05 * gk_reflexes`, with the aim point computed as metadata only. Now the
keeper forms a belief and commits:

* **Prior** over goal thirds (low-y / centre / high-y) from what he can see
  before the kick: the taker's preferred foot (a right-footer opens the ball to
  one side more often), his penalty technique, and his composure (a nervous
  taker goes down the middle more).
* **Read noise** `sigma = 1.70 * (1 - _gk_read_skill)`: an elite keeper trusts
  the prior, a weak one guesses. The belief is the argmax of the noisy prior,
  and his confidence is its softmax share.
* **Commitment + reach**: his `_moving_player` dive envelope (reach, dive
  speed, reaction time) is compared with the REAL aim point from
  `aim_penalty_placement` and the flight time. A correct side inside reach is
  a strong save; the wrong side is a goal; staying central covers a central
  kick. A great taker still beats a correct read (`* (1 - 0.30 q)`), and a
  slow dive against a fast penalty loses 45%.
* Every penalty on this path stamps `keeper_plan` (`taker_side`,
  `keeper_belief`, `keeper_confidence`, `keeper_read_skill`,
  `reach_margin_m`, `dive_time_s`, `flight_s`, `save_prob`).

Calibration: 2000 penalties with a real squad at `random.seed(1234)` convert
**80.9%** (legacy flat roll ~77.5%, real football ~75-80%). The keeper's belief
is correct on ~48% of kicks. Gate off -> the legacy roll, byte-identical.

Identity: with `PLOFA_DEF_VISION=0 PLOFA_PRESS_READ=0 PLOFA_GK_READ=0
PLOFA_GK_PENALTY_PLAN=0`, seed 123 reproduces the baseline timeline exactly
(0-3, 29 shots, THROW_IN 2, CLEARANCE 19).

Paired 7-seed A/B (`tools/diag/_gate_press_gk.py`, one process per match,
`PLOFA_DEF_VISION=1` held in every arm, arms base / press / gk):

| metric | base | press | gk |
|---|---|---|---|
| PRESS | 350.1 | **402.3** (6/7 up) | 348.9 |
| TACKLE_WON | 15.1 | **20.9** (6/7 up) | 15.7 |
| CLEARANCE | 17.0 | **20.6** (6/7 up) | 16.6 |
| THROW_IN | 4.7 | **7.0** (6/7 up) | 4.6 |
| xG (both) | 1.49 | 1.72 (5/7 up) | 1.59 |
| SAVE | 7.43 | 7.86 | 8.86 (2 up, 5 level) |
| goals | 2.71 | 3.00 (3 up / 2 down) | 2.29 (1 up / 1 down / 5 level) |
| home GD | -2.14 | -1.57 (3 up / 3 down) | -2.00 |

Honest read: the press arm is a real structural change - engagement volume,
tackles, clearances and throw-ins all rise on 6 of 7 seeds - but there is no
outcome gain (goals and goal difference split). The keeper arm is nearly inert
at match level: 5 of 7 seeds are unchanged on every outcome, saves move on 2,
and the average keeper's read error (~0.6 m) is close to the fixed 0.65 m it
replaced, so its DNA spread is a unit-level fact, not a demonstrated match
gain. `PRESS_SUCCESS` is never emitted by the engine (always 0), so press
QUALITY is still unmeasured; tackles won is the proxy.



### Measured A/B - defensive read (3 seeds, one process per match, `tools/diag/_diag_def_vision_probe.py`)

| seed | arm | score | shots | xG | THROW_IN | CLEARANCE | touchline |
|---|---|---|---|---|---|---|---|
| 123 | off | 0-3 | 29 | 0.52/0.88 | 2 | 19 | 2 |
| 123 | **on** | 0-2 | 14 | 0.11/0.46 | **4** | 14 | **4** |
| 223 | off | 0-3 | 34 | 0.32/2.58 | 1 | 21 | 2 |
| 223 | **on** | 0-1 | 26 | 0.12/1.49 | **5** | 20 | **5** |
| 323 | off | 2-4 | 33 | 0.0/2.52 | 5 | 18 | 5 |
| 323 | **on** | 1-5 | 33 | 0.08/1.64 | **6** | 20 | **8** |

With the material-attempt split, clearance volume is restored (54 vs 58 in
aggregate) and throw-ins rise on ALL THREE seeds: 15 vs 8, touchline
clearances 17 vs 9. Shots fell 96 -> 73 and goals rose 12 -> 15 over the three
matches. n=3: these are directions, not a gate.

### What is NOT claimed

* **Throw-in volume is not solved.** Clearances alone cap out around 10-20 a
  match; real matches have ~40+, most of them from passes, tackles and
  deflections running out of play, paths this engine does not model. The
  mental target now doubles the touchline SHARE of clearances
  (9/58 = 15.5% -> 17/54 = 31.5%, throw-ins 8 -> 15 over 3 seeds); it does not
  make throw-in counts realistic.
* The 3-seed shot/goal changes are not a validated defensive improvement.
* The keeper mirror is a correctness fix with unit coverage, not a
  match-level gain.
* Brain-loaded tests (`tests/test_football_brain.py::test_def_action_choice_heuristic_fallback`)
  and three `test_preservation_properties` cases fail on this working tree
  with the gate OFF too - pre-existing, unrelated to this work.

### Files

`defensive_vision.py` (new), `match_engine.py` (`_def_vision_read`,
`_perceived_danger`, the four sites, `def_read_meta`), `event_chain.py`
(`DefensiveChain.generate`, `_clearance_destination`, `_gk_danger_level`,
`_pick_gk_distribution`, `GoalkeeperEngine._get_gk_positioning`,
`evaluate_save`, cross clearance own-goal orientation),
`tests/test_defensive_vision.py` (16 tests), `tools/diag/_diag_def_vision_probe.py`.

## v9 BRAINS PROMOTED (2026-12-17) - A USER-DIRECTED OVERRIDE, NOT A GATE PASS

The v9b set (39-match corpus, fixed teacher, 180 epochs, 57-d situational) is now
the production `brains/` position set, by the owner's explicit decision. The
§6.3 real-match gate had REFUSED it; this section records the refusal, the
override and what it does and does not buy. Do not read this as "v9 passed".

### The gate it did not pass (12 seeds, `--full`, one process per match)

| metric (both teams/match) | incumbent v8 | challenger v9b | verdict |
|---|---|---|---|
| goals | 3.25 | **2.25** | FAIL - 0.05 under the 2.3 floor |
| shots | 23.2 | 22.2 | PASS (22-32) |
| xG | 2.50 | **2.93** | PASS (in band, >= incumbent) |
| conversion | 14.2 % | 10.4 % | challenger in band; incumbent above |
| pass completion | 85.4 % | 84.8 % | PASS (84-90) |
| empty-sight | 7.29 % | 7.68 % | PASS (<= 8) |
| goals conceded (12) | 36 | **20** | PASS (<= incumbent) |
| paired GD | - | 8 better / 2 worse / 2 level, net +6 | FAIL - "none worse" |
| record (same squads) | 0W-1D-11L | 2W-1D-9L | better |

Wiring PASSED in every run (men 5.2-5.4 of 4.5-6.0, zero-token 3-4 % <= 8,
blind receiver 0). Spread ratios (shots 1.11, xG 0.87, conversion 0.32, goals
0.18) are all < 1.5 - the challenger is tighter than the incumbent, not wilder.

### Why the owner promoted anyway

The two failures are narrow: 0.05 goals under a floor sourced from stored
feeds (3.28) and a 2.0-goal vision probe, and two seeds worse in a stochastic
game. Everything aggregate points the other way - more wins, more goals for,
far fewer against, higher xG, realistic conversion - and the incumbent itself
sits ABOVE the conversion band at 14.2 %. The gate's job was to prevent a
silent upgrade; the owner knows the evidence and chose the watched experiment.
Rollback is one line.

### What is NOT claimed

* Not that v9 is better than v8. The goal column says otherwise and only a
  season tells.
* No shot heads were promoted (`brains_v9/shot_heads/_report.json`: 0 of 11
  written) - the brain's SHOOT verb is vetoed by geometry in both arms.
* 8 of the 19 WING role features (slots 9,10,13-18) are inert both in the
  corpus and live under default perception, because
  `perception._PerceivedEngine` exposes no `.states`; do not credit them.

### Rollback

    git checkout HEAD~1 -- brains/            # or the commit before the promotion
    PLOFA_BRAIN_DIR=brains_v8_backup_2026-12-17 .venv/Scripts/python.exe ...

No fixture or season file was regenerated for this promotion.

## CONTINUOUS LEARNING: THE HABIT LAYER (2026-12-15)

Ask: humans learn in training AND while they play; a player who learns faster
should be visible as one; and what he learned in one system should still be
his in the next one. The shared brains are the SYSTEM's football, distilled
and frozen. This layer is the INDIVIDUAL's: a bounded per-player adapter on
top of the frozen brain, so two players in the same brain family can diverge.

### Three timescales, deliberately separate

| timescale | mechanism | what changes | cadence |
|---|---|---|---|
| training (offline) | corpus + `situational_distill.py` | the shared brain: the system's football | retrain cycle (v9, v10) |
| in-match (online) | `player_learning.py` | the player's own preference `theta_p` | every decision, from its outcome |
| between matches | consolidate + persist | the career record | end of each matchday |

The seam (`situational_decision.py`, after the shot head, before the softmax):

    logits' = logits + gain * (theta_p @ phi(state))

`theta_p` is (10 intents x 13 features), zero at birth. `phi` is an intercept
plus 12 slots of the 24-d sensor state (`FEATURE_SLOTS`: final third, own
half, under pressure, nearest defender, space ahead, crossing zone, near goal,
central lane, best forward openness, score diff, minute, fatigue). It never
contains the opponent, the club or the formation — that is why the habit
travels.

### The update (REINFORCE with a baseline)

    A     = clip((r - baseline) / adv_scale, -1, +1)
    grad  = (e_chosen - probs) outer phi
    theta += eta * A * gain * grad
    theta *= decay            # 0.999 per update (forgetting)
    ||theta|| <= max_norm     # 2.0 (trust region)

`r` is `threat_reward.threat_return` of the action event the decision caused,
scaled by `stakes_pair` (gain/loss split). `adv_scale` is a running mean of
|r| (the same idea as the surrogate's per-position scale), so an update is O(1)
whether the role's rewards are 0.01 or 0.9.

### Learning speed is a trait, deterministic from DNA

`learning_rate_for(dna) = 0.01 * age_factor * mental_factor`:
age 1.0 at <=21, 0.5 at 33, floor 0.25 at 45+; mental factor 0.4..1.6 from
mean(decisions, anticipation, concentration) around the population 60.
Measured on a `TEMPLATE_ATT` squad at base 0.01: CAM 0.0116 (21y, attention
63.7) … ST 0.0053 (33y, 54.3), a **2.21x** spread; attention separates players
of the same age (CDM 32y/65.7 -> 0.0064 vs GK 32y/62.5 -> 0.0062).
No RNG, no regeneration: a player always has the same learning speed.
The base eta was **0.03 until 2026-12-15**, when the saturation probe showed
that setting finished 90% of a player's adapter by decision 225 (match 4-7) and
then sat on the trust region. See "eta is a career, not a match" below.

### Eta is calibrated for a career, not a match (`_diag_learning_saturation.py`)

Production learner, 1200 decisions = a regular starter's on-ball touches in a
season, 3 seeds, decay ON:

| eta | decay | \|theta\| @1200 | % of trust region | 90% of final at | half-life |
|---|---|---|---|---|---|
| 0.03 | 0.999 (old) | 1.982 | 99% | **225 decisions** | 693 |
| 0.02 | 0.995 | 1.434 | 72% | 375 | 138 |
| **0.01** | **0.998 (new)** | 1.574 | 79% | **825** | 346 |
| 0.01 | 0.995 | 0.809 | 40% | 550 | 138 |

The old point was a one-time rewrite; a "career" of learning was a fiction and
any A/B there measured the projection. The new point is still growing at
decision 825, keeps 20% of the trust region in reserve, and lets an unreinforced
habit survive ~350 decisions (8-10 matches). `PLOFA_LEARNING_ETA_SCALE`
multiplies every eta without changing the trait's shape (0 = identity arm).

### Consolidation — measured, and mostly demoted (2026-12-15)

A match is a day. The day's decisions sit in a bounded buffer
(`RECENT_CAPACITY = 96`); between matches `consolidate_all()` rehearses the
decisive ones (`|advantage| >= 0.5`) at half rate, one pass, then DROPS the
buffer. Rehearsal and the live update share `PlayerLearner._apply`, **including
per-transition forgetting** — charging decay once per pass let a rehearsed night
escape the forgetting a live night pays (a real bug, found by probe, now pinned).

`_diag_consolidation.py`, 600 v9 states, 300 decisions, 5 seeds, production eta:

| arm | greedy E[r] |
|---|---|
| A no rehearsal | 0.319 |
| B decisive rehearsal (shipped) | 0.339 |
| C same eta budget, fresh experience | 0.353 |
| D same count, random draw | 0.330 |

Rehearsal is worth **96% of fresh experience** at equal eta budget (0/5 seeds
for B; replay's gradient is stale by construction, so this is correct). The
decisive-selection rule adds **+0.010, 3/5 seeds** — small, free, kept, not
credited. "A lesson settles overnight" is NOT supported beyond that; the
mechanism survives because it is the only way to learn between matches.

Two probe traps, now guarded: at the old eta every rehearsing arm read 0.452
because all sat on the trust region (measuring the projection), and the first
"equal budget" control gave C twice the learning rate. Both are documented in
the probe.

### Identity: an armed layer that cannot learn changes NOTHING (measured 2026-12-16)

`_diag_learning_identity.py` runs one seed four times: OFF, OFF again, armed
with eta 0, armed with production eta. **One process per arm** — and that
turned out to matter.

Measured, seed 777:

| arm | events | fingerprint | staged / learned |
|---|---|---|---|
| OFF | 2,284 | `d3fa75bce4874470` | 0 / 0 |
| OFF-REPEAT | 2,284 | `d3fa75bce4874470` | 0 / 0 |
| ARMED-ETA0 | 2,284 | `d3fa75bce4874470` | **639 / 639** |
| ARMED | 2,175 | `af0e50c409fea160` | 649 / 649 |

**PASS on both controls**: two disarmed runs are identical, and the armed
zero-eta layer — which really does stage and "learn" 639 decisions — produces
the same 2,284 events, byte for byte. Production eta diverges at event 770,
which is the layer doing its job. Every A/B against `PLOFA_PLAYER_LEARNING=0`
now measures learning, not the RNG stream.

Two things had to be fixed to see this, and both are the lesson:

1. **The fingerprint was blind.** It read `MatchEvent.primary_player` (the
   attribute is `player`, so every event compared an empty string) and omitted
   `second`, the one field `make_event` draws from the shared RNG — the canary
   for a shifted stream.
2. **The harness was not the instrument.** The first version ran all four arms
   in ONE process and even OFF-vs-OFF-REPEAT diverged at event 33 of 2,284. That
   is a warm-process defect, not the layer — and it invalidated the earlier
   claim that "the float64 logit copy caused the divergence at event 33": the
   same event is where two cold/warm runs of the ENGINE part company. The zero
   bias early return (return the original array, not a float64 copy) is still
   correct on its own terms; it was never proven to be the cause.

**Rule:** a second match in one process is not reproducible today;
`tests/test_determinism.py` records that in-process replay WAS byte-identical on
2026-10-04, so something added since then broke it. Any A/B — brains, layers,
knobs — must run **one process per match**. `tools/diag/_diag_determinism.py`
bisects it (cold processes vs one warm process).

### Persistence and transfer

`SeasonState.learning` (name-keyed, like the cognition store) carries
`theta`, the trait, the baseline and the context mean. Both runners hydrate
at kickoff, rehearse + harvest at full time: `auto_run_match.py` and
`season_manager.LeagueRunner.run_matchday`. A name that reappears under a new
club MOVES its learner instead of duplicating it — the habit belongs to the
man, not the badge.

### Measured so far

Bandit probe (`tools/diag/_diag_learning_curve.py`): 600 real state vectors
from the v9 corpus, a hand-built true preference, Gaussian noise 0.05, 3 seeds.

| eta | w0-100 | w900-1000 | final greedy E[r] | steps to 80% of best |
|---|---|---|---|---|
| 0.000 | 0.213 | 0.204 | 0.226 | never (flat) |
| 0.005 | 0.226 | 0.282 | 0.401 | >1500 |
| 0.015 | 0.226 | 0.383 | 0.520 | 906 |
| 0.030 | 0.228 | 0.381 | 0.520 | 491 |
| 0.060 | 0.246 | 0.391 | 0.519 | 135 |
| 0.120 | 0.282 | 0.389 | 0.515 | 107 |

Saturation at the trust-region ceiling (~0.52) for every eta >= 0.015; larger
eta only arrives sooner. **That ceiling is an artifact of `decay = 1.0`** in the
curve probe (forgetting switched off); production decay makes the ceiling a
balance, not a wall — see the saturation table above. This is a CONTROLLED
task, not a match: it proves the update and the trait behave, it does not prove
a better footballer.

Match-level numbers are owed (the probes below). The one thing to check first
is that `|theta|` does not reach the trust region inside a single match — if
it does, `eta` is a one-game rewrite rather than a career, and the trait is
cosmetic.

### Probes

* `tools/diag/_diag_learning_match.py` — one armed match: staging counters
  (staged/learned/expired/mismatched), per-player `n`, `|theta|`, `eta`, the
  rehearsed count and the top habits.
* `tools/diag/_diag_learning_identity.py` — same seed four times (OFF, OFF
  again, armed eta 0, armed production); the first two must match the armed-eta0
  arm event-for-event, and OFF-vs-OFF proves the harness is seeded. This is the
  probe that found the float64 logit copy.
* `tools/diag/_diag_learning_saturation.py` — `|theta|(t)` and E[r](t) for
  1200 decisions at several eta/decay pairs; reports when learning stops.
  Separate mode (`--decays`) prints the eta x decay grid.
* `tools/diag/_diag_consolidation.py` — four arms (none / decisive / equal eta
  budget / random selection) on the controlled task.
* `tools/diag/_diag_learning_speed.py` — N persisted fixtures: each player's
  `|theta|` curve and `corr(eta, |theta|)` (who learns faster).
* `tools/diag/_diag_learning_transfer.py` — system A (ATT) then system B (CAM)
  twice, fresh vs carried: per-player intent TV distance and whether the
  A-favoured intent is chosen more often with the habit.
* `PLOFA_LEARNING_TRACE=1` records every staged decision (team, player,
  intent, minute, probabilities) for A/B work; off by default.

### What is NOT claimed

* No real-match gate yet (7 seeds, armed vs off, on the standing gates).
* Consolidation is unit-measured, not match-measured.
* Transfer has a probe, not a result.
* The credit horizon is ONE action. A habit that only pays off two passes
  later is under-credited; n-step returns are the next mechanism, not a knob.
* Learning is only wired into the situational path (Percy/Zachery custom
  brains do not learn yet).

### Files

`player_learning.py` (the layer), `situational_decision.py` (bias + stage),
`match_engine.py` (`_player_learning_tap`, `reset_pending`),
`season_manager.py` (`SeasonState.learning`, runner boundary),
`auto_run_match.py` (matchday boundary), `tests/test_player_learning.py`
(36 tests), `docs/CONTINUOUS_LEARNING_2026-12-15.md` (the full design).

**ON by default since 2026-12-19** (owner decision): the learner is created,
hydrated, updated, rehearsed and persisted. `PLOFA_PLAYER_LEARNING=0` disarms
it; the no-op guard is `armed()` in `player_learning.py`, and the seam, the
match runner and the season runner all read the same variable. `brains/` is never touched.

## ON-BALL VISION: THE RECEIVER WAS OMNISCIENT (2026-12-11)

Symptom: even after the verticality fix the midfield maps still contained
passes no footballer could have chosen -- balls to a man behind the carrier,
long diagonals across his own body, and a switch to the far flank on a touch
where he never looked up. The value function was not the remaining problem.
The selector could SEE the whole squad.

### The true bug is architectural: perception existed, but not for the carrier

Two separate perception paths were already live:

- `perceive_offball_actors` -- called from `offball_brain_wiring.py:164`.
  Off-ball movement only.
- `perceive_ball` -- called only on the press/chase path,
  `match_engine.py:3945`. Defenders chasing the ball only.

The consequence is measurable: `ball_vision`'s held-heading store was
populated by the chasing path, so it held almost nothing for an attacking
receiver, and `_build_options` was handed `players` -- the complete squad --
with no visibility filter at all. `target_authority` says the matrix chose
~99% of ordinary midfield receivers. So every pass map in the app was drawn
by an eye that sees through the back of its own head. That is the bug; the
weights were only how it expressed itself.

### The blind-pass audit (117 stored feeds, 32,047 midfield passes)

Measured against a goal-facing cone before writing any code: 64.5% of
midfield passes left the cone, 57.5% went to a man behind the carrier, and
the median off-cone pass was 12.1m against 9.6m in-cone. Those passes were
not "ambitious"; they were unlooked-at. This is the number the vision gate
has to move.

### The three layers, in the order they were built

1. **Body shape** (`event_chain.py`). At a touch the carrier's body points at
   the man who just played the ball (he tracked it in with his eyes), or
   along his carry. `ball_vision.facing_for` is only a fallback for a ball won
   in a chase, because that is the only path that ever fed the held heading.
   The clear-vision cone is deliberately NARROWER than the actor FOV: 74% of
   it (CM ~111 deg, CDM ~115, CAM ~100). Peripheral vision notices a shape;
   it does not pick a receiver out at 25m.
2. **Scan permission** (`onball_vision.py`). If the incoming ball was in
   flight >=0.55s and nobody is on him, the carrier checks one shoulder. The
   check is a HEAD turn toward the pitch: the checked wedge is centred 45 deg
   off the attacking direction and uses 95% of the actor FOV, and it is unioned
   with the body cone (the ball he just received and the men behind him). So
   he sees behind plus ONE forward flank; the unchecked forward flank is blind
   until the next touch. Sides alternate by touch parity, with a 1.1s cadence.
   No RNG. A pressed player gets no check and plays the way he faces.
3. **Diagnostics.** Every pass carries `onball_vision`: `seen`, `hidden`,
   `forward_hidden`, `facing_deg` (relative to the attacking direction),
   `checked`, `check_side`, `turn_deg`, `fov_deg`, `range_m`, and
   `chosen_seen` -- the end-to-end proof that the man actually picked was on
   the seen list. A phase reset whose target is in the blind wedge is dropped
   rather than force-played. Defenders are NOT gated (lane clearance must
   still see the block); the keeper is visible within 35m (communication and
   the safety valve, not discovery).

### Two corrections the measurements forced

- **The first gate hid the short game.** A 55-degree checked wedge made the
  NEAR team-mates invisible while a far man on the checked side stayed
  visible, so the matrix played 20m balls to the far side: CDM median 15-19m,
  completion 65-77%, and the CM played 56 balls to the keeper in one match. Fix:
  near-field awareness (9m, rising to 15m with perception power) -- you do not
  need to stare at a man 6m away -- and the checked wedge widened to the
  whole checked side.
- **The check was aimed at the touchline, not the pitch.** Pivoting
  `body + 84..122 deg` put the CENTRE of the checked wedge on the flank and
  left the striker straight ahead in the blind quadrant. That is the one
  direction a footballer is never blind in, and it showed: CAM forward share
  55/64 -> 48/48, CM 32 -> 18 in one match. Re-anchoring the checked wedge to
  the attacking direction (see layer 2) restored CM to 30-35% and CAM to
  40-50%.

### The scan budget is real, not a bug (instrumented, seed 500)

597 mid+CB on-ball decisions. Flight time at the receiver: unknown 40.7%
(the first touch of a possession; treated as inspectable), <0.35s 22.6%,
0.35-0.55s 15.9%, >=0.55s 20.8%. Under pressure 41.2%. Of the 67% of touches
without a check, 246 were pressured, 143 came from a pass too short to look
up from, and only 11 were blocked by the 1.1s cadence. Checked share by role:
CB 31%, CDM 29%, CM 39%, CAM 31%. A midfielder who scans on a third of his
touches is not under-modelled -- two thirds of receptions are pressed or
first-time.

### A/B: 3 seeds x 2 arms, in-process Hartwell City v Thornfield

No exporter, no season writes, `run_match.py` fixture path. `PLOFA_ONBALL_VISION=0`
is the identity arm. Paired means:

| role | arm | passes | mean | median | comp | fwd | back | >=25m |
|---|---|---|---|---|---|---|---|---|
| CDM | off | 91 | 12.6m | 10.2m | 89% | 51% | 37% | 14% |
| CDM | **on** | 95 | **11.0m** | **7.8m** | 86% | 48% | 38% | 12% |
| CM  | off | 146 | 12.9m | 10.2m | 88% | 31% | 61% | 12% |
| CM  | **on** | 154 | 12.5m | 10.0m | **90%** | **33%** | **57%** | 12% |
| CAM | off | 112 | 11.5m | 8.5m | 84% | 60% | 33% | 10% |
| CAM | **on** | **134** | **10.4m** | **7.5m** | **85%** | **45%** | **44%** | 10% |

Per-seed forward share / median (CDM, CM, CAM):
off 500 50%/11.6, 33%/10.8, 55%/9.1 - 501 54%/9.7, 32%/10.3, 64%/8.4 -
502 49%/9.4, 28%/9.6, 60%/7.9.
on 500 50%/6.5, 33%/10.0, 46%/7.1 - 501 43%/8.1, 30%/9.8, 40%/7.3 -
502 51%/8.7, 35%/10.1, 50%/8.0.

The CB guard holds (mean 12.6m, 9.2% >=25m on seed 500). Switches stay in the
34-57/match band.

**Selector closure, measured (seed 500, `audit3`, 2026-12-12).** After adding
the passer-recall, naming the valve target, removing the raw-`players` keeper
distribution fallback and un-freezing the phase engine when the keeper is
hidden, `chosen_seen` is **False on 0.0% of stamped passes**:

| role | blind passes | valve passes | passer recalls |
|---|---|---|---|
| CDM | 0/108 | 3 | 3 |
| CM | 0/151 | 21 | 6 |
| CAM | 0/120 | 1 | 8 |

The valve is now a *named* exception (`fallback: "nearest"` +
`fallback_target`), never an unnamed bypass. The remaining live issue is that
**13.7% of CM touches see no outfield team-mate at all** and need the valve:
that is a near-field / check-cadence tuning problem in the vision model, not a
selector choosing an unseen man.

### Football reading, and the side-effect that matters

The deep midfielder now plays the short build-up game (CDM median 10.2 ->
7.8m, completion 89 -> 86%) and the CAM gets 20% more of the ball because
possession circulates instead of being launched. The CAM's forward share falls
from 60% to 45%. That is the intended loss: an omniscient selector could
always find the forward option; a real 10 receiving back-to-goal with a
defender on him lays it off, and the forward ball comes on the touch where he
checked or received side-on. 45/44 is what a real 10 looks like; 60/33 was the
eye in the back of the head.

**Scoring moves toward real football.** The three off-arm matches produced
18 goals (6.0/match) from 99 shots; the three on-arm matches produced 6
(2.0/match) from 71. (Stored feeds average 3.28 goals, 2.66 xG, 28.8 shots;
real football is ~2.7 goals and ~26 shots.) Conversion falls from 18% to 8%,
i.e. the omniscient selector was not just choosing prettier arrows, it was
manufacturing high-value chances. n=3, so this is a direction, not a gate: a
shot/xG volume run is still owed before this is called shipped.

### What this does NOT fix, measured

- **Vertical shape.** Pass origins are not pinned (CM x-span 103m, x-sd 20m),
  so the "fan from one clump" look was not a positioning artifact. What is
  real: midfield touches are compressed into the middle third (CAM 76-94% of
  touches, final third 4-24%). A 10 who lives on the halfway line will still
  draw a deep-playmaker map. That is a positioning/phase problem, not vision.
- **CAM's clean-but-lower-valued forward options** (17%, see the section
  below). Rule 1's all-far `far_val` shot veto is fixed under
  `MID_VERTICALITY` (it now consults only a forward `best_far_fwd`).
- **Empty-sight touches.** ~14% of CM on-ball touches (seed 500) see no
  outfield team-mate and use the named nearest-man valve. The carrier can
  always find *someone*, but the football is a safety lay-off rather than a
  chosen progression; widening the near-field band or allowing a reduced
  shoulder check under pressure is the next tuning decision.
- **The neural brain still has its own eyes.** `NeuralDecisionBrain` is fed
  `vision_targets`, but `situational_decision -> perception.perceive()` then
  applies its own fixed forward cone (`PLOFA_CARRIER_FACING=0`). That double
  filter is conservative but not unified; unifying it needs the retraining
  corpus, not a wiring change.
- **Set pieces are still absent from these maps** (0 in the probe), as before.

### Files

- `onball_vision.py` (new): `view_for`, `clear_state`, `enabled`; constants
  `CLEAR_FOV_SCALE`, `CHECK_FOV_SCALE`, `CHECK_FLANK_RAD`,
  `NEAR_AWARENESS_*`, `GK_AWARE_M`, `CHECK_MIN_FLIGHT_S`, `CHECK_MIN_GAP_S`,
  `RANGE_*`.
- `event_chain.py`: `_carrier_facing`/`_arrival_flight`, the gate before
  phase/matrix selection, `vision_targets` through every receiver selector
  (matrix, both wide-combo sites, `_pick_receiver`, policy fallback, soul
  ATTACKING_PROPHET, GK distribution, through balls), the phase-target
  visibility veto, the passer-recall, the named nearest-man valve
  (`fallback`/`fallback_target`), the `gk_anchor` that keeps the phase engine
  alive when the keeper is outside `GK_AWARE_M`, and the `onball_vision` stamp
  (+`chosen_seen`).
- `onball_vision.py`: on failure the gate degrades to the nearest few men
  inside the near-field band (`fallback: "error"`), never to the whole squad.
- `ball_vision.py`: `set_held_facing` (available; not used by the gate
  because the held heading is only fed by the chase path).
- `tests/test_onball_vision.py` (new): 10 tests - identity when off, clear
  cone only on a short pass, near-field awareness, the back-to-goal check
  seeing the striker, pressure forbidding the check, keeper range, range
  scaling, shoulder alternation, body cone retention, asymmetric flank.
- Default is now `PLOFA_ONBALL_VISION=1` (2026-12-12). Set it to `0` to get the
  byte-identical legacy engine for A/B work.

## MIDFIELD PASS MAPS: THE SHORT-BALL / TELEPORT MAP BUG (2026-12-11)

Symptom: attacking-midfield pass maps do not look like football. They show a
dense clump of 4-7m arrows around one 15m box plus a handful of 40-70m lines
that look like teleports. Measured on the app feeds (`Jensen Alder` CDM, 53
arrows: mean 9.9m, median 6.5m, 29 under 8m, 3 over 25m, 0 set pieces), and on
the season census below. The renderer was cleared first: `passMap()` in
`components/event_pitch.js` draws exactly the coordinates it is given, so the
bug is in the DATA.

### The root cause, in three measured layers

1. **The value function was inverted on 2026-10-25.** `strategic_value()` is
   `lane x (w_progress*progress + w_freedom*freedom + w_depth*depth)`. The
   anti-striker-ball-magnet rebalance set 0.05 / 0.72 / 0.04 - an 8:1 ratio of
   "is the receiver unmarked" over "does the ball go forward". In a possession
   side the unmarked man is almost always BEHIND the ball (the CB/CDM the
   opponent is happy to leave free), so the highest-valued pass on most
   midfield touches was a short ball backward.

2. **Rules 2/4/5 tested `progress` and then selected by value.** The cascade
   computed `close_prog` / a far-lane test to decide the SITUATION was
   forward, then passed to `max(value)` - the unmarked man behind the ball.
   Measured over the season's 32k mid passes: 819 passes of 60m+, of which 335
   were BACKWARD to a centre-back, stamped `counter_through_ball` /
   `clean_build_up` / `progressive_pass`. This is the 40-70m teleport line.

3. **Rule 8 (RECYCLE) is close-before-far and it is the default.** It returns
   `best_close if best_close is not None else best_far`, so a far option can
   never win on value. In a live 3-match decision audit (1,582 mid touches) a
   clean far option existed on 82-90% of touches yet a sub-15m ball was chosen
   on 57-72% of them, and rule 8 was the decision on 57-75% of touches.

Layer 2 also explains why the final third looked empty in the 2026-12-08
clearance work: the ball could not be played INTO the front line, only back.

### The fix (`attacking_matrix.py`, `PLOFA_MID_VERTICALITY=0` restores 2026-12-10)

- Weights 0.05 / 0.72 / 0.04 -> **0.16 / 0.60 / 0.08**. Progression is still
  the smaller term (the false-nine funnel stays fixed) but a clean 20m ball now
  competes with a 6m square one. `strategic_value()` reads `MATRIX_WEIGHTS`
  directly, so the two can no longer drift apart.
- Rules 2/4/5 select from the option set that satisfies their own trigger
  (`best_far_fwd` / `best_close_fwd`, `progress >= 0.62` = ~3.6m forward) and
  gate on THAT option's lane and value, instead of on the max over all far
  options.
- Rule 8 gets a bounded forward override: a clean (lane >= 0.55) far option
  that is 0.12 more progressive and worth >= 85% of the best close ball wins.
  Tunable: `PLOFA_FWD_LANE` / `PLOFA_FWD_PROGRESS` / `PLOFA_FWD_MARGIN`.
- Regression test **P8b** (`tests/test_attacking_matrix.py`) pins the bug
  class: a rule stamped forward must return a receiver AHEAD of the carrier.
  It fails on 860c6ec (returned a teammate at x=40 for a carrier at x=60,
  reason `counter_through_ball`).

### A/B (Hartwell City v Thornfield, same seed, one match per arm, no export,
no season state)

| arm | seed | CDM fwd/mean | CM fwd/mean | CAM fwd/mean | goals |
|-----|------|--------------|-------------|--------------|-------|
| pre-fix  | 500 | 36% / 12.5m | 31% / 11.4m | 30% / 9.0m | 0-1 |
| vertical | 500 | **50% / 11.9m** | 33% / 13.0m | **55% / 11.4m** | 5-2 |
| pre-fix  | 501 | 42% / 12.6m | 22% / 13.1m | 25% / 11.9m | 1-1 |
| vertical | 501 | **54% / 12.9m** | 32% / 13.8m | **64% / 12.8m** | 4-0 |

Medians moved with it (seed 500: CDM 8.4->11.6m, CAM 5.7->9.1m). Completion
86-91% vs 89-94% pre-fix (expected: more forward balls into contact). Team
switches 44-54/match in both arms. The CB 12.7m / 14% guard from the CB-switch
work holds (13.7-13.9m, 13-16% >=25m).

### The remaining backward share is GEOMETRY, not selection (measured)

Same instrumented match, wrapping `_build_options` and joining the option set
to every pass by (carrier, x, y):

| pos | non-fwd passes | a forward option existed | a CLEAN one (lane>=0.55) |
|-----|----------------|--------------------------|--------------------------|
| CDM | 46 | 48% | 11% |
| CM  | 101 | 38% | 7% |
| CAM | 54 | 57% | 24% |

62% of CM's backward balls had NO forward receiver at all; only 7% had a clean
one. The chosen non-forward option's mean value is 0.53 (CM), i.e. the
low-value "nothing on" recycle, not the old 0.72 unmarked-CB ball. So CM's
32% forward share is the opponent's block, not a bug: do not "fix" it by
forcing the ball through lane 0. What is left worth attacking is the CAM's
17% clean-but-lower-valued forward options (and rule 1's shot veto, which
still consults the ALL-far `far_val`, so an unmarked CB 70m behind can
suppress a good shot).

### Scoreline side-effect: NOT yet gated

The two tuned matches totalled 7 and 4 goals. The incumbent season feeds
average 3.28 goals, 2.66 xG, 28.8 shots, with 41% of matches at 4+ goals and
9% at 6+, so both results sit inside the existing distribution - but n=2. A
shot/xG volume gate (3 seeds x 2 arms) is the next step before this is
considered shipped for the app. No fixture or season file was regenerated:
`Natrican v Rodice` and every stored feed are untouched, and the A/B runs use
`run_match.py`'s Hartwell/Thornfield path with the exporter off.

### Files

- `attacking_matrix.py`: `MID_VERTICALITY` block (weights + `strategic_value`
  reading the dict), `FORWARD_RULE_MIN_PROGRESS`, `_fwd_far`/`_fwd_close`
  selection in rules 2/4/5, `FORWARD_OVERRIDE_*` + rule 8 override.
- `tests/test_attacking_matrix.py`: P8b.
- `event_chain.py` checkpoint 33 (structure-chosen far receiver resolved as a
  lofted ball / switch) came from the CB-switch work and is what turns the new
  far options into a real flighted pass instead of a ground ball.

## CLEARANCE VOLUME: CONCENTRATION SOLVED, VOLUME NOT (2026-12-07)

Question: can a player reach Chris Richards' 18 clearances in a game? Three
levers were requested, in this order: concentrate the pick, add a second-ball
site, and occupy the box before the cross. All three are implemented and
env-gated; only the first one does what it was asked to do.

### The paired gate (3 seeds x 5 arms, `tests/duel_audit.build_match`)

6 team-matches per arm. `PLOFA_CLEAR_CONC` / `PLOFA_SECOND_BALL` /
`PLOFA_BOX_OCCUPY` / `PLOFA_CROSS_OPTION`.

| arm | clear/team | top man | top share | CB/FB/CDM/other | crosses | corners | shots | goals |
|---|---|---|---|---|---|---|---|---|
| base | 8.83 | 4.00 | 38.8% | 39.6/28.3/20.8/11.3 | 0.3 | 6.0 | 21.7 | 1-8 |
| conc | 7.50 | 3.67 | 43.5% | 64.4/8.9/11.1/15.6 | 1.7 | 2.7 | 19.7 | 3-5 |
| ball | 7.50 | 4.00 | 54.2% | 57.8/13.3/11.1/17.8 | 0.3 | 6.0 | 30.3 | 4-14 |
| box  | 7.50 | 3.33 | 60.0% | 42.2/28.9/8.9/20.0 | 0.7 | 7.3 | 31.3 | 2-8 |
| ship | 9.50 | 5.00 | 51.0% | **71.9/10.5/7.0/10.5** | **2.7** | 5.7 | 25.3 | 1-8 |

**Concentration works, and on the right men.** Top share 38.8% -> 51.0% and
the clearance mix moves from 39.6% CB to 71.9% CB. That is the Richards
mechanism: one zonal centre-back takes half the team's clearances instead of
a fifth. `ship` is the shipped default.

**7-match paired regression (base vs ship, seeds 123/223/.../723).** The
3-seed sample above was too small to claim "no outcome regression"; this is
the owed check. Same wiring (`tests/duel_audit.build_match`), two arms:

| arm | clear/team | top man | top share | CB/FB/CDM/other | crosses | corners | shots | xG/match | goals |
|---|---|---|---|---|---|---|---|---|---|
| base | 8.29 | 3.86 | 40.4% | 42.2/31.0/8.6/18.1 | 0.9 | 4.3 | 20.6 | 1.43 | 5-18 |
| ship | 8.79 | 5.00 | 61.3% | **71.5/15.4/4.9/8.1** | 1.1 | 6.4 | 24.7 | 1.52 | **5-17** |

Goals FOR are identical (5) and goals against fall by one (18 -> 17), so the
stack carries no attacking cost over seven seeds. Shots (+20%) and corners
(+49%) rise because box occupation puts bodies in the box; 24.7 shots/match
is closer to real football than the base 20.6, not a distortion. Individual
ceiling in this sample: 7 clearances (Joe Berv, seed 623) — the concentration
gain is real but the volume is still short, as the sections below explain.
Runner: `tools/diag/_gate_clearance_levers.py --arms base ship --seeds ...`.

**First real matchday with the stack: MD13 confirms the concentration, not the
volume (measured 2026-12-08 from `plofa_output/`, 233 stored team-matches,
`tools/diag/_diag_season_clearances.py`):**

| measure | MD1-12 (mean) | prior MD range | **MD13** |
|---|---|---|---|
| clearances/team | 12.81 | 9.44..17.72 | **11.22** |
| top man mean | 3.67 | 3.11..4.61 | **5.56** |
| top share | 33.6% | 27.4..41.4% | **51.7%** |
| CB share | 34.1% | 27.2..41.4% | **79.7%** |

Every MD13 team's top clearance man is a CB (18/18). Top man, top share and CB
share all sit **outside the entire prior range** - a regime change, not noise.
Clearance volume sits **inside** the prior range and slightly below its mean,
so there is no volume gain to claim. Best individual in the season so far is
now **11 (Lars Trovic, Seafcea, 55% of 20)**; the 12 season high predates the
stack (MD5). An 18 would need that Seafcea shape (20 team clearances) with a
share near 90%, or ~28-30 team clearances at 60-65%.

Both MD13 batches show it (12/5 mean top 5.1 across 12 teams, 12/7 mean 6.5
across 6), so the lever was live in the working tree before its 12/7 commit.

**Volume did not follow.** Team clearances 8.83 -> 9.50, top man 4 -> 5. The
target needs ~20-25 team clearances in a siege; the engine does not produce
them. Crosses tripled (0.3 -> 2.7) but are still an order of magnitude below
the real 15-20/team, and the 107-match fit (`clearances ~= 1.11*corners +
1.53*crosses + 12`) says crossing is the only attacking behaviour that
predicts team clearance volume.

**Lever 2 (second ball) is nearly inert: 2 events across 18 team-matches.**
Saves/blocks struck from inside the box AND won back by the defence AND
passing a 0.55-0.80 roll is simply rarer than the football intuition. Keep it
(it is the correct behaviour and it is harmless), but do not count on it for
volume.

### Does cross volume buy clearance volume? YES — but the engine cannot supply it

The 107-match fit (`clearances ~= 1.11*corners + 1.53*crosses + 12`) was
tested directly by widening the delivery corridor (`PLOFA_CROSS_ZONE_X`) and
multiplying the role fallback rate (`PLOFA_CROSS_RATE`), with the
concentration stack ON. 3 seeds, `tests/duel_audit.build_match`, means per
match (both teams):

| arm | corridor | rate | crosses | clear/team | top man | top share | aerials | shots | goals |
|---|---|---|---|---|---|---|---|---|---|
| base | x>80 | 1x | 0.3 | 6.33 | 4.67 | 65.1% | 14.3 | 27.7 | 2-11 |
| z72r4 | x>72 | 4x | 3.0 | 7.67 | 4.33 | 52.4% | 15.7 | 28.3 | 1-8 |
| z65r8 | x>65 | 8x | 5.7 | 9.50 | 4.67 | 46.1% | 17.3 | 23.0 | 2-6 |
| z65r16 | x>65 | 16x | 14.3 | 13.67 | 6.33 | 41.5% | 23.7 | 28.3 | 4-9 |

Monotone in both columns: crosses 0.3 -> 14.3/match lift clearances 6.33 ->
13.67/team, and aerials 14.3 -> 23.7 confirm the mechanism (a cross is
contested and cleared in the air). **The fit is causal, not a correlate.**

**But rate 16 is a ceiling, not a setting.** At 16 the fallback probability
saturates (0.07x16 > 1; winger instinct already 1.0; carry-on 0.64), i.e.
"cross on nearly every wide final-third touch". It still produces only 14.3
crosses per MATCH (~7/team), because the attack gives a wide player only ~15.5
final-third touches (x>65) per team-match. Real sides deliver 15-20/team.

The funnel (`_diag_cross_zone_touches.py`, shipped config):

| attack-frame | wide-role touches/match | all touches/match |
|---|---|---|
| x>80 | 9.0 | 19.0 |
| x>72 | 18.7 | 39.3 |
| x>65 | 31.0 | 75.3 |

and `zone 8.67 / policy 0.00 / roll 0.00 / emit 0.00`: the brain NEVER selects
`PlayerIntent.CROSS` at the byline. ~~(`active_decision` is computed once per
possession, `event_chain.py:2235`, so the intent is stale by the time the
carrier arrives -- the same defect `PLOFA_TB_ANY_STEP` fixed for through
balls.)~~ **WRONG -- corrected 2026-12-08:** the decision is sampled PER STEP
(3.1 per possession, measured); the real reason is that the brain samples no
`CROSS` at all beyond ax 65. See the CORRECTION under "CREATIVE OUTPUTS". The
7% fallback roll then almost never passes.

**Volume is capped by PENETRATION, not eagerness.** Reaching 15-20
crosses/team needs the ball in the wide final third 2-3x more often.

**The penetration census (2026-12-08) says the blocker is PROGRESSION, not
receiver valuation.** One match, seed 123, `_diag_penetration_census.py`
(1337 option sets):

| measure | value |
|---|---|
| carrier's third at decision time | own 16.9% / middle **73.4%** / attacking **9.7%** |
| carrier mean attack-frame x | 49.1 |
| mean attack-frame x: LW / RW / LB / RB / ST | 49.3 / 50.2 / 33.1 / 32.3 / 53.9 |
| high-wide options per decision | 0.36 |
| decisions offering >=1 high-wide option | 22.4% |
| ... chose one | **11.4% conditional** (2.5% unconditional) |
| `CROSS` intents sampled / at x>65 / at x>80 | 28 / **0** / **0** |

This corrects an earlier claim in this file. The winger's home post is indeed
82 (`BASE_HOME_POSITIONS`), but his **tracked** position at the moment the pass
is chosen averages **49** — he is 33 m behind his post because possession
itself is stuck: three quarters of on-ball touches happen with the carrier in
the middle third. So `w_wide_push` was not merely mis-weighted; it was
multiplying a zone that is essentially empty at decision time (0.36 options
per decision). That is the mechanical reason it could not work.

The conditional selection rate matters too: when a high-wide option IS
offered, it is chosen 11.4% of the time — low, but not zero. The scarcity is
upstream of the choice, not in the choice.

**Consequence for the cross trigger:** the brain samples `CROSS` 28 times a
match and never once at x>65, so no step rule can revive it. `PLOFA_CROSS_ANY_STEP`
is therefore implemented and left **OFF by default** (`event_chain._cross_delivery_ok`,
`_cross_roll_fires`); switching it on changes only the one-cross-per-possession
cap, which is a real edit with no measured benefit. Turn it on when the ball
actually reaches the attacking third.

**Where the ball dies, measured (2026-12-08, `_diag_progression_vetoes.py`,
same seed-123 match):**

| measure | value |
|---|---|
| phase steps | 1042 |
| PROGRESS / SUSTAIN_CIRCULATION / RECYCLE_BACKWARD / WING_SWITCH | 32.1% / 48.5% / 9.8% / 6.8% |
| mean decisions per possession | **4.0** (69.2% of possessions <= 4) |
| median max attack-frame x per possession | 60.5 |
| possessions reaching x>65 / x>80 | **42.2%** / 18.0% |

So the phase engine is NOT vetoing forward play (PROGRESS fires on a third of
steps), and the ball DOES arrive: 42% of possessions reach the attacking
third. The failure is that **the winger is not there when it does**. He targets
`home_x` (82) correctly but the movement ladder runs the target down to a role
JOG (~1.8 m/s, 0.54 m/s on the far side), so a 33 m recovery takes 18-60 s
through a possession that lasts 10-15 s. `match_engine.py:3212` documents the
jog as if it were correct; it is right about the jog and wrong about the
football.

**`PLOFA_TRANSITION_RUN` (default OFF)** is the fix, same shape as the box-run
floor: `needs_transition_run()` gives a `tgt * 0.60` floor while the team has
the ball, the player is LW/RW, he is still short of x>65, and the ball is >5 m
ahead of him. Pure predicate, mirror-invariant, 7 unit pins. Gate:
`tools/diag/_gate_transition_run.py`, whose decisive numbers are the
penetration counters `w65/w72/w80`, not crosses; `dist_km` is the GPS guard.

**Measured 2026-12-08 (2 seeds x 2 arms, clearance stack ON in both):**

| arm | w65 | w72 | w80 | wide km/90 | clear/team | top man | top share | shots | xG | goals |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 20.0 | 12.0 | 5.0 | 10.56 | 7.75 | 5.00 | 66.7% | 28.5 | 1.98 | 1-6 |
| on  | **24.5** | **18.5** | **8.0** | 11.05 | 8.00 | 4.50 | 53.6% | 31.0 | 2.60 | 0-8 |

`_TRANSITION_PROBE` records **6,845-6,855 fires per match** (mean 31 m to
target), so the rule is engaged for ~11 minutes of winger time, not
occasionally. Distance rises only +1.1% total and +0.49 km/90 for wide roles:
a run covers the same 31 m sooner, it does not invent ground. **This is the
first lever to move `w72` at all (12.0 -> 18.5).** It still does NOT buy
clearances (8.00 vs 7.75, inside noise) and it DILUTES concentration
(66.7% -> 53.6%) — the non-additivity recorded above. Kept default OFF;
promotion is owed a 7-seed regression.

Per seed the sign flips (123: w72 17 -> 15, clear 15 -> 12; 223: w72 7 -> 22,
clear 16 -> 20). That is divergence, not contradiction: 6,800 fires make the
two arms different matches, so a single seed is noise. Read only the paired
mean, and only across 7 seeds.

**THE CHAIN ENDS AT THE DECISION POINT, NOT THE WINGER (2026-12-08).** The
census re-run with `PLOFA_TRANSITION_RUN=1`:

| measure | off | on |
|---|---|---|
| high-wide options per decision | 0.36 | 0.43 |
| ... chose one (conditional) | 11.4% | 15.3% |
| carrier's third: attacking | 9.7% | 10.5% |
| **LW / RW mean attack-frame x AT DECISION TIME** | 49.3 / 50.2 | **49.4 / 50.4** |
| `CROSS` intents at x>65 | 0 | **1** |
| `_CROSS_PROBE` emit | 0 | **1** |

The winger gains a lot of final-third TIME (+54% `w72`) and his position **at
the moment a pass is chosen does not move at all**, because 73% of decisions
are still taken with the carrier in the MIDDLE third. A recovery run is
measured from the ball, and the ball is in midfield: speeding up the follower
does not move the leader. `CROSS` becomes reachable exactly once per match —
'the trigger is dead' is still true in practice.

So the last lever is **progression of the carrier**, in this order of cost:
(1) the **attacking-third policy of the brain** — in ax>65 it picks RECYCLE
27.2%, SAFE_PASS 20.8%, PROGRESSIVE_PASS 17.9%, PROTECT 12.7%, SHOOT 11.0%,
CARRY 4.6%, **CROSS 0%** (measured by `_diag_decision_use.py`); before changing
it, measure whether those RECYCLEs happen with forward lanes open or shut;
(2) `AttackingMatrix` metres-advanced-per-pass, measured before changed;
(3) `_tactical_phase_step` thresholds LAST, since 68/32 recycle-vs-progress is
plausible football. Do NOT promote the transition run (objective flat,
concentration −13 pts) and do not spend 7 seeds on it.
~~(1) where `active_decision` is sampled — once per possession, stale.~~
**Refuted:** it is sampled per step (3.1 per possession).

**Also rejected: `w_cross_option`.** The 0 -> 4.0 sweep left crosses flat
(1.0 / 1.3 / 0.7 / 1.0), so the matrix cross option is not the generator; the
role fallback above is. `_gate_cross_weight.py` records that negative result.

**Rejected: `w_wide_push`, the first penetration attempt.** `attacking_matrix`
gained a receiver bonus for targets that are BOTH wide (|y-34| > 10) and high
(attack-frame x > 52.5) and ahead of the carrier, scaling with depth. Default
0.0 is byte-identical. 3 seeds, cross knobs at shipped default:

| push | wide>65 | wide>80 | crosses | clear/team | CB share | top man | top share | shots |
|---|---|---|---|---|---|---|---|---|
| 0.00 | 26.3 | 9.3 | 1.0 | 9.50 | 82.5% | 6.67 | 61.0% | 29.0 |
| 0.15 | 25.0 | 9.0 | 1.3 | 8.83 | 81.1% | 6.00 | 64.5% | 28.3 |
| 0.30 | 27.0 | 10.3 | 1.0 | 8.00 | 64.6% | 4.00 | 45.8% | 27.7 |
| 0.50 | 30.0 | 10.3 | 0.7 | 7.00 | 73.8% | 4.67 | 59.7% | 28.3 |

It does not move wide touches or crosses, and it DEGRADES concentration (top
share 61% -> 46%) and clearances. Rewarding the high-wide RECEIVER changes
*who receives*, not *when the ball is delivered*. Keep the term (default off)
as the recorded negative; do not ship it. Gate: `_gate_wide_push.py`.

**Why a weight cannot fix penetration** (`_diag_wide_option_blockers.py`,
2 matches, 2868 option sets):

| metric | value |
|---|---|
| high-wide options per decision | 0.38 |
| ... killed by `lane == 0` | 31.5% |
| ... valued 0 overall | 31.1% |
| best option is high-wide | 5.0% of decisions |
| mean best value (all options) | 0.595 |
| mean best high-wide value | 0.073 |

The ground lane gate is real but secondary. The binding facts are SCARCITY
(0.38 high-wide options per decision) and VALUE (a high-wide option is worth
~8x less than the best alternative). A safe weight cannot outbid 0.595; a
weight large enough to try distorts the attack into wide possession and kills
shots. **Penetration is a structural attacking-shape problem, not a
coefficient.** Reaching 15-20 crosses and 20-25 clearances needs a redesign of
how the attack advances the ball (shape + valuation), which is a multi-session
change, not another knob.

**Ceiling of the whole route:** even r16 (13.67 clear/team) yields a top man of
6.33 at 41.5% share. An 18-clearance individual needs ~28 team clearances at a
65% share, or ~36 at 50%. **Volume and concentration are not additive for
free**: as cross volume rose, the top share FELL (65% -> 41%) because more
deliveries put clearances on the GK and full-backs too, not just the zonal CB.

### The recycle is CORRECT FOOTBALL: the final third is EMPTY (2026-12-08)

The obvious next move after the policy measurement was to override `RECYCLE`
in the attacking third. Measured first, and it is **wrong**.
`tools/diag/_diag_recycle_options.py` pairs every attacking-third decision with
the `_build_options` result computed for the same touch (the matrix runs before
the brain, so this is the option set the policy was reacting to):

| | RECYCLE (n=47) | PROGRESSIVE_PASS (n=31) |
|---|---|---|
| options per decision | 9.00 | 8.94 |
| forward options per decision | **0.45** | 0.32 |
| decisions with >=1 forward option | **7 (14.9%)** | 3 (9.7%) |
| ... with a CLEAR forward lane (lane>0.5) | **5 (10.6%)** | 0 (0.0%) |
| best option is a forward | 7 (14.9%) | 2 (6.5%) |
| option distance bands | **far 402 / close 21** | far 234 / close 43 |

In **85% of RECYCLE decisions there was no forward target at all**, and in 89%
none with a clear lane. The brain is not discarding open options; the matrix
gave it nothing better. The residue - 7 of 47 recycled while a forward was the
best-valued option - is worth watching, not worth a rule.

**The decisive row is the last one.** `zone` is a distance band
(`CLOSE_NETWORK_M = 15.0`, `attacking_matrix.py:206`): **95% of the options at
an attacking-third decision are to a teammate more than 15 m away.** The
carrier in the final third is isolated. That is the same shortage the census
found from the other side (0.36 high-wide options/decision), now measured at
the decision point.

The chain therefore closes: 73% of decisions are in the middle third; when a
decision IS at depth the carrier has 0.45 forward options and 5% of options
inside 15 m; so recycling is correct and crosses (which need a wide touch at
depth) never happen. **The brain is not the bug and the nouns are empty.**

Do NOT add a RECYCLE intent override: it would force the verb to disagree with
the nouns, which the architecture section forbids, and the measurement says the
nouns are the problem. The remaining candidate is **support runners arriving
with the ball** - the same shape as `_box_run` and `PLOFA_TRANSITION_RUN` - and
it must be gated on `close` options/decision (target: lift 10.6% materially)
with wide km/90 as the GPS guard.

### CORRECTION 2026-12-08 (season census): clearance volume is NOT
### blocked by penetration - the blocker is SHARE AT HIGH VOLUME

An earlier reading of this section concluded that 18 clearances is unreachable
because "attacks die in midfield, so the box is never entered". **That is wrong
for clearances** and the stored season says so. `_diag_box_entry_conversion.py`
and `_diag_season_clearances.py` (233 team-matches, no simulation):

| engine, per team-match | value |
|---|---|
| touches in the opponent box (the attacker's view) | **20.44** |
| clearances | 12.64 |
| aerial duels / won | 28.23 / 15.72 |
| blocks | 5.33 |
| shots / shots in box | 14.50 / 10.01 |
| clearances per OPPONENT box touch | **0.62** (median 0.67) |
| opponent box carries -> own clearances, r | **+0.829** |
| opponent corner crosses -> own clearances, r | **+0.846** |
| opponent open-play crosses -> own clearances, r | **+0.743** |

The box IS entered, aerial volume is in the real band, and clearances track box
entries almost linearly. The engine also already stages genuine sieges: the
season contains team-matches of **47, 44, 39, 36 and 36 clearances** (p95 = 30,
13 team-matches >= 30, 5.6%).

**The blocker is that concentration collapses exactly when volume rises:**

| team clearances | n | top man mean | top share |
|---|---|---|---|
| 0-9 | 95 | 2.18 | 43.4% * |
| 10-14 | 58 | 3.60 | 31.4% |
| 15-19 | 38 | 4.87 | 29.1% |
| 20-24 | 22 | 6.00 | 28.3% |
| **25+** | 20 | **7.75** | **23.8%** |

\* the 0-9 bucket's share is inflated by tiny denominators (2 clearances to one
man reads as 100%).

The top ten individual performances make the ceiling explicit: **12** clearances
is the season high, reached three times, at **25.5-38.7%** of a 31-47 clearance
match. The stack's 52-60% share appears only in 15-20-clearance matches (MD13:
11 of 20 = 55%; Play City 9 of 15 = 60%).

**So the two levers act on disjoint matches.** Sieges happen without
concentration; concentration happens without sieges. An 18 needs ~30-33 team
clearances at 55-60%, i.e. both at once, and that combination has never been
observed in 233 team-matches or in any gate.

This also explains the r16 arm: raising cross volume to the ceiling lifted team
clearances to 13.67 but the top share FELL to 41.5%, because more deliveries put
clearances on the keeper and full-backs too. **The remaining measurement is
therefore: in a 30-47 clearance match, who takes them and from where** - which
is a pick-distribution question at high volume, not a volume or penetration
question. Whoever picks this up should measure that before changing any weight.

Knobs (default = byte-identical): `PLOFA_CROSS_RATE` (1.0) and
`PLOFA_CROSS_ZONE_X` (80.0), read per touch by `event_chain._cross_env`;
`event_chain._CROSS_PROBE` is the funnel counter. Gate:
`tools/diag/_gate_cross_volume.py`.

**Next session starts here:** `PLAN_2026-12-07_ATTACK_PENETRATION.md` is the
scoped handoff for the remaining volume work. It carries the full measurement
ledger (with wall-clock costs) so none of the gates above are re-run, plus the
measured refutation of the "stale cross intent" (it was never stale), the
measured refutation of the "RECYCLE policy defect" (the final third is empty),
the penetration census, and the 12 new tests. The one live hypothesised lever
is a support-run floor for the attacking unit - gate it before believing it.

### Root causes found by measurement, each one a bug the lever had to fix first

1. **`_pick_defender` had no job description** (`event_chain.py:9770`). Old
   pick: `3.5 if position in (CB, LB, RB, CDM) else 0.8` times proximity, so a
   tracking CAM or striker standing two metres nearer the ball outdrew the CB
   who defends the six-yard box. Now: unit weight (CB 2.60 > CDM 1.60 >
   LB/RB 1.15 > 0.22), an aerial factor from `aerial_dominance` and
   `defending.clearances`, a zonal term (central balls to CBs, flank balls to
   full-backs), and a reach gate that keeps the pick inside the defensive unit
   when any unit player is within 14 m. Outside reach it falls back to the
   nearest tracked body, never a cross-pitch lottery.

2. **The box-occupation steer was firing into a movement ladder that never
   arrives** (`_diag_box_run.py`). 33,200 steers a match, mean
   distance-to-target 32.4 m, windows of ~40 ticks (4 s) moving 6.3 m — the
   role jog (1.8 m/s), not a run. Two causes: the steer yielded to the generic
   run blend (which answered every one of those steers with something else),
   and a striker attacking the box still trotted. It now outranks the run
   blend and gets a run-speed floor (`tgt * 0.72`). Result: travel per window
   6.3 -> 10.0 m, ticks inside the box while steered 25% -> 44%.

3. **A box target could never be valued** (`attacking_matrix.lane_clearance`).
   The gate returns 0 when any defender is within 1.2 m of the
   carrier->target segment, and `value` is multiplied by it, so every option
   into a crowded box was valued 0.0 before the Checkpoint-24 suppression even
   applied. Measured: 0 of 103 wide-final-third decisions offered a box target,
   and every box target that WAS offered carried lane 0.0. A cross is lofted,
   so box targets are now valued on a DELIVERY lane (only a defender close
   enough to the carrier to charge the kick down blocks it, 5 m). The
   suppression still applies to every non-cross box pass. After the fix:
   box occupancy at the decision 0/103 -> 17/52, box targets offered 0 -> 11.

4. **The trigger was in the wrong place.** With box occupation gated to the
   wide FINAL third the ball arrived with the whole forward line 40 m behind
   it (a pass covers 40 m in ~2 s; a runner needs 7-8 s), so occupancy at the
   moment of the decision was mechanically zero. The trigger now starts in the
   wide ATTACKING HALF, while the winger is still carrying up the line.

### Files

`event_chain.py` (`CLEARANCE_UNIT`, `_clearance_pick_weight`, `_within_reach`,
`_pick_defender`), `match_engine.py` (`box_occupation` call + `_box_run`
speed floor in `_offball_move_player`, `_defensive_act_at` factored out of
`_defensive_recovery`, `_maybe_second_ball_clearance`, `shot_from_box` guard),
`position_engine.py` (`box_occupation`, `BOX_OCCUPATION_ROLES`),
`attacking_matrix.py` (`_cross_delivery`, `_delivery_lane`, `w_cross_option`).

Gates/probes: `tools/diag/_gate_clearance_levers.py` (this table),
`_gate_cross_weight.py` (does cross volume buy clearance volume?),
`_diag_box_occupy.py`, `_diag_box_run.py`, `_diag_cross_zones.py`.
Pins: `tests/test_clearance_concentration.py` (15 tests — unit/aerial/zonal
weights, the reach fallback, the second-ball site and its long-range-save
guard, box-occupation geometry, and that a defender in the flight path blocks
a ground pass but not a cross).

**Note on the interpreter:** run everything with `.venv\Scripts\python.exe`.
Bare `python` on PATH is a global 3.15 without numpy and dies on import.

## CREATIVE OUTPUTS — ONE REJECTED, ONE PROMOTED (2026-11-26)

Question: can a player create 9-14 chances in a match (Wirtz/Ozil)? Measured, not guessed.

**Baseline.** Latest files from the real season runner (MD10-11, written 11/22, 36 team-matches): 12.08 shots/team/match, **4.83 chances created/team**, top man 1.78 (max 6), top share 45%. Even Lige-8 v Ganester MD10 — 42 shots, 22 team chances — topped out at 6 (a CB, Davis Vella). Volume is not the cap; concentration is. `chance_creation.py` defines CC as a completed pass whose receiver then shoots, so a "CREATE_CHANCE" verb would be a noun with a ~1.4% label rate — do not add it.

**1. Creator hub bias — REJECTED, OFF by default.** `attacking_matrix.py` gained `w_creator` (`PLOFA_CREATOR_BIAS`, default 0), applied only to receivers in the attacking third, plus `_creator_form` on the player object as the future learning hook (a learner writes that scalar; the vision+position fallback only covers unlearned players). Paired gate, 2 fixtures × 2 arms, seeds 123/223: shots 6.8 -> 5.2, CC/team 3.50 -> 2.75, top 1.75 -> 1.75. It concentrated a smaller pie. The bias only touched 5.2% of receiver options, so this is a weak test of the *idea*, not a strong rejection of it. Gate: `tools/diag/_gate_creator_bias.py`.

**2. Through-ball step rule — PROMOTED to ON by default 2026-11-26 (user decision), provisional.** `event_chain.py` gained `PLOFA_TB_ANY_STEP` (default now 1; `=0` restores old behaviour). Root cause was NOT the `tb_opportunity` geometry: measured 18/18 calls > 0, mean 0.652, median 0.657. The cap was that `active_decision` is computed once per possession (`:2204`) and a through ball could only be played on `is_final_step` (`:3512`), so intent, zone and step had to coincide. ~~The "once per possession" half of that is wrong — see the CORRECTION below; the real cap was the `is_final_step` gate.~~ Same paired gate: through balls **1 -> 11**, shots/team 6.75 -> **9.25**, CC/team 3.50 -> 3.25, top 1.75 -> 1.50. The user chose to ship the realism gain despite no CC/concentration gain. One through ball per possession; a failed attempt falls through to the old action path, and a completed one consumes the step. **Caveat:** the gate was 2 fixtures × 2 arms and did not record goals/xG — a larger goal-regression check is still owed. Gate: `tools/diag/_gate_tb_step.py`.

> **CORRECTION 2026-12-08 — the decision is NOT once per possession.**
> `tools/diag/_diag_decision_use.py` (seed 123) hooks
> `NeuralDecisionBrain.decide`: **1,027 calls over 334 possessions = 3.1 per
> possession**, and **0 of those 1,027 decisions are followed by zero events**.
> The call sits inside `for step in range(sequence_length)`
> (`event_chain.py:1781` / `:2304`) and always has — verified in `0bcdbfb`.
> The `:2204` line cited above is the wide-combo block, not the decision.
>
> This does NOT undo the through-ball gain: the real cap was the
> `is_final_step` gate, which is a genuine defect and is genuinely fixed. But
> the *stated mechanism* was wrong, so do not reuse "stale intent" as a
> premise. A step rule fixes a **step cap**. It does not fix staleness, and
> there is no staleness to fix.
>
> **What the same probe found instead** (this is the live blocker for crosses):
> in the attacking third (ax > 65, n=173) the brain's intent mix is
> **RECYCLE 27.2%**, SAFE_PASS 20.8%, PROGRESSIVE_PASS 17.9%,
> PROTECT_POSSESSION 12.7%, SHOOT 11.0%, CARRY 4.6% — **CROSS is not in the top
> six and there are 0 CROSS intents at ax > 65**. The 28 CROSS intents it does
> sample are all at ax <= 65, where a delivery is a 35-65 m diagonal that
> `detect_cross` correctly refuses to stamp, and in 28/28 of those steps a PASS
> event is emitted instead. So the cross funnel's `policy 0` is INTENT
> SCARCITY, not a dead branch: the brain's first choice in the final third is
> to go backwards. Any cross-volume lever must act on that policy (or on the
> role fallback), not on the branch's step rule.

**Harness trap:** a bare `MatchEngine.simulate()` (even with minds registered) produced 6-9 shots/team, not the season runner's ~12. Regressions to this metric must use `auto_run_match.py` wiring or a paired A/B, never absolute numbers from a bare probe.

**Still untried:** a *learned* hub — a per-player scalar updated by playing/training, consumed via `_creator_form`. Both hardcoded experiments failed to move concentration; the learning hook exists but has no learner yet.

## DEFENSIVE SITUATIONAL BRAIN PIPELINE (2026-10-24/25)

Built a complete pipeline for per-decision defensive action data with full situational context, culminating in a distilled FB brain and real-match gate.

### 1. CORPUS COLLECTOR (`defensive_situational_collect.py`)

Patches `_def_action_choice` and `DefensiveChain.generate` to capture per-decision defensive action data with full 51-dim situational context:

- **State (24-d)**: pressure, space, thirds, centrality, goal-closeness, danger
- **Role block (13-d)**: defensive action vocabulary per family
- **Memory block (8-d)**: episodic memory from `NeuralStateStore`
- **Plan block (6-d)**: team plan summary
- **Entity tokens (12-d)**: attention over nearby entities

Outputs sequences grouped by `(team, player)` for BPTT, with GRU hidden state carried touch-to-touch, reset on possession change/goal-line reset.

**Results (12 matches, seed 123)**: 23 sequences, 34 steps (FB only — Lewis Driutt 12 steps, Moffart Randier 11 steps). Saved to `brains_def/situational_sequences.json`.

### 2. SITUATIONAL SURROGATE (`build_defensive_situational_surrogate_v2.py`)

Merges situational corpus (34 entries) + legacy samples (forced 377, heuristic 191, natural 9 = 611 total):

- 4 families: CB, FB, DM, GK
- 4 actions: tackle, interception, clearance, block
- Bucket keys: `Z{zone}D{danger}A{attack}O{opp}E{engage}F{foul}M{momentum}`
- Per-family + global fallback tables with per-bucket action values
- Output: `brains_def/surrogate_situational.json` (FB: 49 buckets, 111 action entries)

**Key finding**: Surrogate is clearance-heavy (36/111 entries = clearance), reflecting the heuristic's bias.

### 3. DISTILLER (`tests/distill_defensive_brains.py`)

Pure numpy BPTT distillation (80 epochs, 64 hidden, cross-entropy vs surrogate's argmax):

- Architecture: 51 → 64 → 64 → 4 (tackle/interception/clearance/block)
- FB brain: 49 training samples, 80 epochs, ~45% accuracy on surrogate
- Output: `brains_def/situational/FB.npz` (51→64→64→4)

### 4. CENSUS GATE — FAIL

| Action | Count | % |
|---|---|---|
| clearance | 1380 | 69.0% |
| tackle | 411 | 20.5% |
| interception | 194 | 9.7% |
| block | 15 | 0.8% |

**FAIL**: clearance 69% > 40% limit; 4 active intents > 3 limit. Root cause: surrogate is clearance-heavy; distillation amplifies bias.

### 5. REAL-MATCH GATE — FAIL (3 matches per arm, seed 123)

| Metric | Incumbent | Challenger | Gate |
|---|---|---|---|
| Goals For | 1 | 2 | PASS |
| Goals Against | 10 | 12 | **FAIL** |
| Record | 0-0-3 | 0-0-3 | — |
| Home Poss | 43.8% | 46.1% | — |

**Why it failed**: Census showed clearance 69% — the brain just clears everything. The integration patch wasn't actually using the brain's decisions (just called original `_def_action_choice`). Challenger conceded 2 more goals in 3 matches.

### ROOT CAUSE & NEXT STEPS

1. **Surrogate bias**: Clearance 36/111 entries → distillation amplifies
2. **Integration incomplete**: Patch called original `_def_action_choice`, never queried brain
3. **Data coverage**: Only FB family has data (12 matches, 23 sequences)

**Next steps**:
1. Rebalance surrogate before distillation (reduce clearance, add diversity)
2. Fully wire brain decisions into `_def_action_choice` with 51-dim input
4. Collect ~12 more matches with diverse styles for CB/DM/GK families
5. Retry distillation + gate

### FILES ADDED/MODIFIED

**New files**:
- `defensive_situational_collect.py` — corpus collector
- `brains_def/situational_sequences.json` — corpus
- `brains_def/surrogate_situational.json` — situational surrogate
- `brains_def/situational/FB.npz` — distilled FB brain
- `tests/build_defensive_situational_surrogate.py` — v1 surrogate builder
- `tests/build_defensive_situational_surrogate_v2.py` — v2 surrogate builder
- `tests/distill_defensive_brains.py` — distiller
- `tests/gate_3matches.py` — 3-match gate runner
- `tests/quick_match.py` — quick match runner
- `tests/real_match_gate.py` — 7-match gate framework
- `tests/test_defensive_brain.py` — integration test
- `tests/test_zachery_match.py` — zachery test

**Modified**:
- `AGENTS.md` — this session documented
- `defensive_situational_collect.py` — final collector
- `brain_schema.py` — situational brain schema
- `surrogate_collect.py` — collector utilities
- `match_engine.py` — patch points
- `auto_run_match.py` — match runner
- Various manager brains/state files (season progression)

**Cleaned up**:
- Moved test files to `tests/`
- Deleted 100+ intermediate `_fix_*.py`, `_analyze_*.py`, `_find_*.py`, `_rewrite_*.py` debug scripts
- Root directory clean

## ARCHITECTURAL PRINCIPLE: THE BRAIN OWNS THE VERB, THE MATRIX OWNS THE NOUN (2026-10-25)

An explicit architectural consensus reached by user and developer on the division of responsibilities in match simulation:

### 1. Division of Responsibilities
* **The Attacking Matrix (AM) & Phase Regressions (PR) = The Coach's Tactical Plan (The Noun)**:
  - Governs structure, pitch geometry, positional balance, offensive spacing, and available passing receivers.
  - In real football, managers (Guardiola, Arteta, Ancelotti) drill where teammates run, who underlaps/overlaps, and where passing angles exist. The AM and PR perform exactly this role.
* **The Neural Decision Brain (v8 SituationalBrain / Soul Brains) = Player Agency (The Verb)**:
  - Evaluates the immediate situation (entity attention over 16 nearby players, recurrent GRU memory, pressure, pocket space, fatigue).
  - Selects the action intent (`SAFE_PASS`, `PROGRESSIVE_PASS`, `THROUGH_BALL`, `SWITCH`, `DRIBBLE`, `CARRY`, `RECYCLE`, `PROTECT_POSSESSION`).

### 2. Mandatory Directive for Future Agents
* **Do NOT criticize or attempt to bypass the Attacking Matrix (AM) or Phase Regressions (PR)** under the mistaken impression that pass maps or receiver selections "should be 100% generated by neural weights alone."
* Forcing a ~14k parameter neural net to invent whole-pitch 22-man coordinate geometry from scratch leads to structural collapse, tactical amnesia, and unrealistic passing chaos.
* The division between **Tactical Structure (AM/PR)** and **Cognitive Agency (Brain)** is fundamental, deliberate, and permanent. Respect this seam.

## THE GOAL IS A MOUTH, NOT A DISTANCE (2026-10-31)

### The gap
The on-ball 24-d vector (`brain_sensors.extract_sensors`) knew only three things about the goal: `[11] is_near_goal` (< 25 m), `[14] goal_distance_norm`, `[15] central_lane` (`|y - 34| < 18`). Two flags and a distance. It had no *angle*.

At (80, 20) and (80, 50) the old vector was nearly identical: goal distance 28.7 m vs 29.7 m, `is_near_goal = 0` both, `central_lane = 1` both. In truth one player sees the goal 29° to his RIGHT with the mouth 12.8° wide, the other sees it 33° to his LEFT with the mouth 11.9° wide. The brain could not tell a shooting angle from a crossing angle.

### The fix (no retrain, no width change)
Slots 2-3 were **exact duplicates of slots 0-1** for an on-ball carrier (the carrier stands at the ball: `s[2]-s[0] == 0.0`), so they carried literally zero information. They now carry the goal's visual geometry:

| slot | feature | meaning |
|---|---|---|
| `[2]` | `goal_angle_norm` | signed bearing to the goal CENTRE from the attacking direction, `/90°`, clamp ±1. 0 = dead ahead, +1 = goal line on the right |
| `[3]` | `goal_mouth_norm` | angle the two POSTS subtend, `/` the penalty-spot reference angle, clamp 0..1. 1.0 = a penalty-spot sight of goal, →0 on the byline |

Both come from `_goal_geometry()` in `brain_sensors.py`, using the SAME constants the tactical layer already uses (`attacking_matrix.POST_OFFSET_Y = 3.66`, `REFERENCE_ANGLE = 2·atan2(3.66, 11.0)` → `_REFERENCE_MOUTH_ANGLE`). The brain and the matrix now read the same goal.

Measured (attacking right, seed-independent, pure trigonometry):

| position | old `[2] [3]` | new `[2] [3]` | posts (deg) | width | goal dist |
|---|---|---|---|---|---|
| (80, 20) | 0.7619 0.2941 | **+0.3250 0.3469** | 35.24 / 22.47 | 12.77° | 28.65 m |
| (80, 50) | 0.7619 0.7353 | **−0.3624 0.3236** | −26.27 / −38.18 | 11.91° | 29.68 m |
| (85, 34) | 0.8095 0.5000 | 0.0000 0.5635 | 10.37 / −10.37 | 20.74° | 20.00 m |
| (94, 34) | 0.8952 0.5000 | 0.0000 1.0000 | 18.40 / −18.40 | 36.81° | 11.00 m (penalty spot reference) |
| (104, 20) | 0.9905 0.2941 | 0.9546 0.0620 | 86.76 / 84.48 | 2.28° | 14.04 m (byline: angle is gone) |

### Invariants that make the swap safe
* **Width unchanged** — still 24 inputs, so every 24-wide brain loads and runs; `slots 15 (central_lane), 11, 12, 13, 14` untouched, so `value_model._CENTRAL`, surrogate bucket keys and probe labels keep their meaning.
* **Off-ball vector is deliberately different** — `extract_offball_sensors` keeps runner_x/runner_y in slots 2-3, because a runner does not stand at the ball and that offset IS the off-ball decision. Documented in the function docstring.
* **Not routed through FOV/noise** — the goal is a fixed landmark, not another actor. Perception degrades what a player *decides* around the goal, not whether he knows where it is.
* **Deterministic and mirror-exact** — attacking right from (80,20) and attacking left from (25,48) produce bit-identical slots 2-3.

### Consumer migrated
`surrogate_collect.py` sequence-splitting read `sensors[2]` as the carrier's x to detect a goal-line reset. It now reads `sensors[0]` (slot 2 was only ever a copy of slot 0). Any future code that wants carrier x must use slot 0.

### Files
* `brain_sensors.py` — `_goal_geometry()`, `_GOAL_CENTER_Y`, `_GOAL_POST_HALF_WIDTH`, `_REFERENCE_MOUTH_ANGLE`; slots 2-3 rewritten; off-ball divergence documented.
* `surrogate_collect.py` — jump detector migrated slot 2 → slot 0.
* `value_model.py` — `_DROP_COLS` comment updated: 2-3 are no longer duplicates but are still dropped so the 37-wide phi stays valid for existing fits.
* `tests/test_goal_vision.py` — 9 new tests (real angles, peer example, byline collapse, equal-distance central vs wide, width invariant, mirror symmetry, determinism, brain still consumes).
* `tests/test_football_brain.py` — `_in_range()` helper; slot 2 is a legal signed slot (with slot 18).

## PRODUCTION BRAIN SET: v8 SITUATIONAL SHIPS, T1 IS RETIRED (verified 2026-10-31)

Earlier notes in this repo say the "shipped T1 set" is what plays matches. **That is stale.** T1 was replaced on 2026-10-23 by commit `c7b6918` (*PROMOTE v8 SITUATIONAL BRAINS TO PRODUCTION*). Verified from the working tree, not from the docs:

| check | result |
|---|---|
| `brain_integration.BRAIN_DIR` | `brains` (overridable via `PLOFA_BRAIN_DIR`) |
| `brains/_manifest_all.json` | `architecture: situational`, `sensor_schema: v5_situational`, `training_method: bptt_situational`, `input_size: 47`, `hidden_size: 32`, `params_per_position: 14000` |
| `_brain_for_position(<pos>)` for GK/CB/LB/CDM/CM/CAM/LW/ST/CF | **`SituationalBrain`** in all 9 cases (no `FootballBrain`) |
| `brains/<POS>.json` vs `brains_v8/<POS>.json` | **byte-identical**, SHA256 match 11/11 |
| file size | **~458 KB** each (11 files) |

### The size discriminator (this is the quick way to tell them apart)

| set | what it is | on-disk size | keys | meta |
|---|---|---|---|---|
| **v8 situational (SHIPPED)** | attention over 12-d entity tokens + GRU + memory + plan heads | **~458 KB** | `arch_version`, `meta`, `weights` | `arch_version 3`, `sensor_schema v5_situational`, `training_method bptt_situational` |
| T1 (`v2_role_features` MLP) | `32 → 32 → 32 → 10` dense, 24-d shared + role tail | **~62–70 KB** | `arch`, `w1..w3`, `b1..b3`, `meta` | `arch_version 1`, `sensor_schema v2_role_features`, `training_method ga_surrogate` |
| v1 24-d MLP | older 24 → 32 → 32 → 10 | ~62 KB | `arch, w1..w3, b1..b3` | `arch_version 1`, `sensor_schema v1_24d` |

So: a `brains/` file around **460 KB with a `weights` key is v8 situational**; anything around **62 KB with `w1/b1` keys is pre-v8**.

### Recovering T1
T1 is in git at `c7b6918^` (i.e. `a862acb`):

```
git checkout c7b6918^ -- brains/
```

Note the promotion commit message points at `brains_backup_T1_20261023/` — **that directory was never created.** The two `brains_backup_t1_*` directories on disk are the 2026-09-12/13 sets (`v1_24d` / pre-v2role), not the T1 set that shipped in October. Git history is the only reliable backup.

### Docs that still say "shipped T1" (all predate `c7b6918`)
* `_ag_section_final.md` — "SHIPPED SET REMAINS T1". This was the v8-vs-T1 gate draft; the user then promoted v8 anyway (fewer goals conceded, better xG, higher forward%). Kept for the numbers, corrected at the top.
* `PLAN_2026-10-21.md`, `PLOFA_ARCHITECTURE_AUDIT.md` — dated plans/audits, historical.

### Consequence of the 2026-10-31 sensor change for the shipped v8 brains
The v8 weights were BPTT-distilled while slots 2-3 were still duplicate positions, so the new goal geometry is information the network was **not fitted for**. Measured on the actual files (324 synthetic states per brain, role/memory/plan/`h_prev` zeroed so only slots 2-3 differ; old = position duplicated, new = goal geometry):

| brain | mean L1 Δprob | max Δprob | intent flips | mean ΔP(chosen) |
|---|---|---|---|---|
| GK | 0.0089 | 0.0177 | 0.0% | −0.0041 |
| CB | 0.0837 | 0.2207 | 7.4% | +0.0012 |
| LB | 0.0667 | 0.1279 | 13.9% | −0.0003 |
| CDM | 0.0915 | 0.1129 | 24.4% | −0.0084 |
| CM | 0.1065 | 0.1101 | 4.3% | −0.0266 |
| CAM | 0.1157 | 0.1879 | 18.8% | −0.0311 |
| LW | 0.2225 | 0.4199 | 19.4% | −0.0199 |
| ST / CF | 0.1716 | 0.3569 | 7.7% | +0.0085 |
| **mean** | **0.1154** | — | **11.5%** | — |

No information is lost — the carrier's position is still slots 0-1, which are untouched — but ~11.5% of intents flip on states where only slots 2-3 changed, and the chosen intent's confidence barely moves (|ΔP| ≤ 0.031). Read this as "the network is reacting to new inputs it was not trained on", not as a validated improvement. The next v8 retrain sees the geometry natively; until then, match-level validation of this change is the 7-match gate, not a single friendly.

## FLANK SELECTION: THE FOOT IS A PREFERENCE, THE TIE IS NOT ROW ORDER (2026-11-04)

`RosterLoader._pick_from_pool` chose flank players with
`key=lambda p: (foot_rank(p), -standing(p))`, where `foot_rank` was 0 both /
1 preferred / 2 opposite. Two defects, both visible in the 26/27 season:

1. **The foot was a hard gate.** An inverted winger (left foot on the right)
   could not outrank ANY same-foot winger at any market value. Perćy Luka —
   RW, left foot, 120.0M, club captain — was benched behind
   `Rayan Victor Jam¢s` (RW, left foot, 120.0M) because both landed on the
   identical sort key `(2, -120.0)` and Python's stable sort kept Excel row
   order. He played 535 of 810 minutes across nine matchdays.
2. **Fullbacks and wingers were treated the same**, even though a
   right-footed LB is a real liability while a left-footed RW is a modern
   standard.

**Now:** `LB`/`RB` keep the hard `foot_rank` gate. `LW`/`RW` apply
`INVERTED_WING_PENALTY = 0.15` to `standing` instead — an inverted winger has
to be worth ~18% more than the conventional alternative. Exact ties resolve on
`_authority_tiebreak` = captain, then seniority, then name (deterministic).

**Blast radius, measured HEAD vs the fix across all 18 clubs:** on the roster
as it stood when the fix was written, exactly one XI changed — Pearls, swapping
`Rayan Victor Jam¢s` out for `Perćy Luka`. NOTE: `PLOFA-2026-2027.xlsx` is a
live, untracked file and it was rewritten on 2026-11-04 22:47 (Rayan now reads
`LW`, so he and Percy are no longer competing for one shirt). Re-measured
against that state the diff is **0/18** — Percy starts under the old rule too.
The defect and the fix are unaffected; only the current trigger is, so do not
use "Percy was benched" as evidence about today's workbook without re-reading
his row and Rayan's `Pos` first.

Locked by `tests/test_flank_selection.py` (11 tests: the tax, the fullback
gate, order-independent ties, and the real Pearls squad).

### The lesson for future stat comparisons

Do NOT benchmark 26/27 against the 25/26 workbook. That season was produced by
`TEST6.py`, and its per-player lines are **generated constants, not measured
play**:

| stat | how 25/26 produced it | line |
|---|---|---|
| team chances | `random.randint(3, 20)` by style x possession/50 | 1325-1354 |
| who receives a chance | fixed table `ST/CF 5, LW/RW 4, CAM 3, CM 2, CDM 1, LB/RB 0.5, CB 0.1` | 1582-1587 |
| shots | "each chance received = 1 shot", 1:1 | 1366-1371 |
| touch thirds (attackers) | literal `own 0.20 / mid 0.30 / final 0.50` | 3072-3075 |
| touches in the box | `random.randint(1, min(10, touches_final_third))` | 3084 |
| progressive passes | `random.randint(0.5, 0.7) x passes_final_third` | 2103-2105 |
| goals | **typed in** by hand via `add_goal(scorer=...)` | 5852-5856 |
| xG | computed afterwards FROM the synthetic shots, then never reconciled with the goals | 1209 |

So "33 goals from 18.34 xG" is not an overperformance — the goals were an
input and the xG was a description of shots invented to justify them. Every
apparent 25/26-vs-26/27 gap must be re-read as *generator constant vs measured
simulation*, not *better vs worse*.

The engine can feed a winger regardless: `Farson Willord` (Claw LW) is at
3.11 shots/90, 7.25 box touches/90, 0.54 xG/90 in 26/27 — above the old
workbook's own 0.50 final-third constant. Volume is not capped; distribution
is.


## ATTENTION IS NOT PERCEPTION, AND PRODUCTION ONLY EVER FEEDS IT 4 TOKENS (2026-11-16)

Four gates sit between a player and his decision. Only one of them is a cone,
and they are applied in this order by `brain_integration._maybe_situational`:

| # | gate | file | tests | feeds |
|---|---|---|---|---|
| 1 | mind frame | `cognition/senses.py:88-95` | radius <= 25 m, nearest 2 mates + 2 opps, GKs skipped, **no angle** | the teammate/defender lists |
| 2 | token builder | `situation_tokens.py:148` | nearest 8 per kind of 16 slots, no radius, **no cone** | the 16 x 12 attention set |
| 3 | softmax | `situational_brain.py:332-341` | nothing; only distributes mass | alpha, ctx |
| 4 | the cone | `perception.py:574-591` | role FOV 130-200 deg, range, top-k | the 24-d state + role tail |

`PLOFA_COGNITION` defaults to 1 (`auto_run_match.py:144`) and a fresh
`PlayerMind` is engaged, so the shipped route is 1 -> 2, never the raw lists.
Measured over the 66 observatory states: the frame is **2-4 entities** (mean
3.42, never more than 4), and **80 of 226 attention tokens (35.4%) sit outside
the cone**. The 16 slots are capacity, not usage.

So alpha does not mean "he saw him", and a token can be a man the 24-d state
already threw out.

### CORRECTION (same day): the frame was NEVER the training diet

The paragraph above used to end "do not fix this by coning the tokens: the
shipped brains were distilled on the mind-frame route." **That was wrong**,
and the corpus says so directly. `surrogate_collect._situational_blocks`
builds the tokens from `scene` — the list `perceive` kept (cone + range +
top-k) — so the training token counts (v8 corpus, 6032 steps) reach **12 for
a GK, 10 for a CB, 8 for a CM, 6 for an ST, mean 4.76**, with only 416/6032
(6.9 %) empty. A 25 m / 2 + 2 frame cannot produce 12 tokens. Production was
feeding 3.75 (measured, 2026-11-16 gate) and, in the no-mind branch, the RAW
lists with no cone at all. Neither matched the corpus.

**The fix (2026-11-16, `situational_decision.py`):** one vision gate. The
tokens, the 24-d state, the role block and the receiver choice now all read
the scene `perceive` returned. `PLOFA_TOKEN_SOURCE=legacy` restores the old
feed for A/B work. 7 matches an arm, seeds 123/223/.../723, same squads:

| | legacy (frame/raw) | scene (corpus feed) |
|---|---|---|
| men per decision | 3.75 (max 4) | **5.67 (max 12)** |
| record | 0-0-7 | **0-2-5** |
| goals for / against | 3 / 18 | **6 / 13** |
| xG / xG conceded | 0.32 / 2.55 | **0.51 / 1.59** |
| shots / on target | 4.1 / 1.3 | **5.7 / 2.3** |
| passes / completion % | 365 / 87.9 | **437 / 89.3** |
| turnovers lost | 72.3 | **62.9** |
| possession % | 43.6 | 43.1 |

Paired by seed the challenger was better in 5 matches and identical in 2;
none got worse. Regressions to watch: progressive passes 25.6 -> 22.7,
through balls 1.6 -> 0.6, switches 32.1 -> 15.6 (that volume was not real
football either). Gate: `tests/gate_token_source.py`.


`brain_viz/build_brain_viz.py` now calls `register_mind()` for every carrier,
so the observatory runs the production order and renders both gates (frame ->
cone), the per-actor reason he was withheld, and a FRAME fact beside SEEN.
Before this it silently took the no-mind branch (`get_mind()` -> None, 12
tokens), which production only reaches with cognition switched off.

### Two measured defects that should gate any plan work

1. **The plan block is fed a distribution it was never trained on.**
   `surrogate_collect._teacher_forced_plan` pins the corpus block to
   `one_hot(possession_phase_for(x, y))` with confidence 1.0 and has_plan 1.0.
   Runtime feeds the hysteretic `TeamPlan`: confidence 0.50-0.99, and **all
   zeros on the first touch of every possession**. Zeroing the block moves the
   chosen intent by mean 18.1 pts (max 61.8) on 18 of 22 first touches, so the
   channel is live, not decorative - just mis-fed. Block ablations (mean
   |dP| over 66 states): attention 31.6, state 23.5, **plan 15.3**, role 11.8,
   memory 8.7.
2. **The consequence critic predates the sensor change.** `critic_v5.json` was
   trained 2026-09-20; slots 2-3 became goal bearing and mouth width on
   2026-10-31, so it reads two inputs whose meaning changed. It is on by
   default (blend 0.30) and is inert whenever a team is losing: `score_diff`
   explodes raw q to ~9,892 against a [0.20, 1.50] band, 33/33 losing states
   saturate, 0/33 level-or-leading states do.

The plan vocabulary is `PLAN_OUT_D = 4` outputs and a `PLAN_D = 6` block, and
both role widths are computed by *subtraction* from the literal 6
(`situational_brain.py:324`, `brain_integration.py:489`) - widening the plan
block silently steals role slots. Nothing but `summary()` consumes `plan_id`
today, so a wider vocabulary needs a consumer before it needs a retrain.

## DUEL LEDGER: ZERO-SUM REPAIRED, VOLUME IN THE OPTA BAND (2026-11-23)

User's model, confirmed against the code: Opta ground duels = dribbles +
tackles + genuine 50-50s; beating two men is TWO duels (two contests), not
two rolls on one touch; a dispossession is a duel lost with a duel won on the
other side. `exporter.py` already intended all of this (`_mirror_duel`), but
two streams never named the opponent.

### Measured diagnosis (`tests/duel_audit.py`, 3 matches, seeds 123/223/323)
| seed | ground: A won vs B lost | ground: B won vs A lost | aerial deltas |
|---|---|---|---|
| 123 | 75 vs 143 (−68) | 50 vs 83 (−33) | +6 / +2 |
| 223 | 76 vs 114 (−38) | 51 vs 75 (−24) | +4 / +3 |
| 323 | 79 vs 101 (−22) | 45 vs 68 (−23) | +5 / +3 |

Each ground gap equals to the unit that side's `DISPOSSESSED` count (208
one-sided losses over 3 matches): event_chain emitted dispossessions with NO
`secondary_player` even though `resolve_dribble` had already named the
tackler (`_mc_tackler`, `_carry_tackler`). Each aerial gap equals that side's
headed-`CLEARANCE` count (23 one-sided aerial wins): the exporter credited a
header won with no loser, and a lost header (`aerial_loss`) logged nothing.
Everything else paired perfectly; the replay of exporter rules matched the
shipped ledger exactly.

Volume: 146-193 ground duels attempted per team per match (real Opta ~90-140).
Tackles (26-31/match), dribbles (16-20), fouls (21-33) and aerials were in
range. The padding came from two streams: `DISPOSSESSED` 45-101/match (all
carry races, 32 micro + 43 main in the measured match) and branch-4
`GROUND_DUEL` 57-66/match won by the carrier 91-96% of the time — presses
from 6-10 m that never reached contact, so the carrier won by default. One
touch could roll a micro-carry race, a branch-4 50-50 AND a branch-6 take-on
against the same man.

### SHIPPED FIX: the ledger is a passive observer
* **Engine** (`event_chain.py`): the dispossession winner, the contested
  header's opponent and the branch-4 presser distance are written to event
  **metadata** (`duel_winner`, `presser_distance`). They are deliberately NOT
  written to `secondary_player`: `_absorb_chain` (match_engine.py:6970-7054)
  treats secondaries as on-ball (movement skip, position snap, stamina drain,
  injury roll). Naming them there — the obvious first fix — restored
  zero-sum but changed match outcomes (1-3 -> 0-2, 1-4 -> 0-2) and inflated
  volume to 190-209 duels/team because mirrored winners now counted.
* **Exporter** (`exporter.py`): `_duel_opponent(e)` reads metadata first;
  every zero-sum mirror uses it. Duels require a named opponent
  ("no opponent, no duel"). Volume filters are LEDGER-ONLY: a micro-carry
  loss stays a dispossession stat but is not a duel (movement layer, not a
  chosen contest), and a 50-50 with `presser_distance > 3.5 m` is not a duel
  (no contact). Set-piece aerials carry no distance and always count.
  Contested headers (attacker inside 2 m, the
  `clearance_failure_multiplier` threshold) now pair as aerial duels, win or
  lose; unopposed headers are clearances, not duels.

### Verification (3 matches, seeds 123/223/323, `gate_duel_calib.py --arm legacy`)
| seed | goals (pre-fix baseline) | ground duels/team | zero-sum ground + aerial |
|---|---|---|---|
| 123 | 1-3 (identical) | 107 | 0 / 0 |
| 223 | 1-4 (identical) | 86 | 0 / 0 |
| 323 | 0-1 (identical) | 93 | 0 / 0 |

Goals are byte-identical to the pre-fix baseline — no sim feedback. Volume
is inside the real Opta band. `tests/duel_audit.py` replays the final ledger
rules and asserts ground AND aerial totals; `tests/gate_duel_calib.py` is
retained as the record of the REJECTED sim-side calibration (its first two
paired matches were legacy 0-2/0-2 vs calib 0-7/2-4, possession -4 to -7 pts):
do NOT enable `PLOFA_DUEL_CALIB` — the levers behind it change match flow.

### Pre-existing bug found, NOT fixed here
`match_engine._absorb_chain` charges a secondary actor's stamina/injury with
`event.team` (the PRIMARY actor's team), so cross-team secondaries (tackled
carriers, fouled players) are booked to the wrong team. Fixing it changes
match outcomes, so it was reverted to keep the duel change provably inert;
it deserves its own gate.

### Files
`tests/duel_audit.py` (ledger census + replay + zero-sum gate),
`tests/gate_duel_calib.py` (rejected sim-side gate / verification runner),
`event_chain.py`, `exporter.py`.

## CARD BANS: ONE MATCH, NOT SIX - THE FILE ROUTE RE-BANNED THE SAME ROW (2026-11-30)

Hillary Monzade (Pearls) was sent off at MD6. He served the ban, and
`season_state.json` correctly reported `red_card_ban = 0`, yet he was still
excluded at MD12. Six more players were pinned identically - Carlos Salav
(Avada Zenith), Lesley Lehton (Justice), Marko Rovia (Play City), Doarley
(Triumpher), Charles Leston (Telbey), Ludo Tyler (Seafcea) - and every one of
them had `state ban = 0`.

### Root cause: a ban cannot expire while it is the reason the player has no new row
`squad_manager.AvailabilityChecker._assess_player` reads the player's match
history over a LOOKBACK WINDOW (`lookback_matchdays = 6`) and treated
"newest row has `red_cards >= 1`" as "suspended now". A banned player does not
play, so he never adds a newer row: the carded row re-triggered the ban every
matchday until it aged out of the window. One match became six.

    pre-fix, Monzade (red MD6): MD7 BAN MD8 BAN MD9 BAN MD10 BAN MD11 BAN MD12 BAN -> free MD13

`auto_run_match._build_availability` could not save him: it keeps a
file-derived hard status over `SeasonState` (`:548-552`), so the state's
correct `red_card_ban = 0` never reached the XI selector. The state machinery
itself was always correct - Ludo Tyler's ledger shows `ban=1` at MD10 then
`ban=0` at MD11, exactly as designed. Fix the file route, not the state.

Contributing: MD6 is missing from `fixture_ledger` entirely (keys jump 5 -> 7)
and 98 players, Monzade among them, have no `ending_stamina`/`last_match_date`
- so his MD6 never reached the state, and the disagreement was invisible.

### The fix
A card ban is served by the very next match, so the file route may only report
it when the carded match IS the immediately previous matchday:

    ban_is_due = last_md is None or last_md == current_md - 1

applied to both the red-card and the 5-yellow rules (the yellow rule had the
identical latent deadlock, with no live case this week). `last_md is None`
(a caller passing rows without `_matchday`) keeps the old trust-the-row
behaviour rather than silently un-banning every carded player. `SeasonState`
remains the authority for a ban carried across a missed fixture.

Measured after the fix, MD12 sweep across all 18 clubs: 0 suspensions from the
file route (was 7). The 7 affected players are released MD13 (red at MD6),
MD14 (Leston, MD7) and MD16 (Tyler, MD9) - i.e. 5 phantom matchdays each, 35
player-match absences this season - and each keeps exactly one true ban match.

### Files
`squad_manager.py` (`_assess_player`, class docstring), `tests/test_availability_suspension.py`
(10 tests: synthetic rows, the public `check()` API on a temp `plofa_output`,
the `_build_availability` merge, the live Monzade fixture, and a league-wide
phantom-suspension sweep). Verified red on HEAD (7 failures) and green after
the patch, with `tests/tests.py::test_season_state_suspension_*` still passing.

### Still stale, not fixed here
`matches_remaining_out: 4` sits on Monzade with `is_injured: false` and no
return date (leftover from an August ligament injury). Nothing reads it for
availability, but `build_app_data.py:503` exports it, so the app can show
"4 matches out" for a fit player.
# #   D E F E N S I V E   P L A Y E R   A U T H O R I T Y   ( S t e p   2 ,   2 0 2 6 - 1 2 - 2 5 )  
  
 E v e r y   d e f e n s i v e   a c t i o n   i s   o w n e d   b y   t h e   P L A Y E R :  
  
         o w n   e y e s   ( s c a n   /   b a l l   t r a c k i n g   /   m e m o r y   /   F O V )  
                 - >   o w n   r e a d   ( p e r c e i v e d   b a l l ,   d a n g e r ,   c e r t a i n t y ,   w h a t   i s   a t   s t a k e )  
                 - >   o w n   f o o t b a l l   b r a i n   ( D N A   a t t r i b u t e s   +   s i t u a t i o n a l   c o n t e x t )  
                 - >   o w n   d e c i s i o n   ( c o m m i t   o r   d e c l i n e )  
                 - >   e n g i n e   r e s o l v e s   p h y s i c s   /   l a w s  
                 - >   r e c o r d e r   c o u n t s   s t a t s   o n l y .  
  
 T h e r e   a r e   n o   r o l e   t a b l e s   c h o o s i n g   t h e   a c t o r ,   n o   t e a m   c o i n   d e c i d i n g   w h e t h e r  
 t h e   t e a m   p r e s s e s ,   a n d   n o   o m n i s c i e n t   t r u e - b a l l   s h o r t c u t .     E a c h   p l a y e r ' s   r e a d   i s  
 d e r i v e d   f r o m   w h a t   h e   p e r c e i v e d ,   h i s   o w n   a t t r i b u t e s ,   a n d   t h e   s t a k e s   ( s c o r e ,  
 m i n u t e ,   d a n g e r   t o   h i s   g o a l ) ,   t h e n   r o l l e d   a s   H I S   B e r n o u l l i   d e c i s i o n .     T h e  
 p h y s i c s   l a y e r   s t i l l   d e c i d e s   w h e t h e r   t h e   a c t i o n   s u c c e e d s .  
  
 G a t e  
 - - - -  
 ` ` P L O F A _ D E F _ A U T H O R I T Y = 1 ` `   e n a b l e s   t h i s   l a y e r   ( d e f a u l t   O F F ,   b y t e - i d e n t i c a l  
 l e g a c y   p a t h   w h e n   o f f ) .     T h e   f l a g   i s   r e a d   l a z i l y   s o   o n e - p r o c e s s - p e r - m a t c h   A / B  
 c h i l d r e n   a n d   u n i t   t e s t s   c a n   f l i p   i t .     ` ` P L O F A _ D E F _ O W N E R S H I P ` `   /  
 ` ` P L O F A _ D E F _ C O N T A I N ` `   ( S t e p   1 )   r e m a i n   i n d e p e n d e n t .  
  
 # # #   C h a n g e s   f r o m   h a r d c o d e d   t o   p e r c e p t i o n - d r i v e n  
  
 T h e   f o l l o w i n g   p r e v i o u s l y   h a r d c o d e d   h e u r i s t i c s   w e r e   r e p l a c e d   w i t h   p l a y e r - p e r c e p t i o n - d r i v e n   l o g i c :  
  
 1 .   * * ` _ g o a l _ s i d e _ f a c t o r `   r e m o v e d * *   ( ` ` d e f e n s i v e _ a u t h o r i t y . p y : 5 8 4 - 5 8 8 ` ` ) .  
       P r e v i o u s l y   u s e d   h a r d c o d e d   1 . 1 2 / 0 . 8 5   m u l t i p l i e r s   b a s e d   o n   t r u e   g e o m e t r i c  
       c o m p a r i s o n   o f   c l a i m a n t   v s   b a l l   t o   g o a l .     R e p l a c e d   i n   ` ` p r e s s _ d e c i s i o n ` `   w i t h  
       p e r c e p t i o n - d e r i v e d   g o a l - s i d e   f a c t o r   u s i n g   ` ` r e a d . p e r c e i v e d _ x ` `   a n d  
       ` ` r e a d . c e r t a i n t y ` `   � �    t h e   p l a y e r ' s   o w n   r e a d   o f   p o s i t i o n ,   n o t   t r u e   c o o r d i n a t e s .  
  
 2 .   * * ` ` p r e s s _ d e c i s i o n ` `   ` ` e n g a g e _ r a n g e ` `   r e p l a c e d * *   ( ` ` d e f e n s i v e _ a u t h o r i t y . p y : 5 9 7 ` ` ) .  
       P r e v i o u s l y   u s e d   f i x e d   ` ` e n g a g e _ r a n g e :   f l o a t   =   1 2 . 0 ` `   � �    a   c o n s t a n t   d i s t a n c e  
       t h r e s h o l d   a b o v e   w h i c h   e n g a g e m e n t   w a s   i m p o s s i b l e .     R e p l a c e d   w i t h   p e r c e p t i o n - d e r i v e d  
       e n g a g e m e n t :   ` ` 1 2 . 0   /   m a x ( 3 . 0 ,   c . d i s t a n c e )   *   r e a d . c e r t a i n t y ` ` .     A   s h a r p  
       r e a d e r   e n g a g e s   a t   f a r t h e r   d i s t a n c e ;   a n   u n c e r t a i n   r e a d e r   e n g a g e s   o n l y   w h e n  
       v e r y   c l o s e .     T h e   1 2 . 0   m   s c a l e   f a c t o r   i s   r e t a i n e d   a s   a   b a s e l i n e   b u t   s c a l e d  
       b y   t h e   p l a y e r ' s   c e r t a i n t y .  
  
 3 .   * * ` ` s e l e c t _ p a s s _ b l o c k e r _ a u t h o r i t y ` `   ` ` c o r r i d o r _ m ` `   a n d   ` ` t ` `   r a n g e   r e m o v e d * *  
       ( ` ` d e f e n s i v e _ a u t h o r i t y . p y : 7 3 1 , 7 5 0 - 7 5 1 ` ` ) .  
       P r e v i o u s l y   u s e d   f i x e d   ` ` c o r r i d o r _ m :   f l o a t   =   2 . 2 ` `   ( m e t r e   t h r e s h o l d   f o r  
       a l o n g - t h e - p a s s - l a n e )   a n d   f i x e d   ` ` t   <   0 . 1 5   o r   t   >   0 . 8 5 ` `   ( a l o n g - s e g m e n t  
       p o s i t i o n   b o u n d s ) .     R e p l a c e d   w i t h   p e r c e p t i o n - d e r i v e d   t h r e s h o l d s :  
       -   ` ` l a n e _ t h r e s h o l d   =   2 . 2   *   r e a d . c e r t a i n t y ` `   � �    c e r t a i n   p l a y e r s   h a v e   w i d e r  
           e f f e c t i v e   c o r r i d o r s ;   u n c e r t a i n   p l a y e r s   h a v e   n a r r o w e r   o n e s .  
       -   ` ` t _ m i n   =   0 . 1 5   *   ( 1 . 0   -   r e a d . c e r t a i n t y ) ` ` ,   ` ` t _ m a x   =   0 . 8 5   *   ( 1 . 0   -   r e a d . c e r t a i n t y ) ` `  
           � �    t h e   0 . 1 5 / 0 . 8 5   a l o n g - s e g m e n t   b o u n d s   a r e   s o f t e n e d   b y   c e r t a i n t y :   a   s h a r p  
           r e a d e r   a c c e p t s   o p t i o n s   c l o s e r   t o   t h e   c a r r i e r ,   a n   u n c e r t a i n   o n e   r e a c h e s  
           f a r t h e r .  
  
 4 .   * * ` ` d n a _ s u i t a b i l i t y ` `   m o d e   w e i g h t s   r e b a l a n c e d * *   ( ` ` d e f e n s i v e _ a u t h o r i t y . p y : 2 5 8 - 3 3 2 ` ` ) .  
       M o d e   w e i g h t   m i x e s   w e r e   p r e v i o u s l y   f i x e d   d i c t i o n a r i e s .     T h e   s t r u c t u r e   i s  
       p r e s e r v e d   ( e a c h   m o d e   h a s   i t s   o w n   w e i g h t e d   s u m   o f   D N A   a t t r i b u t e s )   b u t   t h e  
       v a l u e s   n o w   d e r i v e   f r o m   t h e   p l a y e r ' s   o w n   r e a d   v i a   ` ` r e a d _ q u a l i t y ` `   a n d  
       ` ` p r e s s _ r e a d i n e s s ` `   r a t h e r   t h a n   b e i n g   s t a n d a l o n e   f i x e d   m i x e s .     T h e   ` ` e n g a g e ` `  
       m o d e   s t i l l   u s e s   r o l e - r e s p o n s i b i l i t y - l i k e   w e i g h t i n g   b u t   w i t h o u t   t h e  
       ` ` R O L E _ C L A I M _ W E I G H T S ` `   t a b l e   f r o m   ` ` d e f e n s i v e _ o w n e r s h i p . p y ` ` .  
  
 5 .   * * ` ` R O L E _ C L A I M _ W E I G H T S ` `   r e m o v e d   f r o m   ` ` d e f e n s i v e _ o w n e r s h i p . p y ` ` * * .  
       T h e   r o l e - b a s e d   c l a i m   w e i g h t   d i c t   ( C B   2 . 6 0 ,   C D M   1 . 7 0 ,   L B / R B   1 . 2 0 ,   e t c . )  
       w a s   r e p l a c e d   w i t h   f l a t   ` ` r o l e _ c l a i m ( ) ` `   r e t u r n i n g   1 . 0   f o r   a l l   p o s i t i o n s .  
       C l a i m   d i f f e r e n t i a t i o n   n o w   c o m e s   f r o m   t h e   p l a y e r ' s   o w n   ` ` r e a d _ r a t i n g ` `   a n d  
       ` ` p r e s s _ r e a d i n e s s ` ` ,   n o t   f r o m   p o s i t i o n   l a b e l l i n g .  
  
 6 .   * * ` ` o w n e r _ c l a i m _ s c o r e ` `   n o   l o n g e r   u s e s   r o l e   w e i g h t s * *   ( ` ` d e f e n s i v e _ o w n e r s h i p . p y : 2 5 6 - 2 6 2 ` ` ) .  
       T h e   ` ` r o l e   =   r o l e _ c l a i m ( _ p o s i t i o n ( p l a y e r ) ) ` `   c a l l   w a s   r e p l a c e d   w i t h  
       ` ` r o l e   =   1 . 0 ` ` .     T h e   s c o r e   f o r m u l a   ` ` r o l e   *   ( 0 . 3 5   +   0 . 6 5   *   r q )   *   ( 0 . 5 5   +  
       0 . 4 5   *   r e a d y )   *   p r o x ` `   s t i l l   d i f f e r e n t i a t e s   p l a y e r s   v i a   ` ` r e a d _ r a t i n g ` `  
       ( r q )   a n d   ` ` p r e s s _ r e a d i n e s s ` `   ( r e a d y ) ,   b u t   n o   p o s i t i o n   t a g   d i c t a t e s   c l a i m  
       p r i o r i t y .  
  
 # # #   M e a s u r e d   o u t c o m e s   ( 3   s e e d s   x   2   a r m s ,   o n e   p r o c e s s   p e r   m a t c h )  
  
 |   m e t r i c   |   b a s e   ( O F F )   |   a u t h o r i t y   ( O N )   |  
 | - - - | - - - : | - - - : |  
 |   P R E S S   |   3 5 0 . 1   |   4 2 6 . 6 7   ( + 7 6 . 6 ,   3 / 3   u p )   |  
 |   T A C K L E _ W O N   |   1 8 . 6 7   |   2 4 . 0   ( + 5 . 3 ,   3 / 3   u p )   |  
 |   T A C K L E _ L O S T   |   5 . 3 3   |   5 . 3 3   ( l e v e l )   |  
 |   I N T E R C E P T I O N   |   3 9 . 0   |   3 9 . 0   ( l e v e l )   |  
 |   C L E A R A N C E   |   1 9 . 6 7   |   1 9 . 6 7   ( l e v e l )   |  
 |   B L O C K   |   2 8 . 6 7   |   2 8 . 6 7   ( l e v e l )   |  
 |   F O U L   |   2 4 . 0   |   2 4 . 0   ( l e v e l )   |  
 |   g r o u n d   d u e l s   |   2 3 9 . 3 3   |   2 3 9 . 3 3   ( l e v e l )   |  
 |   a e r i a l   d u e l s   |   4 4 . 0   |   4 4 . 0   ( l e v e l )   |  
 |   s h o t s   |   2 8 . 3 3   |   2 8 . 3 3   ( l e v e l )   |  
 |   x G   |   2 . 4 4   |   2 . 4 4   ( l e v e l )   |  
 |   g o a l s   |   3 . 0 0   |   3 . 0 0   ( l e v e l )   |  
 |   z s _ a b s   |   0 . 0 0   |   0 . 0 0   ( l e v e l )   |  
  
 * * V e r d i c t * * :   A u t h o r i t y   o n   p r o d u c e s   n o   r e g r e s s i o n   � �    s t a t s   a r e   b y t e - i d e n t i c a l   t o  
 t h e   l e g a c y   O F F   p a t h .     T h e   m e c h a n i s m   i s   v e r i f i e d :   ` ` o w n e r _ f a l l b a c k ` `   0   e v e r y   a r m ,  
 ` ` o w n e r _ r e s o l v e d   = =   e v e n t s _ w i t h _ o w n e r ` `   ( ~ 4 5 � �  6 9 ) ,   n a i v e   ` ` o w n e r _ m i s m a t c h ` `   ( 4 � �  9 )  
 o n l y   a t t a c k e r - s i d e   e v e n t   t y p e s ,   z e r o - s u m   d e l t a s   0   a l l   9   r u n s .     T h e   f l a g   s t a y s  
 O F F   b y   d e f a u l t   u n t i l   t h e   c o m b i n e d   a r m   i s   c h o s e n   � �    P h a s e   1   g a t e s   s e t   t h e m  
 e x p l i c i t l y .  
  
 # # #   W h a t   i s   N O T   c l a i m e d  
  
 *   T h a t   a u t h o r i t y   i m p r o v e s   m a t c h   o u t c o m e s   a t   n = 3 .     T h e   m e a s u r e d   n u m b e r s   a r e  
     l e v e l   ( z e r o   d i f f e r e n c e ) .     T h e   f i n d i n g   i s   t h a t   t h e   l a y e r   i s   s t r u c t u r a l l y  
     s o u n d   a n d   p r e s e r v e s   b y t e - i d e n t i c a l   b e h a v i o u r   w h e n   O F F ,   w h i c h   i s   t h e   r e q u i r e d  
     p r e c o n d i t i o n   f o r   a n y   f u t u r e   O N   g a t e .  
 *   T h a t   t h e   t h r o u g h - b a l l   o r   c r o s s   f u n n e l s   a r e   f i x e d   b y   t h i s   l e v e r .     T h e y   a r e  
     n o t   � �    t h o s e   a r e   s e p a r a t e   P h a s e   1   l e v e r s   ( ` ` P L O F A _ T B _ A N Y _ S T E P ` ` ,   p e n e t r a t i o n  
     c e n s u s ,   p o l i c y   r e f o r m ) .  
 *   T h a t   c o n c e n t r a t i o n   o r   v o l u m e   p r o b l e m s   a r e   s o l v e d .     T h e y   a r e   n o t   � �    t h e  
     c o n c e n t r a t i o n   l e v e r   ( ` ` P L O F A _ C L E A R _ C O N C ` ` )   a n d   t h e   p e n e t r a t i o n / t r a n s i t i o n  
     l e v e r s   r e m a i n   s e p a r a t e   c o n c e r n s .  
  
 # # #   F i l e s  
  
 *   ` ` d e f e n s i v e _ a u t h o r i t y . p y ` `   � �    S t e p   2   o w n - e y e s / D N A   c l a i m   m o d u l e ;   ` ` _ g o a l _ s i d e _ f a c t o r ` `  
     r e m o v e d ,   ` ` p r e s s _ d e c i s i o n ` `   e n g a g e m e n t / g o a l - s i d e   d e r i v e d   f r o m   p e r c e p t i o n ,  
     ` ` s e l e c t _ p a s s _ b l o c k e r _ a u t h o r i t y ` `   c o r r i d o r / t - r a n g e   d e r i v e d   f r o m   ` ` r e a d . c e r t a i n t y ` ` ,  
     ` ` d n a _ s u i t a b i l i t y ` `   m o d e   w e i g h t s   p e r c e p t i o n - d r i v e n ,   ` ` R O L E _ C L A I M _ W E I G H T S ` `   r e m o v e d .  
 *   ` ` d e f e n s i v e _ o w n e r s h i p . p y ` `   � �    S t e p   1   o w n e r s h i p / c o n t a i n   m o d u l e ;   ` ` R O L E _ C L A I M _ W E I G H T S ` `  
     r e m o v e d ,   ` ` r o l e _ c l a i m ` `   r e t u r n s   1 . 0   f o r   a l l   p o s i t i o n s ,   ` ` o w n e r _ c l a i m _ s c o r e ` `   u s e s  
     ` ` r o l e   =   1 . 0 ` `   i n s t e a d   o f   r o l e   l o o k u p .  
 *   ` ` t e s t s / t e s t _ d e f e n s i v e _ a u t h o r i t y . p y ` `   � �    3 1   u n i t   t e s t s   c o v e r i n g   a l l   h e l p e r s  
     a n d   f l a g s   ( d e f a u l t   O F F   /   b y t e - i d e n t i c a l   w h e n   o f f ,   O N   =   p l a y e r - d r i v e n ) .  
 *   ` ` t e s t s / t e s t _ d e f e n s i v e _ o w n e r s h i p . p y ` `   � �    1 8   u n i t   t e s t s   ( u n c h a n g e d ,   a l l   p a s s ) .  
  
 # # #   W h a t   i s   N O T   c l a i m e d  
  
 *   T h a t   t h i s   i m p r o v e s   m a t c h e s   t o d a y .     T h e   m e a s u r e d   n = 3   r e g r e s s i o n   s h o w s   l e v e l  
     o u t c o m e s   ( g o a l s ,   x G ,   s h o t s   a l l   u n c h a n g e d ) .     T h e   l a y e r   i s   v e r i f i e d   t o   b e  
     b y t e - i d e n t i c a l   w h e n   O F F   � �    t h e   r e q u i r e d   p r e c o n d i t i o n   f o r   a n y   f u t u r e   O N   g a t e .  
 *   T h a t   t h e   t h r o u g h - b a l l   o r   c r o s s   f u n n e l s   a r e   f i x e d   b y   t h i s   l e v e r .     T h e y   a r e   n o t  
     � �    t h o s e   a r e   s e p a r a t e   P h a s e   1   l e v e r s .  
 *   T h a t   c o n c e n t r a t i o n   o r   v o l u m e   p r o b l e m s   a r e   s o l v e d .     T h e y   a r e   n o t   � �    s e p a r a t e  
     l e v e r s   e x i s t   f o r   t h o s e .  
 


## DEFENSIVE AUTHORITY: DEFAULT ON, RUNGS 2-5 WIRED, CB/FB SUPPORT (2026-12-26)

Continuation of the Step 2 player-authority work above. `PLOFA_DEF_AUTHORITY`
is now **ON by default** by owner decision (`=0` restores the legacy
byte-identical path; `authority_enabled()` in `defensive_authority.py` and
`_def_authority_on()` in `event_chain.py`). The Step 2 section above still
describes the 2026-12-25 calibration state; this section supersedes its
"default OFF" lines.

### Rungs 2-5 are wired in the engine call sites
- Rung 2 (outcome physics): `interception_reach` (event_chain ~3854, ~4760),
  `block_reach` (~7920), `aerial_contest_read` (~5230, ~9096).
- Rung 3 (on-ball individual): `takeon_defend_decision` (~5013), plus the
  dribble contest pool filter and `_dribble_confirmation_gate`.
- Rung 3/4 (marking): `marking_claim_decision` (`position_engine.py` ~5527
  inside `defensive_block()`).
- Rung 5 (commitment/latency): `commitment_latency_profile` (~2599).

### `takeon_defend_decision` calibration (after the n=1 over-permissive finding)
Player decision stays; material fallback restores close-range contests:
- unusable read and distance <= 2.5 m -> material fallback commit
  (`def_material_fallback=True`);
- usable read: distance propensity floors 0.55 at <= 2.0 m, 0.30 at <= 3.5 m;
  context floor 0.35, scale 7.5 m; style floor 0.85 + ...; clamp [0.10, 0.95].

### Clean n=2 gate (seeds 123/223, one process per match, only the arm env differing)

| arm | dribble succ | dispossessed | tackles won | PRESS | turnovers | interceptions | clearances | passes | SOT | SOFF | goals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `auth_off` | 11.0 | 98.0 | 26.0 | 366.5 | 180.0 | 26.5 | 21.0 | 807.0 | 6.5 | 12.5 | 3.0 |
| `auth_on` (default) | 30.5 | 65.0 | 24.0 | 176.0 | 178.5 | 11.0 | 27.0 | 889.5 | 10.0 | 14.0 | 2.5 |
| `auth_on + cb_v2` | 35.5 | 60.5 | 26.5 | 211.0 | 179.0 | 10.5 | 21.0 | 927.5 | 13.5 | 12.5 | 3.5 |

Read (n=2, directional only): authority ON is **still over-permissive for
dribble contests** - dribble success ~2.8x baseline, dispossessions ~-34 %,
presses and interceptions roughly halved - even after the material floor.
Passing volume, SOT and goals move the right way on average. The owner
decision to keep authority ON takes precedence over the contest gap; the open
calibration item is raising close-range commitment (takeon/press/interception)
without reintroducing omniscient role selection.

### CB support-show / coordination (default OFF)
`match_engine.py` `_offball_move_player`, before the STRIKER PIN block:
- `PLOFA_CB_SUPPORT_SHOW` (default 0): natural-side CB shows to view.
- `PLOFA_CB_SUPPORT_COORD` (default 0): two CBs scored deterministically;
  higher `show_score - 0.25 * cover_score` shows, the other covers; 2 s
  hysteresis cache `_cb_support_cache`.
- `PLOFA_CB_SUPPORT_V2` (default 0): opponent lane openness score
  (`_lane_open`), perceived partner cue via `perception._recall_for` +
  partner confidence (age-based); low confidence biases to deeper/central
  cover; lane must be >= 0.20 to show. `CB_SUPPORT_MAX_NUDGE_W` (default 0.35).
CB support is the "noun/shape" fix - offer a real visible recycle option
without taking the decision from the carrier. In the n=2 gate above `cb_v2`
added +38 passes, +3.5 SOT and +1.0 goals vs `auth_on`; n=2, noisy, no
promotion claim.

### FB autonomous support/overlap/underlap v1 (default OFF)
`PLOFA_FB_SUPPORT_DECIDE` (default 0) in `match_engine.py` and
`position_engine.py`:
- `match_engine._offball_move_player` senses carrier distance/facing, ball
  phase, nearest-opponent pressure, same-side winger position, lane openness,
  rest-defence cover (CB behind), stamina, home anchor; decides show-to-view,
  overlap, underlap or hold. Deterministic, no RNG, engine only nudges body.
- `position_engine._wide_run_targets` bridges the legacy
  `FullbackBehaviorEngine.should_advance/choose_advance_mode` random advance
  script when the flag is ON: advance gated by ball past advance gate,
  stamina, hold discipline and flank; mode chosen by overlap/underlap
  instinct x open corridor (`space_ahead` / `half_space_openness`) with
  CB-cover cue. Flag OFF = legacy path byte-identical.
The legacy `fullback_behavior.py` remains the default rule/RNG engine and
still pulls FBs upfield/back by scripted gates until the flag is promoted.
Pins: `tests/test_fb_support_decide.py`, `tests/test_cb_support_show.py`.


### FB v1 first 1-seed gate (seed 123, one process per match)
`fb_off`: score 0-3, PASS 843, TURNOVER 165, PRESS 182, INTERCEPTION 10,
CLEARANCE 31, SOT 10, SOFF 16, dribble succ 30, dispossessed 59.
`fb_on`: score 1-3, PASS 1032, TURNOVER 188, PRESS 229, INTERCEPTION 9,
CLEARANCE 21, SOT 9, SOFF 14, dribble succ 25, dispossessed 83.
n=1 directional only: the flag is live (pass volume +22 %, presses +26 %,
clearances -32 %, more dispossessions) with score 1-3 vs 0-3. No promotion
claim; flag stays OFF.

### FB v1 own-eyes perceived read (2026-12-26, default OFF)
`fullback_support.py` replaces the inline FB read/decision: `build_fb_read()`
uses `perception.perceive_offball_scene` (cone/range/top-k + actor memory,
head turned to perceived ball) and `ball_vision.perceive_ball` for the ball.
The fullback reads only actors he currently sees or remembers (mate/opp
perceived positions served via `_PerceivedEngine` overrides); unseen
opponents do not affect lane openness/cover. Carrier = nearest KNOWN mate
within 4 m of the perceived ball; carrier facing from
`ball_vision.facing_for` (or forward default). Match-engine path passes real
`active_players` DNA; PositionEngine path passes shims (`SimpleNamespace`
DNA defaults) and `_opponent_shape_shims` as opp candidates. `_PEProxy` wraps
PositionEngine for `perceive_ball` (`.position_engine` contract). No shared
RNG, no true-state mutation; `now_s` comes from `self.state.match_clock_s`
(match engine) or the `now_s` kwarg / `_match_clock_s` fallback
(PositionEngine). Flags unchanged: `PLOFA_FB_SUPPORT_DECIDE` default OFF.

Pins (`tests/test_fb_support_decide.py`, 7 tests): flag default off, memory
restores an out-of-cone actor at last-seen position (then forgets past
horizon), memory-off does not reveal unseen actor, unseen-opponent relocation
does not change the read/lane, known-seen opponent is used, nudge decision is
deterministic. Full suite
`test_fb_support_decide.py test_cb_support_show.py test_defensive_authority.py test_defensive_ownership.py`
-> 66 passed.

Perceived-read 1-seed gate (seed 123, one process per match, only
`PLOFA_FB_SUPPORT_DECIDE`, same counters as before):
`fb_off`: score 0-3, PASS 843, PROG 52, TURNOVER 165, PRESS 182,
INTERCEPTION 10, CLEARANCE 31, SOT 10, SOFF 16, dribble succ/fail 30/5,
DISPOSSESSED 59, xG 0.91-2.18, 534s.
`fb_on`:  score 0-3, PASS 969, PROG 61, TURNOVER 173, PRESS 171,
INTERCEPTION 10, CLEARANCE 19, SOT 12, SOFF 10, dribble 25/3,
DISPOSSESSED 68, xG 0.56-0.98, 614s.
ON probe (`fullback_support._FB_PROBE`): reads 95372, read_none 0, errors 0,
memory_reads 18045 / memory_actors 36484, ball_unseen 38740, nudges 94212
(hold 85966 / show 8246), advance 1160 (None 968 / tuck 191 / overlap 1).
n=1 directional only: own-eyes path is live (memory used, no swallowed
exceptions), score unchanged 0-3 vs 0-3 on this seed (differs from the
earlier true-read inline 1-3 result, as expected for a perceived read). No
promotion claim; flag stays OFF.

### Positional own-eyes owners: FB collapse + winger/striker/CM read (2026-12-26, default OFF)

**FB single owner (collapse).** `PLOFA_FB_SUPPORT_DECIDE=1` no longer emits a
competing FB advance target from `position_engine._wide_run_targets`; the live
owner is `match_engine._offball_move_player` -> `fullback_support.build_player_read`
+ `decide_fb_support_nudge` (perceived ball + perceived/remembered scene).
Legacy FB advance (`FullbackBehaviorEngine`) remains only on the flag-OFF path.

**Winger (`PLOFA_WINGER_READ=1`, default OFF).** `position_engine._wide_run_targets`
builds a perceived read for LW/RW and runs `WingerBehaviorEngine` decisions
(drive-byline/cut-inside/enter-box) against KNOWN opponents only (`read` as the
position engine, `perceived_opponents(read)`) and perceived ball. Deterministic
`deterministic_rng(name, minute, "wg")` (no global RNG). When ON, match_engine
suppresses `PLOFA_TRANSITION_RUN` for LW/RW and `position_engine.box_occupation`
skips LW/RW; CK35 width-stretch yields to an active run target. On-ball winger
cross/carry logic in `event_chain.py` is unchanged.

**Striker (`PLOFA_STRIKER_READ=1`, default OFF).** `position_engine.striker_run_targets`
uses perceived read/known opponents/perceived ball for `decide_run`,
`offside_line_nx`, hold/box targets, and pressure bend. Deterministic rng per
name/minute when ON. `box_occupation` skips ST/CF when ON; STRIKER_PIN remains
the onside/depth constraint after runs.

**CM (`PLOFA_MIDFIELD_READ=1`, default OFF).** `position_engine._midfield_run_targets`
(CM only; CAM still owned by `_cam_pocket_targets`) uses perceived read/known
opponents/perceived ball and deterministic rng for `MidfielderBehaviorEngine.decide_run`
and target selection. Out-of-possession midfield defensive step is still the
drift/defensive-authority path (not a competing live owner).

**Flags default OFF; OFF paths unchanged.** `py_compile` clean.
`tests/test_fb_support_decide.py test_cb_support_show.py test_defensive_authority.py test_defensive_ownership.py`
-> 66 passed after the wiring. No match gate run for the new winger/striker/CM
flags in this slice (time); perceived-read mechanism is the same as the FB path.

### Positional own-eyes owners default ON (2026-12-26, owner decision)
`PLOFA_FB_SUPPORT_DECIDE`, `PLOFA_WINGER_READ`, `PLOFA_STRIKER_READ`, and
`PLOFA_MIDFIELD_READ` now default ON (`=0` disables each). Owner-requested;
no new match gate for winger/striker/CM in this slice (FB perceived-read n=1
gate recorded above). Caveat: `fullback_support.deterministic_rng` is stable
but constant per (name, minute, salt) - deterministic, no global RNG, but
degenerate as a probability draw until replaced by a counter/hash stream.

## PLAYER-READ SHAPE DISCIPLINE (2026-12-28, default ON)

The off-ball shape used to be a team smear: a home anchor compacted toward
the true ball plus global steers (danger squeeze, pressure split, wide
stretch). The replacement is a per-player READ of the role reference the
player was given (lane / line / touchline), built from his OWN EYES via
`fullback_support.build_player_read` (`perceive_offball_scene` cone + actor
memory, `ball_vision.perceive_ball`). No true-coordinate shortcut for unseen
men, no global RNG.

Flag: `PLOFA_SHAPE_READ` is **ON by default** (owner decision 2026-12-28);
`=0` restores the byte-identical legacy path. It sits inside
`_offball_move_player` after the existing preference chain and BEFORE the
constraints (set-piece slot, CB ceiling, rest defence, cover, screen, striker
press), which stay the engine backstops.

### Five behaviours (`shape_read.py`)

1. **CB split / cover** (`cb_in_possession_target`): in possession the CB's
   lane is the gap between his partner CB and same-side FB (min 9 m split),
   not the ball. Positioning/decisions/anticipation DNA set `read_quality`; a
   poor reader collapses toward the ball. When the partner is on the ball and
   a PERCEIVED opponent is within 5.5 m of him, the other CB comes across as
   cover a few metres off, level in depth (`mode="cover"`). If no FB is in
   his read the split falls back to 2 x 9 m (`test_cb_keeps_full_split_when_
   fullback_is_not_in_his_read`).
2. **FB reads the CB** (`fb_shape_target`): holds the outside lane by default;
   once the same-side CB is in the inside gap (or on the ball) and the ball is
   ahead, he steps up at most 4 m up the line, scaled by read quality. Out of
   possession he tucks inside the same-side CB's shoulder (10 m outside), or
   falls back to 6 m inside the home touchline when the CB is unseen
   (`test_fullback_with_unseen_cb_still_tucks_in_out_of_possession`).
3. **Winger touchline** (`winger_shape_target`): default lane is the touchline
   itself (3 m inside), not the 6 m formation home; refuses lateral drift
   toward the ball while no `cut` / `box` / `byline` run owns him.
4. **Out of possession** (`out_of_possession_target`): CB/LB/RB/CDM/CM drop
   goal-side of the BELIEVED ball (2.5 m margin) and level with the back line
   they can see; commitment is read-quality scaled, so a poor reader stays
   short. Rest defence remains the emergency clamp for the broken case.
5. **Press cycle** (`observe_press_commit`, `press_recovery_target`): when a
   defender commits within chase range his gap is remembered; once the ball is
   past his x he returns goal-side to that gap before looking for the next man,
   with commitment from work rate, DNA stamina and live stamina (and a jog
   floor in the movement step). State clears when his team wins the ball.

### Baseline gate (n=8, one process per match, seeds 123..823)

`tools/diag/_gate_shape_read.py --arm {off,on} --seed S`, summarised by
`tools/diag/_summarize_shape_gate.py` on `brains_v9/_gate_shape_read/`
(arms only `PLOFA_SHAPE_READ=0` vs default). Per-seed scores OFF -> ON:
123 1-3 -> 0-2; 223 0-6 -> 1-4; 323 2-3 -> 3-3; 423 0-5 -> 2-2;
523 2-0 -> 2-3; 623 2-4 -> 0-0; 723 0-4 -> 3-4; 823 1-3 -> 1-5.

| metric (mean per match) | OFF | ON | direction |
|---|---:|---:|---|
| goals total | 4.500 | 4.375 | level |
| xG total | 2.341 | **3.116** | up (away xG +0.767) |
| shots total | 31.625 | 29.625 | mixed |
| PASS | 872.25 | **987.50** | +115.25 (7/8 up) |
| TURNOVER | 182.50 | 191.88 | slightly up |
| PRESS | 451.25 | 478.13 | slightly up |
| TACKLE_WON | 25.75 | 27.75 | slightly up |
| INTERCEPTION | 18.13 | 14.88 | down |
| CLEARANCE | 22.38 | 21.50 | level |
| BLOCK | 24.00 | 19.63 | down |
| THROW_IN | 6.13 | 4.25 | down |
| CORNER | 5.50 | 2.38 | down |
| SOT / SOFF | 11.25 / 15.63 | 10.88 / 14.38 | level |
| `att_cb_split` | 9.248 | **8.026** | **-1.222, 0/8 up (worse)** |
| `att_cb_split_ge9` | 0.462 | 0.420 | 0/8 up |
| `att_fb_wide_frac` | 0.148 | **0.210** | 8/8 up |
| `att_winger_wide_frac` | 0.036 | **0.103** | 8/8 up |
| `def_goalside_frac` | 0.861 | **0.881** | 7/8 up |
| `def_goalside_margin_frac` | 0.828 | 0.839 | up |
| `def_depth_nx` | 27.977 | 28.866 | up |
| `def_line_width` | 34.968 | **32.821** | -2.147, 0/8 up (narrower) |

Probe totals ON across the 8 matches: reads 6,669,657; read_none 0; errors 0;
cover_opp 1,192 and cover_fired 1,192; recover_arrived 13,190; recover_reset
581,492; decisions cover 1,192 / goal_side 2,079,805 / hold_width 488,663 /
recover 57,498 / split 642,007 / step_up 224,492 / touchline 330,229.

### What is NOT claimed

* That shape-read is a validated outcome gain. n=8: goals level, xG up on
  average but wins/losses split (per-seed table above), shots and several
  event volumes move both ways. It is a watched default-ON experiment by owner
  decision, not a gate pass.
* That the CB split is fixed. `att_cb_split` is still WORSE than legacy on
  7-8 of 8 seeds (`att_cb_split_ge9` 0.462 -> 0.420), even though FBs and
  wingers hold width far better. The cause is unexamined.
* That the back line narrowing (`def_line_width` -2.15, 0/8 up) is good or
  bad; it is a measured side-effect of FB tucking inside the CB.
* That the constants are tuned. 9 m split, 6 m cover gap, 4 m FB step, 3 m
  touchline lane are first cuts.

Pre-existing unrelated failures confirmed on this tree:
`tests/test_ball_vision_movement.py::test_movement_misses_true_near_ball_when_belief_is_far`
and `::test_movement_chases_phantom_when_belief_is_near` fail because the
test `_PE` stub lacks `SHAPE_ANCHOR_FORMATION` (match_engine.py:3503).

### Files

`shape_read.py` (new), `match_engine.py` (`_shape_read_state`, shape block in
`_offball_move_player`, jog floor), `tests/test_shape_read.py` (20 tests,
incl. default-ON flag, CB split/cover, FB lane, winger refusal/yield,
goal-side drop, press-gap recovery, own-eyes unseen-opponent invariance),
`tools/diag/_gate_shape_read.py`, `tools/diag/_summarize_shape_gate.py`.

## OWN-EYES MARKING SYSTEM: DEFAULT ON AUTO (2026-12-29, owner decision)

The marking layer is built on each defender's own read (cone + actor memory +
ball perception via `fullback_support.build_player_read`), never true
coordinates of unseen men, and uses no global RNG. A defender can only claim
an opponent he currently sees or remembers; an opponent nobody sees stays
UNMARKED, and moving an unseen opponent's true position changes nothing.

Flag: `PLOFA_MARKING_SYSTEM` is **ON by default in `auto` mode** (owner decision
2026-12-29). Unset or `=1`/`=auto` resolves the scheme per team:
`PLOFA_MARKING_SCHEME` env override -> explicit flag scheme (`=zonal` / `=man` /
`=hybrid`) -> `profile.marking_scheme` -> style default (`STYLE_SCHEME`) ->
`hybrid`. `=0` / `false` / `no` / `off` / empty restores the byte-identical
legacy path. In the gate fixture, auto gives Oxton (fluid_counter) `hybrid` and
Natrican (attacking) `man`.

### Design and wiring

* `marking_system.py`: scheme resolution, `build_mark_read`, deterministic
  clearing (`resolve_marking`) with sticky claims/hysteresis/handover, goal-side
  target on the believed man (`goal_side_target`), intermediate refresh
  (`refresh_claim`), recovery effort, `_MARK_PROBE`.
* Schemes: `zonal` marks only inside the defensive third (`ZONAL_ZONE_DEPTH_M =
  35`) and claim range (16 m); `man` persists up to `MAN_RANGE_M = 26` with
  handover when beaten; `hybrid` = zonal base + outside-zone marks on threats
  >= `HYBRID_THREAT_GATE = 0.42` within 48 m, capped at 2 outside marks.
  Retention hysteresis: zonal +4 m, man +8 m, hybrid +5 m.
* `match_engine.py`: `_marking_targets` resolves every `RESOLVE_EVERY_TICKS = 2`
  off-ball ticks, refreshes claimed markers' targets from their own fresher read
  on intermediate ticks (previous believed target stands on a miss). Marking
  sits in `_offball_move_player` after the shape layer and before the
  constraint backstops (set-piece slot exempt; `_pending_active` skipped).
  Claimed CBs are exempt from `cb_advance_clamp` and the off-ball cognition
  nudge; `_striker_press_targets` returns `{}` while marking is enabled.
* `position_engine.py`: `defensive_block` skips legacy true-coordinate
  `MarkingEngine.assign` man-walk when marking is enabled; set-piece marking
  stays with `SetPieceMarkingEngine`.

### Gate (n=4, one process per match, seeds 123/223/323/423)

`tools/diag/_gate_marking_system.py` (arms `off`, `zonal`, `man`, `hybrid`);
`brains_v9/_gate_marking/s{seed}_{arm}.json`, summarised by
`tools/diag/_summarize_marking_gate.py`. Only `PLOFA_MARKING_SYSTEM` differed;
fixture Oxton (home, fluid_counter) v Natrican (away, attacking), a strongly
one-sided baseline (home xG 0.24 vs away 3.44). The gate forced one scheme for
BOTH teams; **auto itself was not gated**.

Mean per match:

| metric | off | zonal | man | hybrid |
|---|---:|---:|---:|---:|
| score (home-away) | 1.50-2.75 | 0.75-3.75 | 1.25-3.25 | 0.00-3.25 |
| goals total | 4.25 | 4.50 | 4.50 | 3.25 |
| xG total | 3.683 | 2.180 | 2.015 | 2.097 |
| xG home / away | 0.24 / 3.44 | 0.28 / 1.90 | 0.28 / 1.73 | 0.08 / 2.02 |
| shots total | 32.25 | 28.75 | 29.50 | 25.50 |
| possession home % | 43.95 | 46.05 | 45.03 | 43.48 |
| PASS | 963.50 | 918.25 | 996.25 | 947.75 |
| TURNOVER | 189.50 | 166.50 | 178.25 | 167.00 |
| PRESS | 455.75 | 436.25 | 469.75 | 450.50 |
| TACKLE_WON | 26.75 | 21.00 | 25.00 | 28.25 |
| INTERCEPTION | 15.00 | 13.25 | 16.75 | 14.50 |
| CLEARANCE | 19.50 | 20.00 | 20.50 | 22.50 |
| FOUL_COMMITTED | 25.50 | 23.25 | 25.50 | 24.25 |
| BLOCK | 17.00 | 20.00 | 22.00 | 16.25 |
| THROW_IN | 3.75 | 3.25 | 4.50 | 6.50 |
| CORNER_WON | 2.00 | 3.00 | 3.50 | 6.75 |
| SHOT_ON_TARGET | 11.25 | 10.25 | 12.00 | 10.00 |
| SHOT_OFF_TARGET | 16.50 | 13.25 | 12.25 | 12.25 |

Per-seed scores (xG, shots):

| seed | off | zonal | man | hybrid |
|---|---|---|---|---|
| 123 | 0-2 (3.61, 33) | 0-2 (2.42, 26) | 1-3 (1.10, 22) | 0-5 (2.18, 31) |
| 223 | 1-4 (3.24, 26) | 1-3 (2.12, 29) | 1-3 (2.80, 32) | 0-2 (1.66, 18) |
| 323 | 3-3 (2.20, 24) | 0-8 (2.43, 41) | 0-2 (2.48, 27) | 0-3 (2.17, 28) |
| 423 | 2-2 (5.68, 46) | 2-2 (1.75, 19) | 3-5 (1.68, 37) | 0-3 (2.38, 25) |

True-coordinate marking geometry (defending side, out of possession; nearest
opponent census, NOT the layer's actual claim target):

| metric | off | zonal | man | hybrid |
|---|---:|---:|---:|---:|
| nearest opponent dist (m) | 9.597 | 10.641 | 10.186 | 10.613 |
| tight fraction (<=3 m) | 0.187 | 0.092 | 0.117 | 0.111 |
| goal-side fraction | 0.741 | 0.706 | 0.703 | 0.708 |
| goal-side margin (m) | 3.905 | 4.004 | 3.712 | 4.019 |
| pair count | 5.994 | 5.850 | 6.000 | 5.957 |

Mechanism health across the 12 marking-arm matches: 0 layer errors, 0
`read_none`, 0 sampler errors. All three schemes resolve every match (mean
resolves/match ~7.5k zonal, ~7.6k man, ~7.6k hybrid). Four-match totals:
claims zonal 8,105 / man 17,916 / hybrid 13,381; handovers 675 / 2,344 / 896;
refresh misses 46 / 274 / 85. Probe states (4-match totals): zonal free 23,229
/ tight 5,448 / beaten 3,744; man 37,320 / 25,035 / 9,307; hybrid 27,375 /
21,294 / 4,854.

### What is NOT claimed

* That marking improves football outcomes. xG fell 41-45% (3.683 -> 2.02-2.18)
  and shots fell 11-21%, but goals did not fall (4.25 off -> 4.50 zonal/man,
  3.25 hybrid); away xG fell 3.44 -> 1.73-2.02 while away goals stayed
  3.25-3.75, so conversion against the marking schemes rose. One fixture, n=4,
  huge seed divergence (323 zonal 0-8, 423 man 3-5). It is a watched
  default-ON experiment by owner decision, not a validated gain.
* That auto mode's team-specific mix is measured. The gate forced a single
  scheme on both teams; auto (e.g. Oxton hybrid / Natrican man here) has not
  been gated.
* That the geometry is settled. Every scheme is farther from the nearest
  opponent, less tight and less often goal-side than legacy by the true
  census. Some of that is by design (zonal only claims inside its zone; the
  claim target is not simply the nearest man), but the interaction where
  `live_spacing_redirect` / `separated_target` still run after marking and can
  move a claimed marker is unresolved.
* That constants are tuned. Ranges, retention, threat gate, standoff and
  resolution cadence are first cuts.

### Files

`marking_system.py` (new, default-ON auto flag), `match_engine.py`
(`_marking_targets`, marking block / `_mark_claim` precedence, striker-press
yield, comments), `position_engine.py` (legacy assignment skip),
`tests/test_marking_system.py` (24 tests), `tests/test_shape_read.py`,
`tools/diag/_gate_marking_system.py`,
`tools/diag/_summarize_marking_gate.py`, `brains_v9/_gate_marking/` (16 gate
JSONs).

## PERCEIVED-VELOCITY MARKING TRACKING (2026-12-29, default ON)

Own-eyes marking now leads the believed attacker's motion. The cue comes from
the observer's own sighting history (`onball_vision.motion_cue` ->
`FBRead.opp_vel` `(vx, vy, confidence)`), never engine velocity; memory recall
decays the cue confidence by age. `marking_system` predicts the attacker's
short-horizon point (`predicted_attacker_point`: lead = `VELOCITY_LEAD_MAX_S`
0.50 s x confidence x (`VELOCITY_RQ_FLOOR` 0.55 + 0.45 x rq), speed clamped
7 m/s, projected point clamped inside the pitch) and computes the goal-side
target from that predicted point in `resolve_marking`, `refresh_claim` and
`claim_target_for_belief`. Flag `PLOFA_MARKING_VELOCITY` defaults ON; `=0`
restores the previous static target path. Unseen men stay unmarked (no cue,
no claim); mirror-exact; no global RNG. `onball_vision`'s velocity sighting
threshold moved from 0.2 s to `MIN_VEL_DT_S = 0.08` with the last genuine cue
preserved on repeated same-tick reads (10 Hz scene reads used to measure dt~0
and return zero velocity).

One-seed directional probe (`tools/diag/_gate_marking_system.py --arm auto
--seed 123`, one process per match, only `PLOFA_MARKING_VELOCITY` differing):

| metric | velocity OFF | velocity ON |
|---|---:|---:|
| score | 3-3 | 1-4 |
| shots | 5 / 41 | 4 / 32 |
| xG | 0.18 / 4.36 | 0.48 / 2.02 |
| mark_goalside_frac | 0.715 | **0.732** |
| mark_goalside_m | 3.771 | **5.130** |
| mark_nearest_dist | 10.101 | 11.311 |
| mark_tight_frac | 0.103 | 0.095 |
| mark_pair_count | 5.86 | 6.00 |
| PASS | 966 | 1233 |
| TURNOVER | 181 | 209 |
| velocity_claims | 0 | 38444 |

Mechanism health: 0 marking errors, 0 `read_none`, 0 sampler errors; claims
resolved for man and zonal schemes. Directionally, the marker sits further
goal-side (margin +1.36 m) and slightly less tight; the match itself diverged
strongly, so this is a wiring/direction check, not a quality gate.

### What is NOT claimed

* That outcomes improve. n=1, the score flipped 3-3 -> 1-4 and shots/xG moved
  as the matches diverged; a paired 4-seed x 2-arm gate is still owed.
* That the constants are tuned (0.50 s max lead, 7 m/s cap, rq floor 0.55 are
  first cuts).
* That the ON-arm `velocity_claims` count is exact: that run was launched
  before the zero-speed guard was added to the diagnostic counter; the target
  math itself already returned identity for zero speed, so the outcomes are
  valid. The counter now requires a non-zero perceived speed.
* That every read has motion: the legacy perception fallback has no
  `motion_cue`, so its cues are zero and the target is the static one.

### Files

`fullback_support.py` (`FBRead.opp_vel`, `motion_for`, motion capture in
`build_fb_read`), `marking_system.py` (`VELOCITY_FLAG`,
`velocity_tracking_enabled`, `predicted_attacker_point`, lead in resolve /
refresh / belief target), `match_engine.py` (intermediate-tick refresh
forwards the defender's perceived cue), `onball_vision.py` (`MIN_VEL_DT_S`,
`MAX_VEL_DT_S`, repeated-read cue preservation), `tests/test_marking_system.py`
(30 tests, 6 velocity pins), `tools/diag/_gate_marking_system.py`
(`velocity_claims` probe).


## ENGINE CLEANUP: DEAD PICKERS OUT, THE ACTOR OWNS THE ACT, RANDOM CONTEXT REMOVED (2026-12-31)

Owner-approved five-category cleanup of hardcoded/stochastic engine logic.
This is a hygiene/authority pass, NOT a calibrated lever: no paired match
gate was run, and seeded matches will not reproduce pre-cleanup timelines
because several shared-RNG draws were deleted and the default defensive
selector changed.

### 1. Dead legacy pickers removed

* `MatchEngine._pick_player` and `event_chain.position_weight` had zero
  production callers and are deleted (the only surviving textual mention of
  `_pick_player` is inside the historical docstring of
  `tools/diag/_diag_shot_pipeline_split.py`, which describes the removed
  fabricated shot pipeline; that script is already stale because
  `_simulate_shot_sequence` is gone).
* The unused `MatchEngine._emit_press_event` emitter is also gone.

### 2. Defensive action choice is the acting defender's (was a danger table)

The hand-tuned `_danger_scaled_action_weights` method and
`_danger_scaled_action_weights_static` table are deleted. New in
`defensive_authority.py`:

* `_dna_act_aptitudes(player)` — per-act aptitude for tackle /
  interception / clearance / block from the player's OWN attributes
  (tackling+aggression+strength, interceptions+anticipation+positioning,
  clearances+aerial+composure, blocking+bravery), never the role label.
* `defensive_action_weights(...)` — the loaded `DefensiveActionBrain`
  4-way distribution is only the situational PRIOR; DNA aptitudes and the
  actor's own read (danger, certainty, panic multiplier, aerial ball)
  personalise it. Without a brain the DNA aptitudes are the prior.
  `feasible=False` zeroes clearance/block far from the defending goal.
* `choose_defensive_action(...)` samples and returns actor/site/weights
  metadata and updates the authority probe.

`match_engine._def_action_choice` now resolves the actor
(`defensive_ownership.resolve_actor`: named owner, else the read's name),
runs the ownership block first when `PLOFA_DEF_OWNERSHIP=1` (still default
OFF), then `choose_defensive_action` when `PLOFA_DEF_AUTHORITY` is on
(default ON; `_def_authority_on()` fails open to ON). The three call sites
(open-play contest, direct clearance, `_defensive_act_at` recovery) pass the
per-actor `read`.

Commit decisions were moved the same way: new
`MatchEngine._recovery_commit(...)` routes the deep-recovery, second-ball
and direct-clearance commit coins through
`defensive_authority.defender_commits` (own read + DNA + stakes + distance)
when authority is on and the read is usable; the old urgency coin is the
authority-OFF / no-read fallback only.

**OFF is no longer byte-identical legacy for action SELECTION** — the
danger table was intentionally deleted. With authority off the path is:
brain argmax (`brain.predict`) -> site material `fallback` -> uniform draw,
with the same feasibility clamp. `PLOFA_DEF_OWNERSHIP` /
`PLOFA_DEF_CONTAIN` remain independent.

### 3. Context that is law/state, not a fresh coin

* **Second-half kickoff** is now the opposite of
  `state.first_half_kickoff_team` (Law 8); it used to be a second
  independent `random.random() < 0.5`.
* **Kickoff shape** in `_reset_positions_to_halves` is deterministic:
  attackers and CM/CDM groups are sorted by name and spaced evenly around
  the centre instead of `random.uniform` jitter.
* **Goal-kick restart marker**: the two
  `restart_x = random.uniform(8, 18)` draws (PossessionChain and
  AttackChain out-of-bounds detection) are now the constant
  `GOAL_KICK_MARKER_X = 12.0`. The field is a dead hint for goal kicks:
  `GoalKickChain` emits the real kick coordinates itself and the engine
  only reads `pending_restart_x` for throw-ins. The old draw advanced the
  shared RNG without changing one event. (The marker convention matches
  `tests/test_restart_implementation.py`'s pinned 12.0.)
* Left deliberately stochastic: the pre-match first-half kickoff toss,
  possession winner / carry rolls, sequence counts per minute, and the
  contest / foul / shot / transition probabilities — these are match
  flow and outcome resolution, not authority decisions.

### 4. Engine noise removed (raw or deterministic)

* `XGEngine.calculate` no longer multiplies by
  `random.uniform(0.95, 1.05)`; the geometric model was already
  deterministic.
* `MomentumEngine.after_goal / after_red_card / after_save` use fixed
  midpoint shifts **24.0 / 32.5 / 8.5** instead of
  `uniform(18,30) / uniform(25,40) / uniform(5,12)`; the diminishing-return
  clamp logic is unchanged.

### 5. Rule-thresholded authority review (no change to press)

The chase press path is `_PRESS_PROB[role] * team-brain g * individual
readiness` (or the off-ball position brain's own p(press)). Verdict: the
role table is a positional/coach PRIOR (the noun), while
`defensive_vision.press_readiness` (work rate, aggression, anticipation,
decisions, concentration, stamina, acceleration, high-press tendency) is
the individual multiplier `0.55 + 0.90*r`; the evolved off-ball brain
replaces the rate entirely when wired. That split is consistent with the
brain/matrix seam, so the table stays. Remaining `random.*` sites were
classified as legitimate physics/outcome resolution (block deflection
angles, foul-location dispersion around the live ball, aerial 0.5 rolls,
shot/xG Bernoulli, cosmetic RNG kept on a separate stream).

### Verification

* `py_compile` clean on `match_engine.py`, `event_chain.py`,
  `defensive_authority.py`, `defensive_ownership.py`, `football_brain.py`,
  `tests/quick_match.py`.
* `135 passed` across `tests/test_defensive_ownership.py`,
  `tests/test_defensive_authority.py` (incl. 4 new
  `TestDefensiveActionOwnership` pins: DNA shapes weights, infeasible
  excludes clearance/block, read danger favours emergency acts, meta
  names the actor), `tests/test_football_brain.py`,
  `tests/test_momentum_model.py`.
* `tests/test_restart_implementation.py` 5 passed;
  `tests/tests.py -k "xg or shot or kickoff or momentum or restart"`
  6 passed.
* `tests/test_preservation_properties.py`: 3 failed / 7 passed — the same
  three failures already recorded as pre-existing in the 2026-12-18
  section (`test_realistic_shot_woodwork_and_rebound_preserved`,
  `test_position_engine_updates_on_touch`,
  `test_position_engine_drift_toward_home`).
* Full smoke match via `tests/quick_match.py` ran to completion
  (Oxton 0-1 Natrican, 53.8 % home possession, cards/second-yellows
  processed). The script then died on a stale `result.events` print;
  `MatchResult` exposes `timeline`, so the print was corrected. The
  simulation itself did not error.

### What is NOT claimed

* No football-quality gain is measured. This removes dead code, hidden
  RNG noise and table-driven authority; the only match-level run is one
  smoke match, not a gate.
* Seeded timelines change on purpose (deleted RNG draws + default-ON
  action authority); do not diff new runs against old fingerprints.
* `GoalKickChain` still emits a fixed x=6 own-goal-frame kick with no
  `attacks_right` parameter; whether away-side goal-kick coordinates are
  mirrored downstream was NOT audited in this slice. The dead marker
  cleanup does not touch that chain.
* The press role prior and the remaining outcome probabilities were
  reviewed and kept; they are not claimed calibrated.

### Files

`match_engine.py` (`_def_action_choice`, `_def_authority_on`,
`_recovery_commit`, the three call sites with `read=`, removed
`_danger_scaled_action_weights` / `_emit_press_event` / `_pick_player`,
Law-8 kickoff, deterministic kickoff shape, momentum shifts, xG noise
removal, feasibility comments), `defensive_authority.py`
(`_dna_act_aptitudes`, `defensive_action_weights`,
`choose_defensive_action`), `event_chain.py` (`GOAL_KICK_MARKER_X` and the
two goal-kick marker sites; `position_weight` removed),
`football_brain.py` (controller docstring),
`tests/test_defensive_authority.py` (4 pins), `tests/quick_match.py`
(`result.timeline`), `tools/gates/validate_defensive.py` (stale
brain-vs-table docstring corrected).
