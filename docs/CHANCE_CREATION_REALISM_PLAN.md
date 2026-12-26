# Chance Creation & Shot Realism Plan

Status: **proposal only**. No engine, exporter, brain, fixture, season, or stored-feed file has been changed by this plan. Implementation waits for approval.

## 0. Goal and non-negotiables

Bring PLOFA's chance creation and shooting into realistic football ranges, and let selected players (starting with Danso Potwemi) carry individual creator-identity brains without changing the shared brain set.

Rules that apply to every phase:

1. **Measure before tuning.** Stored season feeds are diagnostic evidence, not a gate. Every gameplay claim is made on fresh paired matches.
2. **Separate accounting from football.** Reporting defects are fixed and verified first. They never share a flag with a gameplay change.
3. **One flag per lever, legacy path intact.** `PLOFA_<LEVER>=0` must reproduce the pre-change engine byte-for-byte, including the random stream. New flags start OFF during evaluation.
4. **One process per match.** `AGENTS.md` records that a second match in one process is not reproducible. Every A/B arm runs in its own cold process.
5. **No stored data is rewritten.** No fixture, `plofa_output/` timeline, `season_state.json`, or `brains/` file is regenerated or edited during diagnosis or evaluation.
6. **Respect the brain/matrix seam.** The brain owns the verb (intent); the attacking matrix and phase engine own the noun (available geometry and receiver). Creator identities do not get to invent teammates or shots.
7. **The shared `brains/` set stays intact.** Creator brains are additional, player-keyed identity assets, not replacements for position brains.

## 1. Evidence base

### 1.1 Corpora that must not be mixed

| Corpus | Size | Role |
|---|---:|---|
| Stored season `plofa_output/` | 134 non-empty timelines, 268 team-matches (135 files; one empty excluded) | Diagnosis of PLOFA's stored output; can contain outputs from older engine versions |
| `battlefield/data/plofa_feats.json` | 48 PLOFA matches, 96 team-matches | Same-engine feature benchmark, not a target |
| `battlefield/data/statsbomb_feats.json` | 102 StatsBomb matches, 204 team-matches | External realism reference, not a style template |
| `battlefield/BATTLEFIELD_REPORT.md` | accounting notes | Documents definition mismatches (StatsBomb xG is pre-shot; PLOFA counts inside box by 16.5 m; penalties fixed at 0.79) |

Averages from these sources are never pooled. StatsBomb is the target range; the 48-match PLOFA set shows how a controlled PLOFA sample relates to it; the stored season shows what the product actually emitted.

### 1.2 PLOFA's own stored numbers are currently inconsistent

The stored ledger and the stored player rows disagree, and several rows are counted from the wrong event population:

- **`exporter.py` GOAL branch double-counts a shot.** A goal is normally preceded by `SHOT_ON_TARGET` or `HIT_WOODWORK`. The shot branch already increments shots/xG and writes `shot_map`; the GOAL branch then increments `shots_on_target` again, calls `_add_xg()` again, and directly adds `npxg`, `xg_penalty`, `xg_setpiece`/`xg_open_play` a second time. This explains most of raw stored SOT 5.944/team-match vs ledger 4.80, and raw xG 1.896 vs ledger 1.645.
- **Penalties are reported wrongly.** `PENALTY_MISSED` adds fixed xG 0.79, increments `shots_on_target` even on a miss, and records outcome `"saved"`. A missed penalty is a shot with xG but not automatically a shot on target or a save.
- **Direct free kicks are counted twice and mislabelled.** `_freekick_chain()` emits `FREEKICK_DIRECT` (no xG) and then a same-taker `SHOT_*` event carrying xG. `ChanceCreationLedger` treats `FREEKICK_DIRECT` as part of the shot population, adding 68 phantom shot/save rows. The emitted `SHOT_*` event also omits `situation=SituationType.DIRECT_FREEKICK`, so stored rows read as open play. The `FREEKICK_DIRECT` marker is an action marker, not a second shot.
- **AttackChain misses lose their situation label.** In `AttackChain.generate()`, the saved/worldie branches pass `situation=situation`, but the `SHOT_BLOCKED` and `SHOT_OFF_TARGET` branches omit it. The emitted event defaults to open play. Consequently stored "fast break" rows appear to contain **only** on-target shots and woodwork hits, with 146 goals and +110 goals over xG. That is not evidence fast breaks are supernaturally clinical: most fast-break misses are probably sitting in the open-play bucket. **Do not tune fast-break physics on the stored situation split.** Fix labels and measure fresh matches.
- **Creator fields were stale in MD1–MD10.** Raw player `chances_created` 1,915 vs ledger 1,897 (44 player-row mismatches, all MD1–MD10; MD11–MD15 exact). The exporter merge order applies the ledger and then later Opta passes; canonical creation fields must be overlaid last.
- **Conversion denominator omits woodwork.** `_finalise()` computes `total_shots = shots_on_target + shots_off_target + shots_blocked_att`, excluding woodwork and relying on overcounted SOT. It must use the canonical shot count.

### 1.3 Unified baseline after canonical reconciliation

`Canonical` below means one shot per real attempt: a goal following a shot is the outcome of that shot, not a second shot; `FREEKICK_DIRECT` is paired to its following same-taker shot; penalties are one shot each. Values are per team-match.

| Metric | Stored player rows (raw, N=268) | Canonical stored ledger (N=268) | 48-match PLOFA | StatsBomb (N=204) |
|---|---:|---:|---:|---:|
| Goals | 1.511 | 1.511 | 1.906 | 1.637 |
| xG | 1.896 | 1.645 | 1.416 | 1.426 |
| Shots | not reliable (components overcount) | 13.433 before FK pair / **13.179** paired | 12.302 | 12.147 |
| xG per shot | — | 0.1225 before pairing / **0.1248** paired | 0.110 | 0.118 |
| Shots on target | 5.944 | 4.802 before pairing / **4.55** paired (34.5%) | 5.062 (41.1%) | 4.804 (39.75%) |
| Inside-box share | — | 50.9% before pairing / **51.9%** paired | 41.9% | 66.4% |
| Passes attempted | 424.549 | 424.549 | 425.9 | 538.1 |
| Pass accuracy | 85.39% | 85.39% | 79.94% | 82.42% |
| Corners | 5.914 | 5.914 | 5.29 | 4.62 |
| Progressive passes | 24.754 | 24.754 | — | — |
| Passes ending final third | 54.959 | 54.959 | — | — |
| Passes into opponent box | 25.037 | 25.037 | — | — |
| Chances created | 7.146 | 7.079 | — | — |
| Big chances created | 1.660 | 1.660 | — | — |

Reliable stored outcome breakdown once direct-FK markers are paired (3,532 shots): open play 2,668 (198 goals, xG 341.42), fast break 445 (146 goals, xG 35.94), corner 317 (34 goals, xG 31.89), direct free kick 68 (0 goals, xG 4.69), penalty 34 (27 goals, xG 0.79 each). Only the open-play/fast-break split is suspect because of the missing situation stamps; the total shot count, total xG and penalty/corner rows are useful.

Stored distance buckets (3,532 paired shots): ≤11 m 1,055 (29.9%, 230 goals), 11–22 m 1,161 (32.9%, 82), >22 m 1,316 (37.3%, 93). The stored side is therefore not a shot-volume crisis (13.18 vs 12.15 shots); it has too many long shots, too few box shots and too few shots on target, while the pass game is short in volume and neat in accuracy.

**Pass-volume definition caveat:** before trusting the 424.5 vs 538.1 gap, Phase 0 must count exactly which events feed PLOFA `passes_attempted`/`passes_completed` (PASS, GOAL_KICK, corners, free kicks, throw-ins, crosses) and compare with the StatsBomb pass definition. If the populations differ, normalize before setting a pass target. The plan below treats 538 as provisional until this parity check passes.

## 2. Measurement contract and realism bands

### 2.1 Canonical shot record

Create one pure, read-only source of truth, proposed `shot_accounting.py`, with `canonical_shots(timeline) -> list[ShotRecord]`. No RNG, no mutation of event objects. Each record has:

`shot_id`, `team`, `shooter`, `situation`, `x`, `y`, `distance`, `origin_depth`, `body_part`, `xg`, `outcome` (`goal|save|miss|block|woodwork`), `is_shot_on_target`, `is_inside_box`, `is_big_chance`, `source_event_index`, optional `goal_event_index`, and `pair_rule`.

Pairing rules, in order:

1. `SHOT_ON_TARGET`, `SHOT_OFF_TARGET`, `SHOT_BLOCKED`, `HIT_WOODWORK` open a shot.
2. An immediately following `GOAL` by the same team and player attaches as the outcome of that open shot; it never creates another shot. An orphan `GOAL` with no predecessor remains one shot, outcome `goal`, and increments an `orphan_goal` counter.
3. `PENALTY_SCORED` is one shot, outcome `goal`; `PENALTY_MISSED` is one shot with non-goal outcome. Its SOT flag is true only if physics metadata says it was on target/saved; otherwise false. It is never labelled `"saved"` by default.
4. `FREEKICK_DIRECT` is a marker, not a shot. It pairs to a following same-team/same-taker shot outcome (within the same sequence). The outcome event inherits `situation=DIRECT_FREEKICK` in the canonical record. An unpaired marker is reported as `orphan_freekick_marker`, not counted as a shot.
5. `CORNER_TAKEN`, `SAVE`, passes, carries and `FREEKICK_WON` are never shots.

Derived per-player totals from canonical records must satisfy:

- `shots == shots_on_target + shots_off_target + shots_blocked_att + non_goal_woodwork` (with a woodwork goal counted once as SOT/goal, not also as a second woodwork shot);
- `xg == xg_penalty + xg_open_play + xg_setpiece` and `npxg == xg_open_play + xg_setpiece`;
- `shot_map` has exactly one row per canonical shot;
- `shot_conversion = goals / canonical_shots`, not `goals / (SOT + off + blocked)`.

`ChanceCreationLedger` consumes the same canonical shot list (or an equivalent shared pairing function) so the ledger and exporter cannot disagree about which event is a shot. Creation-field overlay must be last in `Exporter.export()`.

### 2.2 Target bands

These are team-match aggregate gates for the **final combined realistic arm**, using StatsBomb as reference and wide enough for PLOFA's style variance. A gate requires both a mean inside the target band and no tail collapse.

| Metric | Target band (mean) | Hard fail outside |
|---|---:|---:|
| Goals | 1.30–2.00 | <1.15 or >2.15 |
| xG | 1.20–1.70 | <1.05 or >1.85 |
| Goals − xG | −0.15 to +0.25 | abs > 0.35 |
| Shots | 10.8–13.8 | <10.0 or >14.5 |
| xG per shot | 0.100–0.135 | <0.090 or >0.145 |
| Shots on target share | 36–43% | <33% or >46% |
| Inside-box share | 60–72% | <56% or >76% |
| Passes attempted | 500–580 after definition parity | <460 or >630 |
| Pass accuracy | 80.5–84.5% | <79% or >86% |
| Corners | 3.2–6.5 | <2.5 or >7.5 |

Preservation floors (must not regress below stored canonical baseline while chasing volume):

- progressive passes ≥ 24.75/team-match and ≥ 5.0% of attempts;
- passes ending in final third ≥ 54.96 and ≥ 11% of attempts;
- passes into opponent box ≥ 25.04 and ≥ 4.9% of attempts;
- team chances created ≥ 7.0 and big chances ≥ 1.4;
- pass attempts and completion must scale together; increasing attempts by adding only failed balls is a fail.

Situation calibration: penalties unchanged (near 79% conversion); corners goals−xG near zero; fast-break and open-play goal/xG ratios should each be close to 1 after labels are fixed (report each; a ratio outside 0.80–1.25 across the gate is a fail). Tail guard: the share of team-matches with 0–4 goals and the distribution of pass counts must be reported; no new blowout/famine tail without owner sign-off.

## 3. Phase 0 — accounting, labels and instrumentation (no gameplay change)

Proposed flags, all default OFF until their exit test passes:

- `PLOFA_SHOT_ACCOUNTING_V2=1`: exporter and ledger use canonical shots and canonical outcome/xG/SOT/box/shot-map fields.
- `PLOFA_SHOT_SITUATION_STAMP=1`: emitted shot events carry the correct `situation`:
  - `AttackChain` `SHOT_BLOCKED` and `SHOT_OFF_TARGET` pass `situation=situation` (also `HIT_WOODWORK` is already correct; verify every branch).
  - `_freekick_chain()` stamps `SituationType.DIRECT_FREEKICK` on its emitted `SHOT_ON_TARGET`, `SHOT_OFF_TARGET`, `SHOT_BLOCKED`, `SAVE`/metadata as appropriate, not only on `GOAL`.
  - Penalty outcome metadata always identifies saved/missed/woodwork if physics provides it.
  - With the flag OFF, event payloads and all random draws are byte-identical to HEAD.

Implementation steps:

1. Add `shot_accounting.py` with the canonical pairing rules and validation counters. Recompute a read-only accounting report from all 134 stored feeds; no file in `plofa_output/` is written.
2. In `exporter.py`, replace the GOAL/SHOT/penalty double-accounting with canonical per-player fields when `PLOFA_SHOT_ACCOUNTING_V2=1`. Keep goal scoring/assists and non-shot stats in the normal event loop. Do not call `_add_xg()` for a GOAL that is already attached to a shot. Ensure canonical shot fields are overlaid after `OptaAnalytics.compute()`, `ChanceCreationLedger`, `compute_opta_stats()` and `_apply_opta_stats()`, immediately before `_finalise()`. `_finalise()` uses canonical shot count for conversion.
3. Feed `ChanceCreationLedger` from canonical shot candidates and canonical situation/big-chance flags so the ledger's shot count equals the exporter's. Keep the no-fallback creator rule intact (an unassisted shot has no creator).
4. Add read-only diagnostic `tools/diag/_diag_shot_accounting.py`: per corpus report of raw-vs-canonical totals, invariants, pairing exceptions, and the direct-FK/missing-situation counts. Add a pass-population parity section now, even before pass tuning.
5. Add tests in `tests/test_shot_accounting.py` and exporter tests:
   - SOT → GOAL counts one shot, one SOT, one xG;
   - woodwork → GOAL counts one shot;
   - direct FK marker + outcome counts one shot, situation DIRECT_FREEKICK;
   - penalty scored/missed counts one shot, SOT only when on target, no false "saved";
   - orphan GOAL/marker fallback and invariant assertions;
   - synthetic exporter timeline is identical with the accounting flag OFF; ON changes only stat fields, never timeline/RNG;
   - creator ledger/exporter equality on a stored fixture.
6. Add `PLOFA_SHOT_SITUATION_STAMP` tests: fast-break wide/blocked events carry `fast_break`, direct-FK outcomes carry `direct_free_kick`; flag OFF is byte-identical; ON changes no event type/player/score/RNG.

**Phase 0 exit:** canonical stored audit reproduces one consistent table (counts, xG, SOT, box, shot_map, conversion) with zero invariant failures; exporter and ledger agree on every stored match; situation-stamp timeline has same goals/shots/RNG as legacy; new cold-process matches produce trustworthy situation splits. Only then can Phase 1 use fast-break numbers. Because stored timelines cannot recover missing labels for old fast-break misses, old feeds remain diagnostic for totals only.

## 4. Phase 1 — shot generation, location and outcome realism

### 4.1 Zero-RNG funnel instrumentation

Before changing probabilities, add counters (no random calls) in a diagnostic wrapper/probe for every shot-creation path: possession matrix SHOOT, possession gate roll-out, policy SHOOT, `AttackChain` direct, `settle_from_range`, corner/header/rebound, direct FK, penalty, transition fast break; and count geometry refusals and shot origin when live position is missing. Measure on fresh production wiring, not bare `MatchEngine.simulate()`.

### 4.2 Lever A: honest shot origin (`PLOFA_SHOT_ORIGIN_V2`)

Problem: `AttackChain.generate()` first computes a state-bound origin from the shooter's tracked position, then a hard-coded 30% `settle_from_range` branch teleports it to 20–28 m and forces `"shoot"`, bypassing `_select_action_from_position`. This both fabricates origins and defeats the geometry selector.

ON behavior:

- When `position_engine` has the shooter's live position, always use that position + small strike pocket (existing 0.5–2.5 m forward, ±1.5 m lateral, clamped). Never replace it with a synthetic 20–28 m point.
- `settle_from_range` remains only as the fallback when no tracked position exists or as an action choice (pass/cross) when geometry refuses a shot; it never overrides a known origin.
- Keep geometry refusal authoritative; a refused shot still returns possession/corner exactly as before.
- OFF is the current code path byte-identical.

Gate: shots origin distribution, inside-box share, xG/shot, shot count, geometry refusal rate, corner rate, goals; plus trajectory/origin consistency (`shot origin within 2.6 m of shooter tracked position` for ≥95% of shots in a diagnostic sample). Accept only if origin fidelity is ~100% and team-match bands stay in range or improve.

### 4.3 Lever B: shot selection from viable positions (`PLOFA_SHOT_SELECTION_V2`)

After origin is honest, audit the matrix `shot_score`, `shot_threshold`, possession gates `(shot_score - 0.63)/0.30`, policy gate, and direct calls. Do not simply lower/raise one global shot probability. ON design:

- Raise the effective bar for low-angle/long-range shots (outside 20–22 m) so they are chosen only with clean lane, good angle and high shooter quality; keep close central opportunities competitive.
- Ensure the policy SHOOT verb still requires matrix geometry; the brain does not get a shot that the matrix did not offer.
- Remove any arbitrariness where `settle_from_range` or a fallback forces a shot without matrix support.
- Tune stepwise: one parameter change per paired run, recorded; no simultaneous sweep of threshold, gate and finishing.

Gate: shots 10.8–13.8, inside-box 60–72%, xG/shot 0.100–0.135, xG 1.20–1.70, SOT share later vetted by finishing; no collapse in corners, chance creation, passes or possession.

### 4.4 Lever C: fast-break anchoring (`PLOFA_FAST_BREAK_V2`)

Do not tune this until Phase 0 labels are live. Then measure fresh fast-break origin, keeper geometry, shot outcome and goals−xG. The suspect code is `TransitionChain` generating a pass/carry endpoint and `AttackChain`'s context branch adding `uniform(-2, 5)` to `context_x` rather than using the receiver's actual tracked position. ON behavior:

- Anchor the break's shooter origin to the receiver/carrier's live tracked position when available; use context endpoint only when untracked.
- Cap any strike pocket so a pass endpoint cannot teleport the shooter into the six-yard box; resolve keeper motion from actual ball/shooter geometry.
- Preserve fast-break frequency (do not delete the transition chain) and preserve offside/possession rules.
- Do not add a special "fast break conversion" multiplier to cancel the old anomaly; fix the geometry and than accept what the normal xG/keeper model says.

Gate: fast-break share of shots, xG/shot, goals/xG ratio within 0.80–1.25, total goals/xG calibration, no material change to non-fast-break shots. If fast breaks remain over-xG after the origin fix, audit keeper start/dive reach and the hybrid worldie/spill gate separately under Lever D, not with another hidden multiplier.

### 4.5 Lever D: shot placement and keeper conversion calibration (`PLOFA_FINISHING_V2`)

After A–C, decompose outcomes: on-target, blocked, wide, woodwork, saved, goal; by distance/situation/body part. If goals−xG or SOT share remain outside bands, change the **physical** terms in `aim_shot_flight`/`resolve_shot`/`GoalkeeperEngine` (aim spread, pressure effect, block geometry, keeper reach) rather than adding random goal rolls. Re-measure and keep the existing xG model as the independent calibration target; do not "fix" xG to equal observed goals. Penalty keeper plan stays unchanged. Gate uses SOT share 36–43%, goals−xG band, situation calibration, and keeper save distribution. Reject any change that only raises goals by weakening keepers while leaving SOT/shot-location unchanged.

### 4.6 Set pieces

After Phase 0, corner and penalty rows already calibrate well in stored data (corner 34 goals vs 31.89 xG; penalties 27/34 vs 0.79 xG). Direct free kicks are 68 shots, 0 goals vs 4.69 xG, with a label/accounting defect. First measure clean labels and wall/keeper outcomes on fresh matches; only if direct-FK goals/xG is still materially off should a dedicated FK placement/wall lever be added (new flag), never by counting the marker as another shot.

## 5. Phase 2 — pass volume and accuracy

Do not chase 538 until pass-population parity is established in Phase 0. Then separate the two changes:

- `PLOFA_PASS_VOLUME_V2`: increase genuine circulation/possession passes through the existing possession chain and matrix: widen eligible safe support options and continue a possession when the matrix chooses RECYCLE and a geometrically valid short lane exists. It must be a real pass event with the normal lane/target/outcome model, not a synthetic pass inserted into stats. No artificial clock slowdown or forced extra event that has no target. Calibrate on passes attempted/team-match and passes per possession; use per-team distribution as well as mean. Do not reduce turnovers by making every pass safe.
- `PLOFA_PASS_DIFFICULTY_V2`: bring accuracy down from 85.4% to ~82.4% by making risky progressions honestly riskier in the existing pass-resolution model (distance, lane clearance, pressure, direction, execution skill). No flat random "fail 3% more passes" hack. Reject if most of the accuracy drop lands on safe short passes while long/progressive passes stay unrealistically accurate, or if completion falls without a corresponding increase in completed progressive/final-third/box passes.

Sequential paired arms, same squads and seeds:

1. baseline (Phase 0 flags fixed in every arm);
2. volume only (`PASS_DIFFICULTY_V2=0`);
3. difficulty only (`PASS_VOLUME_V2=0`);
4. combined.

Choose only an arm where: passes 500–580, accuracy 80.5–84.5%, progressive/final-third/box totals at least their preservation floors, possession share mean near 50% and not collapsed to one style, chance creation and shots inside target bands, no corner/defender/injury/time distribution collapse. If volume rises but accuracy remains >85%, keep tuning difficulty; if difficulty drops accuracy but kills progression, fix the geometric risk model rather than compensating with a brain intent override.

## 6. Phase 3 — creator identity for selected players only

### 6.1 Registration and wiring

Keep the existing Danso brain (`brains/danso_v9.json`, AM-only `bptt_situational_creator`, `DANSO_CREATOR_BIAS`) and existing identity tests. Replace ad-hoc name branches with a small player-keyed registry in `danso_the_chosen.py`/runtime wiring (only named players receive a creator brain; everyone else uses the shipped `brains/` position brains). Both `auto_run_match.py` and `run_match.py` read the same registry. No change to `brains/`, no fixture/season regeneration. Danso's DNA remains untouched; the soul remains responsible for it.

### 6.2 Make the through-ball verb executable (`PLOFA_CREATOR_THROUGH_V2`)

The measured finding stands: Danso's creator brain selects THROUGH 24% of its held-out intents and creates progression, but the THROUGH_BALL section runs after the generic pass branch, which already emits the ball; `PLOFA_TB_ANY_STEP=1` cannot help a touch that has already passed. ON behavior, scoped to carriers with a creator identity brain:

- Before the generic pass branch, if the active policy intent is `THROUGH_BALL` and the matrix supplies a valid forward receiver with a usable lane, resolve and emit **one** THROUGH_BALL pass through the normal pass/flight model; do not later emit a second generic pass.
- If no valid receiver/lane exists, fall through to the existing generic pass branch with no special success bonus. Matrix geometry owns the noun; creator brain owns the intent.
- When the flag is OFF, or for players without a creator brain, the current ordering and RNG path are byte-identical. Implement the deferral so only the creator path changes; do not branch the global RNG for everyone.
- Keep `PLOFA_TB_ANY_STEP` behavior documented; do not silently depend on it for creator identity.

### 6.3 Identity gate

Evaluate on fresh matches, one process per match, same fixtures/squads: baseline (creator brain absent or legacy intent order) vs creator identity ON. Use at least 12 paired matches (3 fixtures × 4 seeds) for the identity gate because creator events are rarer than team totals. Primary: selected player's completed through balls, chances created, xA, team chances created/big chances, shots into box from his passes. Guard: progression, turnovers, team shots/goals/xG inside Phase 1+2 bands, no change for other players' shared brains, and no fantasy creator fallback. A pass requires actual creation to move (not only progression): e.g. team chances created rises by a meaningful paired margin on a majority of matches and selected-player xA/CC rises, with no team band regression. If creation still does not move, report that honestly and do not call the identity shipped.

## 7. Paired A/B protocol

- Interpreter: `.venv\Scripts\python.exe` only (bare `python` is a different global install).
- Runner: production wiring via `auto_run_match.py` (or the existing `tools/diag/_gate_*.py` harness that reproduces it), same squads/fixtures, exporter disabled unless auditing stats, **no season or output writes**. Do not use a bare `MatchEngine.simulate()` as evidence.
- Isolation: for lever attribution set `PLOFA_PLAYER_LEARNING=0` so online habit updates do not add a second varying input; final integration rerun uses production defaults. Every Phase 0 flag is held identical across gameplay arms.
- Replication: standard 7 paired seeds (`123,223,323,423,523,623,723`); 12 pairs for creator identity and the final combined arm. One fresh OS process per match, one seed per process. Never run multiple arms in one warm process.
- Measurements: save per-match canonical metrics plus paired deltas and distributions, not only means. Report seed-by-seed direction, mean, and percentile/MAD; a lever that wins only on one seed is not shipped.
- Determinism: for every new flag, prove `FLAG=0` matches the pre-change cold-process fingerprint event-for-event; for `FLAG=1`, two fresh identical runs agree; accounting flags must leave timeline fingerprint unchanged.
- Stored feeds may be read for diagnostics, never as an A/B arm and never rewritten.

## 8. Implementation order and stop/go

1. **Phase 0a** canonical shot module + accounting report + tests; no gameplay. Exit: invariants zero failures, stored reconciliation documented.
2. **Phase 0b** exporter + ledger canonical wiring and situation stamping behind flags; tests and stored-read-only re-audit. Exit: flags OFF byte-identical; ON correct and no RNG change.
3. **Phase 1 instrumentation** on fresh matches; establish current-code canonical baseline (not the mixed-history stored season) with canonical situation splits.
4. **Phase 1A/1C** origin fix and fast-break anchor first; measure. Then **1B** shot selection; then **1D** finishing only if still needed. One flag per paired gate; stop any lever that fails its gate or guard.
5. **Phase 2** pass parity, volume-only, difficulty-only, combined. Stop until both pass volume and accuracy are in band with progression preservation.
6. **Phase 3** creator registry + through-order fix on selected players; 12 paired identity matches; verify gameplay ranges with identity active.
7. **Promotion decision** by owner only. Update `AGENTS.md` with measured tables, flags, rollback and explicit non-claims. Do not promote a flag merely because one aggregate improved.

Rollback: every lever has its OFF switch (`PLOFA_<LEVER>=0`); producer flags default OFF in code until the owner promotes them. Accounting rollback restores legacy stat fields but never changes simulation. No schema migration and no stored file migration is required.

## 9. Explicit non-claims

- This plan does not claim stored fast-break conversion is a physics defect until situation labels are fixed and fresh matches are measured.
- It does not claim the 48-match PLOFA benchmark or StatsBomb corpus represents one required style; only their aggregate ranges guide realism.
- It does not promise that adding a creator brain alone raises chances created; the through-ball ordering fix is the measured prerequisite, and the identity gate must prove creation moves.
- It does not claim any flag is safe to turn on by default before its cold-process paired gate and invariant tests pass.
- It does not change, revert, or include unrelated pre-existing working-tree changes; creator work remains isolated and uncommitted until approved.
