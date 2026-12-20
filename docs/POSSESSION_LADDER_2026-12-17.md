# THE LADDER - possession spacing as a chain, not a crowd
*(design, 2026-12-17. Implemented behind `PLOFA_POSSESSION_LADDER` (OFF by
default); the two measured arms are in §7 and both say keep it OFF.)*

## 1. The measured bug (this is not a hunch)

Across 252 stored feed files, in the ATTACKING frame (0 = own goal line):

| pos | pass x (med) | receive x (med) | receives/90 (med) |
|---|---|---|---|
| GK | 24.1 | 23.3 | 16.5 |
| CB | 48.5 | 45.0 | 26.2 |
| LB / RB | 52.6 / 53.7 | 50.5 / 52.4 | 19.5 / 19.0 |
| CDM | 51.2 | 48.7 | 37.1 |
| CM | 54.7 | 51.1 | 34.1 |
| CAM | 50.7 | 49.4 | 43.6 |
| LW / RW | 58.1 / 58.6 | 54.3 / 55.0 | 29.8 / 30.3 |
| ST | 54.4 | 53.4 | 37.7 |

Every position lives within ~15 m of the halfway line: the striker receives
9 m ahead of the centre-back, and even the keeper passes from x 24.  In real
football the striker's median touch is ~75-85 and the CB's ~20-40.  The
per-position pass counts (CB 32/90 vs real 45-95; ST tail 30 % above its real
band) are RE-ARRANGEMENTS inside that compressed band, not separate bugs:
the striker is a midfielder by position, and the CB is bypassed because the
first line never gets the ball back (recycle-backward 9.8 % of phase steps,
keeper 16.5 receives/90).

So there is ONE bug - vertical occupation - and it shows up in eleven columns.

## 2. Why the obvious levers did not fix it

* `w_wide_push`: changed WHO receives, not WHEN the ball is delivered
  (measured: wide touches flat, concentration down).
* `PLOFA_TRANSITION_RUN`: the winger reached x>72 far more often, but his
  position AT THE DECISION did not move, because 73 % of decisions happen
  with the carrier in the middle third.
* cross rate: bought clearances, not penetration.

All of those adjusted a WEIGHT or a RUN SPEED while the occupants' base
positions stayed piled around the ball.  The ladder changes the OCCUPANTS.

## 3. The design: bands relative to the ball, not home posts

While the team has the ball, each outfield role is assigned a slot on a
ladder measured from the CARRIER (attacking frame, metres):

     role    band (carrier + offset)   purpose
     CB      -18 .. -10               first-line circulation (the way back)
     DM      -10 .. -4                pivot
     FB      -6 .. +6  (lateral)      width beside the ball
     CM      +2 .. +10                near support
     CAM     +8 .. +16                between the lines
     WING    +12 .. +22 (wide)        the outlet ahead
     ST      +24 .. +34               the man ahead of the ball

Rules:
* **Clamp by legality**: never past the offside line (`striker_run_targets`
  already applies Law 11), never past the formation's own limits, and the
  GK is exempt.
* **Hysteresis**: a band is held until the carrier moves 6 m (the existing
  plan hysteresis pattern), so players do not oscillate at a boundary.
* **One man per band, assigned by role priority** (ST first for the top
  band, CB for the bottom) - the ladder is a CHAIN, so duplicates are
  collapsed: if the ST cannot hold the top band (offside), the CAM takes
  it.
* **The speed floor is the `_box_run` pattern**: a steered player moves at
  `max(jog, target_speed * 0.72)` toward his band, not a jog.
* **Rest-defence untouched**: bands apply only while the team has the ball
  and only up to the DM/CB pair; the defensive shape remains the engine's.

Why a chain and not one high striker: progression needs successive men
10-20 m apart (CB -> DM -> CM -> outlet -> ST).  A lone striker 30 m away is
a low-value far option under the freedom-dominant value function; the ladder
puts a NEAR forward option (+12..+22) in the value function's close network
at every step.

## 4. Code sites (the next session's checklist)

* `position_engine.py`: a pure `ladder_targets(carrier_x, carrier_y,
  attacks_right, role, formation_x, ...) -> Optional[(tx, ty)]` - band table,
  clamps, offside, priority assignment.  Unit-testable with no engine.
* `position_engine.offball_run_targets` / `striker_run_targets`: consume the
  ladder target as an override when in possession (their existing return
  shape `(blend, tx, ty, mode)` stays).
* `match_engine._offball_move_player`: the speed floor beside the
  `_box_run` one.
* Flag: `PLOFA_POSSESSION_LADDER=0` default (identity arm); probes count
  fires and mean distance-to-band like `_TRANSITION_PROBE`.
* Tests: `tests/test_possession_ladder.py` - mirror invariance, offside
  clamp, band ordering, priority collapse, identity when disarmed.

## 5. The gate (7 seeds x 2 arms, full harness)

| metric | pass |
|---|---|
| receive x median: CB | falls from 45 toward 30-40 |
| receive x median: ST | rises from 53 toward 65+ |
| spread (ST - CB median x) | rises from ~8 m to >= 25 m |
| per-position passes/90 vs the real bands | CB in band more often, ST above-band share falls from 30 % |
| shots / xG / goals | inside the 6.3 bands |
| pass completion | not worse |
| paired GD | better majority, none worse |

Falsifiers, written before building:
* **Bands move, shots do not** -> spacing alone is not enough; the value
  function still will not use the forward option.  Then the next target is
  valuation, not shape.
* **Compression returns** (players drift back within 10 minutes) -> the
  ladder is losing to the movement blend; the speed floor is the suspect.
* **More forward options, more turnovers, no xG** -> the ladder is feeding
  a riskier game; check under-pressure decisions before promoting.

## 6. What NOT to do

* Do not raise the shot or cross weights in the same run - one change, one
  gate (the repo's own rule).
* Do not tune the band offsets around a census flag; the offsets above are
  football first-guesses and the gate decides.
* Do not claim the WING velocity features help here: they are dead until
  the perceived-states re-collect (`PLOFA_PERCEIVED_STATES`).

## 7. Measured (2026-12-18): two mechanisms, both kept OFF

7 seeds x 2 arms, `--full`, one process per match, `brains_v9` in both arms,
`PLOFA_POSSESSION_LADDER=0/1`. Flag OFF is the identity arm in both runs
(0 ladder fires; the incumbent columns reproduce exactly between the two
gates, which is the harness's own sanity check).

### Arm 1 - additive steer (`tx += (ldx - tx) * 0.55`, after the runs blend)

`brains_v9/_gate_ladder` (commit `2e460f4`):

| metric | incumbent | challenger | target |
|---|---|---|---|
| receive x: CB | 48.8 | 45.9 | 30-40 |
| receive x: ST | 51.0 | 51.0 | 65+ |
| ST-CB spread | 2.2 | 5.1 | >= 25 |
| paired GD | - | **net -2** | none worse |
| goals for / against | 4 / 12 | 2 / 17 | - |

Verdict: FAIL on spacing and on the paired rule. Wiring passed
(men 5.04, zero-token 4.81 %, blind 0).

### Arm 2 - the ladder as the BASE in-possession target

Diagnosis of arm 1: in-possession bodies actually sat near the bands
(ST p50 ~68-72, CB ~30-32 on seed 123), but the additive steer was applied
before the depth anchor, wide stretch, box/triangle/build-up/spread steers,
which moved the final target away (LB -9.8 m, CB -3.8, CM -4.4, CAM -4.2)
- a 0.55 blend against everything downstream. The ladder was also cached on
`match_clock_s`, which `_offball_run_ticks` holds CONSTANT for the whole live
window, so targets were frozen at the window's first ball position.

Change: `match_engine._offball_move_player` substitutes the ladder target as
the base shape target (after a pending touch, which is an assignment), so
every preference steer acts on the chain, and the constraints (rest defence,
CB ceiling, cover, screen, striker press) still hold last. The cache is keyed
on `_offball_tick_seq` instead of the frozen clock.

`brains_v9/_gate_ladder_base`:

| metric | incumbent | challenger | target |
|---|---|---|---|
| receive x: CB | 48.8 | 47.8 | 30-40 |
| receive x: ST | 51.0 | 51.5 | 65+ |
| ST-CB spread | 2.2 | **3.7** | >= 25 |
| standing x: CB / LB / RB | 25.5 / 29.7 / 31.2 | **30.9 / 35.2 / 35.5** | up |
| standing x: ST | 54.3 | 53.0 | up |
| through balls / match | 0.7 | 1.9 | informational |
| shots (both) | 20.9 | 22.1 | 22-32 |
| goals (both) | 2.29 | 2.43 | 2.3-3.4 |
| pass completion % | 85.1 | 85.8 | 84-90 |
| paired GD | - | net -1 | none worse |
| ladder fires | 0 | 3,029,367 (mean 6.6 m from band) | - |

Verdict: still FAIL on the decisive spacing table. The base-target mode does
move the back line up 4-5 m of standing position and roughly doubles the
receive spread against arm 1, but the ST-CB spread is 3.7 m against a 25 m
target, and the paired rule is still net negative. Keep the flag OFF.

Open puzzle, recorded honestly: receive x is read from the PASS event's
`end_x`, and `_pass_destination_to_receiver` aims the ball at the receiver's
LIVE position - so the metric should track standing, yet it reads ~48-52 for
every role. The event-type exclusion was suspected (the gate counts only plain
`PASS`); it was measured from the seed-123 dumps on 2026-12-18 and is NOT the
explanation: the home side played 347 plain passes against 28 progressive,
2 through balls and 14 switches (~11 % non-`PASS`), which cannot move a median
by 20 m. The instrument is therefore fair, and the reading is genuine: the
striker stands high on most in-possession ticks (ST standing p50 ~73 on seed
123) but is FED mostly when he checks back toward the ball, because a short
unmarked option still outvalues a far one. That is the valuation half of the
problem, not spacing - the falsifier written in §5 before any code was
written ("bands move, shots do not" -> the value function still will not use
the forward option).

### Step 1 of the follow-up: the forward option's price, decomposed

`tools/diag/_diag_value_decomp.py`, one bare-harness match (seed 123), every
`_build_options` call (1,243 option sets), forward = target >= 2 m ahead of
the carrier in the attacking frame:

| group | exists | best option | lane == 0 | rank | core p / f / d | gap | lane gain | gap left |
|---|---|---|---|---|---|---|---|---|
| ALL forward | 59 % | 69 % | 14 % | 2.0 | 0.12 / 0.54 / 0.01 | 0.11 | 0.06 | 0.01 |
| near (<= 15 m) | 54 % | 57 % | 15 % | 2.4 | 0.12 / 0.53 / 0.01 | 0.14 | 0.07 | 0.01 |
| **far (> 15 m)** | **25 %** | 41 % | 21 % | 2.7 | 0.16 / 0.56 / 0.02 | 0.18 | **0.13** | **-0.03** |

Reading, with the weights at 0.16/0.60/0.08:

* When a forward option EXISTS it is usually already the best option (69 %) -
  the selector is not the main blocker for near-forward balls.
* The FAR forward option exists on only a quarter of decisions, which is the
  support-scarcity the ladder was meant to address.
* Its value is freedom-dominated (0.56 of a 0.69 core) - but so is every
  option's, including the winner's. The counterfactual is what settles the
  cause: clearing its lane is worth 0.13 of the 0.18 gap, and after that the
  far option would OUTVALUE the best option (-0.03). **The far forward option
  loses to lane geometry, not to the weight balance** - most far options are
  not fully lane-zeroed (21 %), they are PARTIALLY obstructed.
* Role notes: the RW's near forward options are the marked exception
  (freedom 0.41, rank 4.9, gap 0.42); the ST as carrier rarely has any forward
  option (26 %) and his far ones are 78 % lane-blocked.

Consequence for the plan: a `MATRIX_WEIGHTS` rebalance is NOT what this
supports (treating the wrong variable). The next change is geometric - give a
far forward pass the same DELIVERY-lane treatment the cross and switch options
already have, or improve the support angle. One seed, so this is a direction;
the gate that follows must still be a 7-seed paired A/B.

### Step 2 - delivery lane for far forward passes: implemented, gate FAILED

`PLOFA_FWD_DELIVERY` (OFF by default): a far forward option is priced on the
delivery lane (only a man who can charge the kick down blocks it), the cross /
switch mechanism. `tests/test_attacking_matrix.py::test_far_forward_delivery_lane_is_armed_only_by_flag`
pins the arm (far revived, near unchanged by the 15 m band gate, already-clear
option unchanged). The `_core` refactor that made this shareable was verified
IDENTICAL to HEAD: 400 random option sets, zero field mismatches (exact float
equality) - and this check is needed, because the OFF arm is no longer
comparable to pre-2026-12-19 gates since `PLOFA_PLAYER_LEARNING` flipped ON by
default (AGENTS.md), which changes every match irrespective of this work.

7 seeds x 2 arms, `--full`, `brains_v9/_gate_fwd_delivery`:

| metric | OFF | ON | target |
|---|---|---|---|
| receive x: CB / ST | 50.4 / 50.8 | 51.4 / 51.9 | 30-40 / 65+ |
| ST-CB spread | 0.4 | 0.5 | >= 25 |
| standing x: ST | 54.3 | 55.6 | up |
| shots (both) | 24.6 | 24.7 | 22-32 |
| xG (both) | 2.47 | 2.87 | 2.2-3.2 |
| goals (both) | 3.14 | **4.0** | 2.3-3.4 |
| completion % | 84.6 | 84.9 | 84-90 |
| paired GD | - | **net 0** (3 up / 3 down / 1 level) | none worse |

Verdict: FAIL on the decisive spacing table and no paired gain, with goals
both out of band (conceded 20 -> 24). Keep OFF.

Why a live lever moved nothing: the probe counted 444 of 5,636 far-forward
option evaluations armed in one match (mean +0.42 value), so the option DID
get revived - yet receive x did not move. The selection is still structurally
close-first: rule 8 (`RECYCLE`) returns `best_close` whenever ANY close option
exists, so a revived far option must clear the bounded forward override to
win at all. The delivery lane fixed the PRICE of the far option; the close-
before-far RULE is the next gate if this is continued.
