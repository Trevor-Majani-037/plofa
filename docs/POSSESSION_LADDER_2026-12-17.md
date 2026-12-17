# THE LADDER - possession spacing as a chain, not a crowd
*(design, 2026-12-17 - not implemented.  Measured diagnosis first, then the
mechanism, the exact code sites, the gate and the falsifiers.)*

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
