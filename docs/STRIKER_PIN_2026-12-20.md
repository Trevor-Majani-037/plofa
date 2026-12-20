# THE STRIKER PIN - hold the last line, don't drop to link

*(2026-12-20.  `PLOFA_STRIKER_PIN`, gate verdict OFF, ON by owner decision -
paired with the line-break delivery rule, see AGENTS.md.  `PLOFA_STRIKER_PIN=0`
reverts.)*

## 1. Why this lever, after five shape/valuation arms failed

The earlier arms changed where players STAND or how options are priced:

| arm | standing shape moved | ST receive x | ST-CB receive spread |
|---|---|---|---|
| ladder additive | yes | ~flat | 5.1 m |
| ladder base-target | yes | ~flat | 3.7 m |
| forward delivery lane | - | ~flat | 0.5 m |
| three lines v1 / v2 | yes | ~flat | 1.0 / 0.9 m |

The corrected matrix census (`docs/THREE_LINES_2026-12-20.md`) shows the
matrix decides on every on-ball touch (1,086/match) and 58 % of those are the
default recycle (the best close option by value).  The decomposition
(`docs/POSSESSION_LADDER_2026-12-17.md` §7) shows near-forward options (<=15 m)
are already the best option 57 % of the time - the selector is not the blocker
there - while far options lose to lane geometry.

So the blocker is not the shape the team holds, it is that the striker comes
back to the ball:

* `striker_behavior.StrikerSpatialProfile.hold_up_target` returns
  `max(35, min(62, ball_x - 6))` - six metres BEHIND the ball.
* `StrikerBehaviorEngine.decide_run` picks `"hold"` with probability
  `hold_up_instinct * 0.6` whenever the ball is outside the final third.
* `PositionEngine.striker_run_targets` steers the live target toward it with
  `STRIKER_RUN_BLEND = 0.30`.

That drags the striker's target, and therefore his receive x, back to the
ball's depth - measured receive x ST 51.0 vs CB 48.9 (2.1 m apart).  The
user's own brief says the opposite: in possession the striker pushes forward
and pins the defence; out of possession he may come back.

## 2. The mechanism (`PLOFA_STRIKER_PIN`, OFF by default)

Pure geometry in `position_engine.py`:

```python
STRIKER_PIN_ROLES = ("ST", "CF")
STRIKER_PIN_MARGIN_M = 1.0

def striker_pin_target(role, tx, ty, ball_x, attacks_right,
                       offside_nx=None):
    nx = tx if attacks_right else PITCH_X - tx
    ball_nx = ball_x if attacks_right else PITCH_X - ball_x
    line_nx = ball_nx if offside_nx is None else max(ball_nx, offside_nx)
    floor_nx = line_nx - STRIKER_PIN_MARGIN_M
    if nx >= floor_nx:
        return tx, ty
    return mirrored(floor_nx), ty
```

The offside line is the second-last opponent (Law 11, keeper included),
resolved once per tick by `MatchEngine._ladder_offside_nx`.  When the ball is
ahead of that line, the floor is the ball's own depth minus a metre: the pin
never asks a striker to stand offside or beyond the ball.

Wired in `match_engine._offball_move_player` AFTER the preference steers
(including the hold-up run) and before the constraints, guarded by
`has_ball`, `not _pending_active`, role in ST/CF, and not the dead-ball owner.
Out of possession nothing changes.  Lateral y is untouched: the pin is a
depth rule, not a lateral one.

A run in behind (line + 2 m) sits above the floor and is untouched; a box
arrival target (82-96 m in the attacking frame) normally sits at or above the
floor and can only be lifted by a couple of metres; a drop-to-link target is
lifted to the floor.

### 2a. The speed floor (added the same day)

The target floor alone moves a target, not a body.  Measured on a full
seed-123 match with the target floor only:

* the pin bound on 37 % of ST ticks (12,876 of 34,609), mean gap closed 8.4 m;
* but the ST's tick-level median x while his team had the ball in the
  ATTACKING frame was **52.9 m** only, and the gate's ST `standing_x`/`receive
  x` did not move (54.5 -> 54.6, 51.0 -> 51.1).

Cause: the generic ladder trots at the role jog (~1.8 m/s), which covers ~20 m
in a 10-15 s possession, so the striker starts every possession deep and is
still in transit when the ball moves on.  The box run and the ladder arm hit
the same wall; the fix is the same one they used:

```python
if _striker_pinned:
    jog = max(jog, tgt * STRIKER_PIN_SPEED_FLOOR)   # 0.72 * ~7 m/s
```

`STRIKER_PIN_SPEED_FLOOR = 0.72` (same share of top speed as the box run).
Measured with the floor on (single seed 123, direct tick probe, attack frame):
binding rose to 70 % of ST ticks, the ST in-possession median x became
**81.6 m** (p25 58.6, p50 81.6, p75 92.9) against a pin floor median of 86.9,
and he sat within 3 m of the line on 53 % of in-possession ticks (median gap
2.4 m).  Out-of-possession shape is untouched, which is why the once-per-minute
`standing_x` (all phases) only moves +1.3 m.

## 3. Tests

`tests/test_striker_pin.py` (12 tests): disarmed identity; the drop-to-link
target lifts to line - 1 m; a behind-run target is untouched; the ball-ahead
case floors at ball - 1; no-line fallback; non-striker roles untouched; CF is
pinned like ST; mirror exact; engine wiring (hold lifted only when armed, a
run above the floor left alone, out of possession unchanged); a pinned
striker steps at the run floor (~0.50 m per 0.1 s tick) rather than the jog
(~0.18 m).

## 4. Gate

7 seeds x 2 arms, `--full`, one process per match, all other flags default,
`brains_v9/_gate_striker_pin_speed` (speed floor included; the earlier
target-only gate is `brains_v9/_gate_striker_pin`).

| metric | pin0 | pin1 | delta |
|---|---|---|---|
| ST receive x | 51.0 | 51.7 | **+0.7** |
| CB receive x | 48.9 | 49.0 | +0.1 |
| **ST-CB receive spread** | 2.1 | **2.7** | +0.6 (target >= 25) |
| ST standing x (all minutes) | 54.5 | 55.8 | +1.3 |
| CB standing x | 23.6 | 18.2 | **-5.4** |
| LB receive x | 52.6 | 37.3 | **-15.3** |
| goals / match (both) | 3.86 | **2.0** | below the 2.3 floor |
| shots / match | 23.9 | 22.9 | in band |
| xG / match | 2.77 | 2.58 | in band |
| pass completion % | 85.7 | 85.9 | in band |
| paired GD (7 seeds) | - | 5 up / 2 down | net **+3** |
| wiring invariants | - | - | PASS |

**Verdict: FAIL on the design target; keep OFF.** The lever does exactly what
it was built to do - the striker really does hold the line (in-possession
median x 81.6 m, 53 % of ticks within 3 m of the offside line) - and it still
buys only +0.7 m of receive x. The reason is measurable: with the pin on, 85 %
of the striker's completed receptions end below x = 70 (median 53.2, p90 75.1)
in the same match in which he stands at 81.6.  The team does not deliver the
ball to a striker 30 m from the carrier; the matrix's far-option valuation and
lane gate (measured in `docs/POSSESSION_LADDER_2026-12-17.md` §7) remain the
binding constraint, not the striker's depth.

The side-effects are the reason not to ship it even for the +3 net GD: the
striker stops coming short (LB receive x -15.3 m, CB standing x -5.4 m) and
goals fall from 3.86 to 2.0 per match, i.e. the pin trades a real part of the
short build-up game for a receiver the team cannot find.

This closes the shape/valuation line of attack. Six arms now agree: moving
where men stand (ladder additive, ladder base-target, three lines v1/v2,
striker pin) or how options are priced (forward delivery lane) does not move
the ST-CB receive spread, because the ball's progression to the final third is
the upstream constraint.  Any future attempt must act on the DELIVERY of the
far forward ball (or on progression itself), and should be gated on the same
receive-x table.
