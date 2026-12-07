# THE MANAGER LEDGER

*Design record, 2026-12-07. Status: schema agreed, core module built (`manager_ledger.py`).*

## The problem it fixes

Today a coach exists only as a slot on a club. `manager_state.json` stores one
`ManagerProfile` per club, and `ManagerPool._ensure_all` handles a sacked coach by
**replacing the profile in place**. Worse, when a club has a `MANAGER_OVERRIDES`
entry the tracked profile is *renamed* to the incoming coach while keeping the
old results (`manager_profile.py:337-343`, the comment claims this preserves
"job-security history across manager changes"). So a change of manager leaves
no record of the man who left, and his results get attributed to his successor.

Play City's change before MD8 is the worked example: the results show a
possession flip from ~33% to ~64% (`32.8` -> `64.4`, +31.6, the largest in the
league; no other club moved more than +8.5), yet no file records who was sacked.
The ledger makes that impossible to lose again.

## Principle: three layers, one direction of flow

```
EVENT (append-only fact)  ->  SPELL (a job)  ->  INDEX / CAREER (derived views)
                 \
                  ->  MANAGER (the person, identity + philosophy)
```

- **Events are the source of truth.** `events.jsonl`, one JSON object per line,
  immutable, deduplicated by a deterministic key, so re-running a matchday can
  never double-write history.
- **Spells and managers are projections** that the events created or closed.
- **Everything else is a view**: board confidence, career totals, sack race,
  head-to-head. Delete the index and it rebuilds.

This mirrors how real football keeps its records - the LMA career register is a
list of tenures and events, not a snapshot of who works where today.

## Files

```
manager_ledger/
  events.jsonl                # append-only event log (the truth)
  _counters.json              # id sequences (single writer, like the rest of the repo)
  managers/<manager_id>.json  # the person
  spells/<spell_id>.json      # one job: club, contract, per-match rows, end
  index.json                  # derived: manager/club lookup + current state
```

The live pointer can still be `manager_state.json`; the ledger never deletes it.

## Person (`managers/<manager_id>.json`)

```json
{
  "schema_version": 1,
  "manager_id": "mgr-0011",
  "name": "Respi Tepiro",
  "nationality": "Spanish",
  "tactical_philosophy": "Possession",
  "philosophy_digest": "f6abff347a497b302b1326db308a827f5256c8f4",
  "traits": {
    "risk_tolerance": 0.45, "substitution_patience": 0.249, "style_bias": 0.807,
    "rotation_tendency": 0.45, "man_management": 0.55, "prefer_possession": 0.8,
    "face_pressure": 0.54
  },
  "mind": {
    "pedagogy": 0.5, "eq": 0.5, "empathy": 0.5, "dogma": 0.5,
    "youth_trust": 0.5, "rotation_discipline": 0.5, "pressure_baseline": 0.5
  },
  "reputation": 50.0,
  "honours": [],
  "spells": ["spl-0012"],
  "created": {"season": "26/27", "matchday": 13, "source": "seeded"}
}
```

`philosophy_digest` is what makes the one-philosophy rule enforceable: `validate()`
re-hashes `tactical_philosophy` and rejects any edit after creation.

`traits` is `ManagerProfile.to_dict()` minus the club-specific fields; `mind` is
the design half of `manager_brains/live/<Club>/mind.json` (the runtime fields -
`composure_current`, `stress_accumulator`, `history_posture_counts` - stay in the
brain).

### The one-philosophy rule

`tactical_philosophy` is written once and is **immutable**: `validate()` rejects
any later change. A manager can grow (`mind`, `reputation`), but he cannot
become a different football brain. That is a deliberate constraint for drama:
sackings move a fixed philosophy between clubs, they do not morph it.

## Spell (`spells/<spell_id>.json`)

```json
{
  "schema_version": 1,
  "spell_id": "spl-0001",
  "manager_id": "mgr-0001",
  "manager_name": "Respi Tepiro",
  "club": "Play City",
  "season_from": "26/27", "matchday_from": 8,
  "season_to": null, "matchday_to": null,
  "origin": "appointed",
  "contract": {"start": null, "end": null, "weekly_wage": null},
  "matches": [
    {"season": "26/27", "md": 8, "opp": "Uditon", "venue": "A",
     "gf": 5, "ga": 2, "xg": null, "xga": null, "pts": 3, "xp": 1.102,
     "posture": null, "source": "seeded"}
  ],
  "end": null
}
```

A spell may have `manager_id: null` when the world forgot the man - the schema
carries `manager_name` ("Unrecorded predecessor") so a lost identity is still
representable instead of being silently merged into his successor.

Per-match rows give form, head-to-head, "first 50 games" and the posture
fingerprint for free, and they are cheap (34 rows x 18 clubs per season).

## Events (`events.jsonl`)

```json
{"event_id":"evt-a4a0f26502","type":"SACKED","season":"26/27","matchday":8,"date":null,
 "club":"Play City","manager_id":null,"manager_name":"Unrecorded predecessor",
 "spell_id":"spl-0011","reason":"USER_RECOLLECTION","board_confidence":null,
 "replaced_by":"mgr-0011","replaced_by_name":"Respi Tepiro","source":"user_recollection",
 "detail":null}
```

`event_id` is `evt-` plus a digest of `(season, matchday, club, type, manager_id)`,
checked against the log before writing, so the same event appended twice is a no-op.

Real-world partings, mapped rather than copied:

| Real-world ledger | Event type | In our world |
|---|---|---|
| Appointed | `APPOINTED` | opens a spell, sets contract |
| Caretaker / interim | `INTERIM_APPOINTED`, `CONFIRMED` | three games to prove it |
| Dismissed | `SACKED` | carries `reason`, `board_confidence`, `replaced_by` |
| Resigned | `RESIGNED` | `reason: OPPORTUNITY` for a bigger club |
| Mutual consent | `MUTUAL_CONSENT` | the polite cover for a sack |
| End of contract | `CONTRACT_EXPIRED` | |
| Extension | `RENEWED` | after a good run |
| Retirement | `RETIRED` | optional |
| Trophy / award | `TROPHY`, `AWARD` | links to the app's awards page |
| Milestone | `MILESTONE` | 100th game, first win |

`source` is `season_runner`, `user`, `seeded` or `user_recollection` - the last
one exists exactly because a world fact can predate the record.

## Board confidence

`ManagerProfile.sack_risk(window=8)` already reads points vs xP over a rolling
window. The ledger's `confidence` is the long memory the 8-game window cannot
hold, derived from every match in the spell:

```
confidence = clamp( 0.60 + 0.06 * sum(pts - xp), 0.0, 1.0 )
```

Below 0.25 for two matchdays suggests a sacking; above 0.80 across a season
suggests a renewal. `sack_risk` stays the short-term view; `confidence` is the
story. A charismatic manager (`man_management`, `face_pressure`) can be given a
`patience` modifier when the board logic is built.

## Reputation and the carousel

`reputation` (0-100) rises with points over expectation, titles and honours, and
decays slowly with idleness. When a club has a vacancy, hiring scores candidates:

```
0.40 * philosophy_fit(club identity, manager)
+ 0.35 * reputation
+ 0.15 * affordability
+ 0.10 * board risk tolerance
```

That is what turns a sacking into drama instead of a cosmetic swap: the man you
fired is a candidate elsewhere - possibly at your rival - and his memory
(`manager_brains/live/<Club>/memory.json`, snapshotted into
`snapshots/<spell_id>/` at the end of a spell) travels with him.

## Migration

1. Seed every current coach from `manager_state.json` (18 people, `source: seeded`).
2. Seed one spell per club from `ManagerProfile.result_history`, joined to
   `season_stats.json` for opponent / venue / score. The ledger starts where the
   manager system starts, not where the season does.
3. Rebuild the remembered Play City change at MD8: split the seeded spell, close
   the predecessor spell with `manager_id: null` and `source: user_recollection`.
4. From MD14 on, the season runner appends match rows and events.
5. The app later gets the views: a Manager page (career register, sack race,
   carousel timeline), and `build_news.py` can quote `reason` directly.

## Deliberately out of scope

Backroom staff, agents, compensation money (needs club finances), and manager
head-to-head as a stored field - it is derivable from the per-match rows, so it
is never stored.

## What is built now

- `manager_ledger.py` - ledger module + CLI:
  - `seed` - from `manager_state.json` (idempotent)
  - `sync` - append new matchdays, record manager changes instead of renaming
  - `status`, `history <club|manager>`, `index`, `validate`
- `manager_ledger/` - seeded from the live state: **20 people, 21 spells, 148
  match rows, 2 events**. Play City is the proof: `spl-0011` Unrecorded
  predecessor (MD5-8, `SACKED` `USER_RECOLLECTION`) and `spl-0012` Respi Tepiro
  (MD8-, confidence 0.75).
- `tests/test_manager_ledger.py` - 9 tests: philosophy immutability, event
  dedupe across reload, career totals, same-matchday replacement, confidence
  direction and sack line, recollection split, seed idempotency, sync appending
  rows once, and sync recording a change instead of renaming.

Open next: hook `sync` into the matchday routine, then export the views (sack
race, carousel timeline) to the app.
