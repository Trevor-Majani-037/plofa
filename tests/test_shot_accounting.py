"""
PLOFA 26/27 - CANONICAL SHOT ACCOUNTING (Phase 0)
==================================================
tests/test_shot_accounting.py

What this file pins:

  * `shot_accounting.canonical_shots` pairs the timeline rows that describe
    ONE attempt into ONE record: a goal following its shot is that shot's
    outcome; a direct free-kick marker is not a second shot; a penalty is one
    shot whose on-target flag comes from physics, never from a default
    "saved".
  * The derived per-player totals satisfy the invariants the exporter and the
    chance ledger rely on (one exhaustive bucket per shot, xG = penalty +
    open play + set piece, npxg = open play + set piece).
  * `ChanceCreationLedger` under PLOFA_SHOT_ACCOUNTING_V2 sees exactly the
    canonical population (and the legacy path is unchanged when it is OFF).
  * The exporter's canonical overlay rewrites only shot fields, draws no
    random numbers and never touches the timeline.
  * PLOFA_SHOT_SITUATION_STAMP gives fast-break misses their real situation
    and direct free-kick outcomes DIRECT_FREEKICK, with the same events,
    players and random stream as the flag OFF.
"""
from __future__ import annotations

import os
import random
from types import SimpleNamespace

import pytest

from match_engine import MatchEvent, EventType, SituationType
import shot_accounting as SA
from chance_creation import ChanceCreationLedger
from exporter import StatAccumulator
from tools.diag._diag_shot_accounting import _event_from_row


# ── helpers ──────────────────────────────────────────────────────

def evt(etype, team="Home", player="S", **kw):
    base = dict(
        minute=10, second=0, secondary_player=None,
        situation=SituationType.OPEN_PLAY,
        location_x=90.0, location_y=34.0, end_x=None, end_y=None,
        xg=0.0, xa=0.0, outcome=True, body_part="right_foot",
        metadata={},
    )
    base.update(kw)
    return MatchEvent(event_type=etype, team=team, player=player, **base)


def canon(timeline, **kw):
    counters = {}
    records = SA.canonical_shots(timeline, counters)
    return records, SA.summarize_by_player(records), counters


# ── pairing rules ───────────────────────────────────────────────

def test_sot_then_goal_is_one_shot_one_sot_one_xg():
    records, totals, _ = canon([
        evt(EventType.SHOT_ON_TARGET, xg=0.35),
        evt(EventType.GOAL, xg=0.35),
    ])
    assert len(records) == 1
    r = records[0]
    assert r.outcome == "goal" and r.is_shot_on_target
    assert r.pair_rule == "open_shot+goal"
    assert totals["S"]["shots"] == 1
    assert totals["S"]["shots_on_target"] == 1
    assert totals["S"]["xg"] == pytest.approx(0.35)


def test_woodwork_then_goal_is_one_shot_and_not_also_woodwork():
    records, totals, _ = canon([
        evt(EventType.HIT_WOODWORK, xg=0.40),
        evt(EventType.GOAL, xg=0.40),
    ])
    assert len(records) == 1
    assert records[0].outcome == "goal"
    assert totals["S"]["shots"] == 1
    assert totals["S"]["shots_on_target"] == 1
    assert totals["S"]["hit_woodwork"] == 0


def test_woodwork_without_goal_is_its_own_bucket_not_sot():
    _, totals, _ = canon([evt(EventType.HIT_WOODWORK, xg=0.2)])
    assert totals["S"]["hit_woodwork"] == 1
    assert totals["S"]["shots_on_target"] == 0
    assert totals["S"]["shots"] == 1


def test_save_and_corner_are_never_shots():
    records, _, _ = canon([
        evt(EventType.CORNER_TAKEN, situation=SituationType.CORNER),
        evt(EventType.SAVE, team="Away", player="GK"),
        evt(EventType.FREEKICK_WON),
        evt(EventType.PASS, secondary_player="X", end_x=70.0),
        evt(EventType.CARRY, end_x=95.0),
    ])
    assert records == []


def test_direct_freekick_marker_pairs_to_its_outcome():
    records, totals, counters = canon([
        evt(EventType.FREEKICK_WON),
        evt(EventType.FREEKICK_DIRECT, player="T"),
        evt(EventType.SHOT_OFF_TARGET, player="T", xg=0.05),
    ])
    assert len(records) == 1
    r = records[0]
    assert r.situation == "DIRECT_FREEKICK"
    assert r.pair_rule == "freekick_direct+outcome"
    assert r.marker_event_index == 1
    assert r.xg == pytest.approx(0.05)
    assert counters["freekick_paired"] == 1
    assert totals["T"]["shots"] == 1
    assert totals["T"]["shots_off_target"] == 1


def test_unpaired_freekick_marker_is_reported_not_counted():
    records, _, counters = canon([evt(EventType.FREEKICK_DIRECT, player="T")])
    assert records == []
    assert counters["orphan_freekick_marker"] == 1


def test_freekick_marker_does_not_pair_with_another_player():
    records, _, counters = canon([
        evt(EventType.FREEKICK_DIRECT, player="T"),
        evt(EventType.SHOT_ON_TARGET, player="OTHER", xg=0.1),
    ])
    assert len(records) == 1
    assert records[0].situation == "OPEN_PLAY"
    assert counters["orphan_freekick_marker"] == 1


def test_orphan_goal_is_one_shot_and_counted():
    records, totals, counters = canon([evt(EventType.GOAL, xg=0.3)])
    assert len(records) == 1
    assert records[0].outcome == "goal"
    assert records[0].pair_rule == "orphan_goal"
    assert counters["orphan_goal"] == 1
    assert totals["S"]["shots"] == 1


def test_freekick_marker_then_bare_goal_is_one_direct_freekick_shot():
    records, _, counters = canon([
        evt(EventType.FREEKICK_DIRECT, player="T"),
        evt(EventType.GOAL, player="T", xg=0.07),
    ])
    assert len(records) == 1
    assert records[0].pair_rule == "freekick_direct+goal"
    assert records[0].situation == "DIRECT_FREEKICK"
    assert records[0].outcome == "goal"
    assert counters["freekick_paired"] == 1
    assert counters.get("orphan_goal", 0) == 0


def test_a_rebound_goal_by_another_player_is_its_own_shot():
    records, _, _ = canon([
        evt(EventType.SHOT_ON_TARGET, player="D", xg=0.5),
        evt(EventType.SAVE, team="Away", player="GK"),
        evt(EventType.GOAL, player="E", xg=0.8),
    ])
    assert [r.shooter for r in records] == ["D", "E"]
    assert records[0].outcome == "save"
    assert records[1].outcome == "goal"


# ── penalties ──────────────────────────────────────────────────

def test_penalty_scored_is_one_goal_shot():
    _, totals, _ = canon([evt(EventType.PENALTY_SCORED, xg=0.79)])
    assert totals["S"]["shots"] == 1
    assert totals["S"]["shots_on_target"] == 1
    assert totals["S"]["xg_penalty"] == pytest.approx(0.79)


def test_penalty_missed_without_metadata_is_not_saved_by_default():
    """A following SAVE is not evidence: the legacy chain emitted one after
    EVERY miss. Without physics the miss stays off target and unsaved."""
    records, totals, counters = canon([
        evt(EventType.PENALTY_MISSED, xg=0.79),
        evt(EventType.SAVE, team="Away", player="GK"),
    ])
    assert len(records) == 1
    assert records[0].outcome == "miss"
    assert not records[0].is_shot_on_target
    assert totals["S"]["shots_off_target"] == 1
    assert totals["S"]["shots_on_target"] == 0
    assert counters["penalty_off_target"] == 1


def test_penalty_missed_with_physics_inside_the_frame_is_on_target():
    records, _, counters = canon([
        evt(EventType.PENALTY_MISSED, xg=0.79,
            metadata={"physics": {"target_x": 105.0, "target_y": 34.5,
                                  "target_z": 1.2}}),
    ])
    assert records[0].is_shot_on_target
    assert records[0].outcome == "save"
    assert counters["penalty_on_target"] == 1


def test_penalty_missed_with_physics_outside_the_frame_is_off_target():
    records, _, _ = canon([
        evt(EventType.PENALTY_MISSED, xg=0.79,
            metadata={"physics": {"target_x": 105.0, "target_y": 39.5,
                                  "target_z": 1.2}}),
    ])
    assert not records[0].is_shot_on_target
    assert records[0].outcome == "miss"


# ── invariants ────────────────────────────────────────────────

def test_invariants_hold_on_a_mixed_timeline():
    timeline = [
        evt(EventType.PASS, secondary_player="S", end_x=80.0),
        evt(EventType.SHOT_ON_TARGET, xg=0.2),
        evt(EventType.GOAL, xg=0.2),
        evt(EventType.FREEKICK_WON),
        evt(EventType.FREEKICK_DIRECT, player="T"),
        evt(EventType.SHOT_BLOCKED, player="T", xg=0.05),
        evt(EventType.PENALTY_SCORED, player="P", xg=0.79),
        evt(EventType.PENALTY_MISSED, player="Q", xg=0.79,
            metadata={"physics": {"target_x": 105.0, "target_y": 34.0,
                                  "target_z": 0.5}}),
        evt(EventType.HIT_WOODWORK, player="W", xg=0.3),
    ]
    records, totals, _ = canon(timeline)
    assert len(records) == 5
    assert SA.check_invariants(totals) == []


# ── ledger ────────────────────────────────────────────────────

def _ledger_timeline():
    return [
        evt(EventType.PASS, player="A", secondary_player="S", end_x=84.0),
        evt(EventType.SHOT_ON_TARGET, player="S", xg=0.3),
        evt(EventType.GOAL, player="S", xg=0.3, secondary_player="A"),
        evt(EventType.FREEKICK_WON, player="T"),
        evt(EventType.FREEKICK_DIRECT, player="T"),
        evt(EventType.SHOT_OFF_TARGET, player="T", xg=0.04),
        evt(EventType.PENALTY_MISSED, player="P", xg=0.79),
    ]


def test_ledger_v2_sees_the_canonical_population(monkeypatch):
    monkeypatch.setenv("PLOFA_SHOT_ACCOUNTING_V2", "1")
    timeline = _ledger_timeline()
    ledger = ChanceCreationLedger(timeline).compute()
    records = SA.canonical_shots(timeline)
    assert len(ledger.records) == len(records) == 3
    by_shooter = {r.shooter: r for r in ledger.records}
    # the direct free kick is one shot, stamped as a set piece
    assert by_shooter["T"].situation == "DIRECT_FREEKICK"
    # the goal following the shot is the same shot, with the real assist
    assert by_shooter["S"].outcome == "goal"
    assert by_shooter["S"].creator == "A"
    # the missed penalty is not a save
    assert by_shooter["P"].outcome == "miss"


def test_ledger_legacy_still_counts_the_freekick_marker_as_a_shot(monkeypatch):
    """The legacy path is the reason the flag exists: the marker and its
    outcome were two shots. Pinned so the V2 fix cannot silently regress."""
    monkeypatch.setenv("PLOFA_SHOT_ACCOUNTING_V2", "0")
    ledger = ChanceCreationLedger(_ledger_timeline()).compute()
    assert len(ledger.records) == 4


#: One real stored feed. Untracked season output, so the test SKIPS when the
#: file is absent rather than depending on a live file's existence.
STORED_FIXTURE = os.path.join(
    "plofa_output", "Avada_Zenith_vs_Claw_MD03", "Avada_Zenith_vs_Claw_MD3.json")


def test_ledger_and_exporter_agree_on_a_stored_fixture(monkeypatch):
    """Phase 0 exit criterion: on a real stored match the ledger and the
    exporter see the same shots, player by player."""
    import json
    if not os.path.exists(STORED_FIXTURE):
        pytest.skip(f"stored fixture not present: {STORED_FIXTURE}")
    monkeypatch.setenv("PLOFA_SHOT_ACCOUNTING_V2", "1")
    with open(STORED_FIXTURE, encoding="utf-8") as f:
        rows = json.load(f)["timeline"]
    events = [e for e in (_event_from_row(r) for r in rows) if e is not None]

    ledger = ChanceCreationLedger(events).compute()
    acc, _ = _overlay(events)

    assert len(ledger.records) == sum(s["shots"] for s in acc.stats.values())
    assert len(ledger.records) > 0
    for name, s in acc.stats.items():
        ledger_shots = sum(1 for r in ledger.records if r.shooter == name)
        assert s["shots"] == ledger_shots, name
        assert len(s["shot_map"]) == ledger_shots, name


# ── exporter overlay ─────────────────────────────────────────

def _overlay(timeline, seed=7):
    """Run the canonical overlay on a bare accumulator (no match needed)."""
    acc = object.__new__(StatAccumulator)
    acc.result = SimpleNamespace(
        timeline=timeline,
        config=SimpleNamespace(home_team="Home", away_team="Away"))
    acc.stats = {}
    for e in timeline:
        if e.player:
            acc.stats.setdefault(e.player, {"team": e.team})
    random.seed(seed)
    state_before = random.getstate()
    acc._apply_canonical_shots()
    return acc, state_before


def test_overlay_rewrites_shot_fields_and_draws_no_randomness():
    timeline = [
        evt(EventType.SHOT_ON_TARGET, xg=0.35, end_x=105.0, end_y=34.0),
        evt(EventType.GOAL, xg=0.35, end_x=105.0, end_y=34.0),
        evt(EventType.PENALTY_MISSED, player="P", xg=0.79),
    ]
    acc, state_before = _overlay(timeline)
    assert random.getstate() == state_before, "the overlay must not consume RNG"
    s = acc.stats["S"]
    assert s["shots"] == 1
    assert s["shots_on_target"] == 1
    assert s["xg"] == pytest.approx(0.35)
    assert len(s["shot_map"]) == 1
    assert s["shot_map"][0]["outcome"] == "goal"
    p = acc.stats["P"]
    assert p["shot_map"][0]["outcome"] == "miss", "no default 'saved'"


def test_overlay_does_not_touch_the_timeline():
    timeline = [evt(EventType.SHOT_ON_TARGET, xg=0.2), evt(EventType.GOAL, xg=0.2)]
    before = [(e.event_type, e.player, e.situation, e.xg) for e in timeline]
    _overlay(timeline)
    after = [(e.event_type, e.player, e.situation, e.xg) for e in timeline]
    assert before == after


def test_goal_after_shot_is_not_double_counted_end_to_end(monkeypatch):
    """The measured defect: GOAL used to add its own SOT and xG on top of the
    shot. After the loop and the overlay, a SOT+GOAL is one shot, 0.35 xG."""
    monkeypatch.setenv("PLOFA_SHOT_ACCOUNTING_V2", "1")
    sot = evt(EventType.SHOT_ON_TARGET, xg=0.35)
    goal = evt(EventType.GOAL, xg=0.35, secondary_player="A")
    acc = object.__new__(StatAccumulator)
    acc.result = SimpleNamespace(
        timeline=[sot, goal],
        config=SimpleNamespace(home_team="Home", away_team="Away"))
    keys = {
        "goals": 0, "shots_on_target": 0, "shots_off_target": 0,
        "shots_blocked_att": 0, "hit_woodwork": 0,
        "shots_inside_box": 0, "shots_outside_box": 0,
        "big_chances_scored": 0, "big_chances_received": 0,
        "xg": 0.0, "npxg": 0.0, "xg_open_play": 0.0, "xg_setpiece": 0.0,
        "xg_penalty": 0.0, "pen_goals": 0, "open_play_goals": 0,
        "headed_goals": 0, "left_foot_goals": 0, "right_foot_goals": 0,
        "shot_map": [],
    }
    acc.stats = {
        "S": {"team": "Home", **keys},
        "A": {"team": "Home", "assists": 0, "gca": 0, "xa": 0.0,
              "xa_setpiece": 0.0, "open_play_assists": 0},
    }
    for e in (sot, goal):
        acc._process_event(e)
    before = acc.stats["S"]["xg"]
    acc._apply_canonical_shots()
    s = acc.stats["S"]
    assert before == pytest.approx(0.35), "the GOAL branch must not add a second xG"
    assert s["shots_on_target"] == 1
    assert s["shots"] == 1
    assert s["xg"] == pytest.approx(0.35)
    assert s["goals"] == 1
    assert acc.stats["A"]["assists"] == 1


# ── situation stamp ─────────────────────────────────────────

def _fake_p(name, pos):
    dna = SimpleNamespace(
        technical=SimpleNamespace(penalty_taking=85.0, finishing=80.0,
                                  free_kick=85.0),
        physical=SimpleNamespace(strength=75.0),
        mental=SimpleNamespace(composure=80.0, anticipation=70.0,
                               concentration=70.0),
        gk_attrs=SimpleNamespace(reflexes=70.0, positioning_gk=70.0),
        preferred_foot="right", specialties=[])
    return SimpleNamespace(name=name, position=pos, dna=dna, is_starter=True)


def _freekick_events(monkeypatch):
    from event_chain import SetPieceChain
    from match_engine import MatchState, MatchPhase

    taker = _fake_p("Taker", "CAM")
    gk = _fake_p("GK", "GK")
    monkeypatch.setattr(SetPieceChain, "_pick_sp_taker", classmethod(
        lambda cls, players, situation="setpiece", **ctx: taker))
    monkeypatch.setattr(SetPieceChain, "_pick_gk_player", classmethod(
        lambda cls, players: gk))
    state = MatchState()
    state.phase = MatchPhase.FIRST_SPELL
    state.minute = 30
    state.match_clock_s = 1800.0
    random.seed(123)
    return SetPieceChain._freekick_chain(
        30, "Home", "Away", [taker], [gk], state,
        SituationType.DIRECT_FREEKICK, True,
        context_x=85.0, context_y=34.0)


def test_direct_freekick_outcomes_carry_their_situation(monkeypatch):
    monkeypatch.setenv("PLOFA_SHOT_SITUATION_STAMP", "1")
    res = _freekick_events(monkeypatch)
    shot_like = [e for e in res.events if e.event_type in (
        EventType.SHOT_ON_TARGET, EventType.SHOT_OFF_TARGET,
        EventType.SHOT_BLOCKED, EventType.SAVE)]
    assert shot_like, "the chain must emit an outcome"
    for e in shot_like:
        assert e.situation == SituationType.DIRECT_FREEKICK, e.event_type.name


def test_direct_freekick_flag_off_keeps_legacy_payload(monkeypatch):
    monkeypatch.delenv("PLOFA_SHOT_SITUATION_STAMP", raising=False)
    res = _freekick_events(monkeypatch)
    shot_like = [e for e in res.events if e.event_type in (
        EventType.SHOT_ON_TARGET, EventType.SHOT_OFF_TARGET,
        EventType.SHOT_BLOCKED, EventType.SAVE)]
    assert shot_like
    for e in shot_like:
        assert e.situation == SituationType.OPEN_PLAY, e.event_type.name


def test_attack_chain_misses_keep_their_fast_break_situation():
    """The stored "fast break" bucket contains only on-target shots and
    woodwork because blocked/off-target rows lost the label. Sweep seeds:
    the flag must relabel exactly those rows and nothing else."""
    from tests.test_chance_truth import _build_engine, _attack

    def sweep(flag):
        if flag is None:
            os.environ.pop("PLOFA_SHOT_SITUATION_STAMP", None)
        else:
            os.environ["PLOFA_SHOT_SITUATION_STAMP"] = flag
        rows = []
        try:
            for seed in range(40):
                random.seed(3100 + seed)
                eng = _build_engine()
                res = _attack(eng, shooter="ST", assister="LW",
                              ctx_x=88.0, situation=SituationType.FAST_BREAK)
                for e in res.events:
                    if e.event_type in (
                            EventType.SHOT_BLOCKED, EventType.SHOT_OFF_TARGET,
                            EventType.SHOT_ON_TARGET, EventType.HIT_WOODWORK):
                        rows.append((e.event_type.name, e.player, e.second,
                                     round(e.xg, 4), e.situation.value))
        finally:
            os.environ.pop("PLOFA_SHOT_SITUATION_STAMP", None)
        return rows

    off = sweep(None)
    on = sweep("1")
    assert off and len(off) == len(on)
    # identical events, identical draws (the placeholder `second` is the RNG
    # canary), identical xG - only the situation field may differ
    assert [r[:4] for r in off] == [r[:4] for r in on]
    misses = [(a, b) for a, b in zip(off, on)
              if a[0] in ("SHOT_BLOCKED", "SHOT_OFF_TARGET")]
    assert misses, "the sweep produced no blocked/off-target shot to relabel"
    assert all(a[4] == "open_play" for a, _ in misses)
    assert all(b[4] == "fast_break" for _, b in misses)
