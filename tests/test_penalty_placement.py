"""Penalties have a real, varied goal-plane entry point (x, y, z).

The set-piece chains build no ball flight, so until 2026-12-01 a penalty had
no endpoint at all: the exporter reconstructed one from the FIXED penalty-spot
origin (94, 34) / (11, 34), which made every penalty from a given half land on
the exact same central point with no height. This module locks in the fix:
``aim_penalty_placement`` supplies a per-kick aim point, ``_penalty_chain``
records it in event metadata, and the exporter uses it verbatim.

The outcome roll is untouched — placement is a passive observer, so no match
result changes with this file.
"""
import random
from types import SimpleNamespace

from match_engine import EventType, MatchEvent, SituationType
from possession_physics import aim_penalty_placement
from event_chain import SetPieceChain
from exporter import PLOFAExporter, StatAccumulator


def _dna(skill=85.0, foot="right"):
    return SimpleNamespace(
        technical=SimpleNamespace(penalty_taking=skill, finishing=80.0),
        physical=SimpleNamespace(strength=75.0),
        mental=SimpleNamespace(composure=80.0),
        preferred_foot=foot,
        gk_attrs=SimpleNamespace(reflexes=70.0),
    )


# ── the aim helper ─────────────────────────────────────────────────────

def test_penalty_aim_is_on_the_goal_plane_and_inside_the_frame():
    dna = _dna()
    for right in (True, False):
        for i in range(60):
            p = aim_penalty_placement(dna, right, random.Random(i))
            assert p.x == (105.0 if right else 0.0)
            assert 30.46 <= p.y <= 37.54       # posts at 30.34 / 37.66
            assert 0.08 <= p.z <= 2.36          # under the 2.44 m bar


def test_penalty_aim_varies_between_kicks():
    dna = _dna()
    pts = [aim_penalty_placement(dna, True, random.Random(i)) for i in range(40)]
    assert len({p.y for p in pts}) > 25
    assert len({p.z for p in pts}) > 20


def test_penalty_aim_is_mirror_exact():
    """Attacking right from a given draw == attacking left, y mirrored."""
    dna = _dna()
    for i in range(30):
        rp = aim_penalty_placement(dna, True, random.Random(i))
        lp = aim_penalty_placement(dna, False, random.Random(i))
        assert rp.x == 105.0 and lp.x == 0.0
        assert rp.y == lp.y
        assert rp.z == lp.z


def test_skilled_takers_hug_the_posts_more_than_poor_ones():
    def mean_edge(skill):
        dna = _dna(skill=skill)
        vals = []
        for i in range(400):
            p = aim_penalty_placement(dna, True, random.Random(i))
            vals.append(abs(p.y - 34.0))
        return sum(vals) / len(vals)

    assert mean_edge(95.0) > mean_edge(40.0) + 0.25


# ── the chain records it on the events ────────────────────────────────

def _penalty_events(monkeypatch, n=40):
    """Run ``_penalty_chain`` ``n`` times with a small library of fake takers."""
    takers = [SimpleNamespace(name=f"Taker{i}", dna=_dna(skill=60.0 + i % 40,
                                                        foot="right" if i % 2 else "left"))
              for i in range(n)]
    gk = SimpleNamespace(name="Keeper", dna=_dna())
    picked = iter(takers)
    monkeypatch.setattr(SetPieceChain, "_pick_sp_taker", classmethod(
        lambda cls, players, situation="setpiece", **ctx: next(picked)))
    monkeypatch.setattr(SetPieceChain, "_pick_gk_player", classmethod(
        lambda cls, players: gk))

    state = SimpleNamespace(phase=None, game_state=None)
    out = []
    for taker in takers:
        res = SetPieceChain._penalty_chain(
            45, "Home", "Away", [taker], [gk], state, attacks_right=True)
        out.extend(res.events)
    return out


def test_penalty_events_carry_a_varied_goal_plane_point(monkeypatch):
    random.seed(1234)
    events = _penalty_events(monkeypatch, 40)
    shots = [e for e in events
             if e.event_type in (EventType.PENALTY_SCORED, EventType.PENALTY_MISSED)]
    assert len(shots) == 40
    assert any(e.event_type == EventType.PENALTY_SCORED for e in shots)
    assert any(e.event_type == EventType.PENALTY_MISSED for e in shots)
    for e in shots:
        phys = (e.metadata or {}).get("physics") or {}
        assert set(("target_x", "target_y", "target_z")) <= set(phys)
        assert phys["target_x"] == 105.0
        assert 30.46 <= phys["target_y"] <= 37.54
        assert 0.08 <= phys["target_z"] <= 2.36
    assert len({e.metadata["physics"]["target_y"] for e in shots}) > 20
    assert len({e.metadata["physics"]["target_z"] for e in shots}) > 20


# ── the exporter consumes it verbatim ─────────────────────────────────

def _bare_exporter(timeline):
    exp = PLOFAExporter.__new__(PLOFAExporter)
    exp.result = SimpleNamespace(timeline=timeline)
    return exp


def _penalty_event(name, target_y, target_z, scored):
    return MatchEvent(
        minute=45, second=12, event_type=(
            EventType.PENALTY_SCORED if scored else EventType.PENALTY_MISSED),
        team="Home", player="Taker",
        situation=SituationType.PENALTY,
        location_x=94.0, location_y=34.0,
        metadata={"physics": {"target_x": 105.0,
                              "target_y": target_y,
                              "target_z": target_z}},
    )


def test_timeline_rows_use_real_penalty_placement():
    events = [
        _penalty_event("a", 37.1, 0.42, True),
        _penalty_event("b", 30.8, 1.73, False),
    ]
    rows = _bare_exporter(events)._timeline_json()
    assert len(rows) == 2
    first, second = rows
    assert (first["end_x"], first["end_y"], first["end_z"]) == (105.0, 37.1, 0.42)
    assert (second["end_x"], second["end_y"], second["end_z"]) == (105.0, 30.8, 1.73)
    assert first["end_y"] != second["end_y"]
    assert first["end_z"] != second["end_z"]


def test_shot_map_keeps_penalty_placement_instead_of_reconstructing():
    acc = StatAccumulator.__new__(StatAccumulator)
    actor = {
        "team": "Home", "shot_map": [], "xg": 0.0, "xg_penalty": 0.0, "npxg": 0.0,
        "xg_open_play": 0.0, "xg_setpiece": 0.0, "goals": 0, "pen_goals": 0,
        "pen_missed": 0, "shots_on_target": 0,
    }
    acc.stats = {"Taker": actor}
    acc._process_event(_penalty_event("a", 37.1, 0.42, True))
    acc._process_event(_penalty_event("b", 30.8, 1.73, False))
    shots = actor["shot_map"]
    assert len(shots) == 2
    assert shots[0]["end_x"] == 105.0
    assert shots[0]["end_y"] == 37.1
    assert shots[0]["end_z"] == 0.42
    assert shots[0]["trajectory"] == "penalty_placement"
    assert shots[1]["end_y"] == 30.8
    assert shots[1]["end_z"] == 1.73


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
