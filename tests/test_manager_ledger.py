"""Invariants of the manager ledger (docs/MANAGER_LEDGER.md).

Run: .venv\\Scripts\\python.exe -m pytest tests/test_manager_ledger.py -q
"""

import json

import pytest

from manager_ledger import ManagerLedger, UNRECORDED_NAME


def _ledger(tmp_path):
    return ManagerLedger(root=tmp_path / "ledger")


def _manager(ledger, name="Test Coach", philosophy="Possession"):
    return ledger.add_manager(name, philosophy, nationality="Tolodian",
                              traits={"risk_tolerance": 0.5},
                              mind={"pedagogy": 0.5}, season="26/27", matchday=1)


def test_philosophy_is_immutable(tmp_path):
    ledger = _ledger(tmp_path)
    manager = _manager(ledger)
    assert ledger.validate() == []
    manager["tactical_philosophy"] = "Counter"   # the thing the rule forbids
    ledger.save_manager(manager)
    problems = ledger.validate()
    assert any("tactical_philosophy changed" in p for p in problems)


def test_event_dedupe_survives_reload(tmp_path):
    ledger = _ledger(tmp_path)
    manager = _manager(ledger)
    first = ledger.append_event("APPOINTED", club="Test FC", season="26/27",
                                matchday=1, manager_id=manager["manager_id"])
    second = ledger.append_event("APPOINTED", club="Test FC", season="26/27",
                                 matchday=1, manager_id=manager["manager_id"])
    assert first is not None and second is None
    reloaded = _ledger(tmp_path)
    assert len([e for e in reloaded.events if e["type"] == "APPOINTED"]) == 1
    assert reloaded.validate() == []


def test_career_totals_from_matches(tmp_path):
    ledger = _ledger(tmp_path)
    manager = _manager(ledger)
    spell = ledger.open_spell("Test FC", "26/27", 1, manager["manager_id"])
    ledger.record_match(spell["spell_id"], "26/27", 1, opp="A", venue="H", gf=2, ga=0, pts=3, xp=1.4)
    ledger.record_match(spell["spell_id"], "26/27", 2, opp="B", venue="A", gf=1, ga=1, pts=1, xp=1.2)
    ledger.record_match(spell["spell_id"], "26/27", 3, opp="C", venue="H", gf=0, ga=1, pts=0, xp=1.8)
    career = ledger.career(manager["manager_id"])
    assert (career["matches"], career["w"], career["d"], career["l"]) == (3, 1, 1, 1)
    assert (career["gf"], career["ga"], career["gd"]) == (3, 2, 1)
    assert career["pts"] == pytest.approx(4.0)
    assert career["pps"] == pytest.approx(-0.4)


def test_record_match_replaces_same_matchday(tmp_path):
    ledger = _ledger(tmp_path)
    manager = _manager(ledger)
    spell = ledger.open_spell("Test FC", "26/27", 1, manager["manager_id"])
    ledger.record_match(spell["spell_id"], "26/27", 1, gf=1, ga=0, pts=3, xp=1.0)
    ledger.record_match(spell["spell_id"], "26/27", 1, gf=2, ga=0, pts=3, xp=1.2)
    rows = ledger.spells[spell["spell_id"]]["matches"]
    assert len(rows) == 1 and rows[0]["gf"] == 2


def test_confidence_direction_and_bounds(tmp_path):
    ledger = _ledger(tmp_path)
    manager = _manager(ledger)
    good = ledger.open_spell("Good FC", "26/27", 1, manager["manager_id"])
    bad = ledger.open_spell("Bad FC", "26/27", 1, None)
    for md in range(1, 7):
        ledger.record_match(good["spell_id"], "26/27", md, pts=3, xp=1.0)
        ledger.record_match(bad["spell_id"], "26/27", md, pts=0, xp=1.0)
    assert ledger.confidence(good["spell_id"]) > 0.6
    assert ledger.confidence(bad["spell_id"]) < 0.25   # below the sack line
    for sid in (good["spell_id"], bad["spell_id"]):
        assert 0.0 <= ledger.confidence(sid) <= 1.0


def _mini_world(tmp_path, with_play_city=True):
    state = {"managers": {
        "Alpha FC": {"name": "Alpha Boss", "tactical_philosophy": "Direct",
                     "nationality": "Tolodian", "risk_tolerance": 0.5,
                     "result_history": [[5, 3, 1.0], [7, 1, 1.2]]},
        "Beta FC": {"name": "Beta Boss", "tactical_philosophy": "Counter",
                    "nationality": "Tolodian", "risk_tolerance": 0.4,
                    "result_history": [[5, 0, 1.1], [6, 3, 2.0]]},
    }}
    if with_play_city:
        state["managers"]["Play City"] = {
            "name": "New Boss", "tactical_philosophy": "Possession",
            "nationality": "Spanish", "risk_tolerance": 0.45,
            "result_history": [[5, 0, 0.1], [7, 0, 0.6], [8, 3, 1.1], [9, 3, 1.6]],
        }
    stats = {"matches_processed": [
        {"matchday": 5, "home": "Alpha FC", "away": "Beta FC", "score": "2\u20130", "date": "2026-08-01"},
        {"matchday": 5, "home": "Play City", "away": "Gamma FC", "score": "1\u20132", "date": "2026-08-01"},
        {"matchday": 6, "home": "Beta FC", "away": "Alpha FC", "score": "0\u20130", "date": "2026-08-08"},
        {"matchday": 7, "home": "Alpha FC", "away": "Play City", "score": "1\u20131", "date": "2026-08-15"},
        {"matchday": 8, "home": "Play City", "away": "Uditon", "score": "5\u20132", "date": "2026-08-22"},
        {"matchday": 9, "home": "Avada Zenith", "away": "Play City", "score": "1\u20133", "date": "2026-08-29"},
    ]}
    state_path = tmp_path / "manager_state.json"
    stats_path = tmp_path / "season_stats.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    stats_path.write_text(json.dumps(stats), encoding="utf-8")
    return state_path, stats_path


def test_seed_splits_recollection_and_is_idempotent(tmp_path):
    ledger = _ledger(tmp_path)
    state_path, stats_path = _mini_world(tmp_path)
    first = ledger.seed_from_manager_state(state_path, stats_path)
    assert first["events"] == 2

    pc_spells = sorted((s for s in ledger.spells.values() if s["club"] == "Play City"),
                       key=lambda s: s["matchday_from"])
    assert len(pc_spells) == 2
    old, new = pc_spells
    assert old["manager_id"] is None and old["manager_name"] == UNRECORDED_NAME
    assert old["end"]["type"] == "SACKED" and old["end"]["matchday"] == 8
    assert [m["md"] for m in old["matches"]] == [5, 7]
    assert new["manager_name"] == "New Boss" and new["matchday_from"] == 8
    assert [m["md"] for m in new["matches"]] == [8, 9]
    # the fixture join carried opponent, venue and score
    assert (new["matches"][0]["opp"], new["matches"][0]["venue"],
            new["matches"][0]["gf"], new["matches"][0]["ga"]) == ("Uditon", "H", 5, 2)

    second = ledger.seed_from_manager_state(state_path, stats_path)
    assert second == {"managers": 0, "spells": 0, "matches": 0, "events": 0}
    assert ledger.validate() == []


def test_seed_without_recollection_keeps_one_spell(tmp_path):
    ledger = _ledger(tmp_path)
    state_path, stats_path = _mini_world(tmp_path, with_play_city=False)
    ledger.seed_from_manager_state(state_path, stats_path)
    assert not [e for e in ledger.events if e["source"] == "user_recollection"]
    alpha = [s for s in ledger.spells.values() if s["club"] == "Alpha FC"]
    assert len(alpha) == 1 and alpha[0]["matchday_from"] == 5
    assert len(alpha[0]["matches"]) == 2


def _add_fixture(stats_path, fixture):
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    stats["matches_processed"].append(fixture)
    stats_path.write_text(json.dumps(stats), encoding="utf-8")


def test_sync_appends_new_rows_once(tmp_path):
    ledger = _ledger(tmp_path)
    state_path, stats_path = _mini_world(tmp_path)
    ledger.seed_from_manager_state(state_path, stats_path)
    _add_fixture(stats_path, {"matchday": 10, "home": "Alpha FC", "away": "Delta FC",
                              "score": "2\u20131", "date": "2026-09-05"})
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["managers"]["Alpha FC"]["result_history"].append([10, 3, 1.3])
    state_path.write_text(json.dumps(state), encoding="utf-8")

    report = ledger.sync_from_manager_state(state_path, stats_path)
    assert report["rows_added"] == 1 and report["changes"] == []
    second = ledger.sync_from_manager_state(state_path, stats_path)
    assert second["rows_added"] == 0
    alpha = [s for s in ledger.spells.values() if s["club"] == "Alpha FC"][0]
    assert [m["md"] for m in alpha["matches"]] == [5, 7, 10]
    assert alpha["matches"][-1]["opp"] == "Delta FC"


def test_sync_records_manager_change_instead_of_renaming(tmp_path):
    ledger = _ledger(tmp_path)
    state_path, stats_path = _mini_world(tmp_path)
    ledger.seed_from_manager_state(state_path, stats_path)
    _add_fixture(stats_path, {"matchday": 10, "home": "Play City", "away": "Epsilon FC",
                              "score": "2\u20130", "date": "2026-09-05"})
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["managers"]["Play City"]["name"] = "Third Boss"
    state["managers"]["Play City"]["tactical_philosophy"] = "Counter"
    state["managers"]["Play City"]["result_history"].append([10, 3, 1.0])
    state_path.write_text(json.dumps(state), encoding="utf-8")

    report = ledger.sync_from_manager_state(state_path, stats_path)
    assert report["changes"] == [("Play City", "New Boss", "Third Boss")]
    spells = sorted((s for s in ledger.spells.values() if s["club"] == "Play City"),
                    key=lambda s: s["spell_id"])
    assert spells[1]["manager_name"] == "New Boss" and spells[1]["end"]["type"] == "SACKED"
    assert spells[2]["manager_name"] == "Third Boss" and spells[2]["matchday_from"] == 10
    # the new spell owns only the new match - history is never re-attributed
    assert [m["md"] for m in spells[2]["matches"]] == [10]
    third = ledger.find_manager("Third Boss")
    assert third["tactical_philosophy"] == "Counter"
    assert ledger.validate() == []
