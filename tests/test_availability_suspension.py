"""Availability / card-suspension regressions — ``squad_manager.AvailabilityChecker``
=====================================================================================

THE BUG (measured 2026-11-30)
-----------------------------
Hillary Monzade (Pearls) was sent off at MD6.  He served his one-match ban, and
``season_state.json`` correctly reported ``red_card_ban = 0`` — yet he was still
excluded at MD12.  Six other carded players across the league were pinned the
same way (Carlos Salav, Lesley Lehton, Marko Rovia, Doarley, Charles Leston,
Ludo Tyler); every one of them had ``state ban = 0``.

``AvailabilityChecker._assess_player`` read the player's newest match row out of
a six-matchday lookback window and treated "newest row has ``red_cards >= 1``"
as "suspended now".  A banned player does not play, so he never produces a newer
row: the carded row re-triggered the ban every matchday until it aged out of the
window.  ONE match became SIX.

    pre-fix, Monzade (red MD6):  MD7 BAN MD8 BAN MD9 BAN MD10 BAN MD11 BAN
                                 MD12 BAN -> finally free at MD13

``auto_run_match._build_availability`` could not save him either: it keeps a
file-derived hard status over ``SeasonState`` (auto_run_match.py:548-552), so
the state's correct ``red_card_ban = 0`` never reached the XI selector.

The fix gates both card rules on the card being in the *immediately previous*
matchday — the only matchday a card ban can ever apply to.  ``SeasonState``
stays the authority for a ban carried across a missed fixture.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from squad_manager import AvailabilityChecker, AvailabilityStatus

TEAM = "Pearls"
PLAYER = "Hillary Monzade"


# ── helpers ────────────────────────────────────────────────────────────────

def _history(*specs) -> pd.DataFrame:
    """Build a player's match rows, newest first, as ``check()`` hands them over.

    Each spec is ``(matchday, red_cards, yellow_cards, minutes_played)``.
    """
    rows = [
        {
            "player": PLAYER,
            "_matchday": md,
            "red_cards": red,
            "yellow_cards": yel,
            "minutes_played": mins,
            "ending_stamina": 80.0,
        }
        for md, red, yel, mins in specs
    ]
    df = pd.DataFrame(rows)
    return df.sort_values("_matchday", ascending=False).reset_index(drop=True)


def _write_matchday(root: Path, md: int, name: str = PLAYER, *,
                    red: int = 0, yellow: int = 0, minutes: int = 90) -> None:
    """Write a minimal ``plofa_output`` player CSV so the file route runs."""
    folder = root / f"Pearls_vs_Rival_MD{md:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"Pearls_vs_Rival_MD{md}_players.csv"
    pd.DataFrame([{
        "player": name,
        "team": TEAM,
        "red_cards": red,
        "yellow_cards": yellow,
        "minutes_played": minutes,
        "ending_stamina": 80.0,
    }]).to_csv(path, index=False)


def _status(rows: pd.DataFrame, current_md: int):
    return AvailabilityChecker()._assess_player(PLAYER, rows, current_md)


# ── the reported bug: a red card bans ONE match ────────────────────────────

def test_red_card_bans_only_the_next_matchday():
    """Red at MD6 -> suspended at MD7, available at MD8 onward."""
    rows = _history((6, 1, 1, 65), (5, 0, 0, 74), (4, 0, 0, 99))

    assert _status(rows, 7).status is AvailabilityStatus.SUSPENDED_RED
    for md in (8, 9, 10, 11, 12):
        assert _status(rows, md).status is not AvailabilityStatus.SUSPENDED_RED, (
            f"a one-match ban must not still be in force at MD{md}"
        )


def test_red_card_ban_expires_while_the_row_is_still_in_the_lookback_window():
    """The exact Monzade case: at MD12 the MD6 row is still inside the window.

    The window is `lookback_matchdays=6`, so MD6 is visible from MD7 to MD12.
    Pre-fix every one of those six matchdays returned SUSPENDED_RED.
    """
    rows = _history((6, 1, 1, 65))
    seen = {md: _status(rows, md).status for md in range(7, 13)}
    banned = [md for md, st in seen.items() if st is AvailabilityStatus.SUSPENDED_RED]

    assert banned == [7], f"expected one banned matchday, got {banned}"


def test_red_card_bans_the_next_matchday_even_if_the_player_missed_a_fixture():
    """A card in the immediately previous match is always a ban, whoever else missed."""
    rows = _history((9, 1, 0, 90))
    assert _status(rows, 10).status is AvailabilityStatus.SUSPENDED_RED


def test_rows_without_matchday_stamps_keep_the_legacy_behaviour():
    """No `_matchday` column -> trust the newest row (never silently un-ban)."""
    rows = _history((6, 1, 1, 65)).drop(columns=["_matchday"])
    assert _status(rows, 12).status is AvailabilityStatus.SUSPENDED_RED


# ── same defect class in the 5-yellow rule ─────────────────────────────────

def test_five_yellows_bans_only_the_next_matchday():
    """5th yellow at MD5 -> suspended at MD6, available at MD7 onward."""
    rows = _history(
        (5, 0, 1, 90), (4, 0, 1, 90), (3, 0, 1, 90), (2, 0, 1, 90), (1, 0, 1, 90),
    )

    assert _status(rows, 6).status is AvailabilityStatus.SUSPENDED_YEL
    for md in (7, 8, 9, 10, 11):
        assert _status(rows, md).status is not AvailabilityStatus.SUSPENDED_YEL


def test_four_yellows_never_ban():
    rows = _history(
        (5, 0, 1, 90), (4, 0, 1, 90), (3, 0, 1, 90), (2, 0, 1, 90), (1, 0, 0, 90),
    )
    assert _status(rows, 6).status is AvailabilityStatus.FIT


# ── end-to-end through check() on a real folder layout ─────────────────────

def test_check_releases_a_one_match_red_card_at_the_reported_matchday(tmp_path):
    """MD6 red, read through the public API at MD12: fit."""
    _write_matchday(tmp_path, 5)
    _write_matchday(tmp_path, 6, red=1, yellow=1, minutes=65)
    checker = AvailabilityChecker(str(tmp_path))

    at_seven = checker.check(TEAM, 7)
    assert at_seven[PLAYER].status is AvailabilityStatus.SUSPENDED_RED

    for md in (8, 9, 10, 11, 12):
        report = checker.check(TEAM, md)
        assert report[PLAYER].status is AvailabilityStatus.FIT, (
            f"MD{md}: {report[PLAYER].status.value} — {report[PLAYER].reason}"
        )


def test_build_availability_does_not_keep_a_served_file_ban(tmp_path):
    """The merge must not resurrect a ban SeasonState has already served.

    auto_run_match._build_availability keeps a file-derived hard status over
    SeasonState (the MD6 desync left the red card out of the state entirely),
    which is why the stale file verdict reached the XI selector unchecked.
    """
    pytest.importorskip("auto_run_match")
    from auto_run_match import _build_availability
    from season_manager import SeasonState

    _write_matchday(tmp_path, 5)
    _write_matchday(tmp_path, 6, red=1, yellow=1, minutes=65)

    state = SeasonState("26/27", path=str(tmp_path / "season_state.json"))
    state.players = {
        PLAYER: {
            "confidence": 66.7,
            "fatigue_level": 0.6,
            "starting_stamina": 99.4,
            "is_injured": False,
            "injury_type": "none",
            "yellow_cards_last_6": [1, 0, 0, 0],
            "red_card_ban": 0,          # the ban was recorded and served
            "season_minutes": 310,
            "season_matches": 4,
            "recent_ratings": [6.0] * 5,
            "recent_goals": [0] * 5,
        }
    }

    availability = _build_availability(TEAM, 12, state, str(tmp_path), None)
    assert availability[PLAYER].status is AvailabilityStatus.FIT


# ── the real fixture ──────────────────────────────────────────────────────

REPO = Path(__file__).resolve().parents[1]
LIVE_OUTPUTS = REPO / "plofa_output"


@pytest.mark.skipif(
    not (LIVE_OUTPUTS / "Pearls_vs_Justice_MD06").is_dir(),
    reason="live plofa_output fixture folder not present",
)
def test_monzade_live_fixture_is_available_from_md8():
    """Real 26/27 data: sent off at MD6, so he is out at MD7 only."""
    checker = AvailabilityChecker(str(LIVE_OUTPUTS))

    assert checker.check(TEAM, 7)[PLAYER].status is AvailabilityStatus.SUSPENDED_RED
    for md in (8, 11, 12):
        got = checker.check(TEAM, md).get(PLAYER)
        if got is None:          # aged out of the lookback window entirely
            continue
        assert got.status is AvailabilityStatus.FIT, f"MD{md}: {got.reason}"


@pytest.mark.skipif(
    not (LIVE_OUTPUTS / "Pearls_vs_Justice_MD06").is_dir(),
    reason="live plofa_output fixture folder not present",
)
def test_no_phantom_suspensions_league_wide_at_md12():
    """The 2026-11-30 sweep: seven players were pinned with state ban = 0."""
    state_path = REPO / "season_state.json"
    if not state_path.exists():
        pytest.skip("no season_state.json")

    state = json.loads(state_path.read_text(encoding="utf-8"))
    players = state.get("players", {})
    ledger = state.get("fixture_ledger", {})
    teams = sorted({k.split("|")[1] for k in ledger} | {k.split("|")[2] for k in ledger})
    if not teams:
        pytest.skip("fixture ledger is empty")

    checker = AvailabilityChecker(str(LIVE_OUTPUTS))
    phantom = []
    for team in teams:
        for name, avail in checker.check(team, 12).items():
            season = players.get(name, {})
            if avail.status is AvailabilityStatus.SUSPENDED_RED and not season.get("red_card_ban"):
                phantom.append((team, name, "red", avail.reason))
            if avail.status is AvailabilityStatus.SUSPENDED_YEL and \
                    sum(season.get("yellow_cards_last_6") or []) < 5:
                phantom.append((team, name, "yellow", avail.reason))

    assert not phantom, f"file route re-banned players the season state has released: {phantom}"
