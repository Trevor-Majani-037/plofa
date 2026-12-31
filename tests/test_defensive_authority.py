"""Defensive authority (Step 2) unit tests (2026-12-25).

Tests for the pure player authority module: own-read-driven decisions,
DNA suitability, claim scoring, commitment propensity, and all decision
helpers.  Default OFF = byte-identical legacy path; ON = player-driven.
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from defensive_authority import (
    authority_enabled, own_read, read_usable, read_meta,
    claim_score, commit_propensity, dna_suitability,
    select_claimant, select_owner_authority,
    press_decision, filter_race_defenders,
    filter_shot_blockers, select_pass_blocker_authority,
    select_aerial_defenders_authority, select_aerial_defender_authority,
    select_fouler_authority, transition_press_decision,
    chase_decision, keeper_ball_read,
    interception_reach, block_reach, aerial_contest_read,
    takeon_defend_decision, marking_claim_decision,
    commitment_latency_profile,
    MIN_CERTAINTY, MIN_READINESS, _flag_on, reset_probe, probe_snapshot,
    stakes_factor,
)
from defensive_ownership import CONTAIN_SITES, CLAIM_DISTANCE_M, role_claim
from defensive_vision import DefensiveRead


# Helper: minimal mock player object
def make_mock_player(name, position, dna=None):
    """Create a minimal mock player object."""
    class _Player:
        def __init__(self, name, position, dna):
            self.name = name
            self.position = position
            self.dna = dna
    return _Player(name, position, dna)


# Helper: minimal mock engine
def make_mock_engine(state=None, position_engine=None, defending_team="team1"):
    """Create a minimal mock engine."""
    class _PE:
        def __init__(self, attacks_right):
            self.states = {}
            self.team_attacks_right = {defending_team: attacks_right}
    class _Engine:
        def __init__(self, state, position_engine, defending_team):
            self.state = state
            self.position_engine = position_engine or _PE(True)
            self.active_players = {defending_team: []}
    return _Engine(state, position_engine, defending_team)


class TestAuthorityEnabled:
    """Test the gate flag."""

    def test_default_on(self, monkeypatch):
        monkeypatch.delenv("PLOFA_DEF_AUTHORITY", raising=False)
        assert authority_enabled() is True

    def test_with_flag_off(self, monkeypatch):
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY", "0")
        assert authority_enabled() is False


class TestOwnRead:
    """Test the own_read function produces a DefensiveRead."""

    def test_own_read_returns_defensive_read(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        player = make_mock_player("test", "CB")
        read = own_read(engine, player, "team1", 50.0, 30.0, 30.0)
        assert read is not None
        assert hasattr(read, "visible")
        assert hasattr(read, "certainty")
        assert hasattr(read, "danger")
        assert hasattr(read, "perceived_x")
        assert hasattr(read, "perceived_y")

    def test_read_usable_when_visible(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        player = make_mock_player("test", "CB")
        read = own_read(engine, player, "team1", 50.0, 30.0, 30.0)
        assert read_usable(read) is True  # default visible=True

    def test_read_unusable_when_not_visible(self):
        # own_read returns a read; make visible=False to test unusable
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        player = make_mock_player("test", "CB")
        read = own_read(engine, player, "team1", 50.0, 30.0, 30.0)
        read.visible = False
        assert read_usable(read) is False


class TestReadUsable:
    """Test read_usable logic using own_read outputs."""

    def test_visible_is_usable_via_own_read(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        player = make_mock_player("test", "CB")
        read = own_read(engine, player, "team1", 50.0, 30.0, 30.0)
        assert read_usable(read) is True

    def test_unusable_after_disabling_visibility(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        player = make_mock_player("test", "CB")
        read = own_read(engine, player, "team1", 50.0, 30.0, 30.0)
        read.visible = False
        assert read_usable(read) is False


class TestReadMeta:
    """Test read_meta produces correct metadata."""

    def test_read_meta_with_read(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        player = make_mock_player("test", "CB")
        read = own_read(engine, player, "team1", 50.0, 30.0, 30.0)
        md = read_meta(read)
        assert "def_true_x" in md
        assert "def_true_y" in md
        assert "def_read_visible" in md

    def test_read_meta_with_none(self):
        md = read_meta(None)
        assert md == {}


class TestClaimScore:
    """Test claim_score derives from player attributes, not role table."""

    def test_claim_score_with_usable_read(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        player = make_mock_player("test", "CB")
        read = own_read(engine, player, "team1", 50.0, 30.0, 30.0)
        # Distance 0 (at the contest point)
        score = claim_score(player, read, 0.0, mode="engage", stakes=1.0)
        assert score > 0.0

    def test_claim_score_unusable_read_returns_zero(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        player = make_mock_player("test", "CB")
        read = own_read(engine, player, "team1", 50.0, 30.0, 30.0)
        # Set visible=False to make it unusable
        read.visible = False
        score = claim_score(player, read, 0.0, mode="engage", stakes=1.0)
        assert score == 0.0

    def test_claim_score_zero_distance(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        player = make_mock_player("test", "CB")
        read = own_read(engine, player, "team1", 50.0, 30.0, 30.0)
        # At distance 0, prox = 1.0
        score = claim_score(player, read, 0.0, mode="engage", stakes=1.0)
        assert isinstance(score, float)


class TestCommitPropensity:
    """Test commit_propensity derives from read + DNA, not hardcoded weights."""

    def test_commit_propensity_unusable_read_returns_zero(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        player = make_mock_player("test", "CB")
        read = own_read(engine, player, "team1", 50.0, 30.0, 30.0)
        read.visible = False
        prop = commit_propensity(player, read, 5.0, mode="engage", stakes=1.0, context=1.0)
        assert prop == 0.0

    def test_commit_propensity_with_read(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        player = make_mock_player("test", "CB")
        read = own_read(engine, player, "team1", 50.0, 30.0, 30.0)
        prop = commit_propensity(player, read, 5.0, mode="engage", stakes=1.0, context=1.0)
        assert isinstance(prop, float)
        assert 0.0 <= prop <= 0.95


class TestDnaSuitability:
    """Test dna_suitability derives from DNA attributes, not position table."""

    def test_dna_suitability_press_mode(self):
        dna = type('DNA', (), {
            'defending': type(' defending', (), {'tackling': 70, 'interceptions': 60})(),
            'mental': type(' mental', (), {'work_rate': 65, 'anticipation': 60, 'decisions': 60, 'concentration': 60, 'aggression': 55})(),
            'physical': type(' physical', (), {'stamina': 65, 'acceleration': 60})(),
        })()
        suit = dna_suitability(type('Player', (), {'dna': dna})(), mode="press")
        assert isinstance(suit, float)
        assert 0.0 <= suit <= 1.0

    def test_dna_suitability_race_mode(self):
        dna = type('DNA', (), {
            'defending': type(' defending', (), {'tackling': 70, 'interceptions': 60})(),
            'mental': type(' mental', (), {'anticipation': 60, 'decisions': 60})(),
            'physical': type(' physical', (), {'acceleration': 60})(),
        })()
        suit = dna_suitability(type('Player', (), {'dna': dna})(), mode="race")
        assert isinstance(suit, float)
        assert 0.0 <= suit <= 1.0

    def test_dna_suitability_block_mode(self):
        dna = type('DNA', (), {
            'defending': type(' defending', (), {'blocking': 70})(),
            'mental': type(' mental', (), {'bravery': 60, 'anticipation': 60, 'decisions': 60})(),
            'physical': type(' physical', (), {'strength': 70})(),
        })()
        suit = dna_suitability(type('Player', (), {'dna': dna})(), mode="block")
        assert isinstance(suit, float)
        assert 0.0 <= suit <= 1.0


class TestRoleClaim:
    """Test role_claim no longer uses role weights dict."""

    def test_role_claim_returns_unity(self):
        # All positions should return 1.0 since ROLE_CLAIM_WEIGHTS is removed
        assert role_claim("CB") == 1.0
        assert role_claim("ST") == 1.0
        assert role_claim("GK") == 1.0
        assert role_claim("CM") == 1.0


class TestStakesFactor:
    """Test stakes_factor uses live score/minute, not fixed bonuses."""

    def test_stakes_factor_uses_read_danger(self):
        # Create engine with state
        class _State:
            home_goals = 1
            away_goals = 1
            minute = 80.0
        engine = type('Engine', (), {'state': _State()})()
        # Read with danger
        read = type('Read', (), {'danger': 80.0, 'certainty': 0.8})()
        st = stakes_factor(engine, engine, "team1", read, mode="engage")
        assert isinstance(st, float)
        assert 0.80 <= st <= 1.25

    def test_stakes_factor_foul_mode(self):
        class _State:
            home_goals = 1
            away_goals = 1
            minute = 80.0
        engine = type('Engine', (), {'state': _State()})()
        read = type('Read', (), {'danger': 80.0, 'certainty': 0.8})()
        st = stakes_factor(engine, engine, "team1", read, mode="foul")
        assert isinstance(st, float)


class TestSelectClaimant:
    """Test select_claimant uses player-driven decisions."""

    def test_select_claimant_with_reads(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        players = [make_mock_player(f"p{i}", "CB") for i in range(3)]
        # All at same position - should still pick one (deterministic)
        claim = select_claimant(
            engine, "team1", players, 50.0, 30.0, 30.0,
            mode="engage"
        )
        # May return None if no player is tracked, that's OK
        # The important thing is it doesn't crash


class TestSelectOwnerAuthority:
    """Test select_owner_authority uses own-eyes claim."""

    def test_select_owner_authority_basic(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        players = [make_mock_player(f"p{i}", "CB") for i in range(3)]
        claim = select_owner_authority(
            engine, "team1", players, 50.0, 30.0, 30.0,
            state=None, rng=None
        )
        # May return None if position engine has no states


class TestPressDecision:
    """Test press_decision uses per-defender reads."""

    def test_press_decision_basic(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        players = [make_mock_player(f"p{i}", "CB") for i in range(3)]
        best, committed, md = press_decision(
            engine, "team1", players, 50.0, 30.0, 30.0,
            own_goal_x=0.0, zone_prob=0.20, team_mult=1.0,
            state=None, rng=None
        )
        # May return None if no defender commits


class TestFilterRaceDefenders:
    """Test filter_race_defenders uses per-defender reads."""

    def test_filter_race_defenders_basic(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        players = [make_mock_player(f"p{i}", "CB") for i in range(3)]
        kept, meta = filter_race_defenders(
            engine, "team1", players, 50.0, 30.0, 30.0,
            state=None, rng=None
        )
        assert isinstance(kept, list)
        assert isinstance(meta, dict)


class TestFilterShotBlockers:
    """Test filter_shot_blockers uses per-defender reads."""

    def test_filter_shot_blockers_basic(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        players = [make_mock_player(f"p{i}", "CB") for i in range(3)]
        kept, meta = filter_shot_blockers(
            engine, "team1", players, 50.0, 30.0, 30.0,
            state=None, rng=None
        )
        assert isinstance(kept, list)


class TestSelectAerialDefendersAuthority:
    """Test select_aerial_defenders_authority uses perception."""

    def test_select_aerial_defenders_authority_basic(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        players = [make_mock_player(f"p{i}", "CB") for i in range(5)]
        result, md = select_aerial_defenders_authority(
            engine, "team1", players, 50.0, 30.0, 30.0,
            state=None, rng=None
        )
        assert isinstance(result, list)
        # md may be None if no contestants commit


class TestSelectAerialDefenderAuthority:
    """Test select_aerial_defender_authority uses perception."""

    def test_select_aerial_defender_authority_basic(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        players = [make_mock_player(f"p{i}", "CB") for i in range(3)]
        player, md = select_aerial_defender_authority(
            engine, "team1", players, 50.0, 30.0, 30.0,
            state=None, rng=None
        )
        assert player is None or hasattr(player, 'name')


class TestSelectFoulerAuthority:
    """Test select_fouler_authority uses perception."""

    def test_select_fouler_authority_basic(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        players = [make_mock_player(f"p{i}", "CB") for i in range(3)]
        player, md = select_fouler_authority(
            engine, "fouling_team", players, 50.0, 30.0, 30.0,
            state=None, rng=None
        )
        assert player is None or hasattr(player, 'name')


class TestTransitionPressDecision:
    """Test transition_press_decision uses per-player reads."""

    def test_transition_press_decision_basic(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        players = [make_mock_player(f"p{i}", "CB") for i in range(3)]
        best, committed, md = transition_press_decision(
            engine, "team1", players, 50.0, 30.0, 30.0,
            press_intensity=1.0, state=None, rng=None
        )
        assert best is None or (best is not None and hasattr(best, 'name'))


class TestChaseDecision:
    """Test chase_decision uses per-defender read."""

    def test_chase_decision_basic(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        player = make_mock_player("test", "CB")
        commit, md = chase_decision(
            engine, "team1", player, 50.0, 30.0, 30.0,
            state=None, rng=None
        )
        assert isinstance(commit, bool)


class TestKeeperBallRead:
    """Test keeper_ball_read uses own read."""

    def test_keeper_ball_read_basic(self):
        engine = make_mock_engine(position_engine=make_mock_engine(None).position_engine)
        gk = make_mock_player("gk", "GK")
        read, md = keeper_ball_read(
            engine, gk, "team1", 50.0, 30.0, 30.0
        )
        # read may be None if GK not tracked; that's OK


class TestRungs2To5:
    """Tests for Rung 2 (reach/read), Rung 3 (take-on), Rung 4 (marking), Rung 5 (latency)."""

    @staticmethod
    def _tracked_engine(name, x, y, defending_team="team1"):
        engine = make_mock_engine(defending_team=defending_team)
        engine.position_engine.states[name] = type(
            "State", (), {"current_x": x, "current_y": y}
        )()
        return engine

    @staticmethod
    def _rich_dna(tackling=85, marking=80, aerial_dominance=85,
                  anticipation=85, decisions=80, composure=75,
                  aggression=70, work_rate=80, positioning=80,
                  concentration=75, stamina=80):
        return type("DNA", (), {
            "defending": type("Def", (), {"tackling": tackling, "marking": marking})(),
            "mental": type("Mental", (), {
                "anticipation": anticipation,
                "decisions": decisions,
                "composure": composure,
                "aggression": aggression,
                "work_rate": work_rate,
                "positioning": positioning,
                "concentration": concentration,
            })(),
            "physical": type("Phys", (), {"stamina": stamina})(),
            "aerial_dominance": aerial_dominance,
        })()

    def test_rungs_2_to_5_inert_when_off(self, monkeypatch):
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY", "0")
        engine = self._tracked_engine("d1", 50.0, 30.0)
        player = make_mock_player("d1", "CB", dna=self._rich_dna())
        assert interception_reach(engine, "team1", player, 50.5, 30.0, 10.0) == (False, None)
        assert block_reach(engine, "team1", player, 50.5, 30.0, 10.0) == (False, None)
        assert aerial_contest_read(engine, "team1", player, 50.5, 30.0, 10.0) == (0, None)
        assert takeon_defend_decision(engine, "team1", player, 50.5, 30.0, 10.0) == (False, None)
        assert marking_claim_decision(engine, "team1", player, 50.5, 30.0, 10.0) == (False, None)
        assert commitment_latency_profile(player) == {
            "commit_mult": 1.0, "latency_mult": 1.0, "hold_mult": 1.0,
        }

    def test_rung2_interception_reach_uses_defender_distance(self, monkeypatch):
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY", "1")
        near_engine = self._tracked_engine("d1", 50.0, 30.0)
        far_engine = self._tracked_engine("d1", 20.0, 30.0)
        player = make_mock_player("d1", "CB", dna=self._rich_dna())

        near_ok, near_md = interception_reach(near_engine, "team1", player, 50.5, 30.0, 10.0)
        far_ok, far_md = interception_reach(far_engine, "team1", player, 50.5, 30.0, 10.0)
        assert near_ok is True
        assert near_md["def_authority_mode"] == "interception_reach"
        assert far_ok is False
        assert far_md["def_interception_perceived_dist"] > far_md["def_interception_reach"]

    def test_rung2_block_reach_reads_nested_tackling_dna(self, monkeypatch):
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY", "1")
        engine = self._tracked_engine("d1", 50.0, 30.0)
        strong = make_mock_player("d1", "CB", dna=self._rich_dna(tackling=95))
        weak = make_mock_player("d1", "CB", dna=self._rich_dna(tackling=25))

        _, md_strong = block_reach(engine, "team1", strong, 51.0, 30.0, 10.0)
        _, md_weak = block_reach(engine, "team1", weak, 51.0, 30.0, 10.0)
        assert md_strong["def_block_tackling"] > md_weak["def_block_tackling"]
        assert md_strong["def_block_reach"] > md_weak["def_block_reach"]

    def test_rung2_aerial_contest_read_scales_with_dna_and_distance(self, monkeypatch):
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY", "1")
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY_CALIB", "0")
        engine = self._tracked_engine("d1", 50.0, 30.0)
        dominant = make_mock_player("d1", "CB", dna=self._rich_dna(aerial_dominance=95))
        weak = make_mock_player("d1", "CB", dna=self._rich_dna(aerial_dominance=20))

        c_dom, md_dom = aerial_contest_read(engine, "team1", dominant, 51.0, 30.0, 10.0)
        c_weak, md_weak = aerial_contest_read(engine, "team1", weak, 51.0, 30.0, 10.0)
        assert c_dom in (0, 1)
        assert c_weak == 0
        assert md_dom["def_aerial_confidence"] > md_weak["def_aerial_confidence"]

        # Calib mode keeps DNA scaling but allows physically close contest.
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY_CALIB", "1")
        c_dom_cal, md_dom_cal = aerial_contest_read(engine, "team1", dominant, 51.0, 30.0, 10.0)
        c_weak_cal, md_weak_cal = aerial_contest_read(engine, "team1", weak, 51.0, 30.0, 10.0)
        assert md_dom_cal["def_aerial_confidence"] > md_weak_cal["def_aerial_confidence"]
        assert c_dom_cal in (0, 1)
        assert c_weak_cal in (0, 1)

    def test_rung3_takeon_defend_decision_on(self, monkeypatch):
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY", "1")
        engine = self._tracked_engine("d1", 50.0, 30.0)
        player = make_mock_player("d1", "CB", dna=self._rich_dna())
        commit, md = takeon_defend_decision(engine, "team1", player, 51.0, 30.0, 10.0)
        assert isinstance(commit, bool)
        assert md["def_authority_mode"] == "takeon_defend"
        assert md["def_takeon_tackling"] == 0.85

    def test_rung4_marking_claim_decision_on(self, monkeypatch):
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY", "1")
        engine = self._tracked_engine("d1", 50.0, 30.0)
        player = make_mock_player("d1", "CB", dna=self._rich_dna())
        commit, md = marking_claim_decision(
            engine, "team1", player, 52.0, 30.0, 10.0, runner_threat=0.8
        )
        assert isinstance(commit, bool)
        assert md["def_authority_mode"] == "marking_claim"
        assert md["def_mark_marking"] == 0.8

    def test_rung5_commitment_latency_profile_modes(self, monkeypatch):
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY", "1")
        player = make_mock_player("d1", "CB", dna=self._rich_dna())
        press = commitment_latency_profile(player, mode="press")
        contain = commitment_latency_profile(player, mode="contain")
        assert press["commit_mult"] > contain["commit_mult"]
        assert contain["hold_mult"] > press["hold_mult"]
        assert 0.60 <= press["latency_mult"] <= 1.60



class TestAuthorityCalibration:
    """Calib regression pins (2026-12-27): physically engaged defenders contest."""

    def _tracked_engine(self, name, px, py, defending_team="team1"):
        pe = type("PE", (), {"states": {}, "team_attacks_right": {defending_team: True}})()
        pe.states[name] = type("St", (), {"current_x": px, "current_y": py, "team": defending_team, "position": "CB"})()
        return make_mock_engine(position_engine=pe, defending_team=defending_team)

    def test_commit_propensity_material_floor_when_close(self, monkeypatch):
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY", "1")
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY_CALIB", "1")
        monkeypatch.setenv("PLOFA_DEF_MATERIAL_ATTEMPT", "1")
        engine = self._tracked_engine("d1", 50.0, 30.0)
        player = make_mock_player("d1", "CB", dna=None)
        read = own_read(engine, player, "team1", 50.5, 30.0, 30.0)
        p = commit_propensity(player, read, 1.5, mode="race", stakes=1.0, context=1.0)
        assert p >= 0.72

    def test_commit_propensity_legacy_calib_off_keeps_small_floor(self, monkeypatch):
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY", "1")
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY_CALIB", "0")
        monkeypatch.delenv("PLOFA_DEF_MATERIAL_ATTEMPT", raising=False)
        engine = self._tracked_engine("d1", 50.0, 30.0)
        player = make_mock_player("d1", "CB", dna=None)
        read = own_read(engine, player, "team1", 50.5, 30.0, 30.0)
        p = commit_propensity(player, read, 1.5, mode="race", stakes=1.0, context=1.0)
        assert p < 0.72

    def test_takeon_material_fallback_when_unusable_but_close(self, monkeypatch):
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY", "1")
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY_CALIB", "1")
        monkeypatch.setenv("PLOFA_DEF_MATERIAL_ATTEMPT", "1")
        engine = self._tracked_engine("d1", 50.0, 30.0)
        player = make_mock_player("d1", "CB", dna=None)
        # force unusable read
        import defensive_authority as da
        monkeypatch.setattr(da, "own_read", lambda *a, **k: type("R", (), {"visible": False, "certainty": 0.0, "danger": 0.0, "perceived_x": 50.0, "perceived_y": 30.0, "extra": {}})())
        commit, md = takeon_defend_decision(engine, "team1", player, 51.0, 30.0, 10.0)
        assert commit is True
        assert md["def_material_fallback"] is True

    def test_filter_race_defenders_keeps_close_material_contestant(self, monkeypatch):
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY", "1")
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY_CALIB", "1")
        monkeypatch.setenv("PLOFA_DEF_MATERIAL_ATTEMPT", "1")
        engine = self._tracked_engine("d1", 50.0, 30.0)
        player = make_mock_player("d1", "CB", dna=None)
        import defensive_authority as da
        # unusable read but physically close => material fallback keeps
        monkeypatch.setattr(da, "own_read", lambda *a, **k: type("R", (), {"visible": False, "certainty": 0.0, "danger": 0.0, "perceived_x": 50.0, "perceived_y": 30.0, "extra": {}})())
        kept, meta = filter_race_defenders(engine, "team1", [player], 51.0, 30.0, 10.0)
        assert player in kept
        assert meta["d1"]["committed"] is True

    def test_interception_reach_material_fallback_close_true_dist(self, monkeypatch):
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY", "1")
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY_CALIB", "1")
        monkeypatch.setenv("PLOFA_DEF_MATERIAL_ATTEMPT", "1")
        engine = self._tracked_engine("d1", 50.0, 30.0)
        player = make_mock_player("d1", "CB", dna=None)
        import defensive_authority as da
        monkeypatch.setattr(da, "own_read", lambda *a, **k: type("R", (), {"visible": False, "certainty": 0.0, "danger": 0.0, "perceived_x": 50.0, "perceived_y": 30.0, "extra": {}})())
        ok, md = interception_reach(engine, "team1", player, 51.0, 30.0, 10.0)
        assert ok is True
        assert md["def_material_fallback"] is True

    def test_block_reach_material_fallback_close_true_dist(self, monkeypatch):
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY", "1")
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY_CALIB", "1")
        monkeypatch.setenv("PLOFA_DEF_MATERIAL_ATTEMPT", "1")
        engine = self._tracked_engine("d1", 50.0, 30.0)
        player = make_mock_player("d1", "CB", dna=None)
        import defensive_authority as da
        monkeypatch.setattr(da, "own_read", lambda *a, **k: type("R", (), {"visible": False, "certainty": 0.0, "danger": 0.0, "perceived_x": 50.0, "perceived_y": 30.0, "extra": {}})())
        ok, md = block_reach(engine, "team1", player, 51.0, 30.0, 10.0)
        assert ok is True
        assert md["def_material_fallback"] is True

    def test_press_decision_not_double_discounted_in_calib(self, monkeypatch):
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY", "1")
        monkeypatch.setenv("PLOFA_DEF_AUTHORITY_CALIB", "1")
        engine = self._tracked_engine("d1", 50.0, 30.0)
        player = make_mock_player("d1", "CB", dna=None)
        # Should not crash and should be able to return a decision
        best, committed, md = press_decision(
            engine, "team1", [player], 50.5, 30.0, 30.0,
            own_goal_x=0.0, zone_prob=0.20, team_mult=0.8,
            state=None, rng=None)
        assert isinstance(committed, bool)


class TestDefensiveActionOwnership:
    """The acting defender owns tackle/interception/clearance/block."""

    def _player(self, name="d1", **attrs):
        from types import SimpleNamespace
        mental = SimpleNamespace(
            aggression=attrs.get("aggression", 55.0),
            anticipation=attrs.get("anticipation", 60.0),
            positioning=attrs.get("positioning", 60.0),
            decisions=attrs.get("decisions", 60.0),
            composure=attrs.get("composure", 60.0),
            bravery=attrs.get("bravery", 60.0))
        dfd = SimpleNamespace(
            tackling=attrs.get("tackling", 60.0),
            interceptions=attrs.get("interceptions", 60.0),
            clearances=attrs.get("clearances", 60.0),
            blocking=attrs.get("blocking", 60.0))
        phys = SimpleNamespace(
            strength=attrs.get("strength", 60.0))
        tend = SimpleNamespace(
            tackles_aggressively=attrs.get("tackles_aggressively", 0.4))
        dna = SimpleNamespace(
            defending=dfd, mental=mental, physical=phys,
            tendencies=tend, aerial_dominance=attrs.get("aerial", 60.0))
        return make_mock_player(name, attrs.get("position", "CB"), dna)

    def test_dna_shapes_action_weights(self):
        import defensive_authority as da
        stopper = self._player(
            tackling=99.0, interceptions=40.0, clearances=40.0,
            blocking=40.0, tackles_aggressively=0.9)
        blocker = self._player(
            tackling=40.0, interceptions=40.0, clearances=40.0,
            blocking=99.0, bravery=95.0)
        ws_stop = da.defensive_action_weights(stopper, feasible=True)
        ws_block = da.defensive_action_weights(blocker, feasible=True)
        assert ws_stop[0] > ws_stop[2]
        assert ws_block[3] > ws_block[0]
        assert ws_stop != ws_block

    def test_infeasible_far_from_goal_excludes_clearance_and_block(self):
        import defensive_authority as da
        player = self._player(clearances=99.0, blocking=99.0)
        ws = da.defensive_action_weights(player, feasible=False)
        assert ws[2] == 0.0 and ws[3] == 0.0
        assert ws[0] > 0.0 and ws[1] > 0.0

    def test_read_danger_favours_emergency_acts(self):
        from types import SimpleNamespace
        import defensive_authority as da
        player = self._player()
        calm = SimpleNamespace(danger=5.0, certainty=0.95)
        panic = SimpleNamespace(danger=95.0, certainty=0.30)
        ws_calm = da.defensive_action_weights(
            player, read=calm, perception_mult=1.0, feasible=True)
        ws_panic = da.defensive_action_weights(
            player, read=panic, perception_mult=1.4, feasible=True)
        emergency_share = lambda w: (w[2] + w[3]) / sum(w)
        assert emergency_share(ws_panic) > emergency_share(ws_calm)

    def test_choose_defensive_action_meta_identifies_actor(self):
        import defensive_authority as da
        import random as _r
        player = self._player("d9")
        act, md = da.choose_defensive_action(
            player, feasible=False, site="contest",
            rng=_r.Random(7))
        assert act in ("tackle", "interception")
        assert md["def_action_actor"] == "d9"
        assert md["def_action_site"] == "contest"
        assert md["def_action_weights"]["clearance"] == 0.0


# Run all tests when module is executed
if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
