import math
import os

import pytest

import position_engine as pe
from physics.player_motion import KinematicState, integrate
from physics.adapter import EngineAdapter
from types import SimpleNamespace


_FLAG_KEYS = (
    "PLOFA_PLAYER_Z", "PLOFA_AERIAL_Z", "PLOFA_GK_Z",
    "PLOFA_BLOCK_Z", "PLOFA_CONTACT_Z", "PLOFA_VISUAL_SKELETON",
)


@pytest.fixture(autouse=True)
def _restore_z_flags():
    saved = {k: os.environ.get(k) for k in _FLAG_KEYS}
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _flag(on):
    os.environ["PLOFA_PLAYER_Z"] = "1" if on else "0"


def test_phase1_3_4_flags_default_on():
    for k in _FLAG_KEYS:
        os.environ.pop(k, None)
    assert pe.player_z_enabled() is True
    assert pe.aerial_z_enabled() is True
    assert pe.gk_z_enabled() is True
    assert pe.block_z_enabled() is True
    assert pe.contact_z_enabled() is True
    assert pe.vertical_export_enabled() is True
    from visual_skeleton import skeleton_enabled
    assert skeleton_enabled() is True


def test_player_spatial_state_defaults_grounded():
    _flag(False)
    s = pe.PlayerSpatialState(player_name="P", position="CM", team="T", home_x=10, home_y=20)
    assert (s.z, s.vz, s.grounded, s.vertical_mode, s.last_support_t) == (0.0, 0.0, True, "grounded", 0.0)


def test_flag_off_normalizes_to_grounded():
    _flag(False)
    s = pe.PlayerSpatialState(player_name="P", position="CM", team="T", home_x=10, home_y=20,
                              z=3.0, vz=2.0, grounded=False, vertical_mode="airborne", last_support_t=9.0)
    assert (s.z, s.vz, s.grounded, s.vertical_mode, s.last_support_t) == (0.0, 0.0, True, "grounded", 0.0)


def test_flag_on_preserves_vertical_fields():
    _flag(True)
    try:
        s = pe.PlayerSpatialState(player_name="P", position="CM", team="T", home_x=10, home_y=20,
                                  z=1.5, vz=0.2, grounded=False, vertical_mode="airborne", last_support_t=9.0)
        assert s.z == 1.5
        assert math.isclose(s.vz, 0.2)
        assert s.grounded is False
        assert s.vertical_mode == "airborne"
        assert math.isclose(s.last_support_t, 9.0)
    finally:
        _flag(False)


def test_teleport_and_set_piece_reset_vertical_state():
    _flag(True)
    try:
        eng = pe.PositionEngine()
        st = pe.PlayerSpatialState(player_name="P", position="CB", team="T", home_x=10, home_y=20)
        st.z, st.vz, st.grounded, st.vertical_mode = 2.0, -1.0, False, "airborne"
        eng.states["P"] = st
        eng.team_rosters["T"] = ["P"]
        st.teleport_to(30, 40, minute=12, now_s=720.0)
        assert (st.current_x, st.current_y) == (30.0, 40.0)
        assert (st.z, st.vz, st.grounded, st.vertical_mode, st.last_support_t) == (0.0, 0.0, True, "grounded", 720.0)

        st.z, st.vz, st.grounded, st.vertical_mode = 1.0, 0.5, False, "airborne"
        eng.set_piece_place("P", 50, 60, minute=13)
        assert (st.current_x, st.current_y) == (50.0, 60.0)
        assert (st.z, st.vz, st.grounded, st.vertical_mode) == (0.0, 0.0, True, "grounded")
    finally:
        _flag(False)


def test_snapshot_includes_z_only_when_flag_on():
    _flag(False)
    os.environ["PLOFA_CONTACT_Z"] = "0"
    eng = pe.PositionEngine()
    eng.states["P"] = pe.PlayerSpatialState(player_name="P", position="CM", team="T", home_x=10, home_y=20)
    eng.team_rosters["T"] = ["P"]
    row = eng.snapshot("T")[0]
    assert "z" not in row

    _flag(True)
    try:
        row = eng.snapshot("T")[0]
        assert row["z"] == 0.0
        assert row["grounded"] is True
        assert row["vertical_mode"] == "grounded"
    finally:
        _flag(False)


def test_kinematic_state_grounded_identity_and_airborne_gravity():
    _flag(False)
    s = KinematicState(1, 2, 3, 4)
    s2 = s.advanced(0.5)
    assert (s2.x, s2.y, s2.vx, s2.vy, s2.z, s2.vz, s2.grounded) == (2.5, 4.0, 3.0, 4.0, 0.0, 0.0, True)

    _flag(True)
    try:
        air = KinematicState(0, 0, 0, 0, z=1.0, vz=0.0, grounded=False, vertical_mode="airborne", last_support_t=1.0)
        landed = air.advanced(1.0)
        assert landed.grounded is True
        assert landed.z == 0.0
        assert landed.vz == 0.0
        assert landed.vertical_mode == "grounded"

        # integrate preserves 2D while applying vertical gravity when airborne
        class Prof:
            max_speed = 8.0
            acceleration = 3.0
            deceleration = 4.0
            agility = 0.5
        stepped = integrate(air, target=(10.0, 0.0), dt=0.1, profile=Prof())
        assert stepped.x > 0.0
        assert stepped.z < 1.0
        assert stepped.grounded is False
    finally:
        _flag(False)


def test_adapter_state_of_propagates_vertical_fields():
    _flag(True)
    try:
        st = pe.PlayerSpatialState(player_name="P", position="CM", team="T", home_x=10, home_y=20,
                                   z=0.7, vz=1.2, grounded=False, vertical_mode="airborne", last_support_t=3.0)
        st.current_x, st.current_y = 11.0, 22.0
        st.velocity_x, st.velocity_y = 1.0, -2.0
        eng = SimpleNamespace(position_engine=SimpleNamespace(states={"P": st}))
        ad = EngineAdapter(eng)
        ks = ad.state_of("P")
        assert ks is not None
        # Adapter derives vx/vy from sampled history (no samples => 0), but
        # persistent vertical state comes from the authoritative spatial state.
        assert (ks.x, ks.y) == (11.0, 22.0)
        assert math.isclose(ks.z, 0.7)
        assert math.isclose(ks.vz, 1.2)
        assert ks.grounded is False
        assert ks.vertical_mode == "airborne"
        assert math.isclose(ks.last_support_t, 3.0)
    finally:
        _flag(False)


def test_vertical_reach_uses_persistent_airborne_z_when_flag_on():
    from geometry_engine import MovingPlayer, Vec2
    _flag(False)
    mp = MovingPlayer(player=object(), position=Vec2(0,0), pace=60, acceleration=4.0, reaction_time=0.2,
                      jump_height=0.5, standing_reach=1.8, z=0.6, vz=0.0, grounded=False)
    # flag off => legacy
    assert mp.vertical_reach(True) <= 2.31

    os.environ["PLOFA_AERIAL_Z"] = "1"
    try:
        assert mp.vertical_reach(True) >= 2.39  # standing_reach + z
    finally:
        os.environ.pop("PLOFA_AERIAL_Z", None)



def test_gk_vertical_reach_uses_persistent_z_when_airborne():
    from geometry_engine import MovingPlayer, Vec2
    os.environ["PLOFA_AERIAL_Z"] = "1"
    try:
        gk = MovingPlayer(player=object(), position=Vec2(0,34), pace=50, acceleration=4.0, reaction_time=0.2,
                          is_goalkeeper=True, jump_height=0.6, standing_reach=2.1, dive_reach=1.4, dive_speed=3.0,
                          dive_vertical_reach=2.9, z=0.5, vz=0.0, grounded=False)
        assert gk.vertical_reach(True) >= 2.59
        assert gk.vertical_reach(True) <= 2.9
    finally:
        os.environ.pop("PLOFA_AERIAL_Z", None)


def test_phase2_flags_follow_master_when_unset():
    for k in ["PLOFA_PLAYER_Z","PLOFA_AERIAL_Z","PLOFA_GK_Z","PLOFA_BLOCK_Z"]:
        os.environ.pop(k, None)
    # Default ON: master and all subflags inherit ON when unset.
    assert pe.player_z_enabled() is True
    assert pe.aerial_z_enabled() is True
    assert pe.gk_z_enabled() is True
    assert pe.block_z_enabled() is True
    os.environ["PLOFA_PLAYER_Z"] = "0"
    try:
        assert pe.player_z_enabled() is False
        assert pe.aerial_z_enabled() is False
        assert pe.gk_z_enabled() is False
        assert pe.block_z_enabled() is False
        os.environ["PLOFA_GK_Z"] = "1"
        assert pe.gk_z_enabled() is True
        assert pe.aerial_z_enabled() is False
    finally:
        for k in ["PLOFA_PLAYER_Z","PLOFA_AERIAL_Z","PLOFA_GK_Z","PLOFA_BLOCK_Z"]:
            os.environ.pop(k, None)
    os.environ["PLOFA_PLAYER_Z"] = "1"
    os.environ["PLOFA_AERIAL_Z"] = "0"
    assert pe.aerial_z_enabled() is False
    assert pe.gk_z_enabled() is True


def test_set_vertical_state_helper_respects_flag():
    st = pe.PlayerSpatialState("P","ST","T",0.0,0.0)
    pe.set_vertical_state(st, z=0.5, vz=1.0, grounded=False, vertical_mode="airborne", now_s=1.2, enabled=False)
    assert (st.z, st.vz, st.grounded, st.vertical_mode) == (0.0, 0.0, True, "grounded")
    pe.set_vertical_state(st, z=0.5, vz=1.0, grounded=False, vertical_mode="airborne", now_s=1.2, enabled=True)
    assert math.isclose(st.z, 0.5)
    assert st.vertical_mode == "airborne"
    assert math.isclose(st.last_support_t, 1.2)

def test_moving_player_gets_z_from_position_engine_state():
    _flag(True)
    try:
        import event_chain as ec
        eng = pe.PositionEngine()
        st = pe.PlayerSpatialState(player_name="P", position="ST", team="T", home_x=10, home_y=20,
                                   z=0.4, vz=0.1, grounded=False, vertical_mode="airborne")
        st.current_x, st.current_y = 10, 20
        eng.states["P"] = st
        player = type("P", (), {})()
        player.name = "P"
        player.position = "ST"
        player.dna = type("D", (), {
            "physical": type("Phys", (), {"pace":60,"acceleration":60,"jumping":60,"strength":60,"agility":60})(),
            "technical": type("Tech", (), {"ball_control":60})(),
            "defending": type("Def", (), {"tackling":60})(),
            "mental": type("Ment", (), {"anticipation":60,"vision":60})(),
            "gk_attrs": None,
        })()
        mp = ec.BaseChain._moving_player(player, eng)
        assert math.isclose(mp.z, 0.4)
        assert mp.grounded is False
    finally:
        _flag(False)


def test_contact_fall_flag_gated():
    os.environ['PLOFA_CONTACT_Z'] = '0'
    st = pe.PlayerSpatialState('P','ST','T',0.0,0.0)
    pe.mark_contact_fall({'P': st}, 'P', now_s=10.0, mode='fallen')
    assert st.vertical_mode == 'grounded'
    os.environ['PLOFA_CONTACT_Z'] = '1'
    try:
        pe.mark_contact_fall({'P': st}, 'P', now_s=10.0, mode='fallen')
        assert st.vertical_mode == 'fallen'
        assert st.grounded is True
        assert st.z == 0.0
        assert st.last_support_t == 10.0
    finally:
        os.environ.pop('PLOFA_CONTACT_Z', None)


def test_visual_skeleton_pose_deterministic():
    from visual_skeleton import pose_from_state
    state = {'x':10,'y':20,'z':0.4,'vx':3.0,'vy':0.0,'vz':1.0,'body_facing':0.0,'grounded':False,'vertical_mode':'airborne'}
    a = pose_from_state(state, [])
    b = pose_from_state(state, [])
    assert a == b
    assert a['airborne'] is True
    assert set(a['joints'].keys()) == set(a['rig'])
    fallen = pose_from_state({'x':10,'y':20,'z':0.0,'grounded':True,'vertical_mode':'fallen'}, [])
    assert fallen['fallen'] is True
    assert fallen['joints']['head'][2] < 0.6


def test_contact_fall_recovers_after_brief_hold():
    os.environ['PLOFA_PLAYER_Z'] = '0'
    os.environ['PLOFA_CONTACT_Z'] = '0'
    st = pe.PlayerSpatialState('P', 'ST', 'T', 0.0, 0.0)
    pe.mark_contact_fall({'P': st}, 'P', now_s=10.0, mode='fallen')
    assert pe.recover_vertical_states({'P': st}, 20.0) == 0
    os.environ['PLOFA_CONTACT_Z'] = '1'
    try:
        pe.mark_contact_fall({'P': st}, 'P', now_s=10.0, mode='fallen')
        assert pe.recover_vertical_states({'P': st}, 10.5) == 0
        assert st.vertical_mode == 'fallen'
        assert pe.recover_vertical_states({'P': st}, 12.5) == 1
        assert st.vertical_mode == 'grounded'
        assert st.grounded is True
        assert st.z == 0.0

        pe.mark_contact_fall({'P': st}, 'P', now_s=20.0, mode='landing')
        assert pe.recover_vertical_states({'P': st}, 20.3) == 0
        assert pe.recover_vertical_states({'P': st}, 20.7) == 1
        assert st.vertical_mode == 'grounded'
    finally:
        os.environ.pop('PLOFA_CONTACT_Z', None)


def test_contact_fall_flag_off_is_noop_for_recovery():
    os.environ['PLOFA_PLAYER_Z'] = '0'
    os.environ['PLOFA_CONTACT_Z'] = '0'
    st = pe.PlayerSpatialState('P', 'ST', 'T', 0.0, 0.0)
    st.vertical_mode = 'fallen'
    assert pe.recover_vertical_states({'P': st}, 100.0) == 0
    assert st.vertical_mode == 'fallen'


def test_replay_pose_export_is_flag_gated_and_deterministic(tmp_path):
    import json
    import pitch_replay as pr

    os.environ['PLOFA_VISUAL_SKELETON'] = '0'
    replay = pr.ReplayData(
        home_team='H', away_team='A', home_goals=0, away_goals=0,
        home_possession=50.0, duration_s=60.0,
        ball=[{'t': 0.0, 'x': 52.5, 'y': 34.0}, {'t': 60.0, 'x': 52.5, 'y': 34.0}],
        frames=[{'minute': 0, 'home_goals': 0, 'away_goals': 0,
                 'home': [{'player': 'P', 'position': 'ST', 'x': 50.0, 'y': 34.0}],
                 'away': []}],
        subs={}, player_path={},
    )
    off_path = tmp_path / 'off.json'
    p_off = pr.export_interpolated(replay, step=30.0, path=str(off_path), verbose=False)
    assert 'skeleton_rig' not in p_off
    assert 'pose' not in p_off['states'][0]['home'][0]

    os.environ['PLOFA_VISUAL_SKELETON'] = '1'
    try:
        on_path = tmp_path / 'on.json'
        p_on = pr.export_interpolated(replay, step=30.0, path=str(on_path), verbose=False)
        assert 'skeleton_rig' in p_on
        assert 'pose' in p_on['states'][0]['home'][0]
        p_on2 = pr.export_interpolated(replay, step=30.0, path=str(on_path), verbose=False)
        assert p_on == p_on2
        saved = replay.to_json()
        assert 'poses' in saved
    finally:
        os.environ['PLOFA_VISUAL_SKELETON'] = '0'
    saved_off = replay.to_json()
    assert 'poses' not in saved_off and 'skeleton_rig' not in saved_off


def test_visual_skeleton_has_no_engine_imports():
    import ast
    src = open('visual_skeleton.py', encoding='utf-8').read()
    allowed = {'__future__', 'os', 'math', 'typing'}
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods.update(a.name.split('.')[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split('.')[0])
    assert mods <= allowed, f"visual_skeleton imports engine modules: {mods - allowed}"
