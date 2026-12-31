from rotation_policy import match_importance, rotation_advice


def test_low_risk_vs_bottom_team_opens_rotation_window():
    imp = match_importance(team_rank=1, opp_rank=18)
    ra = rotation_advice("Top FC", "Bottom FC", team_rank=1, opp_rank=18, heavy_minute_players=["Star A"], manager_personality="balanced")
    assert imp < 0.45
    assert ra.rotation_window is True
    assert ra.start_star_then_sub is True
    assert ra.max_rotations >= 1


def test_important_match_keeps_core_stable():
    ra = rotation_advice("Top FC", "Rival FC", team_rank=2, opp_rank=3, heavy_minute_players=["Star A"], manager_personality="balanced", must_win=True, derby=True)
    assert ra.rotation_window is False
    assert ra.max_rotations == 0
