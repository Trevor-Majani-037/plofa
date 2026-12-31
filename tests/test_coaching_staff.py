from coaching_staff import season_context_snapshot


class _State:
    home_goals = 0
    away_goals = 0
    current_minute = 10
    timeline = []


class _Engine:
    state = _State()
    home_team = "Oxton"
    away_team = "Natrican"


def test_season_context_snapshot_is_read_only_and_safe():
    ctx = season_context_snapshot(_Engine(), "Oxton")
    assert isinstance(ctx, dict)
    assert ctx.get("opponent") == "Natrican"
    assert "team_season_totals" in ctx
    assert "opponent_season_totals" in ctx
