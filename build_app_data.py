"""
PLOFA Stats Hub â€” Data Builder
================================
Reads all match JSONs from plofa_output/ and season_stats.json,
computes league table from scratch, and outputs clean JSON
to the adventurous-mendel/data/ directory.

Usage: python build_app_data.py
"""

import os
import sys
import json
import glob
import math
from pathlib import Path
from collections import defaultdict

# Force UTF-8 output on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# â”€â”€â”€ Paths â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
PLOFA_DIR = Path(__file__).parent
OUTPUT_DIR = Path(r"C:\Users\Trevor Majani\Documents\antigravity\adventurous-mendel\data")
SEASON_STATS_FILE = PLOFA_DIR / "season_stats.json"
SEASON_STATE_FILE = PLOFA_DIR / "season_state.json"
PLOFA_OUTPUT_DIR = PLOFA_DIR / "plofa_output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)

def save_json(data, filename):
    out = OUTPUT_DIR / filename
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    print(f"  [OK] {filename} ({out.stat().st_size // 1024}KB)")

def safe_round(val, ndigits=2):
    """Round a value, returning 0.0 if val is None or not numeric."""
    try:
        return round(float(val or 0), ndigits)
    except (TypeError, ValueError):
        return 0.0


#: Goal situations Opta classes as set-piece deliveries (engine VALUES).
SETPIECE_GOAL_SITUATIONS = {
    "corner", "direct_freekick", "crossed_freekick", "throw_in",
    "set_piece", "free_kick",
}


def _fold_name(value) -> str:
    import unicodedata
    text = str(value or "")
    text = unicodedata.normalize("NFKD", text)
    return "".join(
        ch.lower() for ch in text
        if not unicodedata.combining(ch) and ord(ch) < 128
    )


# ── carry stats sourced from the per-match `_players.csv` physical export ──
# `build_app_data` reads match JSON for per-player totals; these carry fields
# live in `_players.csv`, so aggregate them per (folded) player across matches.
import csv as _csv

CARRY_CSV_FIELDS = (
    "shot_ending_carries", "goal_ending_carries", "chance_creating_carries",
    "assist_carries", "carry_directness_sum", "carry_directness_count",
    "carries_own_half", "carries_opp_half", "carries_own_box",
    "carries_own_box", "carries", "carry_distance", "progressive_carries",
    "progressive_carry_distance", "final_third_carries", "carries_opp_box",
    "carry_chains", "longest_progressive_carry", "high_speed_sprints",
    # attacking-style fields that match-JSON doesn't carry but `_players.csv` does
    "open_play_goals", "own_goals", "headed_goals", "pen_goals", "pen_missed",
    "xg_open_play", "xg_setpiece", "xg_penalty", "runs", "runs_without_ball",
    "left_foot_goals", "right_foot_goals", "left_foot_goals", "right_foot_goals",
    # broad restore: fields `_players.csv` has but match-JSON / emitted list omitted
    "open_play_cc", "setpiece_cc", "zone14_entries", "touches_opp_box",
    "big_chances_missed", "hit_woodwork", "line_breaking_passes", "deep_completions",
    "passes_opp_box", "passes_final_third", "passes_under_pressure", "switches_of_play",
    "crosses_box_comp", "forward_passes", "packing_passes", "packing_dribbles",
    "ball_progression_chains", "dangerous_possessions", "dribbles_to_box", "bad_touches",
    "dispossessed", "turnovers", "recoveries", "ground_duels_won", "ground_duels_att",
    "dribbled_past", "dribblers_tackled", "last_man_tackles", "possession_won",
    "errors_leading_to_goal", "top_speed", "epa", "goals_prevented", "xgot_faced",
    "saves_inside_box", "saves_outside_box", "setpiece_assists",
    "clean_sheet", "clean_sheets", "goalline_saves", "minutes_played", "goals_conceded",
)
_CARRY_EXTRA = None


def _num(x):
    if isinstance(x, bool):
        return 1.0 if x else 0.0
    try:
        return float(str(x).strip() or 0)
    except (ValueError, TypeError):
        return 0.0


def carry_csv_extra() -> dict:
    """Aggregate carry (+HSS/foot) fields per player from every `_players.csv`."""
    global _CARRY_EXTRA
    if _CARRY_EXTRA is not None:
        return _CARRY_EXTRA
    agg: dict[str, dict] = {}
    pattern = str(PLOFA_OUTPUT_DIR / "*" / "*_players.csv")
    for fn in glob.glob(pattern):
        with open(fn, encoding="utf-8", errors="replace", newline="") as fh:
            for row in _csv.DictReader(fh):
                name = _fold_name(row.get("player") or row.get("name"))
                if not name:
                    continue
                d = agg.setdefault(name, {k: 0.0 for k in CARRY_CSV_FIELDS})
                for k in CARRY_CSV_FIELDS:
                    d[k] += _num(row.get(k))
                # `_players.csv` has `clean_sheet` (bool) not `clean_sheets`; count it
                d["clean_sheets"] += _num(row.get("clean_sheet"))
    # derived per-player values
    for name, d in agg.items():
        d["carry_directness"] = round(d["carry_directness_sum"] / d["carry_directness_count"], 4) if d["carry_directness_count"] else None
        d["avg_carry_m"] = round(d["carry_distance"] / d["carries"], 3) if d["carries"] else None
    _CARRY_EXTRA = agg
    return agg


def goal_assist_ledger(players: dict, goals: list) -> dict:
    """Opta goal assists from the match's `goals` array.

    Returns ``{player: (open_play, set_piece)}``. Fantasy assists are NOT
    included — they are a separate column. A player cannot assist himself.
    """
    folded = {_fold_name(name): name for name in players}
    ledger = {}
    for goal in goals or []:
        assist = str(goal.get("assist") or "").strip()
        if not assist:
            continue
        scorer = str(goal.get("scorer") or "").strip()
        if scorer and assist == scorer:
            continue
        name = assist if assist in players else folded.get(_fold_name(assist))
        if not name:
            continue
        situation = str(goal.get("situation") or "").lower()
        bucket = 1 if situation in SETPIECE_GOAL_SITUATIONS else 0
        rec = ledger.setdefault(name, [0, 0])
        rec[bucket] += 1
    return {name: (rec[0], rec[1]) for name, rec in ledger.items()}


# â”€â”€â”€ Discover all match JSON files â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def discover_matches():
    matches = []
    for match_dir in sorted(PLOFA_OUTPUT_DIR.iterdir()):
        if not match_dir.is_dir():
            continue
        for jf in match_dir.glob("*.json"):
            # Skip player CSV's json twin; only take the main match json
            if "players" in jf.name.lower():
                continue
            # Skip sidecar `*_brain_report.json` (a list, not a match object)
            if jf.name.lower().endswith("_brain_report.json"):
                continue
            try:
                data = load_json(jf)
                if not isinstance(data, dict) or "match" not in data:
                    continue
            except Exception:
                continue
            matches.append(jf)
    return matches

# â”€â”€â”€ Parse one match JSON â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def parse_match(path: Path):
    data = load_json(path)
    info = data.get("match", {})
    goals = data.get("goals", [])
    players = data.get("players", {})

    home = info.get("home_team", "")
    away = info.get("away_team", "")
    score_str = info.get("score", "0-0")
    
    # Parse score — handles unicode dash variants
    score_str_clean = score_str.replace("\u2013", "-").replace("\u2014", "-")
    parts = score_str_clean.split("-")
    home_goals_count = int(parts[0].strip()) if len(parts) == 2 else 0
    away_goals_count = int(parts[1].strip()) if len(parts) == 2 else 0

    # Aggregate team stats from player data
    team_stats = {}
    for pname, pdata in players.items():
        team = pdata.get("team", "")
        if team not in team_stats:
            team_stats[team] = {
                "shots_on_target": 0, "shots_off_target": 0, "shots_blocked_att": 0,
                "passes_attempted": 0, "passes_completed": 0,
                "xg": 0.0, "xa": 0.0,
                "tackles_won": 0, "tackles_att": 0,
                "interceptions": 0, "clearances": 0,
                "fouls_committed": 0, "yellow_cards": 0, "red_cards": 0,
                "corners_att": 0, "offsides": 0,
                "big_chances_scored": 0, "big_chances_missed": 0,
                "progressive_passes": 0, "key_passes": 0,
                "crosses_att": 0, "crosses_comp": 0,
                "aerial_duels_att": 0, "aerial_duels_won": 0,
                "ground_duels_att": 0, "ground_duels_won": 0,
                "dribbles_att": 0, "dribbles_comp": 0,
                "pressures": 0, "press_success": 0,
                "distance_covered": 0.0, "sprints": 0,
                "touches": 0, "recoveries": 0,
                "saves": 0, "goals_conceded": 0,
                "chances_created": 0, "big_chances_created": 0,
            }
        ts = team_stats[team]
        for field in ts:
            val = pdata.get(field, 0)
            if isinstance(val, (int, float)):
                ts[field] += val

    # Compute possession from measured time-in-possession seconds (real
    # Opta-style, exported by the engine). Fall back to pass-share only for
    # legacy match JSON files written before possession seconds were exported.
    home_poss_s = info.get("home_possession_s")
    away_poss_s = info.get("away_possession_s")
    if (isinstance(home_poss_s, (int, float)) and isinstance(away_poss_s, (int, float))
            and (home_poss_s + away_poss_s) > 0):
        home_poss = round(home_poss_s / (home_poss_s + away_poss_s) * 100, 1)
        away_poss = round(100 - home_poss, 1)
    else:
        home_passes = team_stats.get(home, {}).get("passes_attempted", 0)
        away_passes = team_stats.get(away, {}).get("passes_attempted", 0)
        total_passes = home_passes + away_passes
        home_poss = round(home_passes / total_passes * 100, 1) if total_passes > 0 else 50.0
        away_poss = round(100 - home_poss, 1)

    # Player ratings per team
    assist_ledger = goal_assist_ledger(players, goals)
    home_players_list = []
    away_players_list = []
    for pname, pdata in players.items():
        team = pdata.get("team", "")
        op_a, sp_a = assist_ledger.get(pname, (0, 0))
        entry = {
            "name": pname,
            "position": pdata.get("position", ""),
            "archetype": pdata.get("archetype", ""),
            "is_starter": pdata.get("is_starter", False),
            "minutes_played": pdata.get("minutes_played", 0),
            "sub_in": pdata.get("sub_in"),
            "sub_out": pdata.get("sub_out"),
            "rating": pdata.get("rating", 6.0),
            "is_mvp": pdata.get("is_mvp", False),
            "goals": pdata.get("goals", 0),
            "assists": op_a + sp_a,
            "open_play_assists": op_a,
            "setpiece_assists": sp_a,
            "fantasy_assists": pdata.get("fantasy_assists", 0),
            "yellow_cards": pdata.get("yellow_cards", 0),
            "red_cards": pdata.get("red_cards", 0),
            "xg": round(pdata.get("xg", 0.0), 3),
            "xa": round(pdata.get("xa", 0.0), 3),
            "passes_attempted": pdata.get("passes_attempted", 0),
            "pass_accuracy": round(pdata.get("pass_accuracy", 0.0), 1),
            "shots_on_target": pdata.get("shots_on_target", 0),
            "tackles_won": pdata.get("tackles_won", 0),
            "interceptions": pdata.get("interceptions", 0),
            "key_passes": pdata.get("key_passes", 0),
            "dribbles_comp": pdata.get("dribbles_comp", 0),
            "distance_covered": pdata.get("distance_covered", 0.0),
            "saves": pdata.get("saves"),
            "goals_conceded": pdata.get("goals_conceded"),
            "clean_sheet": pdata.get("clean_sheet", False),
            "clean_sheets": pdata.get("clean_sheets", 0),
            "goalline_saves": pdata.get("goalline_saves", 0),
            "goalline_saves_per90": None,
        }
        if team == home:
            home_players_list.append(entry)
        elif team == away:
            away_players_list.append(entry)

    # Sort: starters first, by position order
    pos_order = {"GK": 0, "CB": 1, "LB": 2, "RB": 3, "CDM": 4, "CM": 5, "CAM": 6,
                 "LM": 6, "RM": 6, "LW": 7, "RW": 7, "CF": 8, "ST": 9}
    for lst in [home_players_list, away_players_list]:
        lst.sort(key=lambda p: (not p["is_starter"], pos_order.get(p["position"], 10)))

    # Determine result
    if home_goals_count > away_goals_count:
        home_result, away_result = "W", "L"
    elif home_goals_count < away_goals_count:
        home_result, away_result = "L", "W"
    else:
        home_result, away_result = "D", "D"

    # Find PNG assets relative to plofa_output
    assets = {}
    parent_dir = path.parent
    for png in parent_dir.glob("*.png"):
        name = png.name
        # Make path relative-ish for app
        rel = str(png).replace(str(PLOFA_DIR), "").replace("\\", "/").lstrip("/")
        if "shot_map" in name:
            assets["shot_map"] = rel
        elif "pass_network" in name:
            assets["pass_network"] = rel
        elif "pressure_map" in name:
            assets["pressure_map"] = rel
        elif "xg_timeline" in name:
            assets["xg_timeline"] = rel
        elif "summary" in name:
            assets["summary"] = rel

    return {
        "id": f"{home.replace(' ', '_')}_{away.replace(' ', '_')}_MD{info.get('matchday', 0)}",
        "matchday": info.get("matchday", 0),
        "home_team": home,
        "away_team": away,
        "score": score_str,
        "home_goals": home_goals_count,
        "away_goals": away_goals_count,
        "home_result": home_result,
        "away_result": away_result,
        "home_xg": round(info.get("home_xg", 0.0), 2),
        "away_xg": round(info.get("away_xg", 0.0), 2),
        "date": info.get("date", ""),
        "venue": info.get("venue", ""),
        "season": info.get("season", "26/27"),
        "competition": info.get("competition", "PLOFA"),
        "is_derby": info.get("is_derby", False),
        "added_time": info.get("added_time", 0),
        "home_possession": home_poss,
        "away_possession": away_poss,
        "goals": goals,
        "home_stats": team_stats.get(home, {}),
        "away_stats": team_stats.get(away, {}),
        "home_players": home_players_list,
        "away_players": away_players_list,
        "assets": assets,
    }

# â”€â”€â”€ Build League Table â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def build_league_table(all_matches):
    # Test-only clubs: never real fixtures, excluded from the published table.
    TEST_CLUBS = frozenset({"Hartwell City", "Thornfield United"})
    table = {}

    def add_team(name):
        if name not in table:
            table[name] = {
                "team": name, "played": 0, "won": 0, "drawn": 0, "lost": 0,
                "gf": 0, "ga": 0, "gd": 0, "points": 0,
                "xgf": 0.0, "xga": 0.0,
                "cs": 0,  # clean sheets
                "form": [],  # last 5
            }

    for m in all_matches:
        home, away = m["home_team"], m["away_team"]
        if not (home or "").strip() or not (away or "").strip():
            continue
        if home in TEST_CLUBS or away in TEST_CLUBS:
            continue
        add_team(home)
        add_team(away)

        hg, ag = m["home_goals"], m["away_goals"]

        # Home
        table[home]["played"] += 1
        table[home]["gf"] += hg
        table[home]["ga"] += ag
        table[home]["xgf"] += m["home_xg"]
        table[home]["xga"] += m["away_xg"]
        if ag == 0:
            table[home]["cs"] += 1
        if m["home_result"] == "W":
            table[home]["won"] += 1
            table[home]["points"] += 3
            table[home]["form"].append("W")
        elif m["home_result"] == "D":
            table[home]["drawn"] += 1
            table[home]["points"] += 1
            table[home]["form"].append("D")
        else:
            table[home]["lost"] += 1
            table[home]["form"].append("L")

        # Away
        table[away]["played"] += 1
        table[away]["gf"] += ag
        table[away]["ga"] += hg
        table[away]["xgf"] += m["away_xg"]
        table[away]["xga"] += m["home_xg"]
        if hg == 0:
            table[away]["cs"] += 1
        if m["away_result"] == "W":
            table[away]["won"] += 1
            table[away]["points"] += 3
            table[away]["form"].append("W")
        elif m["away_result"] == "D":
            table[away]["drawn"] += 1
            table[away]["points"] += 1
            table[away]["form"].append("D")
        else:
            table[away]["lost"] += 1
            table[away]["form"].append("L")

    # Sort: pts â†’ gd â†’ gf â†’ name
    for row in table.values():
        row["gd"] = row["gf"] - row["ga"]

    sorted_table = sorted(
        table.values(),
        key=lambda t: (-t["points"], -t["gd"], -t["gf"], t["team"])
    )

    # Add position + computed fields
    for i, row in enumerate(sorted_table):
        row["pos"] = i + 1
        row["xgf"] = round(row["xgf"], 2)
        row["xga"] = round(row["xga"], 2)
        row["xgd"] = round(row["xgf"] - row["xga"], 2)
        row["form"] = row["form"][-5:]  # last 5

    return sorted_table

# â”€â”€â”€ Build Players Data â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def build_players(season_stats, season_state):
    players_out = {}
    _CARRY_ALL = carry_csv_extra()   # per-player carry + HSS + foot from `_players.csv`

    for player_name, pdata in season_stats.get("players", {}).items():
        info = pdata.get("info", {})
        totals = pdata.get("totals", {})
        per_matchday = pdata.get("per_matchday", {})
        _CARRY = _CARRY_ALL.get(_fold_name(player_name), {})
        
        state = season_state.get("players", {}).get(player_name, {})

        # Match log â€” sorted by matchday
        match_log = []
        for md_key, md_data in per_matchday.items():
            match_log.append({
                "matchday": int(md_key),
                "rating": md_data.get("rating", 6.0),
                "goals": md_data.get("goals", 0),
                "assists": md_data.get("assists", 0),
                "open_play_assists": md_data.get("open_play_assists", 0),
                "setpiece_assists": md_data.get("setpiece_assists", 0),
                "fantasy_assists": md_data.get("fantasy_assists", 0),
                "minutes_played": md_data.get("minutes_played", 0),
                "is_mvp": md_data.get("is_mvp", False),
                "match_result": md_data.get("match_result", ""),
                "xg": round(md_data.get("xg", 0.0), 3),
                "xa": round(md_data.get("xa", 0.0), 3),
            })
        match_log.sort(key=lambda x: x["matchday"])

        # DNA attributes
        dna = info.get("dna", {})

        players_out[player_name] = {
            "name": player_name,
            "team": info.get("team", ""),
            "position": info.get("position", ""),
            "archetype": info.get("archetype", ""),
            "age": info.get("age", 0),
            "nationality": info.get("nationality", ""),
            "preferred_foot": info.get("preferred_foot", ""),
            "specialties": info.get("specialties", ""),
            "dna": {
                "pace": round(dna.get("dna_pace", 50), 1),
                "finishing": round(dna.get("dna_finishing", 50), 1),
                "passing": round(dna.get("dna_passing", 50), 1),
                "defending": round(dna.get("dna_defending", 50), 1),
                "vision": round(dna.get("dna_vision", 50), 1),
                "composure": round(dna.get("dna_composure", 50), 1),
                "overall": round(dna.get("dna_overall", 50), 1),
            },
            "season": {
                "matches_played": totals.get("matches_played", 0),
                "minutes": totals.get("minutes", 0),
                "starts": totals.get("starts", 0),
                "goals": totals.get("goals", 0),
                "assists": totals.get("assists", 0),
                "open_play_assists": totals.get("open_play_assists", 0),
                "setpiece_assists": totals.get("setpiece_assists", 0),
                "fantasy_assists": totals.get("fantasy_assists", 0),
                "xg": safe_round(totals.get("xg", 0.0), 3),
                "xa": safe_round(totals.get("xa", 0.0), 3),
                "npxg": safe_round(totals.get("npxg", 0.0), 3),
                "shots_on_target": totals.get("shots_on_target", 0),
                "shots": totals.get("shots", 0),
                "passes_attempted": totals.get("passes_attempted", 0),
                "passes_completed": totals.get("passes_completed", 0),
                "pass_accuracy": safe_round(totals.get("pass_accuracy", 0.0), 1),
                "short_pass_acc": safe_round(totals.get("short_pass_acc", 0.0), 1),
                "long_pass_acc": safe_round(totals.get("long_pass_acc", 0.0), 1),
                "key_passes": totals.get("key_passes", 0),
                "chances_created": totals.get("chances_created", 0),
                "big_chances_created": totals.get("big_chances_created", 0),
                "progressive_passes": totals.get("progressive_passes", 0),
                "through_balls_comp": totals.get("through_balls_comp", 0),
                "crosses_att": totals.get("crosses_att", 0),
                "crosses_comp": totals.get("crosses_comp", 0),
                "dribbles_att": totals.get("dribbles_att", 0),
                "dribbles_comp": totals.get("dribbles_comp", 0),
                "carries": totals.get("carries", 0),
                "progressive_carries": totals.get("progressive_carries", 0),
                "tackles_att": totals.get("tackles_att", 0),
                "tackles_won": totals.get("tackles_won", 0),
                "interceptions": totals.get("interceptions", 0),
                "clearances": totals.get("clearances", 0),
                "blocks": totals.get("blocks", 0),
                "blocked_shots": totals.get("blocked_shots", 0),
                "blocked_passes": totals.get("blocked_passes", 0),
                "blocked_crosses": totals.get("blocked_crosses", 0),
                "aerial_duels_att": totals.get("aerial_duels_att", 0),
                "aerial_duels_won": totals.get("aerial_duels_won", 0),
                "pressures": totals.get("pressures", 0),
                "press_success": totals.get("press_success", 0),
                "fouls_committed": totals.get("fouls_committed", 0),
                "fouls_won": totals.get("fouls_won", 0),
                "yellow_cards": totals.get("yellow_cards", 0),
                "red_cards": totals.get("red_cards", 0),
                "offsides": totals.get("offsides", 0),
                "distance_covered": safe_round(totals.get("distance_covered", 0.0), 2),
                "sprints": totals.get("sprints", 0),
                # attacking fields sourced from `_players.csv` (real; match-JSON lacks them)
                "open_play_goals": _CARRY.get("open_play_goals", totals.get("open_play_goals", 0)),
                "own_goals": _CARRY.get("own_goals", totals.get("own_goals", 0)),
                "headed_goals": _CARRY.get("headed_goals", totals.get("headed_goals", 0)),
                "pen_goals": _CARRY.get("pen_goals", totals.get("pen_goals", 0)),
                "pen_missed": _CARRY.get("pen_missed", totals.get("pen_missed", 0)),
                "xg_open_play": safe_round(_CARRY.get("xg_open_play", totals.get("xg_open_play", 0.0)), 3),
                "xg_setpiece": safe_round(_CARRY.get("xg_setpiece", totals.get("xg_setpiece", 0.0)), 3),
                "xg_penalty": safe_round(_CARRY.get("xg_penalty", totals.get("xg_penalty", 0.0)), 3),
                "runs": _CARRY.get("runs", totals.get("runs", 0)),
                "runs_without_ball": _CARRY.get("runs_without_ball", totals.get("runs_without_ball", 0)),
                # high-speed sprints + carry stats (from `_players.csv`; real, not estimated)
                "high_speed_sprints": _CARRY.get("high_speed_sprints", totals.get("high_speed_sprints", 0)),
                "carries": _CARRY.get("carries", totals.get("carries", 0)),
                "carry_distance": safe_round(_CARRY.get("carry_distance", totals.get("carry_distance", 0.0)), 2),
                "progressive_carries": _CARRY.get("progressive_carries", totals.get("progressive_carries", 0)),
                "progressive_carry_distance": safe_round(_CARRY.get("progressive_carry_distance", 0.0), 2),
                "longest_progressive_carry": safe_round(_CARRY.get("longest_progressive_carry", 0.0), 2),
                "carries_opp_box": _CARRY.get("carries_opp_box", totals.get("carries_opp_box", 0)),
                "final_third_carries": _CARRY.get("final_third_carries", totals.get("final_third_carries", 0)),
                "carry_chains": _CARRY.get("carry_chains", totals.get("carry_chains", 0)),
                "carries_own_half": _CARRY.get("carries_own_half", 0),
                "carries_opp_half": _CARRY.get("carries_opp_half", 0),
                "carries_own_box": _CARRY.get("carries_own_box", 0),
                "shot_ending_carries": _CARRY.get("shot_ending_carries", 0),
                "goal_ending_carries": _CARRY.get("goal_ending_carries", 0),
                "chance_creating_carries": _CARRY.get("chance_creating_carries", 0),
                "assist_carries": _CARRY.get("assist_carries", 0),
                "carry_directness": _CARRY.get("carry_directness"),
                "avg_carry_m": _CARRY.get("avg_carry_m"),
                "left_foot_goals": _CARRY.get("left_foot_goals", 0),
                "right_foot_goals": _CARRY.get("right_foot_goals", 0),
                # restored from `_players.csv` (real per-player; not estimated)
                "open_play_cc": _CARRY.get("open_play_cc", totals.get("open_play_cc", 0)),
                "open_play_cc_per90": None,
                "setpiece_cc": _CARRY.get("setpiece_cc", totals.get("setpiece_cc", 0)),
                "setpiece_cc_per90": None,
                "zone14_entries": _CARRY.get("zone14_entries", totals.get("zone14_entries", 0)),
                "touches_opp_box": _CARRY.get("touches_opp_box", totals.get("touches_opp_box", 0)),
                "touches_opp_box_per90": None,
                "big_chances_missed": _CARRY.get("big_chances_missed", totals.get("big_chances_missed", 0)),
                "hit_woodwork": _CARRY.get("hit_woodwork", totals.get("hit_woodwork", 0)),
                "hit_woodwork_per90": None,
                "line_breaking_passes": _CARRY.get("line_breaking_passes", totals.get("line_breaking_passes", 0)),
                "line_breaking_passes_per90": None,
                "deep_completions": _CARRY.get("deep_completions", totals.get("deep_completions", 0)),
                "deep_completions_per90": None,
                "passes_opp_box": _CARRY.get("passes_opp_box", totals.get("passes_opp_box", 0)),
                "passes_opp_box_per90": None,
                "passes_final_third": _CARRY.get("passes_final_third", totals.get("passes_final_third", 0)),
                "passes_final_third_per90": None,
                "passes_under_pressure": _CARRY.get("passes_under_pressure", totals.get("passes_under_pressure", 0)),
                "passes_under_pressure_per90": None,
                "switches_of_play": _CARRY.get("switches_of_play", totals.get("switches_of_play", 0)),
                "switches_of_play_per90": None,
                "crosses_box_comp": _CARRY.get("crosses_box_comp", totals.get("crosses_box_comp", 0)),
                "crosses_box_comp_per90": None,
                "forward_passes": _CARRY.get("forward_passes", totals.get("forward_passes", 0)),
                "forward_passes_per90": None,
                "packing_passes": _CARRY.get("packing_passes", totals.get("packing_passes", 0)),
                "packing_passes_per90": None,
                "packing_dribbles": _CARRY.get("packing_dribbles", totals.get("packing_dribbles", 0)),
                "packing_dribbles_per90": None,
                "ball_progression_chains": _CARRY.get("ball_progression_chains", totals.get("ball_progression_chains", 0)),
                "ball_progression_chains_per90": None,
                "dangerous_possessions": _CARRY.get("dangerous_possessions", totals.get("dangerous_possessions", 0)),
                "dangerous_possessions_per90": None,
                "dribbles_to_box": _CARRY.get("dribbles_to_box", totals.get("dribbles_to_box", 0)),
                "dribbles_to_box_per90": None,
                "bad_touches": _CARRY.get("bad_touches", totals.get("bad_touches", 0)),
                "bad_touches_per90": None,
                "dispossessed": _CARRY.get("dispossessed", totals.get("dispossessed", 0)),
                "dispossessed_per90": None,
                "turnovers": _CARRY.get("turnovers", totals.get("turnovers", 0)),
                "turnovers_per90": None,
                "recoveries": _CARRY.get("recoveries", totals.get("recoveries", 0)),
                "recoveries_per90": None,
                "ground_duels_won": _CARRY.get("ground_duels_won", totals.get("ground_duels_won", 0)),
                "ground_duels_won_per90": None,
                "ground_duels_att": _CARRY.get("ground_duels_att", totals.get("ground_duels_att", 0)),
                "ground_duels_att_per90": None,
                "dribbled_past": _CARRY.get("dribbled_past", totals.get("dribbled_past", 0)),
                "dribbled_past_per90": None,
                "dribblers_tackled": _CARRY.get("dribblers_tackled", totals.get("dribblers_tackled", 0)),
                "dribblers_tackled_per90": None,
                "last_man_tackles": _CARRY.get("last_man_tackles", totals.get("last_man_tackles", 0)),
                "last_man_tackles_per90": None,
                "possession_won": _CARRY.get("possession_won", totals.get("possession_won", 0)),
                "possession_won_per90": None,
                "errors_leading_to_goal": _CARRY.get("errors_leading_to_goal", totals.get("errors_leading_to_goal", 0)),
                "errors_leading_to_goal_per90": None,
                "top_speed": safe_round(_CARRY.get("top_speed", totals.get("top_speed", 0.0)), 2),
                "physics_top_speed_mps": safe_round(_CARRY.get("top_speed", totals.get("physics_top_speed_mps", 0.0)), 3),
                "epa": safe_round(_CARRY.get("epa", totals.get("epa", 0.0)), 3),
                "epa_per90": None,
                "goals_prevented": safe_round(_CARRY.get("goals_prevented", totals.get("goals_prevented", 0.0)), 3),
                "goals_prevented_per90": None,
                "xgot_faced": safe_round(_CARRY.get("xgot_faced", totals.get("xgot_faced", 0.0)), 3),
                "saves_inside_box": _CARRY.get("saves_inside_box", totals.get("saves_inside_box", 0)),
                "saves_inside_box_per90": None,
                "saves_outside_box": _CARRY.get("saves_outside_box", totals.get("saves_outside_box", 0)),
                "saves_outside_box_per90": None,
                "setpiece_assists": _CARRY.get("setpiece_assists", totals.get("setpiece_assists", 0)),
                "xT": safe_round(totals.get("xT", 0.0), 3),
                "gpa": safe_round(totals.get("gpa", 0.0), 3),
                "pva": safe_round(totals.get("pva", 0.0), 3),
                "saves": totals.get("saves", 0),
                "goals_conceded": totals.get("goals_conceded", 0),
                "save_pct": round(float(totals.get("save_pct") or 0.0), 1),
                "clean_sheet_pct": round(float(totals.get("clean_sheet_pct") or 0.0), 1),
                "sca": totals.get("sca", 0),
                "gca": totals.get("gca", 0),
                "touches": totals.get("touches", 0),
                "wins": totals.get("wins", 0),
                "draws": totals.get("draws", 0),
                "losses": totals.get("losses", 0),
                "avg_rating": safe_round(totals.get("avg_rating", 6.0), 2),
                # Per 90s
                "goals_per90": safe_round(totals.get("goals_per90", 0.0), 2),
                "assists_per90": safe_round(totals.get("assists_per90", 0.0), 2),
                "xg_per90": safe_round(totals.get("xg_per90", 0.0), 3),
                "xa_per90": safe_round(totals.get("xa_per90", 0.0), 3),
                "xT_per90": safe_round(totals.get("xT_per90", 0.0), 3),
                "shots_on_target_per90": safe_round(totals.get("shots_on_target_per90", 0.0), 2),
                "chances_created_per90": safe_round(totals.get("chances_created_per90", 0.0), 2),
                "big_chances_created_per90": safe_round(totals.get("big_chances_created_per90", 0.0), 2),
                "tackles_won_per90": safe_round(totals.get("tackles_won_per90", 0.0), 2),
                "interceptions_per90": safe_round(totals.get("interceptions_per90", 0.0), 2),
                "clearances_per90": safe_round(totals.get("clearances_per90", 0.0), 2),
                "pressures_per90": safe_round(totals.get("pressures_per90", 0.0), 2),
                "blocks_per90": safe_round(totals.get("blocks_per90", 0.0), 2),
                "blocked_shots_per90": safe_round(totals.get("blocked_shots_per90", 0.0), 2),
                "blocked_passes_per90": safe_round(totals.get("blocked_passes_per90", 0.0), 2),
                "blocked_crosses_per90": safe_round(totals.get("blocked_crosses_per90", 0.0), 2),
                "touches_per90": safe_round(totals.get("touches_per90", 0.0), 2),
                "carries_per90": safe_round(totals.get("carries_per90", 0.0), 2),
                "dribbles_comp_per90": safe_round(totals.get("dribbles_comp_per90", 0.0), 2),
                "sca_per90": safe_round(totals.get("sca_per90", 0.0), 2),
                "gca_per90": safe_round(totals.get("gca_per90", 0.0), 2),
                "turnovers_per90": safe_round(totals.get("turnovers_per90", 0.0), 2),
                "fouls_committed_per90": safe_round(totals.get("fouls_committed_per90", 0.0), 2),
                "recoveries_per90": safe_round(totals.get("recoveries_per90", 0.0), 2),
            },
            "state": {
                "is_injured": state.get("is_injured", False),
                "injury_type": state.get("injury_type", "none"),
                "matches_remaining_out": state.get("matches_remaining_out", 0),
                "yellow_cards_last_6": state.get("yellow_cards_last_6", []),
                "red_card_ban": state.get("red_card_ban", 0),
                "season_minutes": state.get("season_minutes", 0),
                "recent_ratings": state.get("recent_ratings", []),
                "injury_history": state.get("injury_history", []),
                "confidence": state.get("confidence", 50),
                "fatigue_level": state.get("fatigue_level", 0),
            },
            "match_log": match_log,
            "ratings_list": totals.get("ratings", []),
        }

    return players_out

# â”€â”€â”€ Build Teams Data â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def build_teams(all_matches, players_data):
    teams = {}

    for m in all_matches:
        # don't create a stray empty-team key from blank placeholder matches
        if not (m.get("home_team") or "").strip() or not (m.get("away_team") or "").strip():
            continue
        for side in ["home", "away"]:
            team = m[f"{side}_team"]
            if not team.strip():
                continue
            if team not in teams:
                teams[team] = {
                    "name": team,
                    "matches": [],
                }
            opp_side = "away" if side == "home" else "home"
            teams[team]["matches"].append({
                "matchday": m["matchday"],
                "home_team": m["home_team"],
                "away_team": m["away_team"],
                "result": m[f"{side}_result"],
                "goals_for": m[f"{side}_goals"],
                "goals_against": m[f"{opp_side}_goals"],
                "xgf": m[f"{side}_xg"],
                "xga": m[f"{opp_side}_xg"],
                "date": m["date"],
                "score": m["score"],
                "match_id": m["id"],
            })

    # Attach players to teams
    for team_name, team_data in teams.items():
        team_data["players"] = [
            {k: v for k, v in p.items() if k != "match_log"}
            for p in players_data.values()
            if p["team"] == team_name
        ]
        # Sort team matches by matchday
        team_data["matches"].sort(key=lambda x: x["matchday"])

    return teams

# â”€â”€â”€ Build Matches Index â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def build_matches_index(all_matches):
    # Strip heavy player data for index; keep full data for detail
    index = []
    for m in all_matches:
        # drop blank placeholder matches (no teams / `__MD0`)
        if not (m.get("home_team") or "").strip() or not (m.get("away_team") or "").strip():
            continue
        index.append({
            "id": m["id"],
            "matchday": m["matchday"],
            "home_team": m["home_team"],
            "away_team": m["away_team"],
            "score": m["score"],
            "home_goals": m["home_goals"],
            "away_goals": m["away_goals"],
            "home_result": m["home_result"],
            "away_result": m["away_result"],
            "home_xg": m["home_xg"],
            "away_xg": m["away_xg"],
            "date": m["date"],
            "venue": m["venue"],
            "is_derby": m["is_derby"],
            "assets": m["assets"],
        })
    index.sort(key=lambda x: (x["matchday"], x["date"]))
    return index

# â”€â”€â”€ MAIN â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def main():
    print("PLOFA Stats Hub â€” Data Builder")
    print("=" * 40)

    # Load source files
    print("\n[1/5] Loading season_stats.json ...")
    season_stats = load_json(SEASON_STATS_FILE)
    print(f"  Players in season_stats: {len(season_stats.get('players', {}))}")
    print(f"  Matches processed: {len(season_stats.get('matches_processed', []))}")

    print("\n[2/5] Loading season_state.json ...")
    season_state = load_json(SEASON_STATE_FILE)
    print(f"  Players in season_state: {len(season_state.get('players', {}))}")

    print("\n[3/5] Discovering and parsing match JSONs ...")
    match_files = discover_matches()
    print(f"  Found {len(match_files)} match files")

    all_matches = []
    for mf in match_files:
        try:
            parsed = parse_match(mf)
            all_matches.append(parsed)
            print(f"  [OK] {parsed['home_team']} vs {parsed['away_team']} MD{parsed['matchday']} ({parsed['score']})")
        except Exception as e:
            print(f"  [ERR] Error parsing {mf.name}: {e}")

    all_matches.sort(key=lambda m: (m["matchday"], m["date"]))
    print(f"\n  Total matches parsed: {len(all_matches)}")

    print("\n[4/5] Building output data ...")

    # League table
    league_table = build_league_table(all_matches)
    save_json({"season": "26/27", "table": league_table}, "league_table.json")  # type: ignore

    # Matches index
    matches_index = build_matches_index(all_matches)
    save_json(matches_index, "matches_index.json")

    # Full match details (one per match)
    matches_dir = OUTPUT_DIR / "matches"
    matches_dir.mkdir(exist_ok=True)
    for m in all_matches:
        # don't emit blank placeholder matches
        if not (m.get("home_team") or "").strip() or not (m.get("away_team") or "").strip():
            continue
        save_json(m, f"matches/{m['id']}.json")

    # Players
    players_data = build_players(season_stats, season_state)
    save_json(players_data, "players.json")
    print(f"  âœ“ players.json ({len(players_data)} players)")

    # Teams
    teams_data = build_teams(all_matches, players_data)
    save_json(teams_data, "teams.json")
    print(f"  âœ“ teams.json ({len(teams_data)} teams)")

    print("\n[5/5] Done! Data written to:")
    print(f"  {OUTPUT_DIR}")
    print("\nTo serve the app:")
    print(f"  cd \"{OUTPUT_DIR.parent}\"")
    print(f"  python -m http.server 8080")
    print(f"  Open: http://localhost:8080")

if __name__ == "__main__":
    main()
