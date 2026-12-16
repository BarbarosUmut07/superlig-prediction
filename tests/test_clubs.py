"""Tests for predictor/clubs.py on a tiny three-club season."""

import math

import pandas as pd

from predictor import clubs, data

# A, B and C play each other home and away: a finished six-match season.
ROWS = [
    ("2026-08-10", "A", "B", 2, 0),
    ("2026-08-17", "C", "A", 1, 1),
    ("2026-08-24", "B", "C", 0, 3),
    ("2026-08-31", "B", "A", 2, 1),
    ("2026-09-07", "A", "C", 4, 2),
    ("2026-09-14", "C", "B", 0, 0),
]


def season(rows=ROWS, year=2026):
    """Results in the layout of data/matches.csv."""
    table = pd.DataFrame(rows, columns=["date", "home", "away", "hg", "ag"])
    table["date"] = pd.to_datetime(table["date"])
    table.insert(0, "season", year)
    for column in ["odds_h", "odds_d", "odds_a", "odds_over", "odds_under"]:
        table[column] = 2.0
    return data.mark_awarded(table)[data.COLUMNS]


def statistics(matches):
    """Match statistics: A's matches have shots and a half-time score, one of
    them has no shots recorded, the others have nothing at all."""
    stats = matches[["season", "date", "home", "away"]].copy()
    for name in data.STATS_SOURCE:
        stats[name] = math.nan
    stats["kickoff"] = None
    shots = {("A", "B"): (10, 4), ("C", "A"): (6, 8), ("A", "C"): (12, 5)}
    for (home, away), (h, a) in shots.items():
        row = (stats["home"] == home) & (stats["away"] == away)
        stats.loc[row, ["shots_home", "shots_away"]] = [h, a]
    first_half = (stats["home"] == "A") & (stats["away"] == "B")
    stats.loc[first_half, ["ht_home", "ht_away"]] = [1, 0]
    return stats[data.STATS_COLUMNS]


def test_club_matches_are_seen_from_the_club():
    rows = clubs.club_matches(season(), 2026, "A")
    assert list(rows["venue"]) == ["Home", "Away", "Away", "Home"]
    assert list(rows["opponent"]) == ["B", "C", "B", "C"]
    assert list(rows["result"]) == ["W", "D", "L", "W"]
    assert list(zip(rows["scored"], rows["conceded"])) == [(2, 0), (1, 1), (1, 2), (4, 2)]
    assert rows["points"].sum() == 7


def test_home_and_away_add_up():
    split = clubs.home_and_away(clubs.club_matches(season(), 2026, "A"))
    assert split.loc["Home", "points"] == 6 and split.loc["Away", "points"] == 1
    assert (split.loc["Home"] + split.loc["Away"] == split.loc["Total"]).all()


def test_positions_follow_the_table_after_each_match():
    positions = clubs.positions_by_date(season(), 2026, "A")
    # After its first match A lead; after losing at B on 31 August, C are top.
    assert list(positions) == [1, 1, 2, 1]


def test_season_history_marks_finished_seasons():
    older = season([(d.replace("2026", "2025"), h, a, x, y) for d, h, a, x, y in ROWS], 2025)
    matches = pd.concat([older, season(ROWS[:3])], ignore_index=True)
    history = clubs.season_history(matches, "A", deductions_for=lambda year: {})
    assert list(history["season"]) == [2025, 2026]
    assert list(history["finished"]) == [True, False]
    assert history.iloc[0]["position"] == 1 and history.iloc[0]["points"] == 7


def test_statistics_profile_ignores_missing_values():
    matches = season()
    profile = clubs.statistics_profile(statistics(matches), 2026, "A").set_index("statistic")
    # Only statistics with data appear, and the match without shots is left out.
    assert list(profile.index) == ["Shots"]
    assert profile.loc["Shots", "matches"] == 3
    assert profile.loc["Shots", "for"] == (10 + 8 + 12) / 3
    assert profile.loc["Shots", "against"] == (4 + 6 + 5) / 3
    assert profile.loc["Shots", "league"] == (10 + 4 + 6 + 8 + 12 + 5) / 6


def test_goals_by_half_uses_only_matches_with_a_half_time_score():
    matches = season()
    rows = clubs.club_matches(matches, 2026, "A", statistics(matches))
    halves = clubs.goals_by_half(rows)
    # Only A 2-0 B has a half-time score (1-0).
    assert halves.loc["First half"].tolist() == [1, 0]
    assert halves.loc["Second half"].tolist() == [1, 0]
    assert clubs.goals_by_half(clubs.club_matches(matches, 2026, "B", statistics(matches))
                               .assign(ht_scored=math.nan)) is None


def test_turkey_time_follows_uk_summer_time():
    assert clubs.turkey_time("2026-12-14", "17:00") == "20:00"   # UK winter: +3
    assert clubs.turkey_time("2026-08-14", "19:00") == "21:00"   # UK summer: +2
    assert clubs.turkey_time("2026-03-29", "12:00") == "14:00"   # first day of summer time
    assert clubs.turkey_time("2026-10-25", "12:00") == "15:00"   # back to winter time
    assert clubs.turkey_time("2026-12-14", None) == ""
