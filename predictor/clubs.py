"""Facts about one club: its results, form, home and away record, position over
the season, match statistics and earlier seasons.

All functions work on the tables in data/ (results and match statistics) and
only count what was really recorded: a statistic that is missing for a match
is left out of its averages, never counted as zero.
"""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from predictor import data, table

# Match statistics shown per club: (label, column prefix in data/match_stats.csv).
STATISTICS = [
    ("Expected goals", "xg"),
    ("Shots", "shots"),
    ("Shots on target", "on_target"),
    ("Corners", "corners"),
    ("Fouls", "fouls"),
    ("Yellow cards", "yellow"),
    ("Red cards", "red"),
]


def club_matches(matches, season, club, stats=None):
    """Return the club's matches of `season` from its point of view, oldest first.

    Columns: date, venue ("Home" or "Away"), opponent, scored, conceded, result
    ("W", "D" or "L"), points, awarded. With `stats` (data/match_stats.csv),
    every statistic is added as `<name>_for` and `<name>_against`, plus the
    half-time score as ht_scored and ht_conceded and the kick-off time.
    """
    rows = matches[(matches["season"] == season)
                   & ((matches["home"] == club) | (matches["away"] == club))]
    if stats is not None:
        rows = rows.merge(stats, on=["season", "date", "home", "away"], how="left")
    rows = rows.sort_values("date").reset_index(drop=True)
    at_home = rows["home"] == club
    result = pd.DataFrame({
        "date": rows["date"],
        "venue": np.where(at_home, "Home", "Away"),
        "opponent": np.where(at_home, rows["away"], rows["home"]),
        "scored": np.where(at_home, rows["hg"], rows["ag"]),
        "conceded": np.where(at_home, rows["ag"], rows["hg"]),
        "awarded": rows["awarded"] if "awarded" in rows else False,
    })
    result["result"] = np.select([result["scored"] > result["conceded"],
                                  result["scored"] == result["conceded"]], ["W", "D"], "L")
    result["points"] = result["result"].map({"W": 3, "D": 1, "L": 0})
    if stats is not None:
        own, other = ("home", "away"), ("away", "home")
        for _, prefix in STATISTICS:
            result[f"{prefix}_for"] = np.where(at_home, rows[f"{prefix}_{own[0]}"],
                                               rows[f"{prefix}_{own[1]}"])
            result[f"{prefix}_against"] = np.where(at_home, rows[f"{prefix}_{other[0]}"],
                                                   rows[f"{prefix}_{other[1]}"])
        result["ht_scored"] = np.where(at_home, rows["ht_home"], rows["ht_away"])
        result["ht_conceded"] = np.where(at_home, rows["ht_away"], rows["ht_home"])
        result["kickoff"] = rows["kickoff"]
        for column in result.columns:
            if column.endswith(("_for", "_against")) or column.startswith("ht_"):
                result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def record(rows):
    """Played, won, drawn, lost, goals and points of some of a club's matches."""
    return {
        "played": len(rows),
        "won": int((rows["result"] == "W").sum()),
        "drawn": int((rows["result"] == "D").sum()),
        "lost": int((rows["result"] == "L").sum()),
        "scored": int(rows["scored"].sum()),
        "conceded": int(rows["conceded"].sum()),
        "points": int(rows["points"].sum()),
    }


def home_and_away(rows):
    """The club's record at home, away and in total, as a table with three rows."""
    return pd.DataFrame({"Home": record(rows[rows["venue"] == "Home"]),
                         "Away": record(rows[rows["venue"] == "Away"]),
                         "Total": record(rows)}).T


def positions_by_date(matches, season, club, deductions=None):
    """The club's league position after each of its matches: a Series indexed by date."""
    season_rows = matches[matches["season"] == season]
    teams = data.season_teams(matches, season)
    days = club_matches(matches, season, club)["date"]
    positions = {}
    for day in days:
        standing = table.league_table(season_rows[season_rows["date"] <= day], teams, deductions)
        positions[day] = int(standing.index[standing["team"] == club][0])
    return pd.Series(positions, dtype=int)


def season_history(matches, club, deductions_for=table.load_deductions):
    """One row per season the club played: position, record and whether it was finished."""
    rows = []
    for season in sorted(matches["season"].unique()):
        season_rows = matches[matches["season"] == season]
        teams = data.season_teams(matches, season)
        if club not in teams:
            continue
        standing = table.league_table(season_rows, teams, deductions_for(season))
        line = standing[standing["team"] == club].iloc[0]
        rows.append({
            "season": int(season),
            "position": int(standing.index[standing["team"] == club][0]),
            "clubs": len(teams),
            "played": int(line["played"]),
            "won": int(line["won"]),
            "drawn": int(line["drawn"]),
            "lost": int(line["lost"]),
            "scored": int(line["gf"]),
            "conceded": int(line["ga"]),
            "points": int(line["points"]),
            "finished": len(season_rows) == len(teams) * (len(teams) - 1),
        })
    return pd.DataFrame(rows)


def statistics_profile(stats, season, club):
    """Per-match averages of each statistic: for the club, against it, and for an
    average club of the season. Statistics with no data that season are left out.

    Returns a DataFrame with columns statistic, for, against, league, matches.
    """
    season_stats = stats[stats["season"] == season]
    home = season_stats[season_stats["home"] == club]
    away = season_stats[season_stats["away"] == club]
    rows = []
    for label, prefix in STATISTICS:
        own = pd.concat([home[f"{prefix}_home"], away[f"{prefix}_away"]])
        other = pd.concat([home[f"{prefix}_away"], away[f"{prefix}_home"]])
        league = pd.concat([season_stats[f"{prefix}_home"], season_stats[f"{prefix}_away"]])
        own, other, league = own.dropna(), other.dropna(), league.dropna()
        if own.empty:
            continue
        rows.append({"statistic": label, "for": own.mean(), "against": other.mean(),
                     "league": league.mean(), "matches": len(own)})
    return pd.DataFrame(rows, columns=["statistic", "for", "against", "league", "matches"])


def goals_by_half(rows):
    """Goals scored and conceded in each half, from matches with a half-time score.

    Returns None if no match has one.
    """
    known = rows.dropna(subset=["ht_scored", "ht_conceded"])
    if known.empty:
        return None
    first_scored, first_conceded = known["ht_scored"].sum(), known["ht_conceded"].sum()
    return pd.DataFrame(
        {"scored": [first_scored, known["scored"].sum() - first_scored],
         "conceded": [first_conceded, known["conceded"].sum() - first_conceded]},
        index=["First half", "Second half"]).astype(int)


def last_sunday(year, month):
    """The date of the last Sunday of a month."""
    day = datetime(year, month + 1, 1) - timedelta(days=1) if month < 12 else datetime(year, 12, 31)
    return (day - timedelta(days=(day.weekday() + 1) % 7)).date()


def turkey_time(day, kickoff):
    """Turn a kick-off time in UK time (as football-data.co.uk writes it) into
    Turkish time (UTC+3 all year). Returns "" if the time is unknown.

    The UK is on UTC+1 from the last Sunday of March to the last Sunday of
    October and on UTC+0 otherwise.
    """
    if not isinstance(kickoff, str) or ":" not in kickoff:
        return ""
    hours, minutes = (int(part) for part in kickoff.split(":")[:2])
    day = pd.Timestamp(day).date()
    summer = last_sunday(day.year, 3) <= day < last_sunday(day.year, 10)
    hours = (hours + (2 if summer else 3)) % 24
    return f"{hours:02d}:{minutes:02d}"
