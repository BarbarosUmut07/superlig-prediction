"""Tests for predictor/data.py."""

from datetime import date

import pandas as pd
import pytest

from predictor import data


def test_season_code_and_current_season():
    assert data.season_code(2015) == "1516"
    assert data.season_code(2099) == "9900"
    assert data.current_season(date(2026, 6, 30)) == 2025
    assert data.current_season(date(2026, 7, 1)) == 2026


def test_clean_name_maps_spellings_to_one_name():
    assert data.clean_name("Buyuksehyr") == "Başakşehir"
    assert data.clean_name("İstanbul Başakşehir") == "Başakşehir"
    assert data.clean_name("Galatasaray") == "Galatasaray"


def test_remaining_fixtures_count():
    teams = ["A", "B", "C", "D"]  # n = 4, so 4 * 3 = 12 fixtures in total
    played = pd.DataFrame({"home": ["A", "B", "C"], "away": ["B", "A", "D"]})
    remaining = data.remaining_fixtures(played, teams)
    assert len(remaining) == 4 * 3 - 3
    assert ("A", "B") not in set(zip(remaining["home"], remaining["away"]))
    assert ("A", "C") in set(zip(remaining["home"], remaining["away"]))


def test_remaining_fixtures_empty_when_season_is_complete(league):
    season = league[league["season"] == 2000]
    teams = sorted(set(season["home"]))
    assert len(data.remaining_fixtures(season, teams)) == 0


def test_find_team_is_fuzzy():
    teams = ["Fenerbahçe", "Galatasaray", "Gaziantep FK", "Gaziantepspor", "İstanbulspor"]
    assert data.find_team("fener", teams) == "Fenerbahçe"
    assert data.find_team("ISTANBUL", teams) == "İstanbulspor"
    assert data.find_team("galatasary", teams) == "Galatasaray"  # typo
    with pytest.raises(ValueError):
        data.find_team("gaziantep", teams)  # two clubs match
    with pytest.raises(ValueError):
        data.find_team("xyz", teams)


def test_awarded_matches_are_marked():
    matches = pd.DataFrame({
        "season": [2022, 2022, 2022],
        "date": pd.to_datetime(["2023-01-10", "2023-03-05", "2023-03-05"]),
        "home": ["Hatayspor", "Hatayspor", "Galatasaray"],
        "away": ["Konyaspor", "Konyaspor", "Kasımpaşa"],
    })
    assert list(data.mark_awarded(matches)["awarded"]) == [False, True, False]


def results(rows, season=2026):
    """Build a small results table in the layout of data/matches.csv."""
    table = pd.DataFrame(rows, columns=["date", "home", "away", "hg", "ag"])
    table["date"] = pd.to_datetime(table["date"])
    table.insert(0, "season", season)
    for column in ["odds_h", "odds_d", "odds_a", "odds_over", "odds_under"]:
        table[column] = 2.0
    return data.mark_awarded(table)[data.COLUMNS]


def test_pick_odds_fills_gaps_from_the_next_bookmaker():
    raw = pd.DataFrame({"AvgH": [1.5, None], "AvgD": [4.0, None], "AvgA": [6.0, None],
                        "B365H": [1.4, 2.5], "B365D": [4.2, 3.2], "B365A": [7.0, 2.9]})
    odds, found = data.pick_odds(raw, data.ODDS_COLUMN_SETS, ["odds_h", "odds_d", "odds_a"])
    assert found == ["AvgH", "B365H"]
    assert list(odds.iloc[0]) == [1.5, 4.0, 6.0]  # market average when it exists
    assert list(odds.iloc[1]) == [2.5, 3.2, 2.9]  # Bet365 fills the gap


def test_merge_season_adds_new_results():
    old = results([("2026-08-14", "Galatasaray", "Konyaspor", 2, 0)])
    fresh = results([("2026-08-14", "Galatasaray", "Konyaspor", 2, 0),
                     ("2026-08-21", "Konyaspor", "Galatasaray", 1, 1)]).drop(columns="awarded")
    merged, added = data.merge_season(old, fresh, 2026)
    assert added == 1
    assert len(merged) == 2
    assert list(merged.columns) == data.COLUMNS


def test_merge_season_never_deletes_results():
    old = results([("2026-08-14", "Galatasaray", "Konyaspor", 2, 0),
                   ("2026-08-21", "Konyaspor", "Galatasaray", 1, 1)])
    broken = old.iloc[:1].drop(columns="awarded")  # a half-empty download
    merged, added = data.merge_season(old, broken, 2026)
    assert added == 0
    assert len(merged) == 2


def test_parse_fixtures_keeps_only_unplayed_super_lig_matches(tmp_path):
    path = tmp_path / "fixtures.csv"
    lines = [
        "Div,Date,Time,HomeTeam,AwayTeam,AvgH,AvgD,AvgA,Avg>2.5,Avg<2.5",
        "B1,12/12/2026,15:00,Genk,Antwerp,1.6,4.1,5.0,1.6,2.3",
        "T1,13/12/2026,16:00,Fenerbahce,Trabzonspor,1.74,4.03,3.79,1.41,2.74",
        "T1,12/12/2026,13:00,Buyuksehyr,Goztep,2.1,3.5,3.3,1.8,1.9",
        "T1,05/12/2026,16:00,Galatasaray,Konyaspor,1.2,6.0,12.0,1.3,3.2",
    ]
    # The real file starts with a UTF-8 byte order mark.
    path.write_bytes(b"\xef\xbb\xbf" + "\n".join(lines).encode("latin-1"))
    played = results([("2026-12-05", "Galatasaray", "Konyaspor", 3, 0)])

    fixtures = data.parse_fixtures(path, played)
    assert list(fixtures.columns) == data.FIXTURE_COLUMNS
    assert list(zip(fixtures["home"], fixtures["away"])) == [
        ("Başakşehir", "Göztepe"), ("Fenerbahçe", "Trabzonspor")]  # sorted by date
    assert list(fixtures.iloc[1][["odds_h", "odds_over", "odds_under"]]) == [1.74, 1.41, 2.74]
    assert set(fixtures["season"]) == {2026}


def test_parse_fixtures_without_super_lig_matches_is_empty(tmp_path):
    # Between two rounds the file can hold other leagues only.
    path = tmp_path / "fixtures.csv"
    lines = ["Div,Date,Time,HomeTeam,AwayTeam,AvgH,AvgD,AvgA,Avg>2.5,Avg<2.5",
             "E2,16/12/2026,19:45,Barnsley,Reading,2.1,3.4,3.3,1.9,1.9"]
    path.write_text("\n".join(lines), encoding="latin-1")
    played = results([("2026-12-05", "Galatasaray", "Konyaspor", 3, 0)])

    fixtures = data.parse_fixtures(path, played)
    assert list(fixtures.columns) == data.FIXTURE_COLUMNS
    assert fixtures.empty


def test_awaiting_result_marks_fixtures_whose_day_is_over():
    fixtures = pd.DataFrame({"date": pd.to_datetime(["2026-12-11", "2026-12-12", "2026-12-13"])})
    assert list(data.awaiting_result(fixtures, date(2026, 12, 12))) == [True, False, False]


def test_parse_match_stats_reads_statistics_and_leaves_missing_ones_empty(tmp_path):
    path = tmp_path / "T1.csv"
    lines = [
        "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,HS,AS,HST,AST,HC,AC,HY,AY,HR,AR",
        "T1,13/12/2026,17:00,Fenerbahce,Trabzonspor,3,1,1,0,15,9,7,3,6,2,2,4,0,1",
    ]
    path.write_text("\n".join(lines), encoding="latin-1")

    stats = data.parse_match_stats(path, 2026)
    assert list(stats.columns) == data.STATS_COLUMNS
    row = stats.iloc[0]
    assert (row["home"], row["away"], row["kickoff"]) == ("Fenerbahçe", "Trabzonspor", "17:00")
    assert (row["ht_home"], row["shots_away"], row["on_target_home"]) == (1, 9, 7)
    assert (row["red_away"], row["yellow_away"]) == (1, 4)
    # This file has no fouls and no expected goals: those stay empty, never 0.
    assert stats[["fouls_home", "xg_home", "xg_away"]].isna().all().all()


def test_update_match_stats_never_deletes_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RAW_DIR", tmp_path)
    header = "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HS,AS"
    rows = ["T1,12/12/2026,13:00,Goztep,Konyaspor,3,1,12,8",
            "T1,13/12/2026,17:00,Fenerbahce,Trabzonspor,3,1,15,9"]
    raw = tmp_path / "T1_2627.csv"
    out = tmp_path / "match_stats.csv"

    raw.write_text("\n".join([header, *rows]), encoding="latin-1")
    assert len(data.update_match_stats([2026], out)) == 2
    # A broken download with fewer matches must not remove what we have.
    raw.write_text("\n".join([header, rows[0]]), encoding="latin-1")
    assert len(data.update_match_stats([2026], out)) == 2
    assert len(data.load_match_stats(out)) == 2


def test_turkish_order_sorts_clubs_in_turkish_alphabetical_order():
    clubs = ["Trabzonspor", "Çorum FK", "Göztepe", "Gaziantep FK", "Beşiktaş", "Iğdır FK",
             "İstanbulspor", "Ümraniyespor", "Ankaragücü"]
    assert sorted(clubs, key=data.turkish_order) == [
        "Ankaragücü", "Beşiktaş", "Çorum FK", "Gaziantep FK", "Göztepe", "Iğdır FK",
        "İstanbulspor", "Trabzonspor", "Ümraniyespor"]
