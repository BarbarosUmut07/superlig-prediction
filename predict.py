"""Command line for the Süper Lig prediction model.

Usage:
    python predict.py fetch [--first 2015] [--last 2026]
    python predict.py update [--sims 10000]
    python predict.py next
    python predict.py ratings [--as-of YYYY-MM-DD]
    python predict.py match <home> <away> [--as-of YYYY-MM-DD]
    python predict.py table [--season 2026] [--as-of YYYY-MM-DD]
    python predict.py simulate [--season 2026] [--as-of YYYY-MM-DD] [--sims 10000] [--relegation 3]
    python predict.py backtest [--season 2025] [--tune 2022 2023 2024]
                               [--xi 0.01] [--ridge 0.25] [--market-weight 0.8]
"""

import argparse
import sys
from datetime import date

import numpy as np

import pandas as pd

from predictor import charts, data, evaluate, market, simulate, table
from predictor.model import DixonColes


def load():
    """Load all results together with the goals the betting market expected."""
    return market.add_market_goals(data.load_matches())


def load_fixtures():
    """Load the upcoming fixtures together with the goals the market expects."""
    return market.add_market_goals(data.load_fixtures())


def fit_model(matches, as_of):
    """Fit the model on all matches before `as_of` (None = all matches)."""
    model = DixonColes().fit(matches, as_of)
    print(f"Model fitted on matches before {model.as_of:%Y-%m-%d} "
          f"({1 - model.market_weight:.0%} results, {model.market_weight:.0%} market goals): "
          f"home advantage {model.home_adv:.3f} (x{np.exp(model.home_adv):.2f} goals), "
          f"rho {model.rho:.3f}\n")
    return model


def season_on(matches, as_of):
    """Return the season in progress on `as_of` (None = the latest season in the data)."""
    if as_of is None:
        return int(matches["season"].max())
    return data.current_season(as_of)


def cmd_fetch(args):
    """Download all seasons, save data/matches.csv and print a summary."""
    matches = data.fetch_all(args.first, args.last)
    data.print_summary(matches)
    print(f"\nSaved {len(matches)} matches to {data.MATCHES_CSV}")


def print_new_results(old, new):
    """Print the matches that are in `new` but not in `old`."""
    key = ["season", "home", "away"]
    added = new.merge(old[key], on=key, how="left", indicator=True)
    added = added[added["_merge"] == "left_only"]
    for row in added.itertuples():
        print(f"  {row.date:%Y-%m-%d}  {row.home} {row.hg}-{row.ag} {row.away}")


def print_fixtures(fixtures):
    """Print the upcoming fixtures with the bookmakers' odds."""
    print(f"{'date':<12}{'home':<16}{'away':<16}{'1':>6}{'X':>6}{'2':>6}{'>2.5':>6}{'<2.5':>6}")
    for row in fixtures.itertuples():
        print(f"{row.date:%Y-%m-%d}  {row.home:<16}{row.away:<16}{row.odds_h:>6.2f}"
              f"{row.odds_d:>6.2f}{row.odds_a:>6.2f}{row.odds_over:>6.2f}{row.odds_under:>6.2f}")


def cmd_update(args):
    """Add the newest results and fixtures, then redo the forecast of the current season."""
    old = data.load_matches()
    matches, added = data.update_matches()
    print(f"\n{added} new matches, {len(matches)} in total, last one on "
          f"{matches['date'].max():%Y-%m-%d}")
    print_new_results(old, matches)
    stats = data.update_match_stats(sorted({int(matches["season"].max()), data.current_season()}))
    print(f"Saved statistics of {len(stats)} matches to {data.STATS_CSV}")

    print("\nUpcoming fixtures:")
    fixtures = data.update_fixtures(matches)
    if len(fixtures):
        print_fixtures(fixtures)
    else:
        print("  none listed at the moment")
    print(f"Saved {len(fixtures)} fixtures to {data.FIXTURES_CSV}\n")

    matches = market.add_market_goals(matches)
    season = int(matches["season"].max())
    forecast_season(matches, season, None, args.sims, args.relegation)
    print()
    next_round(matches)


def cmd_ratings(args):
    """Print attack, defence and overall rating of the season's clubs."""
    matches = load()
    model = fit_model(matches, args.as_of)
    teams = data.season_teams(matches, season_on(matches, args.as_of))
    table = model.ratings()
    table = table[table["team"].isin(teams)].reset_index(drop=True)
    print(f"{'':>3} {'club':<16}{'attack':>8}{'defence':>9}{'rating':>8}")
    for rank, row in enumerate(table.itertuples(), start=1):
        print(f"{rank:>3} {row.team:<16}{row.attack:>+8.2f}{row.defence:>+9.2f}{row.rating:>+8.2f}")
    missing = sorted(set(teams) - set(table["team"]))
    if missing:
        print(f"\nNo matches yet (treated as slightly below average): {', '.join(missing)}")
    path = charts.ratings_chart(
        table, "Süper Lig club ratings",
        f"Model fitted on results and market odds before {model.as_of:%d %b %Y}")
    print(f"\nChart saved to {path}")


def cmd_match(args):
    """Predict one match: expected goals, outcome chances and likely scores."""
    matches = load()
    season = season_on(matches, args.as_of)
    all_teams = sorted(set(matches["home"]) | set(matches["away"]))

    def find(query):
        # Prefer this season's clubs, so "gaziantep" means Gaziantep FK today.
        try:
            return data.find_team(query, data.season_teams(matches, season))
        except ValueError:
            return data.find_team(query, all_teams)

    try:
        home, away = find(args.home), find(args.away)
    except ValueError as error:
        sys.exit(f"Error: {error}")
    model = fit_model(matches, args.as_of)

    lam, mu = model.expected_goals(home, away)
    home_win, draw, away_win = model.outcome_probs(home, away)
    print(f"{home} vs {away}")
    print(f"Expected goals: {home} {lam:.2f}, {away} {mu:.2f}")
    print(f"{home} win {home_win:.1%} | draw {draw:.1%} | {away} win {away_win:.1%}")

    scores = model.score_matrix(home, away)
    best = np.argsort(scores, axis=None)[::-1][:5]  # the five largest cells
    print("Most likely scores:")
    for flat_index in best:
        x, y = np.unravel_index(flat_index, scores.shape)
        print(f"  {x}-{y}  {scores[x, y]:.1%}")
    print(f"\nChart saved to {charts.match_chart(model, home, away)}")


def season_matches(matches, season, as_of=None):
    """Return one season's matches, optionally only those before `as_of`."""
    rows = matches[matches["season"] == season]
    if as_of is not None:
        rows = rows[rows["date"] < pd.Timestamp(as_of)]
    return rows


def print_table(standings):
    """Print a league table built by table.league_table."""
    print(f"{'':>3} {'club':<19}{'P':>3}{'W':>4}{'D':>4}{'L':>4}{'GF':>5}{'GA':>4}{'GD':>5}{'Pts':>5}")
    for place, row in standings.iterrows():
        print(f"{place:>3} {row.team:<19}{row.played:>3}{row.won:>4}{row.drawn:>4}{row.lost:>4}"
              f"{row.gf:>5}{row.ga:>4}{row.gd:>+5}{row.points:>5}")


def cmd_table(args):
    """Print the league table of a season, with tie-breaks and deductions applied."""
    matches = data.load_matches()
    season = args.season if args.season is not None else season_on(matches, args.as_of)
    teams = data.season_teams(matches, season)
    deductions = table.load_deductions(season)
    print(f"Süper Lig {data.season_label(season)}"
          + (f", matches before {args.as_of}" if args.as_of else ""))
    print_table(table.league_table(season_matches(matches, season, args.as_of), teams, deductions))
    for team, points in deductions.items():
        print(f"{team}: {points} points deducted")


def print_forecast(summary):
    """Print the simulation summary, one row per club."""
    print(f"{'':>3} {'club':<16}{'P':>3}{'Pts':>5}{'xPts':>7}{'5%-95%':>9}{'xPos':>6}"
          f"{'Champ':>7}{'Top 2':>7}{'Top 4':>7}{'Releg':>7}")
    for place, row in enumerate(summary.itertuples(), start=1):
        spread = f"{row.points_p5:.0f}-{row.points_p95:.0f}"
        print(f"{place:>3} {row.team:<16}{row.played:>3}{row.points_now:>5}{row.exp_points:>7.1f}"
              f"{spread:>9}{row.exp_position:>6.1f}{charts.percent(row.champion):>7}"
              f"{charts.percent(row.top2):>7}{charts.percent(row.top4):>7}"
              f"{charts.percent(row.relegation):>7}")


def print_comparison(summary, final_table):
    """Print the forecast next to the real final table and the average points error."""
    real = final_table.reset_index(names="position").set_index("team")
    print(f"\n{'club':<16}{'real pos':>9}{'real pts':>9}{'forecast':>9}{'error':>7}")
    errors = []
    for team in real.index:
        expected = summary.set_index("team").loc[team, "exp_points"]
        error = expected - real.loc[team, "points"]
        errors.append(abs(error))
        print(f"{team:<16}{real.loc[team, 'position']:>9}{real.loc[team, 'points']:>9}"
              f"{expected:>9.1f}{error:>+7.1f}")
    print(f"\nAverage points error per club: {np.mean(errors):.1f}")


def forecast_season(matches, season, as_of, n_sims, relegation):
    """Simulate the rest of `season` as seen on `as_of`, print and save the forecast.

    For a forecast made today (`as_of` None), the upcoming fixtures that have
    bookmaker odds are simulated from the market instead of the model.
    """
    teams = data.season_teams(matches, season)
    if not teams:
        sys.exit(f"Error: no matches for season {season}")
    deductions = table.load_deductions(season)
    known = season_matches(matches, season, as_of)
    model = fit_model(matches, as_of)
    fixtures = None
    if as_of is None:
        fixtures = load_fixtures()
        fixtures = fixtures[fixtures["season"] == season]

    left = len(teams) * (len(teams) - 1) - len(known)
    with_odds = 0 if fixtures is None else int(fixtures["xg_h"].notna().sum())
    print(f"Süper Lig {data.season_label(season)}: {len(known)} matches played, "
          f"{left} simulated {n_sims} times ({with_odds} of them from bookmaker odds)\n")
    summary, position_probs = simulate.simulate_season(
        model, known, teams, n_sims, relegation, deductions, fixtures=fixtures)
    print_forecast(summary)

    charts.OUTPUT_DIR.mkdir(exist_ok=True)
    summary.to_csv(charts.OUTPUT_DIR / f"forecast_{season}.csv", index=False)
    position_probs.to_csv(charts.OUTPUT_DIR / f"positions_{season}.csv", index_label="team")
    title = f"Süper Lig {data.season_label(season)} forecast"
    subtitle = (f"{n_sims:,} simulations of the remaining {left} matches, "
                f"model fitted on matches before {model.as_of:%d %b %Y}")
    charts.forecast_chart(summary, title, subtitle, f"forecast_{season}.png")
    charts.position_heatmap(position_probs, title, subtitle, f"positions_{season}.png")
    print(f"\nSaved forecast_{season} and positions_{season} (.csv and .png) "
          f"to {charts.OUTPUT_DIR}")
    return summary, teams, deductions


def next_round(matches):
    """Print and save model and market predictions for the upcoming fixtures."""
    fixtures = load_fixtures()
    if fixtures.empty:
        print("No upcoming fixtures listed at the moment.")
        return
    model = fit_model(matches, None)
    comparison = market.compare_fixtures(model, fixtures)
    awaiting = data.awaiting_result(comparison)
    print(f"{'':<11}{'':<32}{'market':^20}{'model':^20}")
    print(f"{'date':<11}{'match':<32}{'1':>6}{'X':>7}{'2':>7}{'1':>6}{'X':>7}{'2':>7}")
    for row, is_over in zip(comparison.itertuples(), awaiting):
        note = "  played, result not in yet" if is_over else ""
        print(f"{row.date:%Y-%m-%d} {row.home + ' - ' + row.away:<32}"
              f"{row.market_h:>6.0%}{row.market_d:>7.0%}{row.market_a:>7.0%}"
              f"{row.model_h:>6.0%}{row.model_d:>7.0%}{row.model_a:>7.0%}{note}")
    if awaiting.any():
        print("\nfootball-data.co.uk adds results in batches, usually after the whole round.")
    charts.OUTPUT_DIR.mkdir(exist_ok=True)
    path = charts.OUTPUT_DIR / "next_round.csv"
    comparison.to_csv(path, index=False, encoding="utf-8", float_format="%.4f")
    print(f"\nThe market's numbers are the better forecast for these matches (see README).")
    print(f"Saved to {path}")


def cmd_next(args):
    """Show the upcoming fixtures: what the market expects and what the model expects."""
    next_round(load())


def cmd_simulate(args):
    """Simulate the rest of a season and print each club's chances."""
    matches = load()
    season = args.season if args.season is not None else season_on(matches, args.as_of)
    summary, teams, deductions = forecast_season(matches, season, args.as_of, args.sims,
                                                 args.relegation)
    whole_season = season_matches(matches, season)
    is_finished = len(whole_season) == len(teams) * (len(teams) - 1)
    if args.as_of is not None and is_finished:
        print_comparison(summary, table.league_table(whole_season, teams, deductions))


# Values tried by `backtest --tune`.
XI_GRID = [0.005, 0.01, 0.015]
RIDGE_GRID = [0.15, 0.25, 0.5]
WEIGHT_GRID = [0.5, 0.8, 1.0]


def print_scores(scores):
    """Print the score table of the three forecasters."""
    print(f"{'forecaster':<18}{'RPS':>8}{'log loss':>10}{'Brier':>8}{'accuracy':>10}")
    for row in scores.itertuples():
        print(f"{row.forecaster:<18}{row.rps:>8.4f}{row.log_loss:>10.4f}{row.brier:>8.4f}"
              f"{row.accuracy:>10.1%}")


def print_calibration(predictions, forecaster):
    """Print predicted probability against observed frequency per bin."""
    print(f"\nCalibration, {evaluate.FORECASTERS[forecaster]}:")
    print(f"{'predicted':<11}{'cases':>6}{'avg predicted':>15}{'happened':>10}")
    for row in evaluate.calibration(predictions, forecaster).itertuples():
        print(f"{row.bin:<11}{row.count:>6}{row.predicted:>15.1%}{row.observed:>10.1%}")


def cmd_backtest(args):
    """Walk-forward backtest of one season against the baseline and the bookmakers."""
    matches = load()
    xi, ridge, weight = args.xi, args.ridge, args.market_weight
    if args.tune:
        if max(args.tune) >= args.season:
            sys.exit("Error: --tune must be earlier seasons than --season, "
                     "otherwise the test season would help choose the parameters")
        labels = ", ".join(data.season_label(s) for s in args.tune)
        print(f"Grid search on {labels} "
              f"({len(XI_GRID) * len(RIDGE_GRID) * len(WEIGHT_GRID)} settings) ...")
        grid = evaluate.grid_search(matches, args.tune, XI_GRID, RIDGE_GRID, WEIGHT_GRID)
        print(f"{'xi':>8}{'ridge':>7}{'market':>8}{'mean RPS':>10}")
        for row in grid.itertuples():
            print(f"{row.xi:>8}{row.ridge:>7}{row.market_weight:>8}{row.rps:>10.4f}")
        xi, ridge, weight = (float(grid.loc[0, column])
                             for column in ("xi", "ridge", "market_weight"))
        print(f"Best on {labels}: xi={xi}, ridge={ridge}, market weight={weight}\n")

    predictions = evaluate.walk_forward(matches, args.season, xi, ridge, weight)
    print(f"Backtest {data.season_label(args.season)}: {len(predictions)} matches, "
          f"xi={xi}, ridge={ridge}, market weight={weight}\n")
    print_scores(evaluate.score_table(predictions))
    for forecaster in ("results", "model", "book"):
        print_calibration(predictions, forecaster)

    charts.OUTPUT_DIR.mkdir(exist_ok=True)
    path = charts.OUTPUT_DIR / f"backtest_{args.season}.csv"
    predictions.to_csv(path, index=False, encoding="utf-8", float_format="%.4f")
    print(f"\nSaved predictions to {path}")
    calibrations = {evaluate.FORECASTERS[key]: evaluate.calibration(predictions, key)
                    for key in ("results", "model", "book")}
    chart = charts.backtest_chart(
        evaluate.score_table(predictions), calibrations,
        f"Backtest {data.season_label(args.season)}",
        f"{len(predictions)} matches, each predicted using only earlier matches",
        f"backtest_{args.season}.png")
    print(f"Chart saved to {chart}")


def parse_date(text):
    """Turn YYYY-MM-DD from the command line into a date."""
    return date.fromisoformat(text)


def build_parser():
    """Create the argument parser with one sub-command per task."""
    parser = argparse.ArgumentParser(description="Süper Lig prediction model")
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="download results and build data/matches.csv")
    fetch.add_argument("--first", type=int, default=2015, help="first season (start year)")
    fetch.add_argument("--last", type=int, default=None,
                       help="last season (start year), default: current season")
    fetch.set_defaults(run=cmd_fetch)

    update = commands.add_parser(
        "update", help="add the newest results and fixtures, then redo the forecast")
    update.add_argument("--sims", type=int, default=10_000, help="number of simulations")
    update.add_argument("--relegation", type=int, default=3, help="number of relegated clubs")
    update.set_defaults(run=cmd_update)

    upcoming = commands.add_parser("next", help="model and market for the upcoming fixtures")
    upcoming.set_defaults(run=cmd_next)

    ratings = commands.add_parser("ratings", help="show club ratings")
    ratings.add_argument("--as-of", type=parse_date, default=None,
                         help="use only matches before this date (YYYY-MM-DD)")
    ratings.set_defaults(run=cmd_ratings)

    match = commands.add_parser("match", help="predict one match")
    match.add_argument("home", help="home club (part of the name is enough)")
    match.add_argument("away", help="away club")
    match.add_argument("--as-of", type=parse_date, default=None,
                       help="use only matches before this date (YYYY-MM-DD)")
    match.set_defaults(run=cmd_match)

    standings = commands.add_parser("table", help="show a league table")
    standings.add_argument("--season", type=int, default=None, help="season (start year)")
    standings.add_argument("--as-of", type=parse_date, default=None,
                           help="use only matches before this date (YYYY-MM-DD)")
    standings.set_defaults(run=cmd_table)

    sim = commands.add_parser("simulate", help="simulate the rest of a season")
    sim.add_argument("--season", type=int, default=None, help="season (start year)")
    sim.add_argument("--as-of", type=parse_date, default=None,
                     help="pretend today is this date (YYYY-MM-DD)")
    sim.add_argument("--sims", type=int, default=10_000, help="number of simulations")
    sim.add_argument("--relegation", type=int, default=3, help="number of relegated clubs")
    sim.set_defaults(run=cmd_simulate)

    backtest = commands.add_parser("backtest", help="test the model on a past season")
    backtest.add_argument("--season", type=int, default=2025, help="season to test (start year)")
    backtest.add_argument("--tune", type=int, nargs="+", default=None, metavar="SEASON",
                          help="first choose the settings by grid search on earlier seasons")
    backtest.add_argument("--xi", type=float, default=0.01, help="time decay per day")
    backtest.add_argument("--ridge", type=float, default=0.25, help="ridge penalty")
    backtest.add_argument("--market-weight", type=float, default=0.8,
                          help="share of market goals in what the model learns from")
    backtest.set_defaults(run=cmd_backtest)
    return parser


def main():
    """Parse the command line and run the chosen sub-command."""
    # Windows consoles often default to a code page that cannot print "ş" or "ğ".
    sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
