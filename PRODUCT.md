# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Football fans** following the Süper Lig: they check how likely their club is to win the title, finish in the top 2 or top 4, or go down, what to expect from the next matchweek, and how a single match is likely to go.
- **Data and stats readers**: people judging the modelling itself. They want to see how the model works, how it was tuned, and how it scores against a naive baseline and against bookmakers.

## Product Purpose

The Süper Lig Predictor rates every Süper Lig club with a Dixon-Coles model that learns from real results and from the goals the betting market expected. It predicts single matches, shows the next matchweek, simulates the rest of the season and backtests itself in the open. Success means fans get a forecast they can trust and understand, and stats readers can check every claim against the published backtest.

## Positioning

The model checks itself honestly against bookmakers and says where it loses: when odds exist for a match, the bookmakers' odds are the better forecast and the season simulation uses them. The model covers every match that has no odds yet. Its edge over a results-only model comes from learning from market-implied goals (20% real goals, 80% market goals), with settings chosen on earlier seasons only and confirmed walk-forward on later ones.

## Operating Context

- A Streamlit app (`app.py`) hosted on Streamlit Community Cloud, with pages: Season forecast, Clubs (a page for every club of the current season), Next matchweek, Match predictor, Club ratings, Model accuracy, About. A bar across the top picks the page; the sidebar picks the season and says when results were last added.
- A command-line tool (`predict.py`) with the same functions, which writes charts and CSVs to `output/`.
- Data refreshes automatically: a GitHub Actions workflow checks for new results and fixtures every hour and commits them, and the app shows the new data on its next run. A second workflow visits the app hourly so it does not fall asleep. GitHub skips many scheduled runs, so cron-job.org also starts both workflows every hour.

## Capabilities and Constraints

- Win/draw/loss chances, expected goals and most likely scores for any pairing; market and model side by side for upcoming fixtures; club attack and defence ratings; 5,000-run season simulations in the app with title, top-2, top-4, relegation and every-position chances; a title-race history over the season; past forecasts "as of" any date; walk-forward backtests scored by RPS, log loss, Brier score and accuracy.
- Three clubs are relegated. Ties are broken by the Süper Lig rule (head-to-head points, head-to-head goal difference, head-to-head goals, then overall goal difference and goals); this follows press reports, not the official TFF text.
- Stack: Python 3.12+, Streamlit, Plotly in the app, matplotlib for `output/` charts. The app's look is limited to what Streamlit and its theme config (`.streamlit/config.toml`) allow.
- Point deductions only apply if they are listed in `data/deductions.csv`; none are included, because none could be verified.
- Ranges reflect the luck of the remaining matches, not the uncertainty in the ratings, so they are somewhat too narrow.
- Language: English only.

## Brand Commitments

- Name: "Süper Lig Predictor" (always with the ü).
- Voice: plain, direct and honest about limits. It states where bookmakers beat the model, and it explains the method in plain words with the formulas alongside.
- **Informational only on betting.** Bookmaker odds are shown as a reference point and as an input to the model. Nothing is framed as a betting tip, an edge, value or a recommendation to bet.

## Evidence on Hand

- `data/matches.csv`: every Süper Lig match since 2015/16 with market-average odds, from football-data.co.uk. `data/fixtures.csv`: upcoming fixtures with odds.
- Backtest tables in `README.md` (2018/19 to 2026/27 so far) and the charts `output/forecast_2026.png` and `output/backtest_2025.png`.
- A half-season check: the forecast made on 15 January 2026 was off by 3.5 points per club and had the eventual champion as a 66% favourite.
- No user testimonials, usage numbers or press exist. Do not invent any.

## Product Principles

1. **Honest about where it loses.** Show the bookmaker comparison and the limitations next to the forecasts, never hidden.
2. **Probabilities, not predictions of certainty.** Present chances and ranges, and how they were made.
3. **Fresh and traceable.** Always say how current the data is and where it came from.
4. **Two readers, one product.** A fan should get the answer at a glance; a stats reader should be able to dig into how it was made.
5. **Informational, never betting advice.**
