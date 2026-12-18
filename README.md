# Süper Lig Prediction Model

A command-line tool and a Streamlit app that rate every Süper Lig club with a
Dixon-Coles model, predict single matches, simulate the rest of the season and
check the model honestly against bookmakers.

**Live app: [superlig-prediction.streamlit.app](https://superlig-prediction.streamlit.app)**
(new results and fixtures appear every hour, without anyone having to do anything).

![Season forecast in the app](docs/screenshots/season_forecast.png)

## The app

- **Season forecast:** title and relegation chances, the projected table, your club's
  chance of every final position and the title race over the season. *Look back to an
  earlier date* shows the forecast as it stood on any day of the season.
- **Clubs:** a page for every club of the current season, in its own colours: table
  position, form, its chances, upcoming fixtures, position over the season, results,
  home and away record, match statistics and every season since 2019/20.
- **Next matchweek:** the coming fixtures with the chances of the betting market and of
  the model side by side.
- **Match predictor:** any two clubs, with win/draw/loss chances, expected goals and the
  likeliest scores.
- **Club ratings:** every club's attack and defence rating.
- **Model accuracy:** the backtest of every finished season, with calibration.

The app works on a phone, too.

<table>
  <tr>
    <td width="40%"><img src="docs/screenshots/club_page.png" alt="A club page"></td>
    <td width="40%"><img src="docs/screenshots/next_matchweek.png" alt="Next matchweek"></td>
    <td width="20%"><img src="docs/screenshots/phone.png" alt="A club page on a phone"></td>
  </tr>
</table>

## What it does

- Downloads every Süper Lig result since 2015/16, with bookmaker odds, and adds new
  results automatically within hours (see [Automatic updates](#automatic-updates)).
- Fits a Dixon-Coles model that gives each club an attack and a defence rating, learning
  from the real results and from the goals the betting market expected before each match.
- Predicts any match: win/draw/loss chances, expected goals and the most likely scores.
- Shows the next matchweek: what the betting market and the model expect, side by side.
- Gives every club of the current season its own page: table position, form, title, top 4 and relegation
  chances, upcoming fixtures, position over the season, home and away record, match
  statistics (shots, corners, cards, xG), every result and its seasons since 2019/20, the first season
  with every statistic.
- Simulates the rest of the season 10,000 times (5,000 in the app): title, top 2, top 4
  and relegation chances, expected points and the chance of every final position.
- Travels back in time with `--as-of`: forecast a season from any past date and compare
  it with what really happened.
- Backtests itself over a full season against a naive baseline and against bookmakers.

## How the model works

Goals are modelled as Poisson counts. For a match between a home and an away club:

```
home goals ~ Poisson(λ),   λ = exp(intercept + home_adv + attack[home] + defence[away])
away goals ~ Poisson(μ),   μ = exp(intercept + attack[away] + defence[home])

P(score x-y) = τ(x, y) · Poisson(x; λ) · Poisson(y; μ)
```

`τ` is the Dixon-Coles correction for the four low scores, where independent
Poisson goals are slightly wrong. `ρ` is fitted: on results only it is about -0.08,
which makes 0-0 and 1-1 a little more likely; with market goals (below) it ends up
near +0.05:

```
τ(0,0) = 1 - λμρ     τ(0,1) = 1 + λρ     τ(1,0) = 1 + μρ     τ(1,1) = 1 - ρ     otherwise 1
```

The parameters are found by maximising the likelihood of all past matches, with two additions:

- **Time decay.** A match played `d` days ago has weight `exp(-0.01 · d)`, so a match
  ten weeks old counts half as much as one played yesterday.
- **Ridge penalty.** `0.25 · (Σ attack² + Σ defence²)` is added to the loss. It pulls
  clubs with few matches towards the league average.

The fitted home advantage is about 0.2, which means the home side scores about 23% more
goals than it would away. The fit uses SciPy's L-BFGS-B with an analytic gradient and
takes well under a second.

### Learning from the betting market

A result is a noisy measure of how good two clubs are: a 1-0 can be a lucky goal. The
betting market is a much better measure, because it prices in injuries, line-ups,
transfers and the opinion of a very large crowd. So the model learns from both.

1. **Market goals.** Every match has home/draw/away odds and over/under 2.5 goals odds.
   After removing the bookmaker margin, we search for the expected goals `(λ, μ)` whose
   score probabilities give the same home win, away win and over 2.5 chances as the
   market (`predictor/market.py`; Gauss-Newton steps, all 3,800 matches at once in about
   two seconds). On average the market goals match the real goals closely: 1.57 against
   1.58 for the home side, 1.25 against 1.23 for the away side.
2. **Mixing.** The model is fitted to `0.2 · real goals + 0.8 · market goals` instead of
   the real goals. The Poisson likelihood works just as well with such non-whole numbers;
   the low-score correction `τ` keeps using the real score.

The market only has odds for the next few days, but the ratings learned from it can
predict every remaining match of the season.

For the season forecast, every remaining fixture is sampled from its score matrix in each
simulation. Fixtures of the coming days that already have bookmaker odds are sampled from
the score matrix the market implies, because for those matches the market is the better
forecast (see below); all other fixtures use the model. Each simulated final table is ranked with the Süper Lig rule for clubs level
on points: head-to-head points, head-to-head goal difference, head-to-head goals, then
overall goal difference and overall goals.

## How good is it

Walk-forward backtest of 2025/26: before every match day the models are refitted using
only earlier matches, then they predict that day's games. All forecasters are scored on
the same 306 matches.

| Forecaster        | RPS    | Log loss | Brier  | Accuracy |
|-------------------|--------|----------|--------|----------|
| Baseline          | 0.2250 | 1.0861   | 0.6578 | 42.2%    |
| Results only      | 0.1942 | 0.9940   | 0.5954 | 51.6%    |
| Results + market  | 0.1912 | 0.9831   | 0.5892 | 51.6%    |
| Bookmakers        | 0.1860 | 0.9695   | 0.5790 | 54.2%    |

The baseline is the league's home/draw/away frequencies from earlier seasons. "Results
only" is the first version of this model (time decay 0.0019, ridge 4, no market goals).
Bookmaker probabilities are `1/odds` of the match itself, normalised to remove the margin.
RPS (ranked probability score) is the main metric; lower is better.

Learning from market goals helps in every season tested:

| Season            | Results only | Results + market | Bookmakers |
|-------------------|--------------|------------------|------------|
| 2018/19           | 0.2083       | 0.2079           | 0.2046     |
| 2019/20           | 0.2138       | 0.2111           | 0.2114     |
| 2020/21           | 0.2101       | 0.2096           | 0.2087     |
| 2021/22           | 0.2141       | 0.2118           | 0.2067     |
| 2022/23           | 0.2074       | 0.2036           | 0.2000     |
| 2023/24           | 0.1963       | 0.1909           | 0.1870     |
| 2024/25           | 0.1972       | 0.1895           | 0.1827     |
| 2025/26           | 0.1942       | 0.1912           | 0.1860     |
| 2026/27 (so far)  | 0.2064       | 0.2010           | 0.1941     |
| Average           | 0.2053       | 0.2018           | 0.1979     |

The bookmakers' own odds for a match are still better: they also know that week's
injuries and line-ups. Averaging the model with the bookmakers does not help either. On
all 2,753 matches of the eight finished seasons:

| Mix                           | RPS    | Accuracy |
|-------------------------------|--------|----------|
| Bookmakers alone              | 0.1985 | 52.6%    |
| 75% bookmakers, 25% model     | 0.1991 | 52.7%    |
| 50% bookmakers, 50% model     | 0.1999 | 52.9%    |
| 25% bookmakers, 75% model     | 0.2009 | 52.7%    |
| Model alone                   | 0.2021 | 52.1%    |

The bookmakers alone were best overall and in six of the eight seasons; the small gain
in accuracy of the average is 8 matches out of 2,753. So when odds for a match exist,
they are the best forecast available, and *Most likely* on the app's Next matchweek page
uses them; the model's job is every match that has no odds yet.

![Backtest](output/backtest_2025.png)

### Choosing the settings

The time decay, the ridge penalty and the market share were chosen by grid search on
2022/23, 2023/24 and 2024/25 only (`python predict.py backtest --season 2025 --tune 2022
2023 2024`). The results were flat around a decay of 0.01 to 0.015, a ridge of 0.15 to
0.25 and a market share of 0.8 to 1: the best setting (0.015, 0.15, market only) had a
mean RPS of 0.1943, the chosen one (0.01, 0.25, 0.8) 0.1947, which is within noise. I
kept 20% real goals so that the model still reacts to what really happened on the pitch.
2025/26 played no part in the choice.

The settings are very different from the results-only model (decay 0.0019, ridge 4).
Market goals are much less noisy than real goals, so the model needs neither a long
memory nor a strong pull towards average. The first version needed a ridge of 4 because
it rated a fast-starting promoted club (Amedspor in 2026/27) far above what bookmakers
implied; with market goals that problem is gone, because the market did not believe in
that start either.

As a second check, the season forecast made with data up to 15 January 2026, exactly half
way through 2025/26, was off by 3.5 points per club on average. It had the eventual
champion as a 66% favourite.

## Data

- Results and odds: [football-data.co.uk](https://www.football-data.co.uk/turkeym.php),
  one CSV per season. For every match we keep the market average of the home/draw/away
  odds and of the over/under 2.5 goals odds (Bet365 or Pinnacle where the average is
  missing).
- Upcoming fixtures with their odds: the
  [football-data.co.uk fixtures file](https://www.football-data.co.uk/matches.php),
  saved as `data/fixtures.csv`.
- Match statistics from the same season files, saved as `data/match_stats.csv`:
  half-time score (all seasons), shots, shots on target, corners, fouls, yellow and red
  cards (from 2017/18), kick-off time (from 2019/20, UK time as published) and expected
  goals (from 2026/27). Statistics a file does not have stay empty; the model does not
  use them.
- Fallback for results only: [openfootball/football.json](https://github.com/openfootball/football.json).
  It was not needed for any season so far.

The processed table is committed as `data/matches.csv`. In 2022/23 two clubs withdrew
after the earthquake of 6 February 2023 and their remaining 29 matches were awarded 3-0.
These count for the league table but are left out of the model fit.

## Automatic updates

A GitHub Actions workflow ([`.github/workflows/update.yml`](.github/workflows/update.yml))
runs every hour, and twice an hour on Friday afternoon and Tuesday midday, when
football-data.co.uk uploads the next fixtures and their odds. A run without new data
commits nothing:

1. `python predict.py update` downloads the current season again, adds the new results
   to `data/matches.csv` and their statistics to `data/match_stats.csv`, saves the
   upcoming fixtures to `data/fixtures.csv` and redoes
   the season forecast in `output/`.
2. The tests run.
3. If any file changed, the workflow commits it. Streamlit Community Cloud notices the
   commit and the app shows the new data.

A download can never delete results: if the new file has fewer matches than we already
have, the old data is kept. The app's cached results are keyed on a fingerprint of the
data files, so it never shows a forecast made from older data. When the app first sees
new data it computes every season's forecast, title race and backtest in the background,
so switching pages and seasons stays fast. The workflow can also be
started by hand from the Actions tab ("Run workflow").

Streamlit Community Cloud puts an app to sleep after 12 hours without visitors. A second
workflow ([`.github/workflows/keep-awake.yml`](.github/workflows/keep-awake.yml)) opens
the app in a headless browser every hour, and presses the wake-up button if it fell
asleep anyway.

GitHub skips or delays many scheduled runs (in the first days only about one in four
ran). So [cron-job.org](https://cron-job.org) also starts both workflows every hour,
through GitHub's `workflow_dispatch` API, with a fine-grained token that can only run
the Actions of this repository. GitHub's own schedule stays as a backup.

## Limitations

- The model learns about injuries, transfers and coaching changes only through the
  odds of matches already played, so news shows up one match later than in the market.
- Market goals come from the market average of the odds published a few days before a
  match, not the closing odds just before kick-off, which would be a little sharper.
- The percentile ranges reflect the luck of the remaining matches, not the uncertainty in
  the ratings themselves, so they are somewhat too narrow.
- Point deductions are supported through `data/deductions.csv` (`season,team,points`), but
  no deductions are included, because I could not verify them from an official source.
- The tie-break rule follows press reports of the TFF regulations, not the official text.
- A forecast of 2022/23 made "as of" a date after the two clubs withdrew simulates their
  remaining matches as normal games.

## How to run it

Python 3.12 or newer.

```
pip install -r requirements.txt

python predict.py fetch                         # download results, rebuild data/matches.csv
python predict.py update                        # add new results and fixtures, redo the forecast
python predict.py next                          # market and model for the upcoming fixtures
python predict.py ratings                       # club ratings
python predict.py match galatasaray fener       # one match (part of a name is enough)
python predict.py table --season 2025           # league table with tie-breaks
python predict.py simulate                      # forecast the current season
python predict.py simulate --season 2025 --as-of 2026-01-15    # forecast from a past date
python predict.py backtest --season 2025        # walk-forward backtest
python predict.py backtest --season 2025 --tune 2022 2023 2024 # tune on earlier seasons first

streamlit run app.py                            # the app
python -m pytest                                # the tests
```

Charts and CSV files are written to `output/`. The workflow redraws the season forecast
every hour:

![Season forecast from the command line](output/forecast_2026.png)

## Project structure

```
predict.py                command line (argparse with sub-commands)
app.py                    Streamlit app
predictor/data.py         download, clean, club names, new results, fixtures
predictor/model.py        Dixon-Coles model
predictor/market.py       expected goals implied by bookmaker odds
predictor/table.py        league table and Süper Lig tie-break rules
predictor/simulate.py     Monte Carlo season simulation
predictor/clubs.py        results, form, records and statistics of one club
predictor/evaluate.py     walk-forward backtest, scoring rules, calibration
predictor/charts.py       matplotlib charts for output/
tests/                    pytest tests
.github/workflows/        hourly update and keep-awake visits on GitHub Actions
data/matches.csv          processed results
data/fixtures.csv         upcoming fixtures with odds
data/match_stats.csv      shots, corners, cards, half-time scores and xG per match
data/club_colours.csv     the two kit colours of every club, for its page
output/                   charts and CSVs
docs/screenshots/         pictures of the app for this README
PRODUCT.md, DESIGN.md      who the app is for, and its look
```

## Reference

Dixon, M. J. and Coles, S. G. (1997). Modelling association football scores and
inefficiencies in the football betting market. *Applied Statistics*, 46(2), 265-280.

## Licence

MIT, see [LICENSE](LICENSE).
