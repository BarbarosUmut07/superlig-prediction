"""Streamlit app for the Süper Lig prediction model.

Run with:  streamlit run app.py
"""

import hashlib
import importlib
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import predictor
from predictor import charts, data, evaluate, market, model, simulate, table

CODE_DIR = Path(predictor.__file__).parent


def code_version():
    """Return a fingerprint of the code in predictor/."""
    digest = hashlib.sha1()
    for path in sorted(CODE_DIR.glob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()


# Streamlit Cloud pulls new commits into the running app. It runs app.py again,
# but keeps the old versions of the predictor modules in memory, so app.py could
# call a function that the old module does not have yet. So when the code in
# predictor/ has changed, reload the modules, each after the ones it imports.
if getattr(predictor, "loaded_version", None) != code_version():
    for module in (model, market, table, data, simulate, evaluate, charts):
        importlib.reload(module)
    predictor.loaded_version = code_version()

from predictor.charts import (AMBER, AQUA, BLUE, MUTED, ORANGE, ROSE, TEXT,  # noqa: E402
                              TEXT_SOFT, VIOLET, percent)
from predictor.model import DixonColes  # noqa: E402

APP_SIMS = 5_000      # simulations for the forecast shown in the app
HISTORY_SIMS = 2_000  # simulations per date for the title-race line chart
RELEGATION = 3

st.set_page_config(page_title="Süper Lig Predictor", layout="wide")


# --- cached calculations ---------------------------------------------------
# st.cache_data stores the result for each combination of arguments, so moving
# a slider back to an earlier value does not recompute anything. Every cached
# function takes `version` (see data_version) as its first argument: when the
# daily update adds new matches, the version changes and nothing old is reused.

def data_version():
    """Return a fingerprint of the data files and of the model code."""
    digest = hashlib.sha1(code_version().encode())
    for path in [data.MATCHES_CSV, data.FIXTURES_CSV]:
        if path.exists():
            digest.update(path.read_bytes())
    return digest.hexdigest()


@st.cache_data
def load_matches(version):
    """Load data/matches.csv with the goals the betting market expected."""
    return market.add_market_goals(data.load_matches())


@st.cache_data
def load_fixtures(version):
    """Load data/fixtures.csv with the goals the betting market expects."""
    return market.add_market_goals(data.load_fixtures())


@st.cache_data
def fit_model(version, as_of):
    """Fit the model on all matches before `as_of` (a date)."""
    return DixonColes().fit(load_matches(version), as_of)


@st.cache_data
def run_forecast(version, season, as_of, n_sims, use_odds=False):
    """Simulate the rest of `season` as seen on `as_of`.

    With `use_odds`, upcoming fixtures that have bookmaker odds are simulated
    from the market. Only for a forecast made today: odds published now were
    not known on earlier dates.
    """
    matches = load_matches(version)
    teams = data.season_teams(matches, season)
    known = matches[(matches["season"] == season) & (matches["date"] < pd.Timestamp(as_of))]
    fixtures = None
    if use_odds:
        fixtures = load_fixtures(version)
        fixtures = fixtures[fixtures["season"] == season]
    return simulate.simulate_season(fit_model(version, as_of), known, teams, n_sims,
                                    RELEGATION, table.load_deductions(season),
                                    fixtures=fixtures)


@st.cache_data
def title_history(version, season, last_day):
    """Title chance of every club every two weeks from the start of the season."""
    # Start the day after the first match, so the model always has something to learn from.
    season_rows = load_matches(version).query("season == @season")
    first_day = season_rows["date"].min().date() + timedelta(days=1)
    days = pd.date_range(first_day, last_day, freq="14D").date.tolist()
    if days[-1] != last_day:
        days.append(last_day)
    rows = {day: run_forecast(version, season, day, HISTORY_SIMS)[0]
            .set_index("team")["champion"] for day in days}
    return pd.DataFrame(rows).T


@st.cache_data
def run_backtest(version, season):
    """Walk-forward backtest of one season."""
    return evaluate.walk_forward(load_matches(version), season)


# Computed again on every page view, which only costs reading a few files.
VERSION = data_version()


# --- small helpers -----------------------------------------------------------

def dark(fig, height=420):
    """Apply the shared dark look to a plotly figure."""
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=40, b=10),
                      colorway=[BLUE, ORANGE, AQUA, AMBER, ROSE, VIOLET])
    return fig


def heatmap(values, x, y, x_title, y_title, height):
    """Blue heatmap of probabilities with the percentage written in each cell."""
    text = [[f"{p:.0%}" if p >= 0.005 else "" for p in row] for row in np.round(values, 2)]
    fig = go.Figure(go.Heatmap(
        z=values, x=x, y=y, text=text, texttemplate="%{text}", showscale=False,
        textfont=dict(color="#f0efec"),
        colorscale=[[0, "#1a1a19"], [0.5, "#104281"], [1, BLUE]],
        hovertemplate="%{y}, %{x}: %{z:.1%}<extra></extra>"))
    fig.update_xaxes(title=x_title, side="top", type="category")
    fig.update_yaxes(title=y_title, autorange="reversed", type="category")
    return dark(fig, height)


# --- pages -------------------------------------------------------------------

# Lines in the title race: the reader's club in chalk, the others in colours that
# never mean the model (blue) or the market (orange).
RACE_COLOURS = [AMBER, VIOLET, ROSE, TEXT_SOFT, AQUA, MUTED]
PROBABILITIES = ["Title", "Top 4", "Relegation"]


def headline(summary, finished):
    """Return the page's main message and two lines on the title and relegation."""
    by_title = summary.sort_values("champion", ascending=False)
    by_drop = summary.sort_values("relegation", ascending=False)
    leader = by_title.iloc[0]
    if finished:
        down = ", ".join(by_drop["team"][:RELEGATION])
        return f"{leader.team} are champions", f"**Relegated:** {down}", ""
    if leader.champion > 0.99:
        message = f"{leader.team} are almost certain to win the title"
    elif leader.champion >= 0.5:
        message = f"{leader.team} are favourites for the title"
    else:
        message = "The title race is open"
    contenders = by_title[by_title["champion"] >= 0.01][:3]
    title = " · ".join(f"{row.team} {percent(row.champion)}" for row in contenders.itertuples())
    danger = by_drop[by_drop["relegation"] >= 0.01][:RELEGATION]
    drop = " · ".join(f"{row.team} {percent(row.relegation)}" for row in danger.itertuples())
    return message, f"**Title:** {title}", f"**Relegation:** {drop}" if drop else ""


def club_panel(summary, position_probs, club):
    """Title, top 4 and relegation chances of one club, and where it may finish."""
    row = summary.set_index("team").loc[club]
    with st.container(horizontal=True, gap="medium"):
        st.metric("Title", percent(row.champion), width=140)
        st.metric("Top 4", percent(row.top4), width=140)
        st.metric("Relegation", percent(row.relegation), width=140)
        st.metric("Expected points", f"{row.exp_points:.0f}", width=140,
                  help=f"9 times in 10, {club} finish with {row.points_p5:.0f} to "
                       f"{row.points_p95:.0f} points.")

    chances = position_probs.loc[club]
    n = len(chances)
    fig = go.Figure(go.Bar(
        x=list(chances.index), y=chances.to_numpy(), marker_color=BLUE,
        text=[percent(p) if p >= 0.01 else "" for p in chances], textposition="outside",
        textfont=dict(size=11), cliponaxis=False,
        hovertemplate="Position %{x}: %{y:.1%}<extra></extra>"))
    fig.add_vrect(x0=n - RELEGATION + 0.5, x1=n + 0.5, fillcolor=TEXT, opacity=0.06,
                  line_width=0, annotation_text="Relegation", annotation_position="top",
                  annotation_font_color=TEXT_SOFT)
    fig.update_xaxes(title="Final position", dtick=1, range=[0.5, n + 0.5], fixedrange=True)
    fig.update_yaxes(visible=False, range=[0, chances.max() * 1.25], fixedrange=True)
    fig.update_layout(uniformtext=dict(mode="show", minsize=11))
    st.plotly_chart(dark(fig, 260), config={"displayModeBar": False})


def forecast_table(summary, club):
    """Projected table with the three chances shaded by how likely they are."""
    shown = pd.DataFrame({
        "Club": summary["team"],
        "Points": summary["points_now"],
        "Title": summary["champion"],
        "Top 4": summary["top4"],
        "Relegation": summary["relegation"],
    })

    def shade(p):
        # One tone for every chance; under 1% the number is dimmed instead.
        if p < 0.01:
            return "color: rgba(240, 239, 236, 0.55)"
        return f"background-color: rgba(57, 135, 229, {0.08 + 0.5 * p:.2f})"

    def mark(name):
        return "background-color: rgba(240, 239, 236, 0.14)" if name == club else ""

    # The values stay numbers, so sorting a column sorts by the chance, not the text.
    styled = (shown.style.format(percent, subset=PROBABILITIES)
              .map(shade, subset=PROBABILITIES).map(mark, subset=["Club"]))
    st.dataframe(styled, hide_index=True, width="stretch", height=35 * len(shown) + 38,
                 column_config={
                     "Club": st.column_config.TextColumn(width=104),
                     "Points": st.column_config.NumberColumn(help="Points so far", width=50),
                     "Title": st.column_config.NumberColumn(
                         help="Chance of finishing first", width=60),
                     "Top 4": st.column_config.NumberColumn(
                         help="Chance of finishing in the top four", width=60),
                     "Relegation": st.column_config.NumberColumn(
                         help=f"Chance of finishing in the bottom {RELEGATION}, "
                              "which are relegated", width=80),
                 })


def page_forecast(matches, season):
    """Main message, the reader's club, projected table and title race."""
    rows = matches[matches["season"] == season]
    first_day = rows["date"].min().date() + timedelta(days=1)
    last_day = rows["date"].max().date() + timedelta(days=1)

    # The date slider is drawn at the bottom of the page, but everything above
    # depends on it: so fill an empty container at the top afterwards.
    page = st.container()
    key = f"as_of_{season}"
    if key not in st.session_state:
        st.session_state[key] = last_day
    with st.expander("Look back to an earlier date"):
        as_of = st.slider("Forecast as of", first_day, last_day, key=key,
                          format="DD MMM YYYY",
                          help="The model only sees matches played before this date.")

    today = as_of == last_day
    summary, position_probs = run_forecast(VERSION, season, as_of, APP_SIMS, use_odds=today)
    known = rows[rows["date"] < pd.Timestamp(as_of)]
    played = len(known)
    total = len(summary) * (len(summary) - 1)

    with page:
        message, title_line, drop_line = headline(summary, finished=played == total)
        st.title(message)
        basis = f"Süper Lig {data.season_label(season)}. "
        if played:
            basis += f"Results up to {known['date'].max():%d %B %Y}: "
        basis += f"{played} of {total} matches played"
        if played < total:
            basis += f", the other {total - played} simulated {APP_SIMS:,} times"
            if today:
                basis += " (matches with bookmaker odds use the market's chances)"
        st.caption(basis + ".")
        st.markdown(f"{title_line}  \n{drop_line}")

        if not today:
            st.info(f"This is the forecast as it stood on {as_of:%d %B %Y}.")
            st.button("Back to today", on_click=lambda: st.session_state.update({key: last_day}))

        st.header("Your club")
        teams = sorted(summary["team"])
        saved = st.query_params.get("club")
        club = st.selectbox("Your club", teams,
                            index=teams.index(saved) if saved in teams else None,
                            placeholder="Choose a club", label_visibility="collapsed")
        if club:
            st.query_params["club"] = club
            club_panel(summary, position_probs, club)
        else:
            st.caption("Choose a club to see its chances and where it is likely to finish.")

        st.header("Projected table")
        forecast_table(summary, club)
        st.caption("Clubs in order of expected final points.")

        st.header("Title race over the season")
        history = title_history(VERSION, season, as_of)
        favourites = list(summary.sort_values("champion", ascending=False)["team"][:3])
        if club and club not in favourites:
            favourites.append(club)
        clubs = st.multiselect("Clubs", list(summary["team"]), default=favourites)
        fig = go.Figure()
        others = iter(RACE_COLOURS * 3)
        for name in clubs:
            colour = TEXT if name == club else next(others)
            fig.add_scatter(x=history.index, y=history[name], name=name, mode="lines+markers",
                            line=dict(color=colour, width=3 if name == club else 2))
        fig.update_yaxes(title="Chance of winning the title", tickformat=".0%", range=[0, 1])
        fig.update_layout(legend=dict(orientation="h", y=1.12, x=0))
        st.plotly_chart(dark(fig))
        st.caption(f"One forecast every two weeks, {HISTORY_SIMS:,} simulations each. "
                   "Each point uses only matches played before its date.")

        with st.expander("Every club's chance of every final position"):
            st.plotly_chart(heatmap(position_probs.to_numpy(), list(position_probs.columns),
                                    list(position_probs.index), "Final position", "", 620))


def page_next(matches, season):
    """Upcoming fixtures: what the betting market and the model expect."""
    st.title("Next matchweek")
    fixtures = load_fixtures(VERSION)
    if fixtures.empty:
        st.info("No upcoming Süper Lig fixtures are listed at the moment. They usually "
                "appear a few days before the next matchweek.")
        return
    model = fit_model(VERSION, matches["date"].max().date() + timedelta(days=1))
    comparison = market.compare_fixtures(model, fixtures)
    awaiting = data.awaiting_result(comparison)
    upcoming, played = comparison[~awaiting], comparison[awaiting]

    def chances(row, who):
        return " / ".join(percent(getattr(row, f"{who}_{s}")) for s in ("h", "d", "a"))

    def overview(rows):
        return pd.DataFrame({
            "Date": [f"{day:%a %d %b}" for day in rows["date"]],
            "Match": [f"{row.home} – {row.away}" for row in rows.itertuples()],
            "Market 1 / X / 2": [chances(row, "market") for row in rows.itertuples()],
            "Model 1 / X / 2": [chances(row, "model") for row in rows.itertuples()],
        })

    if upcoming.empty:
        st.info("All listed fixtures have been played. The next matchweek usually appears "
                "a few days before it starts.")
    else:
        st.markdown(
            "For matches that already have odds, the **betting market** is the best forecast "
            "there is: in every season tested it beat the model (see *Model accuracy*), "
            "because it knows this week's injuries and line-ups. The **model** column shows "
            "what our ratings alone would say; a big difference means the market knows "
            "something recent that the ratings have not caught up with yet.")
        st.dataframe(overview(upcoming), hide_index=True, width="stretch")

        columns = st.columns(2)
        for number, row in enumerate(upcoming.itertuples()):
            box = columns[number % 2]
            box.markdown(f"**{row.home} – {row.away}** · {row.date:%a %d %b}")
            labels = [f"{row.home} win", "Draw", f"{row.away} win"]
            fig = go.Figure()
            for who, name, colour in (("market", "Market", ORANGE), ("model", "Model", BLUE)):
                values = [getattr(row, f"{who}_{s}") for s in ("h", "d", "a")]
                fig.add_bar(y=labels, x=values, name=name, orientation="h",
                            marker_color=colour, text=[percent(v) for v in values],
                            textposition="outside")
            fig.update_xaxes(tickformat=".0%", range=[0, 1], showticklabels=False)
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.2, x=0))
            box.plotly_chart(dark(fig, 230), key=f"next_{number}")
            box.caption(f"Expected goals: market {row.market_xg_h:.2f} – {row.market_xg_a:.2f}, "
                        f"model {row.model_xg_h:.2f} – {row.model_xg_a:.2f}")

    if not played.empty:
        st.subheader("Played, result not in yet")
        st.caption("These matches have been played, but our data source "
                   "(football-data.co.uk) adds results in batches, usually after the whole "
                   "round. They are added automatically the morning after it publishes them; "
                   "until then the season forecast still simulates them. The chances below "
                   "are what the market and the model expected before kick-off.")
        st.dataframe(overview(played), hide_index=True, width="stretch")


def page_match(matches, season):
    """Pick two clubs and see the prediction."""
    st.title("Match predictor")
    teams = data.season_teams(matches, season)
    left, right = st.columns(2)
    home = left.selectbox("Home club", teams, index=teams.index("Galatasaray")
                          if "Galatasaray" in teams else 0)
    away_options = [team for team in teams if team != home]
    away = right.selectbox("Away club", away_options)

    model = fit_model(VERSION, matches["date"].max().date() + timedelta(days=1))
    lam, mu = model.expected_goals(home, away)
    probs = model.outcome_probs(home, away)

    columns = st.columns(5)
    columns[0].metric(f"{home} win", f"{probs[0]:.0%}")
    columns[1].metric("Draw", f"{probs[1]:.0%}")
    columns[2].metric(f"{away} win", f"{probs[2]:.0%}")
    columns[3].metric(f"{home} expected goals", f"{lam:.2f}")
    columns[4].metric(f"{away} expected goals", f"{mu:.2f}")

    left, right = st.columns(2)
    bars = go.Figure(go.Bar(x=[f"{home} win", "Draw", f"{away} win"], y=probs,
                            marker_color=[BLUE, MUTED, ORANGE],
                            text=[f"{p:.0%}" for p in probs], textposition="outside"))
    bars.update_yaxes(tickformat=".0%", range=[0, max(probs) + 0.12])
    left.plotly_chart(dark(bars))

    scores = model.score_matrix(home, away)[:6, :6]
    right.plotly_chart(heatmap(scores.T[::-1], list(range(6)), list(range(5, -1, -1)),
                               f"{home} goals", f"{away} goals", 420))


def page_ratings(matches, season):
    """Attack against defence for every club of the season."""
    st.title("Club ratings")
    model = fit_model(VERSION, matches["date"].max().date() + timedelta(days=1))
    ratings = model.ratings()
    ratings = ratings[ratings["team"].isin(data.season_teams(matches, season))]
    ratings = ratings.reset_index(drop=True)
    ratings.index += 1

    fig = go.Figure(go.Scatter(
        x=ratings["attack"], y=ratings["defence"], text=ratings["team"],
        mode="markers+text", textposition="top center", marker=dict(size=11, color=BLUE),
        hovertemplate="%{text}<br>attack %{x:.2f}<br>defence %{y:.2f}<extra></extra>"))
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    fig.add_hline(y=0, line_color=MUTED, line_width=1)
    fig.update_xaxes(title="Attack (right = scores more)")
    fig.update_yaxes(title="Defence (up = concedes fewer)", autorange="reversed")
    st.plotly_chart(dark(fig, 560))
    st.caption("0 is an average club. The best clubs are in the top-right corner. "
               f"Home advantage: x{np.exp(model.home_adv):.2f} goals; rho {model.rho:.3f}.")
    st.dataframe(ratings.round(2).rename(columns=str.capitalize), width="stretch")


def page_accuracy(matches, season):
    """Backtest results and calibration."""
    st.title("Model accuracy")
    # A season is finished when all n * (n - 1) matches are in the data.
    finished = []
    for s in sorted(matches["season"].unique()):
        n = len(data.season_teams(matches, s))
        if s >= 2018 and (matches["season"] == s).sum() == n * (n - 1):
            finished.append(int(s))
    chosen = st.selectbox("Season to test", finished[::-1], format_func=data.season_label)
    predictions = run_backtest(VERSION, chosen)
    scores = evaluate.score_table(predictions)

    st.markdown(
        f"Every one of the {len(predictions)} matches of {data.season_label(chosen)} was "
        "predicted by models that had only seen **earlier** matches: one that learns from "
        "results only, and the one this app uses, which learns from results and from the "
        "goals the betting market expected. Both are compared with a naive baseline (the "
        "league's usual home/draw/away frequencies) and with the bookmaker odds of the match "
        "itself. The main score is the **ranked probability score**: lower is better, "
        "and it rewards probabilities that are close to what happened.")
    left, right = st.columns(2)
    colours = {"Baseline": MUTED, "Results only": AQUA, "Results + market": BLUE,
               "Bookmakers": ORANGE}
    bars = go.Figure(go.Bar(x=scores["forecaster"], y=scores["rps"],
                            marker_color=[colours[name] for name in scores["forecaster"]],
                            text=scores["rps"].map("{:.4f}".format), textposition="outside"))
    bars.update_layout(title="Ranked probability score (lower is better)")
    bars.update_yaxes(range=[0, scores["rps"].max() * 1.2])
    left.plotly_chart(dark(bars))

    curve = go.Figure()
    curve.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect",
                      line=dict(color=MUTED, dash="dash", width=1))
    for key in ("results", "model", "book"):
        bins = evaluate.calibration(predictions, key)
        bins = bins[bins["count"] >= 10]
        name = evaluate.FORECASTERS[key]
        curve.add_scatter(x=bins["predicted"], y=bins["observed"], name=name,
                          mode="lines+markers", line=dict(color=colours[name]))
    curve.update_layout(title="Calibration", legend=dict(x=0.02, y=0.98))
    curve.update_xaxes(title="Predicted probability", tickformat=".0%", range=[0, 1])
    curve.update_yaxes(title="How often it happened", tickformat=".0%", range=[0, 1])
    right.plotly_chart(dark(curve))

    shown = scores.rename(columns={"forecaster": "Forecaster", "rps": "RPS",
                                   "log_loss": "Log loss", "brier": "Brier",
                                   "accuracy": "Accuracy"}).set_index("Forecaster")
    st.dataframe(shown.style.format({"RPS": "{:.4f}", "Log loss": "{:.4f}",
                                     "Brier": "{:.4f}", "Accuracy": "{:.1%}"}))
    st.markdown(
        "**How to read this.** Learning from market goals makes the model better than "
        "learning from results only, in every season since 2018/19. The bookmakers' own odds "
        "for a match are still a little better, because they also know that week's injuries "
        "and line-ups; but odds only exist for the next few days, while the model can "
        "predict every match until the end of the season. On the calibration "
        "chart, points on the dashed line mean that events given, say, a 30% chance really "
        "happened about 30% of the time.")


def page_about(matches, season):
    """How the model works, the data and the limitations."""
    st.title("About")
    st.markdown(f"""
**The model.** A Dixon-Coles (1997) model. Every club has an attack and a defence strength;
goals are Poisson distributed with

- home goals: `λ = exp(intercept + home_adv + attack[home] + defence[away])`
- away goals: `μ = exp(intercept + attack[away] + defence[home])`

and a correction `τ` for the low scores 0-0, 1-0, 0-1 and 1-1.

**Results + market.** Before every match, the home/draw/away and over/under 2.5 goals
odds tell us how many goals the betting market expected from each side. The model does
not learn from the real goals alone, but from 20% real goals + 80% market goals. A lucky
1-0 then counts less, and the market's knowledge of injuries, transfers and line-ups
flows into the ratings. Recent matches count more (a match ten weeks old has half the
weight). These settings were chosen on the seasons 2022/23 to 2024/25 only.

**The forecast.** Every remaining fixture is simulated thousands of times from the model's
score probabilities; fixtures of the coming days that already have bookmaker odds are
simulated from the market's probabilities instead. Each simulated table is ranked with the Süper Lig tie-break rules
(head-to-head first), and the percentages are simply how often something happened.

**The data.** {len(matches):,} Süper Lig matches from {matches['date'].min():%B %Y} to
{matches['date'].max():%d %B %Y}, results and bookmaker odds from
[football-data.co.uk](https://www.football-data.co.uk/turkeym.php). The 29 matches of
2022/23 that were awarded 3-0 after two clubs withdrew count for the table but not for
the model.

**Limitations.** The model learns about injuries, transfers and coaching changes only
through the odds of matches already played, so news shows up one match later than in
the market.
Point deductions are only applied if they are listed in `data/deductions.csv`. The ranges
shown reflect the luck of the remaining matches, not the uncertainty about how good each
club really is.
""")


PAGES = {
    "Season forecast": page_forecast,
    "Next matchweek": page_next,
    "Match predictor": page_match,
    "Club ratings": page_ratings,
    "Model accuracy": page_accuracy,
    "About": page_about,
}


def main():
    """Draw the sidebar and the chosen page."""
    matches = load_matches(VERSION)
    seasons = sorted(matches["season"].unique(), reverse=True)
    st.sidebar.title("Süper Lig Predictor")
    season = int(st.sidebar.selectbox("Season", seasons, format_func=data.season_label))
    st.sidebar.caption(f"Results up to {matches['date'].max():%d %B %Y}. "
                       "New results are added automatically every hour.")
    # Pages in a bar at the top, so they stay visible on a phone, where the
    # sidebar starts collapsed.
    pages = [st.Page(lambda draw=draw: draw(matches, season), title=title,
                     url_path=title.lower().replace(" ", "-"), default=number == 0)
             for number, (title, draw) in enumerate(PAGES.items())]
    st.navigation(pages, position="top").run()


main()
