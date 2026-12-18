"""Streamlit app for the Süper Lig prediction model.

Run with:  streamlit run app.py
"""

import hashlib
import html
import importlib
import logging
import threading
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import predictor
from predictor import charts, clubs, data, evaluate, market, model, simulate, table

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
    for module in (model, market, table, data, clubs, simulate, evaluate, charts):
        importlib.reload(module)
    predictor.loaded_version = code_version()

from predictor.charts import (AMBER, AQUA, BLUE, MUTED, ORANGE, SURFACE, TEXT,  # noqa: E402
                              TEXT_SOFT, VIOLET, percent)
from predictor.model import DixonColes  # noqa: E402

APP_SIMS = 5_000      # simulations for the forecast shown in the app
# The site shows seasons from 2019/20 on: from then the data holds every
# statistic and kick-off time. The model still learns from every season.
FIRST_SHOWN = 2019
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
    for path in [data.MATCHES_CSV, data.FIXTURES_CSV, data.STATS_CSV, data.COLOURS_CSV]:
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
def load_match_stats(version):
    """Load data/match_stats.csv: shots, corners, cards, half-time scores and xG."""
    return data.load_match_stats()


@st.cache_data
def load_club_colours(version):
    """{club: (primary colour, secondary colour)} from data/club_colours.csv."""
    colours = pd.read_csv(data.COLOURS_CSV, encoding="utf-8")
    return {row.club: (row.primary, row.secondary) for row in colours.itertuples()}


@st.cache_data
def club_positions(version, season, club):
    """The club's league position after each of its matches."""
    return clubs.positions_by_date(load_matches(version), season, club,
                                   table.load_deductions(season))


@st.cache_data
def club_history(version, club):
    """The club's position and record in every season the site shows."""
    history = clubs.season_history(load_matches(version), club)
    return history[history["season"] >= FIRST_SHOWN].reset_index(drop=True)


@st.cache_data(show_spinner="Fitting the model…")
def fit_model(version, as_of):
    """Fit the model on all matches before `as_of` (a date)."""
    return DixonColes().fit(load_matches(version), as_of)


@st.cache_data(show_spinner="Simulating the rest of the season…")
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


@st.cache_data(show_spinner="Following the title race through the season…")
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


@st.cache_data(show_spinner="Testing the model on every match of the season…")
def run_backtest(version, season):
    """Walk-forward backtest of one season."""
    return evaluate.walk_forward(load_matches(version), season)


def finished_seasons(matches):
    """Seasons from 2018/19 on with all n * (n - 1) matches in the data."""
    finished = []
    for s in sorted(matches["season"].unique()):
        n = len(data.season_teams(matches, s))
        if s >= 2018 and (matches["season"] == s).sum() == n * (n - 1):
            finished.append(int(s))
    return finished


def warm_up(version):
    """Compute in advance what every page shows, so the first visitor to a page
    finds it ready instead of waiting. The newest season comes first, because
    most visitors look at it; then the earlier seasons."""
    matches = load_matches(version)
    shown = sorted((int(s) for s in matches["season"].unique() if s >= FIRST_SHOWN),
                   reverse=True)
    finished = finished_seasons(matches)
    newest = shown[0]
    for club in data.season_teams(matches, newest):
        club_positions(version, newest, club)
        club_history(version, club)
    for season in shown:
        # New results make this work out of date: the next visitor starts it again.
        if data_version() != version:
            return
        last_day = matches.loc[matches["season"] == season, "date"].max().date()
        last_day += timedelta(days=1)
        run_forecast(version, season, last_day, APP_SIMS, use_odds=True)
        title_history(version, season, last_day)
        if season == newest:
            run_backtest(version, finished[-1])
    for season in reversed(finished):
        if data_version() != version:
            return
        run_backtest(version, season)


@st.cache_resource(show_spinner=False)
def start_warm_up(version):
    """Start warm_up in the background, once for each version of the data."""
    # Outside a page run Streamlit warns that the thread has no page to draw
    # on; warm_up draws nothing, so keep those warnings out of the log.
    logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context") \
        .addFilter(lambda record: record.threadName != "warm-up")
    thread = threading.Thread(target=warm_up, args=(version,), name="warm-up", daemon=True)
    thread.start()
    return thread


# Computed again on every page view, which only costs reading a few files.
VERSION = data_version()


# --- small helpers -----------------------------------------------------------
# Every select box is made with filter_mode=None: choosing is by tapping or
# scrolling only, so a phone does not open its keyboard over the list.

def dark(fig, height=420):
    """Apply the shared dark look to a plotly figure. Dragging does not zoom,
    so a finger scrolling the page on a phone does not move the chart."""
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=40, b=10),
                      colorway=[BLUE, ORANGE, AQUA, AMBER, VIOLET, TEXT_SOFT])
    return fig


def show_chart(fig, where=st, **options):
    """Draw a plotly figure without Plotly's tool bar, which covers the top of
    small charts and has nothing a reader needs."""
    where.plotly_chart(fig, config={"displayModeBar": False}, **options)


def heatmap(values, x, y, x_title, y_title, height):
    """Blue heatmap of probabilities with the percentage written in each cell."""
    text = [[f"{p:.0%}" if p >= 0.005 else "" for p in row] for row in np.round(values, 2)]
    fig = go.Figure(go.Heatmap(
        z=values, x=x, y=y, text=text, texttemplate="%{text}", showscale=False,
        textfont=dict(color=TEXT),
        colorscale=[[0, SURFACE], [0.5, "#104281"], [1, BLUE]],
        hovertemplate="%{y}, %{x}: %{z:.1%}<extra></extra>"))
    fig.update_xaxes(title=x_title, side="top", type="category")
    fig.update_yaxes(title=y_title, autorange="reversed", type="category")
    return dark(fig, height)


# --- look ------------------------------------------------------------------------
# Colours and fonts come from .streamlit/config.toml. This adds what the theme
# cannot set: the scoreboard numbers, the uppercase headings and the panels.
# (Big Shoulders draws < and > like ≤ and ≥, so config.toml leaves those two
# signs out of its unicode range and they come from Source Sans.)
STYLE = """
<style>
/* Type roles, largest to smallest. Each shrinks with the screen and stops at a
   fixed size on wide screens; the steps stay about 1.3 to 1.4 apart. */
:root {
  --type-hero: clamp(1.75rem, 0.9rem + 4.2vw, 3.25rem);         /* 28 to 52px */
  --type-number: clamp(1.375rem, 0.95rem + 2.1vw, 2.5rem);      /* 22 to 40px */
  --type-section: clamp(1.25rem, 0.95rem + 1.3vw, 1.875rem);    /* 20 to 30px */
  --type-minor-number: clamp(1.125rem, 0.9rem + 0.95vw, 1.625rem); /* 18 to 26px */
  --type-title: clamp(1.125rem, 1rem + 0.6vw, 1.5rem);          /* 18 to 24px */
}
[data-testid="stHeading"] h1, [data-testid="stHeading"] h2, [data-testid="stHeading"] h3 {
  text-transform: uppercase; letter-spacing: 0.01em; text-wrap: balance;
}
[data-testid="stHeading"] h1 { font-size: var(--type-hero); line-height: 1; }
[data-testid="stHeading"] h2 { font-size: var(--type-section); line-height: 1.05; }
[data-testid="stHeading"] h3 { font-size: var(--type-title); line-height: 1.1; }
/* The app's name in the sidebar is a label, not the page's message. */
[data-testid="stSidebar"] [data-testid="stHeading"] h1 {
  font-size: var(--type-section); line-height: 1.05;
}
/* Running text keeps a comfortable reading measure on wide screens. */
[data-testid="stMain"] [data-testid="stMarkdownContainer"] > p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li { max-width: 64ch; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
[data-testid="stCaptionContainer"] { text-wrap: pretty; }
/* Formulas line up with the text instead of floating in the middle. */
[data-testid="stMain"] .stMarkdown:has(.katex-display) > div { margin-left: 0; align-self: flex-start; }
[data-testid="stMetricLabel"] p {
  color: #f47faa; text-transform: uppercase; letter-spacing: 0.08em;
  font-size: 0.8rem; font-weight: 600;
}
[data-testid="stMetricValue"] {
  font-family: "Big Shoulders Display", sans-serif; font-weight: 800;
  font-size: var(--type-number); line-height: 1; font-variant-numeric: tabular-nums;
}

/* Page menu. The header gets its own surface; the open page is chalk with a
   flare underline, the others chalk-soft (10:1 on the header), never faded. */
header[data-testid="stHeader"] { background: #1b151c; border-bottom: 1px solid #3b313d; }
[data-testid="stTopNavLink"] {
  min-height: 40px; padding: 0 0.75rem; border-radius: 0; background: transparent;
}
[data-testid="stTopNavLink"], [data-testid="stTopNavLink"] * { color: #c1bbc3; }
[data-testid="stTopNavLink"]:hover { background: rgba(240, 239, 236, 0.06); }
[data-testid="stTopNavLink"]:hover * { color: #f0efec; }
[data-testid="stTopNavLink"][aria-current="page"] {
  background: transparent; box-shadow: inset 0 -3px 0 #d3317b;
}
[data-testid="stTopNavLink"][aria-current="page"],
[data-testid="stTopNavLink"][aria-current="page"] * { color: #f0efec; font-weight: 600; }
[data-testid="stTopNavLink"]:focus-visible, [data-testid="stSidebarNavLink"]:focus-visible,
[data-testid="stExpandSidebarButton"]:focus-visible {
  outline: 2px solid #f47faa; outline-offset: 2px;
}
/* On a phone the menu folds into the sidebar: big enough to tap, and the
   open page is filled with the flare. */
[data-testid="stSidebarNavLink"] { min-height: 44px; border: 1px solid transparent; }
[data-testid="stSidebarNavLink"], [data-testid="stSidebarNavLink"] * {
  color: #c1bbc3; font-size: 1rem;
}
[data-testid="stSidebarNavLink"][aria-current="page"] {
  background: rgba(211, 49, 123, 0.2); border-color: rgba(211, 49, 123, 0.6);
}
[data-testid="stSidebarNavLink"][aria-current="page"],
[data-testid="stSidebarNavLink"][aria-current="page"] * { color: #f0efec; font-weight: 600; }
[data-testid="stExpandSidebarButton"] { min-width: 44px; min-height: 44px; }

.panel {
  border: 1px solid #3b313d; border-radius: 14px;
  padding: clamp(1.25rem, 3vw, 2rem) clamp(1.25rem, 3vw, 2rem) clamp(1rem, 2.5vw, 1.5rem);
  background: linear-gradient(180deg, #231b25, #1b151c); color: #f0efec;
}
.panel.lit {
  background: radial-gradient(120% 90% at 50% -30%, rgba(211, 49, 123, 0.22),
              rgba(211, 49, 123, 0) 60%), linear-gradient(180deg, #231b25, #1b151c);
}
.panel h1, .panel .panel-title {
  font-family: "Big Shoulders Display", sans-serif; font-weight: 800; color: #f0efec;
  text-transform: uppercase; text-wrap: balance; letter-spacing: 0.005em;
  margin: 0 0 0.75rem; padding: 0;
}
.panel h1 { font-size: var(--type-hero); line-height: 1; }
.panel .panel-title { font-size: var(--type-section); line-height: 1.05; }
.panel p { color: #c1bbc3; font-size: 1rem; line-height: 1.6; margin: 0 0 1.25rem;
           max-width: 64ch; text-wrap: pretty; }
.panel p:last-child { margin-bottom: 0; }
.panel strong, .panel em { color: #f0efec; }
.board { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
         gap: 1.25rem 2.5rem; }
.board h2 {
  font-family: "Big Shoulders Display", sans-serif; font-weight: 700; font-size: 1.125rem;
  letter-spacing: 0.12em; text-transform: uppercase; color: #f47faa;
  margin: 0; padding: 0 0 0.4rem; border-bottom: 1px solid #3b313d;
}
.board ol { list-style: none; margin: 0; padding: 0; }
.board li { display: flex; justify-content: space-between; align-items: baseline;
            gap: 1rem; padding: 0.45rem 0; border-bottom: 1px solid #2e2630; }
.board .club { font-weight: 600; }
.board .chance { font-family: "Big Shoulders Display", sans-serif; font-weight: 800;
                 font-size: var(--type-minor-number); line-height: 1;
                 font-variant-numeric: tabular-nums; }
.board li.lead .chance { font-size: var(--type-number); }
/* Fixture list. Market and Model labels carry their fixed colours. */
.fixtures { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.875rem;
            border: 1px solid #3b313d; border-radius: 8px; overflow: hidden;
            font-variant-numeric: tabular-nums; color: #f0efec; }
.fixtures th { background: #1b151c; color: #c1bbc3; font-weight: 400; text-align: left;
               padding: 0.55rem 0.75rem; border-bottom: 1px solid #3b313d; }
.fixtures th.market { color: #d95926; }
.fixtures th.model { color: #3987e5; }
.fixtures td { padding: 0.55rem 0.75rem; border-bottom: 1px solid #2e2630; white-space: nowrap; }
.fixtures tbody tr:last-child td { border-bottom: 0; }
.fixtures td.match { font-weight: 600; white-space: normal; }
.fixtures td.date { color: #c1bbc3; }
.fixtures td.likely { font-weight: 600; }
@media (max-width: 640px) {
  .fixtures thead { position: absolute; width: 1px; height: 1px; overflow: hidden;
                    clip: rect(0 0 0 0); }
  .fixtures tr { display: grid; grid-template-columns: 1fr 1fr; column-gap: 0.75rem;
                 padding: 0.75rem; border-bottom: 1px solid #2e2630; }
  .fixtures tbody tr:last-child { border-bottom: 0; }
  .fixtures td { display: block; padding: 0; border: 0; }
  .fixtures td.match { grid-column: 1 / -1; grid-row: 1; }
  .fixtures td.date { grid-column: 1 / -1; grid-row: 2; }
  .fixtures td.likely { grid-column: 1 / -1; grid-row: 3; margin-bottom: 0.6rem; }
  .fixtures td.date { font-size: 0.8125rem; margin: 0.1rem 0 0.5rem; }
  .fixtures td.likely::before, .fixtures td.market::before, .fixtures td.model::before {
    content: attr(data-label); display: block; font-size: 0.75rem; font-weight: 600;
    letter-spacing: 0.06em; text-transform: uppercase; margin-bottom: 0.15rem;
  }
  .fixtures td.likely::before { color: #f47faa; }
  .fixtures td.market::before { color: #d95926; }
  .fixtures td.model::before { color: #3987e5; }
}
/* Form: the last five results, oldest first. */
.panel .form-title {
  font-family: "Big Shoulders Display", sans-serif; font-weight: 700; font-size: 1.125rem;
  letter-spacing: 0.12em; text-transform: uppercase; color: #f47faa;
  margin: 1.5rem 0 0.6rem; padding: 0;
}
.panel ol.form { list-style: none; margin: 0; padding: 0; display: grid;
        grid-template-columns: repeat(auto-fit, minmax(112px, 1fr)); gap: 0.5rem; }
.panel ol.form li { margin: 0; border: 1px solid #3b313d; border-radius: 8px;
                   padding: 0.5rem 0.6rem;
           background: rgba(18, 13, 19, 0.45); display: grid; gap: 0.1rem; }
.form .letter { font-family: "Big Shoulders Display", sans-serif; font-weight: 800;
                font-size: 1.25rem; line-height: 1; }
.form .W .letter { color: #5fc8a0; }
.form .D .letter { color: #c1bbc3; }
.form .L .letter { color: #e0707f; }
.form .score { font-weight: 600; font-variant-numeric: tabular-nums; }
.form .against { color: #c1bbc3; font-size: 0.8125rem; line-height: 1.3; }
@media (max-width: 640px) {
  .panel ol.form { grid-template-columns: 1fr; gap: 0; }
  .panel ol.form li { display: flex; align-items: baseline; gap: 0.75rem; border: 0;
                      border-bottom: 1px solid #2e2630; border-radius: 0;
                      background: transparent; padding: 0.4rem 0; }
  .form .letter { width: 1.1rem; }
  .form .score { min-width: 2.5rem; }
  .form .against { font-size: 0.875rem; }
}
/* The list of clubs: big, clear buttons, easy to tap. */
[data-testid="stMain"] [data-testid="stButtonGroup"] button {
  min-height: 44px; padding: 0 1.1rem; font-weight: 600;
  background: #231b25; border-color: #3b313d;
}
[data-testid="stMain"] [data-testid="stButtonGroup"] button:hover {
  border-color: #d3317b; color: #f0efec;
}
</style>
"""


def menu_button_style(title):
    """CSS that writes the open page's name beside the phone's menu button."""
    name = title.replace("\\", "").replace('"', "")
    return ("@media (max-width: 767px) {"
            '[data-testid="stExpandSidebarButton"] { width: auto; gap: 0.5rem;'
            " padding: 0 0.75rem 0 0.5rem; border: 1px solid #3b313d; }"
            f'[data-testid="stExpandSidebarButton"]::after {{ content: "{name}";'
            " color: #f0efec; font-family: 'Big Shoulders Display', sans-serif;"
            " font-weight: 700; font-size: 1.125rem; letter-spacing: 0.06em;"
            " text-transform: uppercase; white-space: nowrap; }}")


def fixture_table(rows):
    """Fixtures with the most likely result and the market and model chances: a
    table on wide screens, and on a phone one short block per match, so nothing
    runs off the side."""
    body = "".join(
        f'<tr><td class="date">{html.escape(date)}</td>'
        f'<td class="match">{html.escape(match)}</td>'
        f'<td class="likely" data-label="Most likely">{html.escape(likely)}</td>'
        f'<td class="market" data-label="Market">{html.escape(market)}</td>'
        f'<td class="model" data-label="Model">{html.escape(model)}</td></tr>'
        for date, match, likely, market, model in rows)
    return ('<table class="fixtures"><thead><tr><th>Date</th><th>Match</th>'
            '<th>Most likely</th><th class="market">Market</th><th class="model">Model</th>'
            f"</tr></thead><tbody>{body}</tbody></table>")


def day_span(first, last):
    """'19–21 December' for the days a set of fixtures is played on."""
    if first == last:
        return f"{first:%A} {first.day} {first:%B}"
    if (first.year, first.month) == (last.year, last.month):
        return f"{first.day}–{last.day} {last:%B}"
    return f"{first.day} {first:%B} – {last.day} {last:%B}"


def panel(title, text, lit=False):
    """A raised panel with a display-type title and a short explanation."""
    st.html(f'<section class="panel{" lit" if lit else ""}">'
            f'<div class="panel-title" role="heading" aria-level="2">{html.escape(title)}</div>'
            f"<p>{html.escape(text)}</p></section>")


def board_column(label, rows, lead=0):
    """One column of the scoreboard: a label and rows of a name and a chance.
    The row at index `lead` is drawn larger."""
    items = "".join(f'<li{" class=\"lead\"" if number == lead else ""}>'
                    f'<span class="club">{html.escape(name)}</span>'
                    f'<span class="chance">{html.escape(value)}</span></li>'
                    for number, (name, value) in enumerate(rows))
    return f"<div><h2>{html.escape(label)}</h2><ol>{items}</ol></div>"


# --- pages -------------------------------------------------------------------

# Lines in the title race: the reader's club in chalk, the others in colours that
# never mean the model (blue) or the market (orange).
RACE_COLOURS = [AMBER, VIOLET, TEXT_SOFT, AQUA, MUTED]
PROBABILITIES = ["Title", "Top 4", "Relegation"]


def headline(summary, finished):
    """Return the page's main message and the scoreboard's two columns."""
    by_title = summary.sort_values("champion", ascending=False)
    by_drop = summary.sort_values("relegation", ascending=False)
    leader = by_title.iloc[0]
    if finished:
        down = [(team, "Down") for team in by_drop["team"][:RELEGATION]]
        return (f"{leader.team} are champions", [(leader.team, "Champions")], down)
    if leader.champion > 0.99:
        message = f"{leader.team} are all but champions"
    elif leader.champion >= 0.5:
        message = f"{leader.team} are title favourites"
    else:
        message = "The title race is open"
    contenders = by_title[by_title["champion"] >= 0.01][:3]
    danger = by_drop[by_drop["relegation"] >= 0.01][:RELEGATION]
    return (message,
            [(row.team, percent(row.champion)) for row in contenders.itertuples()],
            [(row.team, percent(row.relegation)) for row in danger.itertuples()])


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

    position_chart(position_probs, club)


def reachable_places(chances, fewest=6):
    """First and last final position with a chance of 0.5% or more, widened to at
    least `fewest` places so a near-certain finish still shows its neighbours."""
    possible = [place for place, p in chances.items() if p >= 0.005]
    first, last = min(possible), max(possible)
    while last - first < fewest - 1 and (first > 1 or last < len(chances)):
        first, last = max(1, first - 1), min(len(chances), last + 1)
    return first, last


def position_chart(position_probs, club):
    """Bar chart of the chance of each final position the club can still reach,
    relegation places shaded. Leaving out the places it cannot reach keeps the
    bars wide enough for their labels on a phone."""
    chances = position_probs.loc[club]
    n = len(chances)
    first, last = reachable_places(chances)
    shown = chances.loc[first:last]
    fig = go.Figure(go.Bar(
        x=list(shown.index), y=shown.to_numpy(), marker_color=BLUE,
        text=[percent(p) if p >= 0.01 else "" for p in shown], textposition="outside",
        textfont=dict(size=11), cliponaxis=False,
        hovertemplate="Position %{x}: %{y:.1%}<extra></extra>"))
    if last > n - RELEGATION:
        fig.add_vrect(x0=n - RELEGATION + 0.5, x1=n + 0.5, fillcolor=TEXT, opacity=0.06,
                      line_width=0)
    fig.update_xaxes(title=f"Final position (the bottom {RELEGATION} are relegated)",
                     dtick=1, range=[first - 0.5, last + 0.5], fixedrange=True)
    fig.update_yaxes(visible=False, range=[0, chances.max() * 1.25], fixedrange=True)
    fig.update_layout(uniformtext=dict(mode="show", minsize=11),
                      margin=dict(l=10, r=10, t=24, b=10))
    show_chart(dark(fig, 240))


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
        message, contenders, danger = headline(summary, finished=played == total)
        basis = f"Süper Lig {data.season_label(season)}. "
        if played:
            basis += f"Results up to {known['date'].max():%d %B %Y}: "
        basis += f"{played} of {total} matches played"
        if played < total:
            basis += f", the other {total - played} simulated {APP_SIMS:,} times"
            if today:
                basis += " (matches with bookmaker odds use the market's chances)"
        columns = board_column("Title", contenders)
        if danger:
            columns += board_column("Relegation", danger)
        st.html(f'<section class="panel lit"><h1>{html.escape(message)}</h1>'
                f'<p>{html.escape(basis)}.</p><div class="board">{columns}</div></section>')

        if not today:
            panel(f"As it stood on {as_of:%d %B %Y}",
                  "This forecast only uses matches played before that date.")
            st.button("Back to today", on_click=lambda: st.session_state.update({key: last_day}))

        st.header("Your club")
        teams = sorted(summary["team"], key=data.turkish_order)
        # The address loses the club on another page: then use the copy.
        saved = st.query_params.get("club") or st.session_state.get("saved_your_club")
        club = club_select("Your club", teams, saved if saved in teams else None,
                           "your_club", placeholder="Choose a club",
                           label_visibility="collapsed")
        if club:
            st.query_params["club"] = club
            club_panel(summary, position_probs, club)
            # The Clubs page only has the clubs of the current season.
            if club in data.season_teams(matches, int(matches["season"].max())):
                st.page_link(PAGE_LINKS["Clubs"], label=f"Everything about {club}",
                             icon=":material/arrow_forward:", query_params={"club": club})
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
        show_chart(dark(fig))
        st.caption(f"One forecast every two weeks, {HISTORY_SIMS:,} simulations each. "
                   "Each point uses only matches played before its date.")

        with st.expander("Every club's chance of every final position"):
            show_chart(heatmap(position_probs.to_numpy(), list(position_probs.columns),
                                    list(position_probs.index), "Final position", "", 620))


def page_next(matches, season):
    """Upcoming fixtures: what the betting market and the model expect."""
    fixtures = load_fixtures(VERSION)
    if fixtures.empty:
        st.title("Next matchweek")
        panel("No fixtures listed yet",
              "The fixtures and their odds come from football-data.co.uk, which "
              "publishes the weekend's matches on Friday afternoon (by 20:00 Turkish "
              "time) and midweek matches on Tuesday (by 16:00). They appear here a "
              "few hours later, without anyone having to do anything.")
        return
    model = fit_model(VERSION, matches["date"].max().date() + timedelta(days=1))
    comparison = market.compare_fixtures(model, fixtures)
    awaiting = data.awaiting_result(comparison)
    upcoming, played = comparison[~awaiting], comparison[awaiting]

    def chances(row, who):
        values = [getattr(row, f"{who}_{s}") for s in ("h", "d", "a")]
        if any(pd.isna(v) for v in values):
            return "No odds yet"
        return " / ".join(percent(v) for v in values)

    def likely(row):
        # The market is the better forecast, so use it where there are odds.
        who = "model" if pd.isna(row.market_h) else "market"
        outcomes = [(f"{row.home} win", getattr(row, f"{who}_h")),
                    ("Draw", getattr(row, f"{who}_d")),
                    (f"{row.away} win", getattr(row, f"{who}_a"))]
        name, chance = max(outcomes, key=lambda outcome: outcome[1])
        return f"{name} · {percent(chance)}"

    def overview(rows):
        return fixture_table([(f"{row.date:%a %d %b}", f"{row.home} – {row.away}",
                               likely(row), chances(row, "market"), chances(row, "model"))
                              for row in rows.itertuples()])

    if upcoming.empty:
        st.title("Next matchweek")
        panel("All listed fixtures are played",
              "football-data.co.uk publishes the next matchweek on Friday afternoon "
              "(by 20:00 Turkish time), or on Tuesday for a midweek round.")
    else:
        count = len(upcoming)
        days = day_span(upcoming["date"].min(), upcoming["date"].max())
        message = f"{count} match{'es' if count > 1 else ''}, {days}"
        st.html(
            f'<section class="panel lit"><h1>{html.escape(message)}</h1><p>The '
            "<strong>betting market</strong> knows this week's injuries and line-ups, so "
            "where there are odds it is the better forecast: it beat the model in every "
            "season tested (see <em>Model accuracy</em>). The <strong>model</strong> shows "
            "what the ratings alone would say.</p></section>")
        st.html(overview(upcoming))
        st.caption("Chances are home win / draw / away win. Most likely uses the market's "
                   "chances where there are odds, the model's otherwise. A big gap between "
                   "the two usually means the market knows something recent that the "
                   "ratings have not caught up with yet.")

        st.header("Match by match")
        # Two cards per row, so on a phone, where columns stack, they stay in date order.
        for number, row in enumerate(upcoming.itertuples()):
            if number % 2 == 0:
                columns = st.columns(2)
            box = columns[number % 2].container(border=True)
            box.subheader(f"{row.home} – {row.away}", anchor=False)
            box.caption(f"{row.date:%A} {row.date.day} {row.date:%B}")
            labels = [f"{row.home} win", "Draw", f"{row.away} win"]
            fig = go.Figure()
            for who, name, colour in (("market", "Market", ORANGE), ("model", "Model", BLUE)):
                values = [getattr(row, f"{who}_{s}") for s in ("h", "d", "a")]
                if any(pd.isna(v) for v in values):
                    continue
                fig.add_bar(y=labels, x=values, name=name, orientation="h",
                            marker_color=colour, text=[percent(v) for v in values],
                            textposition="outside")
            fig.update_xaxes(tickformat=".0%", range=[0, 1], showticklabels=False)
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.2, x=0))
            show_chart(dark(fig, 230), box, key=f"next_{number}")
            goals = f"model {row.model_xg_h:.2f} – {row.model_xg_a:.2f}"
            if not pd.isna(row.market_xg_h):
                goals = f"market {row.market_xg_h:.2f} – {row.market_xg_a:.2f}, " + goals
            box.caption(f"Expected goals: {goals}")

    if not played.empty:
        st.header("Played, result not in yet")
        st.caption("These matches have been played, but our data source "
                   "(football-data.co.uk) adds results in batches, usually after the whole "
                   "round. They are added automatically the morning after it publishes them; "
                   "until then the season forecast still simulates them. The chances below "
                   "are what the market and the model expected before kick-off.")
        st.html(overview(played))


def match_message(home, away, probs):
    """The match predictor's main message, from the home/draw/away chances."""
    names = [home, None, away]
    best = int(np.argmax(probs))
    if best == 1:
        return "A draw is the likeliest result"
    if probs[best] >= 0.6:
        return f"{names[best]} are clear favourites"
    if probs[best] >= 0.45:
        return f"{names[best]} are favourites"
    return "Too close to call"


def keep_choice(key, options, default):
    """Set the box `key` to the club picked in it before, if it is one of
    `options`, or else to `default`. Streamlit forgets a box's choice when its
    list of clubs changes or the box is not drawn; the copy under "saved_"
    survives both."""
    saved = "saved_" + key
    if key in st.session_state:
        st.session_state[saved] = st.session_state[key]
    choice = st.session_state.get(saved)
    st.session_state[key] = choice if choice in options else default


def page_match(matches, season):
    """Pick two clubs and see the prediction."""
    teams = data.season_teams(matches, season)
    keep_choice("home_club", teams, "Galatasaray" if "Galatasaray" in teams else teams[0])
    left, right = st.columns(2)
    home = left.selectbox("Home club", teams, key="home_club", filter_mode=None)
    away_options = [team for team in teams if team != home]
    keep_choice("away_club", away_options, away_options[0])
    away = right.selectbox("Away club", away_options, key="away_club", filter_mode=None)

    last = matches["date"].max().date()
    model = fit_model(VERSION, last + timedelta(days=1))
    lam, mu = model.expected_goals(home, away)
    probs = model.outcome_probs(home, away)
    matrix = model.score_matrix(home, away)

    result = [(f"{home} win", percent(probs[0])), ("Draw", percent(probs[1])),
              (f"{away} win", percent(probs[2]))]
    top = np.argsort(matrix, axis=None)[::-1][:3]
    scores = [(f"{home} {i}–{j} {away}", percent(matrix[i, j]))
              for i, j in zip(*np.unravel_index(top, matrix.shape))]
    basis = (f"The model's view, from results up to {last:%d %B %Y}, with {home} at home. "
             f"Expected goals: {home} {lam:.2f}, {away} {mu:.2f}. Bookmaker odds are not "
             "used here; for the coming matchweek, Next matchweek shows them too.")
    columns = (board_column("Result", result, lead=int(np.argmax(probs)))
               + board_column("Likeliest scores", scores))
    st.html(f'<section class="panel lit"><h1>{html.escape(match_message(home, away, probs))}'
            f'</h1><p>{html.escape(basis)}</p><div class="board">{columns}</div></section>')

    st.header("Every score")
    shown = matrix[:6, :6]
    show_chart(heatmap(shown.T[::-1], list(range(6)), list(range(5, -1, -1)),
                            f"{home} goals", f"{away} goals", 420))
    st.caption("The chance of each exact score up to 5 goals a side; empty cells are under "
               "0.5%. The chances come from the expected goals above, with the Dixon-Coles "
               "correction for low scores.")


def label_positions(names, x, y, x_range, y_range, width=320, height=440):
    """Place each club's name above, below, right or left of its dot, whichever
    does not cover a name already placed. Sizes are estimated for a phone-wide
    chart (the tightest case), in pixels."""
    def to_px(value, low, high, size):
        return (value - low) / (high - low) * size

    placed, positions = [], []
    for name, vx, vy in zip(names, x, y):
        px, py = to_px(vx, *x_range, width), to_px(vy, *y_range, height)
        w, h = 6 * len(name) + 4, 13
        boxes = {"top center": (px - w / 2, py - 8 - h), "bottom center": (px - w / 2, py + 8),
                 "middle right": (px + 8, py - h / 2), "middle left": (px - 8 - w, py - h / 2)}
        for position, (left, top) in boxes.items():
            if all(left + w <= a or a + b <= left or top + h <= c or c + d <= top
                   for a, c, b, d in placed):
                break
        else:
            position, (left, top) = "top center", boxes["top center"]
        placed.append((left, top, w, h))
        positions.append(position)
    return positions


def page_ratings(matches, season):
    """How many goals each club scores and concedes against an average club."""
    last = matches["date"].max().date()
    model = fit_model(VERSION, last + timedelta(days=1))
    ratings = model.ratings()
    ratings = ratings[ratings["team"].isin(data.season_teams(matches, season))]
    ratings = ratings.reset_index(drop=True)
    # The model's ratings are on a log scale; written as "% more goals than an
    # average club" they say the same thing in a fan's terms.
    scored = np.exp(ratings["attack"]) - 1
    conceded = np.exp(ratings["defence"]) - 1
    ratio = np.exp(ratings["rating"])

    def signed(value):
        return f"{value:+.0%}".replace("-", "−")

    top = ratings.iloc[0]
    def more(value, up, down):
        return f"{abs(value):.0%} {up if value >= 0 else down}"

    basis = (f"Ratings after results up to {last:%d %B %Y}. Against an average club, "
             f"{top.team} score {more(scored[0], 'more', 'fewer')} goals and concede "
             f"{more(conceded[0], 'more', 'fewer')}.")
    attack = scored.sort_values(ascending=False).index[:3]
    defence = conceded.sort_values().index[:3]
    columns = (board_column("Best attack", [(ratings["team"][i], signed(scored[i]))
                                            for i in attack])
               + board_column("Best defence", [(ratings["team"][i], signed(conceded[i]))
                                               for i in defence]))
    st.html(f'<section class="panel lit"><h1>{html.escape(top.team)} top the ratings</h1>'
            f'<p>{html.escape(basis)}</p><div class="board">{columns}</div></section>')

    st.header("Attack and defence")
    pad_x = (scored.max() - scored.min()) * 0.12
    pad_y = (conceded.max() - conceded.min()) * 0.08
    x_range = [scored.min() - pad_x, scored.max() + pad_x]
    y_range = [conceded.min() - pad_y, conceded.max() + pad_y]  # fewer conceded is up
    fig = go.Figure(go.Scatter(
        x=scored, y=conceded, text=ratings["team"], mode="markers+text",
        textposition=label_positions(ratings["team"], scored, conceded, x_range, y_range),
        textfont=dict(size=11), cliponaxis=False, marker=dict(size=11, color=BLUE),
        hovertemplate="%{text}<br>scores %{x:+.0%}<br>concedes %{y:+.0%}<extra></extra>"))
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    fig.add_hline(y=0, line_color=MUTED, line_width=1)
    fig.update_xaxes(title="Goals scored vs an average club", tickformat="+.0%",
                     range=x_range)
    fig.update_yaxes(title="Goals conceded (fewer is up)", tickformat="+.0%",
                     range=y_range[::-1])
    show_chart(dark(fig, 560))
    st.caption("0 is an average club; the best clubs are in the top-right corner.")

    st.header("Every club")
    table = pd.DataFrame({"Club": ratings["team"], "Scores": scored, "Concedes": conceded,
                          "Goal ratio": ratio})
    st.dataframe(
        table.style.format({"Scores": signed, "Concedes": signed, "Goal ratio": "{:.2f}"}),
        hide_index=True, height=35 * (len(table) + 1) + 3,
        column_config={"Club": st.column_config.Column(width=120),
                       "Scores": st.column_config.Column(width=72),
                       "Concedes": st.column_config.Column(width=72),
                       "Goal ratio": st.column_config.Column(width=72)})
    st.caption("Against an average club on neutral ground: goals scored and conceded "
               "compared with an average club, and goals scored per goal conceded (1.00 is "
               f"average). Home clubs score {np.exp(model.home_adv):.2f} times as many goals "
               f"as away from home. Low-score correction (rho): {model.rho:.3f}.")


def accuracy_message(order):
    """The model accuracy page's main message, from the forecasters ranked best first."""
    ours, book = "Our model", "Bookmakers"
    if order[0] == ours:
        return "Our model beat the bookmakers"
    if order[0] == book and order[1] == ours:
        return "Second only to the bookmakers"
    return f"{order[0]} scored best"


def page_accuracy(matches, season):
    """Backtest results and calibration."""
    finished = finished_seasons(matches)
    chosen = st.selectbox("Season tested", finished[::-1], format_func=data.season_label,
                          filter_mode=None)
    predictions = run_backtest(VERSION, chosen)
    # "Results + market" is the model this app uses: call it that.
    names = {"Results + market": "Our model"}
    scores = evaluate.score_table(predictions)
    scores["forecaster"] = scores["forecaster"].replace(names)
    by_rps = scores.sort_values("rps")
    by_accuracy = scores.sort_values("accuracy", ascending=False)

    basis = (f"All {len(predictions)} matches of {data.season_label(chosen)}, each predicted "
             "with only the matches played before it. Our model learns from results and "
             "from the goals the betting market expected. The score rewards chances that "
             "are close to what happened: lower is better.")
    columns = (board_column("Score (lower is better)",
                            [(row.forecaster, f"{row.rps:.3f}") for row in by_rps.itertuples()])
               + board_column("Right result picked",
                              [(row.forecaster, f"{row.accuracy:.0%}")
                               for row in by_accuracy.itertuples()]))
    message = accuracy_message(list(by_rps["forecaster"]))
    st.html(f'<section class="panel lit"><h1>{html.escape(message)}</h1>'
            f'<p>{html.escape(basis)}</p><div class="board">{columns}</div></section>')
    st.caption("The score is the ranked probability score (RPS). Baseline: the league's "
               "usual home/draw/away frequencies. Bookmakers: the odds of the match itself, "
               "which only exist a few days ahead.")

    st.header("Calibration")
    colours = {"Baseline": MUTED, "Results only": AQUA, "Our model": BLUE,
               "Bookmakers": ORANGE}
    curve = go.Figure()
    curve.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect",
                      line=dict(color=MUTED, dash="dash", width=1))
    for key in ("results", "model", "book"):
        bins = evaluate.calibration(predictions, key)
        bins = bins[bins["count"] >= 10]
        name = names.get(evaluate.FORECASTERS[key], evaluate.FORECASTERS[key])
        curve.add_scatter(x=bins["predicted"], y=bins["observed"], name=name,
                          mode="lines+markers", line=dict(color=colours[name]))
    curve.update_layout(legend=dict(x=0.02, y=0.98))
    curve.update_xaxes(title="Predicted chance", tickformat=".0%", range=[0, 1])
    curve.update_yaxes(title="How often it happened", tickformat=".0%", range=[0, 1])
    show_chart(dark(curve))
    st.caption("Points on the dashed line mean that results given, say, a 30% chance really "
               "happened about 30% of the time.")

    st.header("All scores")
    shown = scores.rename(columns={"forecaster": "Forecaster", "rps": "RPS",
                                   "log_loss": "Log loss", "brier": "Brier",
                                   "accuracy": "Accuracy"})
    st.dataframe(shown.style.format({"RPS": "{:.4f}", "Log loss": "{:.4f}",
                                     "Brier": "{:.4f}", "Accuracy": "{:.1%}"}),
                 hide_index=True)
    st.caption("For every score but accuracy, lower is better.")
    st.markdown(
        "**How to read this.** Learning from market goals makes the model better than "
        "learning from results only, in every season since 2018/19. The bookmakers' own odds "
        "for a match are still a little better, because they also know that week's injuries "
        "and line-ups; but odds only exist for the next few days, while the model can "
        "predict every match until the end of the season.")

    # Next matchweek shows the bookmakers' chances where there are odds: say why
    # it does not average them with the model.
    book = scores.set_index("forecaster").loc["Bookmakers", "rps"]
    average = evaluate.average_rps(predictions, "model", "book")
    verdict = ("the average did slightly better" if average < book
               else "the bookmakers alone did better")
    st.markdown(
        "**Why not average the two?** We tried it. In "
        f"{data.season_label(chosen)} an average of our model and the bookmakers scores "
        f"{average:.4f}, against {book:.4f} for the bookmakers alone: {verdict}. Over all "
        "seasons tested the bookmakers alone came out ahead, because the model adds little "
        "that they do not already know. So *Most likely* on Next matchweek uses their chances "
        "wherever there are odds.")


def page_about(matches, season):
    """How the model works, the data and the limitations."""
    st.html('<section class="panel lit"><h1>Built on results and the market</h1><p>Every '
            "club gets an attack and a defence rating, learned from its results and from "
            "the goals the betting market expected before each match. The ratings predict "
            "any match, and thousands of simulated seasons turn them into title, top 4 and "
            "relegation chances.</p></section>")

    st.header("The model")
    st.markdown("A Dixon-Coles (1997) model. Every club has an attack strength *a* and a "
                "defence strength *d*; goals are Poisson distributed, with home goals λ and "
                "away goals μ:")
    st.latex(r"\lambda = e^{\,c \,+\, h \,+\, a_\text{home} \,+\, d_\text{away}}")
    st.latex(r"\mu = e^{\,c \,+\, a_\text{away} \,+\, d_\text{home}}")
    st.markdown("Here *c* is the intercept and *h* the home advantage. A correction τ "
                "adjusts the low scores 0-0, 1-0, 0-1 and 1-1.")

    st.header("Learning from the market")
    st.markdown(
        "Before every match, the home/draw/away and over/under 2.5 goals odds tell us how "
        "many goals the betting market expected from each side. The model does not learn "
        "from the real goals alone, but from 20% real goals + 80% market goals. A lucky 1-0 "
        "then counts less, and the market's knowledge of injuries, transfers and line-ups "
        "flows into the ratings. Recent matches count more (a match ten weeks old has half "
        "the weight). These settings were chosen on the seasons 2022/23 to 2024/25 only.")

    st.header("The season forecast")
    st.markdown(
        "Every remaining fixture is simulated thousands of times from the model's score "
        "probabilities; fixtures of the coming days that already have bookmaker odds are "
        "simulated from the market's probabilities instead. Each simulated table is ranked "
        "with the Süper Lig tie-break rules (head-to-head first), and the percentages are "
        "simply how often something happened.")

    st.header("The data")
    st.markdown(
        f"{len(matches):,} Süper Lig matches from {matches['date'].min():%B %Y} to "
        f"{matches['date'].max():%d %B %Y}, results and bookmaker odds from "
        "[football-data.co.uk](https://www.football-data.co.uk/turkeym.php). The 29 matches "
        "of 2022/23 that were awarded 3-0 after two clubs withdrew count for the table but "
        "not for the model.")

    st.header("Limitations")
    st.markdown(
        "- The model learns about injuries, transfers and coaching changes only through the "
        "odds of matches already played, so news shows up one match later than in the "
        "market.\n"
        "- Point deductions are only applied if they are listed in `data/deductions.csv`.\n"
        "- The ranges shown reflect the luck of the remaining matches, not the uncertainty "
        "about how good each club really is.")


# --- club page -----------------------------------------------------------------

RESULT_WORDS = {"W": "Win", "D": "Draw", "L": "Defeat"}


def ordinal(number):
    """1 -> '1st', 2 -> '2nd', 11 -> '11th'."""
    if 10 <= number % 100 <= 20:
        return f"{number}th"
    return f"{number}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(number % 10, 'th') }"


def count(number, word, plural=None):
    """3, 'win' -> '3 wins'; 1, 'win' -> '1 win'."""
    return f"{number} {word if number == 1 else plural or word + 's'}"


def form_strip(rows):
    """The last five results as small labelled blocks, oldest first."""
    items = "".join(
        f'<li class="{row.result}" title="{html.escape(RESULT_WORDS[row.result])}">'
        f'<span class="letter">{row.result}</span>'
        f'<span class="score">{row.scored}–{row.conceded}</span>'
        f'<span class="against">{"v" if row.venue == "Home" else "at"} '
        f'{html.escape(row.opponent)}</span></li>'
        for row in rows.tail(5).itertuples())
    return f'<ol class="form">{items}</ol>'


def club_fixtures(matches, club):
    """Upcoming listed fixtures of the club and their table with the market's and the
    model's chances, or None if none are listed."""
    fixtures = load_fixtures(VERSION)
    fixtures = fixtures[(fixtures["home"] == club) | (fixtures["away"] == club)]
    if fixtures.empty:
        return None
    model = fit_model(VERSION, matches["date"].max().date() + timedelta(days=1))
    comparison = market.compare_fixtures(model, fixtures)
    comparison = comparison[~data.awaiting_result(comparison)]
    if comparison.empty:
        return None

    def chances(row, who):
        values = [getattr(row, f"{who}_{s}") for s in ("h", "d", "a")]
        if any(pd.isna(v) for v in values):
            return "No odds yet"
        return " / ".join(percent(v) for v in values)

    def likely(row):
        who = "model" if pd.isna(row.market_h) else "market"
        outcomes = [(f"{row.home} win", getattr(row, f"{who}_h")),
                    ("Draw", getattr(row, f"{who}_d")),
                    (f"{row.away} win", getattr(row, f"{who}_a"))]
        name, chance = max(outcomes, key=lambda outcome: outcome[1])
        return f"{name} · {percent(chance)}"

    return comparison, fixture_table([(f"{row.date:%a %d %b}", f"{row.home} – {row.away}",
                                       likely(row), chances(row, "market"),
                                       chances(row, "model"))
                                      for row in comparison.itertuples()])


def luminance(colour):
    """Relative luminance of a '#rrggbb' colour (0 is black, 1 is white), as in WCAG."""
    channels = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(first, second):
    """WCAG contrast ratio of two colours, from 1 to 21."""
    light, dark_ = sorted([luminance(first), luminance(second)], reverse=True)
    return (light + 0.05) / (dark_ + 0.05)


def rgb(colour):
    """'#d71920' -> '215, 25, 32', for use in rgba()."""
    return ", ".join(str(int(colour[i:i + 2], 16)) for i in (1, 3, 5))


def mix(base, colour, share):
    """The colour you see when `colour` lies over `base` with the given opacity."""
    return "#" + "".join(
        f"{round(int(base[i:i + 2], 16) * (1 - share) + int(colour[i:i + 2], 16) * share):02x}"
        for i in (1, 3, 5))


def strongest_glow(base, colour, most=0.6):
    """The strongest opacity, up to `most`, at which chalk text stays easy to
    read (contrast 4.5 or more) on `colour` laid over `base`."""
    share = most
    while share > 0.05 and contrast(TEXT, mix(base, colour, share)) < 4.5:
        share -= 0.05
    return round(share, 2)


def club_style(primary, secondary):
    """CSS that paints the club page in the club's colours: a tinted page with a
    strong glow at the top and a second one in the other colour, a lit main
    panel, a stripe of both colours, and the panel's labels in the club colour
    when it is readable. Every glow is kept dark enough for chalk text."""
    def visible(colour):
        # A dark colour does not show on the dark page: a dark but clear colour
        # (navy, claret) is lightened, black or dark grey is skipped.
        if luminance(colour) > 0.03:
            return colour
        channels = [int(colour[i:i + 2], 16) for i in (1, 3, 5)]
        if max(channels) - min(channels) < 40:
            return None
        return "#" + "".join(f"{round(c + (255 - c) * 0.35):02x}" for c in channels)

    shown = [c for c in (visible(primary), visible(secondary)) if c]
    glow = shown[0] if shown else "#f0efec"
    # The second glow uses the other club colour, if there is one.
    other = shown[1] if len(shown) > 1 else glow
    label = next((c for c in (primary, secondary) if contrast(c, "#1b151c") >= 4.5),
                 "#c1bbc3")
    page = mix("#120d13", glow, 0.10)
    top = strongest_glow(page, glow)
    corner = min(strongest_glow(page, other), 0.35)
    panel = strongest_glow("#1b151c", glow)
    return f"""<style>
[data-testid="stMain"], [data-testid="stHeader"] {{ background-color: {page}; }}
[data-testid="stMain"] {{
  background:
    radial-gradient(110% 70% at 50% 0%, rgba({rgb(glow)}, {top}), rgba({rgb(glow)}, 0) 72%),
    radial-gradient(70% 55% at 100% 100%, rgba({rgb(other)}, {corner}),
                    rgba({rgb(other)}, 0) 72%),
    radial-gradient(60% 45% at 0% 60%, rgba({rgb(other)}, {corner / 2}),
                    rgba({rgb(other)}, 0) 72%),
    {page};
  background-attachment: fixed;
}}
.panel.lit.club {{
  border-color: rgba({rgb(glow)}, 0.7);
  box-shadow: 0 0 40px rgba({rgb(glow)}, 0.18);
  background: radial-gradient(130% 100% at 50% -30%, rgba({rgb(glow)}, {panel}),
              rgba({rgb(glow)}, 0) 70%), linear-gradient(180deg, #231b25, #1b151c);
}}
.panel.club .stripe {{
  height: 8px; border-radius: 4px; margin: 0 0 1.1rem; max-width: 200px;
  background: linear-gradient(90deg, {primary} 0 50%, {secondary} 50% 100%);
  box-shadow: 0 0 0 1px rgba(240, 239, 236, 0.18);
}}
.panel.club .board h2, .panel.club .form-title {{ color: {label}; }}
</style>"""



def club_lead(club, season, standing, rows, forecast, rating):
    """The club page's main panel: where the club stands, where it may finish and
    how the model rates it (`rating` is (scored, conceded) against an average
    club, or None)."""
    line = standing[standing["team"] == club].iloc[0]
    position = int(standing.index[standing["team"] == club][0])
    played = int(line["played"])
    if played == 0:
        st.html(f'<section class="panel lit club"><div class="stripe"></div>'
                f"<h1>{html.escape(club)}</h1><p>No matches "
                f"played yet in {data.season_label(season)}.</p></section>")
        return
    finished = forecast is None
    verb = "Finished" if finished else "Currently"
    basis = (f"{verb} {ordinal(position)} of {len(standing)} in the Süper Lig "
             f"{data.season_label(season)}: {count(int(line['won']), 'win')}, "
             f"{count(int(line['drawn']), 'draw')} and {count(int(line['lost']), 'defeat')} "
             f"in {count(played, 'match', 'matches')}, goals "
             f"{int(line['gf'])}–{int(line['ga'])}.")
    now = [("Position", ordinal(position)), ("Points", str(int(line["points"]))),
           ("Goal difference", f"{int(line['gd']):+d}".replace("-", "−"))]
    columns = board_column("Final table" if finished else "Table now", now)
    if not finished:
        row = forecast.set_index("team").loc[club]
        columns += board_column("Season forecast", [
            ("Title", percent(row.champion)), ("Top 4", percent(row.top4)),
            ("Relegation", percent(row.relegation)),
            ("Expected points", f"{row.exp_points:.0f}")], lead=-1)
    if rating is not None:
        scored, conceded = (f"{value:+.0%}".replace("-", "−") if round(value, 2) else "0%"
                            for value in rating)
        columns += board_column("Model rating", [("Scores vs an average club", scored),
                                                 ("Concedes vs an average club", conceded)],
                                lead=-1)
    form = form_strip(rows)
    st.html(f'<section class="panel lit club"><div class="stripe"></div>'
            f"<h1>{html.escape(club)}</h1>"
            f'<p>{html.escape(basis)}</p><div class="board">{columns}</div>'
            f'<h2 class="form-title">Form</h2>{form}</section>')


def position_line(positions, rows, clubs_in_league):
    """The club's league position after each of its matches."""
    labels = [f"{row.result} {row.scored}–{row.conceded} "
              f"{'v' if row.venue == 'Home' else 'at'} {row.opponent}"
              for row in rows.itertuples()]
    fig = go.Figure(go.Scatter(
        x=positions.index, y=positions.to_numpy(), mode="lines+markers", text=labels,
        line=dict(color=TEXT, width=2), marker=dict(size=7, color=TEXT),
        hovertemplate="%{x|%d %b}: %{y}<br>%{text}<extra></extra>"))
    ticks = [1, *range(6, clubs_in_league + 1, 6)]
    fig.update_yaxes(title="Position", range=[clubs_in_league + 0.5, 0.5], tickvals=ticks,
                     fixedrange=True)
    fig.update_xaxes(fixedrange=True)
    fig.update_layout(margin=dict(l=10, r=10, t=16, b=10))
    return dark(fig, 260)


def history_chart(history):
    """The club's final position in each season since FIRST_SHOWN. Each label sits
    on the side of its point away from the line."""
    places = history["position"].tolist()
    sides = []
    for number, place in enumerate(places):
        neighbours = places[max(number - 1, 0):number] + places[number + 1:number + 2]
        # A lower number is higher up: a point above its neighbours is labelled above.
        sides.append("top center" if place <= min(neighbours, default=place)
                     else "bottom center")
    fig = go.Figure(go.Scatter(
        x=[data.season_label(s)[2:] for s in history["season"]], y=places,
        mode="lines+markers+text", text=[ordinal(p) for p in places],
        textposition=sides, cliponaxis=False,
        line=dict(color=TEXT, width=2), marker=dict(size=8, color=TEXT),
        customdata=[data.season_label(s) for s in history["season"]],
        hovertemplate="%{customdata}: %{text}<extra></extra>"))
    fig.update_yaxes(title="Final position", range=[history["clubs"].max() + 1.5, -0.5],
                     tickvals=[1, 5, 10, 15, 20], zeroline=False, fixedrange=True)
    fig.update_xaxes(type="category", tickangle=0, fixedrange=True)
    fig.update_layout(margin=dict(l=10, r=10, t=16, b=10))
    return dark(fig, 260)


def seasons_table(history):
    """One row per season: final position, record, goals and points, newest first."""
    shown = pd.DataFrame({
        "Season": [data.season_label(s) for s in history["season"]],
        "Position": [f"{ordinal(p)} of {n}" for p, n in zip(history["position"],
                                                           history["clubs"])],
        "W–D–L": [f"{w}–{d}–{lost}" for w, d, lost in zip(history["won"], history["drawn"],
                                                          history["lost"])],
        "Goals": [f"{a}–{b}" for a, b in zip(history["scored"], history["conceded"])],
        "Pts": history["points"]}).iloc[::-1]
    st.dataframe(shown, hide_index=True, width="stretch",
                 height=35 * (len(shown) + 1) + 3, column_config={
                     "Season": st.column_config.TextColumn(width=64),
                     "Position": st.column_config.TextColumn(width=80),
                     "W–D–L": st.column_config.TextColumn(
                         help="Won, drawn and lost", width=72),
                     "Goals": st.column_config.TextColumn(
                         help="Goals for and against", width=56),
                     "Pts": st.column_config.NumberColumn(help="Points", width=40)})


def results_table(rows):
    """Every match of the season, newest first: opponent, result and score, and
    where recorded xG and shots. Short columns so the table fits a phone."""
    shown = pd.DataFrame({
        "Date": [f"{day.day} {day:%b}" for day in rows["date"]],
        "Opponent": [f"{'v' if venue == 'Home' else 'at'} {opponent}"
                     for venue, opponent in zip(rows["venue"], rows["opponent"])],
        "Result": [f"{result} {a}–{b}" for result, a, b in
                   zip(rows["result"], rows["scored"], rows["conceded"])],
        "xG": [f"{a:.1f}–{b:.1f}" if not pd.isna(a) else ""
               for a, b in zip(rows["xg_for"], rows["xg_against"])],
        "Shots": [f"{a:.0f}–{b:.0f}" if not pd.isna(a) else ""
                  for a, b in zip(rows["shots_for"], rows["shots_against"])],
    })
    shown.loc[rows["awarded"].to_numpy(), "Result"] += " (awarded)"
    for column in ["xG", "Shots"]:
        if (shown[column] == "").all():
            shown = shown.drop(columns=column)
    shown = shown.iloc[::-1]  # newest first

    def colour(result):
        return {"W": "color: #5fc8a0", "L": "color: #e0707f"}.get(result[0], "")

    st.dataframe(shown.style.map(colour, subset=["Result"]), hide_index=True,
                 width="stretch", height=min(35 * len(shown) + 38, 560),
                 column_config={
                     "Date": st.column_config.TextColumn(width=52),
                     "Opponent": st.column_config.TextColumn(
                         help="v: at home, at: away", width=112),
                     "Result": st.column_config.TextColumn(width=60),
                     "xG": st.column_config.TextColumn(
                         help="Expected goals for and against", width=64),
                     "Shots": st.column_config.TextColumn(
                         help="Shots for and against", width=52)})


def record_tables(rows):
    """Home, away and total record beside the goals scored and conceded per half."""
    split = clubs.home_and_away(rows)
    # Short headings, explained on hover, so the table fits a phone.
    names = {"played": ("P", "Played"), "won": ("W", "Won"), "drawn": ("D", "Drawn"),
             "lost": ("L", "Lost"), "scored": ("GF", "Goals for"),
             "conceded": ("GA", "Goals against"), "points": ("Pts", "Points")}
    split.columns = [names[column][0] for column in split.columns]
    halves = clubs.goals_by_half(rows)
    record = st.columns([5, 2], gap="medium") if halves is not None else [st.container()]
    record[0].dataframe(split, width="stretch", column_config={
        short: st.column_config.NumberColumn(help=long, width=40)
        for short, long in names.values()})
    if halves is not None:
        halves.columns = ["Scored", "Conceded"]
        record[1].dataframe(halves, width="stretch")
        record[1].caption("Goals scored and conceded in each half.")


def statistics_table(stats, season, club):
    """The club's match statistics per match, against its opponents and the league."""
    profile = clubs.statistics_profile(stats, season, club)
    if profile.empty:
        return
    st.header("Match statistics")
    shown = profile.rename(columns={"statistic": "Per match", "for": "For",
                                    "against": "Against", "league": "League"})
    numbers = ["For", "Against", "League"]
    st.dataframe(shown.drop(columns="matches").style.format("{:.1f}", subset=numbers),
                 hide_index=True, width="stretch", column_config={
                     "Per match": st.column_config.TextColumn(width=120),
                     "For": st.column_config.NumberColumn(help=f"{club} per match", width=64),
                     "Against": st.column_config.NumberColumn(
                         help="Their opponents per match", width=64),
                     "League": st.column_config.NumberColumn(
                         help="League average per club and match", width=64)})
    note = (f"Averages over the {int(profile['matches'].max())} matches with statistics: "
            f"for {club}, against them, and the league average per club. ")
    if "Expected goals" in set(profile["statistic"]):
        note += "Expected goals measure the quality of the chances created. "
    st.caption(note + "Source: football-data.co.uk.")


def remember_club(key):
    """Put the club just picked in a club box into the address, and keep a
    copy for when the box comes back after a visit to another page."""
    st.query_params["club"] = st.session_state[key]
    st.session_state["saved_" + key] = st.session_state[key]


def club_select(label, teams, club, key, **options):
    """A box to pick a club, showing `club` (None shows the placeholder).

    The box keeps a fixed key and is set through st.session_state. Giving it
    the club as its index instead would make Streamlit see a new box whenever
    the club changes, and then the next pick would be lost."""
    if key not in st.session_state or st.session_state[key] != club:
        st.session_state[key] = club
    return st.selectbox(label, teams, key=key, on_change=remember_club, args=(key,),
                        filter_mode=None, **options)


def open_club():
    """Open the club picked from the list, and clear the pick for next time."""
    st.query_params["club"] = st.session_state["club_pick"]
    st.session_state["club_pick"] = None


def close_club():
    """Go back from a club to the list of clubs."""
    st.query_params.pop("club", None)


def club_list(teams, season):
    """The Clubs page without a club: a lead panel and every club as a button."""
    st.html(f'<section class="panel lit"><h1>Clubs</h1><p>Every club of the Süper Lig '
            f"{data.season_label(season)}: where it stands, its form, its chances and "
            "every result. Pick one.</p></section>")
    st.pills("Clubs", teams, key="club_pick", on_change=open_club,
             label_visibility="collapsed")


def model_rating(matches, club):
    """Goals scored and conceded by the club against an average club, from
    today's ratings, or None if the club has no rating yet."""
    ratings = fit_model(VERSION, matches["date"].max().date() + timedelta(days=1)).ratings()
    if club not in set(ratings["team"]):
        return None
    rating = ratings.set_index("team").loc[club]
    return np.exp(rating["attack"]) - 1, np.exp(rating["defence"]) - 1


def page_club(matches, season):
    """Everything about one club of the current season: table, forecast, form,
    results and statistics. Earlier seasons are in the club's history."""
    season = int(matches["season"].max())  # always the current season
    teams = data.season_teams(matches, season)
    saved = st.query_params.get("club")
    if saved not in teams:
        club_list(teams, season)
        return
    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        st.button("All clubs", type="tertiary", on_click=close_club)
        club = club_select("Club", teams, saved, "club_select",
                           label_visibility="collapsed", width=220)
    colours = load_club_colours(VERSION)
    if club in colours:
        st.html(club_style(*colours[club]))

    season_rows = matches[matches["season"] == season]
    deductions = table.load_deductions(season)
    standing = table.league_table(season_rows, teams, deductions)
    stats = load_match_stats(VERSION)
    rows = clubs.club_matches(matches, season, club, stats)
    total = len(teams) * (len(teams) - 1)
    forecast = position_probs = None
    if 0 < len(season_rows) < total:
        last_day = season_rows["date"].max().date() + timedelta(days=1)
        forecast, position_probs = run_forecast(VERSION, season, last_day, APP_SIMS,
                                                use_odds=True)

    club_lead(club, season, standing, rows, forecast, model_rating(matches, club))
    if rows.empty:
        return

    upcoming = club_fixtures(matches, club) if forecast is not None else None
    if upcoming:
        listed, overview = upcoming
        st.header("Next match" if len(listed) == 1 else "Next matches")
        st.html(overview)
        st.caption("Chances are home win / draw / away win, from bookmaker odds (market) "
                   "and from the ratings (model).")

    if position_probs is not None:
        st.header("Where they could finish")
        position_chart(position_probs, club)
        st.caption(f"From {APP_SIMS:,} simulations of the rest of the season; places "
                   "with less than a 0.5% chance are left out.")

    st.header("Position over the season")
    show_chart(position_line(club_positions(VERSION, season, club), rows, len(teams)))
    st.caption("League position after each match. Tap or hover a point for the result.")

    st.header("Results")
    results_table(rows)

    st.header("Home and away")
    record_tables(rows)

    statistics_table(stats, season, club)

    history = club_history(VERSION, club)
    if len(history) > 1:
        st.header(f"Since {data.season_label(FIRST_SHOWN)}")
        show_chart(history_chart(history))
        current = "" if history["finished"].iloc[-1] else (
            f" {data.season_label(season)} is the table so far.")
        with st.expander("Every season"):
            seasons_table(history)
        st.caption(f"Final positions since {data.season_label(FIRST_SHOWN)}, the first "
                   f"season with every statistic.{current} Missing seasons were played "
                   "outside the Süper Lig.")


# Filled in main(): the page objects, so a page can link to another one.
PAGE_LINKS = {}

PAGES = {
    "Season forecast": page_forecast,
    "Clubs": page_club,
    "Next matchweek": page_next,
    "Match predictor": page_match,
    "Club ratings": page_ratings,
    "Model accuracy": page_accuracy,
    "About": page_about,
}


def choose_season(seasons, locked):
    """Draw the season choice in the sidebar and return the chosen season.

    When `locked` (on the Clubs page, which always shows the current season)
    the choice shows the current season and cannot be changed; the season
    chosen before comes back on the other pages."""
    if locked:
        st.sidebar.selectbox("Season", seasons[:1], format_func=data.season_label,
                             disabled=True, help="The Clubs page always shows the "
                             "current season. Earlier seasons are in each club's history.",
                             filter_mode=None)
        return seasons[0]
    # Streamlit forgets a choice whose widget is not drawn, so keep a copy.
    if "season_choice" not in st.session_state:
        st.session_state["season_choice"] = st.session_state.get("season", seasons[0])
    season = int(st.sidebar.selectbox("Season", seasons, format_func=data.season_label,
                                      key="season_choice", filter_mode=None))
    st.session_state["season"] = season
    return season


def main():
    """Draw the sidebar and the chosen page."""
    st.html(STYLE)
    matches = load_matches(VERSION)
    seasons = sorted((int(s) for s in matches["season"].unique() if s >= FIRST_SHOWN),
                     reverse=True)
    # Pages in a bar at the top. On a phone Streamlit folds the bar into the
    # sidebar, so the sidebar button then names the open page.
    pages = [st.Page(lambda draw=draw: draw(matches, season), title=title,
                     url_path=title.lower().replace(" ", "-"), default=number == 0)
             for number, (title, draw) in enumerate(PAGES.items())]
    PAGE_LINKS.update({page.title: page for page in pages})
    page = st.navigation(pages, position="top")
    st.sidebar.title("Süper Lig Predictor")
    # The pages read `season` when they run, after it is chosen here.
    season = choose_season(seasons, locked=page.title == "Clubs")
    st.sidebar.caption(f"Results up to {matches['date'].max():%d %B %Y}. "
                       "New results are added automatically every hour.")
    st.html(f"<style>{menu_button_style(page.title)}</style>")
    page.run()
    # After the page is drawn, so the first visitor does not wait for it.
    start_warm_up(VERSION)

main()
