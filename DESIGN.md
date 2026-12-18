---
name: Süper Lig Predictor
description: Dark, numbers-first Streamlit app for Süper Lig forecasts, with terrace-signage headings, its own accent and one shared palette for the app and its chart images.
colors:
  terrace-night: "#120d13"
  stand: "#1b151c"
  raised: "#231b25"
  rail: "#3b313d"
  gridline: "#2e2630"
  chalk: "#f0efec"
  chalk-soft: "#c1bbc3"
  draw-grey: "#969098"
  terrace-flare: "#d3317b"
  flare-text: "#f47faa"
  model-blue: "#3987e5"
  market-orange: "#d95926"
  results-aqua: "#199e70"
  heat-deep: "#104281"
  heat-peak: "#cde2fb"
  series-amber: "#c98500"
  series-violet: "#9085e9"
  result-win: "#5fc8a0"
  result-defeat: "#e0707f"
typography:
  hero:
    fontFamily: "Big Shoulders Display, Source Sans, sans-serif"
    fontSize: "clamp(1.75rem, 0.9rem + 4.2vw, 3.25rem)"
    fontWeight: 800
    lineHeight: 1
    letterSpacing: "0.005em"
  scoreboard:
    fontFamily: "Big Shoulders Display, Source Sans, sans-serif"
    fontSize: "clamp(1.375rem, 0.95rem + 2.1vw, 2.5rem)"
    fontWeight: 800
    lineHeight: 1
    fontFeature: "tnum"
  headline:
    fontFamily: "Big Shoulders Display, Source Sans, sans-serif"
    fontSize: "clamp(1.25rem, 0.95rem + 1.3vw, 1.875rem)"
    fontWeight: 800
    lineHeight: 1.05
    letterSpacing: "0.01em"
  scoreboard-minor:
    fontFamily: "Big Shoulders Display, Source Sans, sans-serif"
    fontSize: "clamp(1.125rem, 0.9rem + 0.95vw, 1.625rem)"
    fontWeight: 800
    lineHeight: 1
    fontFeature: "tnum"
  title:
    fontFamily: "Big Shoulders Display, Source Sans, sans-serif"
    fontSize: "clamp(1.125rem, 1rem + 0.6vw, 1.5rem)"
    fontWeight: 700
    lineHeight: 1.1
  board-label:
    fontFamily: "Big Shoulders Display, Source Sans, sans-serif"
    fontSize: "1.125rem"
    fontWeight: 700
    letterSpacing: "0.12em"
  body:
    fontFamily: "Source Sans, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.6
  label:
    fontFamily: "Source Sans, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.6
  metric-label:
    fontFamily: "Source Sans, sans-serif"
    fontSize: "0.8rem"
    fontWeight: 600
    letterSpacing: "0.08em"
rounded:
  md: "8px"
  lg: "14px"
spacing:
  sm: "8px"
  md: "16px"
  lg: "32px"
components:
  sidebar:
    backgroundColor: "{colors.stand}"
    textColor: "{colors.chalk}"
    width: "300px"
  select:
    backgroundColor: "{colors.raised}"
    textColor: "{colors.chalk}"
    rounded: "{rounded.md}"
    typography: "{typography.label}"
  tag:
    backgroundColor: "{colors.terrace-flare}"
    textColor: "#ffffff"
    rounded: "{rounded.md}"
  data-table:
    backgroundColor: "{colors.terrace-night}"
    textColor: "{colors.chalk}"
    rounded: "{rounded.md}"
    typography: "{typography.label}"
  panel:
    backgroundColor: "{colors.raised}"
    textColor: "{colors.chalk}"
    rounded: "{rounded.lg}"
    padding: "32px 32px 24px"
  metric-tile:
    textColor: "{colors.chalk}"
    typography: "{typography.scoreboard}"
    width: "140px"
---

# Design System: Süper Lig Predictor

## Overview

**Creative North Star: "The Analyst's Terrace"**

A fan's seat with an analyst's view. Someone who follows the league should get the answer at a glance (who wins the title, who goes down, how Saturday's match is likely to go), and someone who wants to check the work should find the method, the backtest and the bookmaker comparison one step below, in the same room. The app is a night match seen from the stand: a deep plum-black ground under the floodlights, tall condensed lettering like terrace signage and scoreboards, chalk-white type, and one flare of colour that belongs to the app itself.

The furniture is still stock Streamlit, because fans and analysts both know how its tables, selects and sliders behave. The character comes from four things the theme and a short style block add on top: layered dark surfaces, Big Shoulders Display for headings and big numbers, the Terrace Flare accent for controls and labels, and raised panels that hold each page's main message. Data keeps its own fixed colours: blue is the model, orange is the market. Charts drawn for the app (Plotly) and charts saved as images (matplotlib, `output/`) share one palette, so a forecast image posted elsewhere still looks like the app.

Rejected on purpose: the betting-site look (neon greens, odds tickers, "hot tips", countdown urgency), club kit colours outside a club's own page, a light theme, and ornament that carries no data (icons, illustrations, badges, decorative shapes). Character comes from colour, type, surface layers and hierarchy, not from added objects.

**Key Characteristics:**
- Dark only: layered plum-black surfaces under a floodlight wash.
- Terrace signage: tall condensed uppercase headings, scoreboard numbers.
- One accent of its own, Terrace Flare, for controls and labels; never for data.
- Colour in charts is encoding: blue is the model, orange is the market.
- Each page leads with one raised panel that says the main message.
- Every figure carries a caption saying what it is based on and how fresh it is.

## Colors

A plum-black night under floodlights, chalk text, one flare of magenta for the app's own voice, and two data colours that always mean the same thing.

### Primary
- **Terrace Flare** (#d3317b): the app's own accent, set as Streamlit's `primaryColor`: selected states, slider, focus, the multiselect tags (white text on it, 4.7:1). Never used for data.
- **Flare Text** (#f47faa): the accent as text on dark surfaces: scoreboard labels ("Title", "Relegation"), metric labels, links (7.7:1 on Terrace Night).
- **Model Blue** (#3987e5): the model's forecasts in every chart and table, and the bright end of probability heatmaps. In a single-match chart it also marks the home win.
- **Market Orange** (#d95926): the betting market and the bookmakers in every comparison chart. In a single-match chart it also marks the away win.

### Secondary
- **Results Aqua** (#199e70): the results-only model in backtest charts.
- **Result Win / Result Defeat** (#5fc8a0, #e0707f): the W and L of a club's own results, in its form list and results table; a draw stays Chalk Soft. Never used for forecasts.
- **Series Amber / Violet** (#c98500, #9085e9): extra lines when a chart needs more series than the named ones. They follow blue, orange and aqua in the Plotly colorway, then Chalk Soft. Lines that are neither the model nor the market (clubs in the title race) use only these, Chalk Soft, Aqua and Draw Grey; the reader's own club is drawn in Chalk.

### Neutral
- **Terrace Night** (#120d13): page and chart background, and the low end of heatmaps.
- **Stand** (#1b151c): the sidebar, table headers and the lower end of panels.
- **Raised** (#231b25): inputs, and the top of panels.
- **Rail** (#3b313d): borders of panels, inputs and tables, and the scoreboard dividers.
- **Gridline** (#2e2630): axes and grid lines in image charts, and the scoreboard row lines.
- **Chalk** (#f0efec): all primary text, and the text written inside heatmap cells.
- **Chalk Soft** (#c1bbc3): text inside panels, tick and axis labels in image charts.
- **Draw Grey** (#969098): the draw outcome, the naive baseline, reference lines (zero lines, the "perfect" calibration line).
- **Heat Deep / Heat Peak** (#104281, #cde2fb): the middle of the heatmap ramp, and its brightest end in image charts.

### Named Rules
**The Fixed Meaning Rule.** Model Blue always means the model and Market Orange always means the market; Draw Grey means a draw or a baseline. Never swap them, and never use them for anything else except home win and away win in a single-match chart. Model forecasts shown alone (a club's chances, its finishing positions) are Model Blue.

**The Flare Is Ours Rule.** Terrace Flare and Flare Text are the app's voice: controls, selection and labels. They never encode a club, a forecast or a forecaster, so a reader never mistakes the accent for data.

**The Club Colours Rule.** Club colours appear only on that club's own page, and only as a clear glow behind the page (at most 60% at the top, 35% in the corners, over a page tinted 10% with the club colour), a stronger glow inside the main panel, a stripe of both colours, and the panel's small labels when they are readable. Every glow is capped by `strongest_glow`, so chalk text keeps a contrast of 4.5 or more. Text stays chalk, and charts keep blue for the model and orange for the market. Shared pages (table, forecasts, matches) never use club colours, so no club looks favoured. The colours live in `data/club_colours.csv`.

## Typography

**Display font:** Big Shoulders Display (variable, 700–800 used), self-hosted from `static/fonts/` under the SIL Open Font License; tall and condensed like terrace signage and stadium scoreboards. Used uppercase for headings, and for big numbers.
**Body font:** Source Sans, Streamlit's default, for body, tables, labels and captions; neutral and legible in dense tables.

Big Shoulders draws `<` and `>` like `≤` and `≥`, so its unicode range in `.streamlit/config.toml` leaves those two signs out and they come from Source Sans: `<1%` and `>99%` always read correctly.

### Hierarchy
Four steps, largest first: the main message, the big numbers, section headings, body text. Each step is about 1.3 times the next on a wide screen. Every size shrinks with the screen between a phone and a fixed desktop maximum (CSS variables `--type-*` in `app.py`), so the order holds at every width.

- **Hero** (800, 28px on a 320px phone, 31px at 390px, 52px on desktop; 1.0 line height; uppercase): the main message inside a page's lead panel ("Galatasaray are title favourites"), and a page title outside a panel ("Next matchweek" when there are no fixtures). Never more than two lines on a phone of 320px or wider, even with the longest club name; the headline copy is kept short to make that true.
- **Scoreboard** (800, 22–40px, tabular figures): metric values and the leader in each scoreboard column.
- **Headline** (800, 20–30px, uppercase): section headings ("Your club", "Projected table"), panel titles, and the app name in the sidebar.
- **Scoreboard minor** (800, 18–26px, tabular figures): the other clubs in a scoreboard column.
- **Title** (700, 18–24px): fixture names on match cards.
- **Board label** (700, 1.125rem, 0.12em tracking, uppercase, Flare Text): the scoreboard column labels.
- **Metric label** (Source Sans 600, 0.8rem, 0.08em tracking, uppercase, Flare Text): labels above metric values.
- **Body** (400, 16px, 1.6): explanatory paragraphs, in Chalk Soft inside panels, at most 64ch (about 75 characters) a line.
- **Label** (400, 14px, 1.6): widget labels, table cells, captions and the sidebar footnote; captions render in a muted tone.

Image charts use 10px base text, 12px bold for the value written on a bar.

## Layout

Streamlit's wide layout: a bar of page links across the top, and a 300px sidebar on the left holding the app name, the season picker and the data-freshness note, and a main column that fills the rest (96px top, 80px side padding at desktop widths). Below 768px the sidebar starts collapsed behind its toggle, the page links move into it, and the main column takes the full width.

Each page leads with one raised panel that carries its main message, then flows top to bottom: sections with headline headings, the main table or chart, a caption explaining the basis. On the season forecast the panel's title is written from the data, followed by a two-column scoreboard (title contenders, relegation candidates) that stacks on a phone; expert tools (the date look-back, the full position heatmap) sit in closed expanders at the bottom. On the next matchweek the panel's title says how many matches are played on which days ("7 matches, 19–21 December"), the fixture list follows as the answer, and bordered cards, two per row in date order (stacking in order on a phone), give the detail. The match predictor puts its two club selects first, then a lead panel whose title names the favourite ("Galatasaray are clear favourites", "Too close to call"), with a Result column (the likeliest outcome drawn large) and a Likeliest scores column, and below it the "Every score" heatmap. Club ratings leads with the top-rated club and Best attack / Best defence columns, then an attack-against-defence scatter and a table of every club. Ratings are never shown on the model's log scale: they are written as goals scored and conceded compared with an average club ("+57%", "−27%") and a goal ratio (1.00 is average); scatter labels are placed so names do not cover each other at phone width. Model accuracy puts the season select first, then a lead panel whose title gives the verdict ("Second only to the bookmakers"), with the forecasters ranked by score and by right results picked; this app's model is called "Our model" everywhere on the page. Calibration and the full score table follow under their own headings. Clubs, without a club chosen, leads with a panel and lists the current season's 18 clubs as large pill buttons in Turkish alphabetical order, never in club colours. A club's page starts with an "All clubs" link beside a club select, then the lead panel: the club's name over its colour stripe, a one-line record, three scoreboard columns (Table now, Season forecast, Model rating written as "+64%" against an average club) and the last five results as Form (cards on wide screens, one line each on a phone). Then Next match (the fixture list), Where they could finish (only the places with at least a 0.5% chance, at least six of them), Position over the season, Results, Home and away (with goals by half beside it), Match statistics, and Since 2019/20 (a line of final positions, the season table in a closed "Every season" expander). Every club table fits a 390px phone without sideways scrolling: short headings explained on hover, one decimal, and combined columns ("W 4–0", "12–2–1"). About leads with a one-paragraph summary in the lead panel, then headed sections (The model, Learning from the market, The season forecast, The data, Limitations); formulas are typeset and left-aligned with the text, and the limitations are a bulleted list under their own heading. Vertical rhythm is Streamlit's 16px gap between blocks. Chart heights are set per chart (230px for a fixture card, 240px for a club's finishing positions, 260px for its position over the season and since 2019/20, 420px default, 560px ratings, 620px position heatmap); tables are sized to show every club without scrolling.

## Elevation & Depth

Tonal layers, no shadows. Terrace Night is the ground; the Stand sidebar sits beside it; lead panels are raised with a vertical gradient from Raised to Stand, a Rail border and, on the main panel of a page, a soft Terrace Flare floodlight wash from the top (radial, 22% at most). Fixture cards and expanders are outlined in Rail. Plotly charts use a transparent background so they sit directly on the page.

### Named Rules
**The One Floodlight Rule.** Only a page's lead panel gets the flare wash. Everything else is flat or outlined, so the light marks the main message.

## Shapes

Gently rounded corners: 8px on inputs, tables and cards (Streamlit defaults), 14px on lead panels. Bars are plain rectangles; markers are circles. Scoreboard rows are separated by 1px lines, never boxed.

## Components

**Navigation.** The seven pages as links in a top bar (`st.navigation(position="top")`). The bar sits on Stand with a 1px Rail line below it, so it reads apart from the page. Links are 40px tall in Chalk Soft (never faded); the open page is Chalk, 600, with a 3px Terrace Flare underline. Below 768px Streamlit folds the links into the sidebar: the sidebar button then writes the open page's name beside its arrow (Big Shoulders, uppercase, at least 44px tall), and the menu rows are 44px tall with the open page filled in flare at 20% and a flare border. The sidebar keeps the app name (in Big Shoulders), the season select box and a muted caption saying when results were last added.

**Lead panel.** Signature component: a 14px-radius Raised-to-Stand panel with a Rail border and the floodlight wash, holding the page's hero title, one short line on what the numbers are based on, and (on the season forecast) the scoreboard. Drawn with `st.html` and the `panel` classes in `app.py`; text is always escaped.

**Scoreboard.** Two columns, each a Flare Text board label over up to three rows: a name in Source Sans 600 on the left, a chance in Big Shoulders on the right, the leading row larger. On the season forecast the columns are Title and Relegation; on the match predictor, Result and Likeliest scores; on club ratings, Best attack and Best defence; on model accuracy, all four forecasters ranked by score and by right results picked. Columns sit side by side from 240px each and stack on a phone. A finished season shows the champion and the three relegated clubs.

**Panel.** The same surface without the wash, with a 2rem Big Shoulders title: empty states ("No fixtures listed yet") and the "As it stood on …" notice when looking back.

**Select box and multiselect.** Streamlit defaults on Raised with a Rail outline; selected clubs appear as Terrace Flare tags.

**Date slider.** "Forecast as of", inside the closed "Look back to an earlier date" expander at the bottom of the season forecast: a Terrace Flare track and thumb; a help icon explains that the model only sees earlier matches. When a past date is chosen, a panel and a "Back to today" button appear at the top.

**Data table.** Streamlit's dataframe with Rail borders and a Stand header; numbers right-aligned, probabilities written with the `<1%` and `>99%` rule so nothing ever shows a misleading 0% or 100%. On the season forecast, chance cells are shaded in Model Blue with opacity growing with the chance (0.08 + 0.5 × p), chances under 1% are dimmed instead, and the reader's club is marked with a faint Chalk tint. Values stay numeric so columns sort by the chance, and column widths are set so the table fits a 390px phone.

**Metric tile.** An uppercase Flare Text label above a Big Shoulders number, no border or background; on the season forecast four, 140px wide, in a wrapping row so a phone shows two per line.

**Fixture list.** The answer on the next matchweek page (and the list of played matches awaiting a result): an HTML table, not a dataframe, so it can change shape. On wide screens: Date, Match (600), Most likely (600: the likeliest result and its chance, from the market where there are odds, from the model otherwise), Market and Model (home win / draw / away win, explained in the caption; never the betting-slip "1 / X / 2"). The Market and Model headers are written in Market Orange and Model Blue. A fixture without odds reads "No odds yet". Below 640px each match becomes one block: the match, the date under it in Chalk Soft, the most likely result under a Flare Text label, then market and model chances side by side under labels in their fixed colours. Nothing runs off the side at 320px.

**Fixture card.** Under a "Match by match" heading, a bordered container per upcoming match: the fixture in Big Shoulders, the date as a caption, grouped Market Orange and Model Blue bars, and expected goals underneath.

**Probability heatmap.** A grid ramping from Terrace Night through Heat Deep to Model Blue, the percentage written in Chalk in each cell (blank under 0.5%), axis labels on top. Used for final positions and for exact scores.

**Caption.** A muted 14px line under every control or chart saying what the numbers are based on (matches played, simulations run, data date).

## Do's and Don'ts

### Do:
- **Do** keep the app dark: Terrace Night (#120d13) page, Stand (#1b151c) sidebar, Raised (#231b25) inputs, Chalk (#f0efec) text, set in `.streamlit/config.toml`.
- **Do** use Terrace Flare (#d3317b) and Flare Text (#f47faa) for controls, selection and labels only.
- **Do** draw the model in Model Blue (#3987e5) and the market or bookmakers in Market Orange (#d95926) in every chart, in the app and in `output/` images alike.
- **Do** use Draw Grey (#969098) for draws, baselines and reference lines.
- **Do** set headings and big numbers in Big Shoulders Display, uppercase for headings; keep body text, tables and labels in Source Sans.
- **Do** lead each page with one panel that states its main message.
- **Do** format probabilities with the shared `percent()` helper, so tiny and near-certain chances read `<1%` and `>99%`.
- **Do** put a caption under each table or chart saying what it is based on and how current it is.
- **Do** style new Plotly charts through the shared `dark()` helper and draw them with `show_chart()`, which hides Plotly's tool bar; style image charts through `charts.apply_theme()`.
- **Do** make every select box with `filter_mode=None`, so a phone does not open its keyboard over the list.

### Don't:
- **Don't** add a light theme or light-background charts.
- **Don't** use club kit colours anywhere except a club's own page, and there never in charts or for text.
- **Don't** borrow the betting-site look: no neon greens, odds tickers, "tips", "value" badges or countdown urgency.
- **Don't** add ornament that carries no data: icons, illustrations, badges or decorative shapes. Colour, type, surface layers and hierarchy are the only sources of character.
- **Don't** put the floodlight wash on more than one panel per page.
- **Don't** use Terrace Flare for data, or give Model Blue or Market Orange any new meaning beyond model, market, home win and away win.
