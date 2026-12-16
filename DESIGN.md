---
name: Süper Lig Predictor
description: Dark, numbers-first Streamlit app for Süper Lig forecasts, with one shared palette for the app and its chart images.
colors:
  pitch-night: "#1a1a19"
  stand-grey: "#262624"
  gridline: "#2c2c2a"
  chalk: "#f0efec"
  chalk-soft: "#c3c2b7"
  draw-grey: "#898781"
  model-blue: "#3987e5"
  market-orange: "#d95926"
  results-aqua: "#199e70"
  heat-deep: "#104281"
  heat-peak: "#cde2fb"
  series-amber: "#c98500"
  series-rose: "#d55181"
  series-violet: "#9085e9"
  notice-bg: "#1e2a3d"
  notice-text: "#85b8f8"
typography:
  display:
    fontFamily: "Source Sans, sans-serif"
    fontSize: "44px"
    fontWeight: 700
    lineHeight: 1.2
  headline:
    fontFamily: "Source Sans, sans-serif"
    fontSize: "28px"
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: "-0.14px"
  title:
    fontFamily: "Source Sans, sans-serif"
    fontSize: "24px"
    fontWeight: 600
    lineHeight: 1.2
  metric:
    fontFamily: "Source Sans, sans-serif"
    fontSize: "36px"
    fontWeight: 400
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
rounded:
  md: "8px"
spacing:
  sm: "8px"
  md: "16px"
components:
  sidebar:
    backgroundColor: "{colors.stand-grey}"
    textColor: "{colors.chalk}"
    width: "300px"
  select:
    backgroundColor: "{colors.pitch-night}"
    textColor: "{colors.chalk}"
    rounded: "{rounded.md}"
    typography: "{typography.label}"
  data-table:
    backgroundColor: "{colors.pitch-night}"
    textColor: "{colors.chalk}"
    rounded: "{rounded.md}"
    typography: "{typography.label}"
  metric-tile:
    textColor: "{colors.chalk}"
    typography: "{typography.metric}"
  notice-info:
    backgroundColor: "{colors.notice-bg}"
    textColor: "{colors.notice-text}"
    rounded: "{rounded.md}"
    padding: "16px"
---

# Design System: Süper Lig Predictor

## Overview

**Creative North Star: "The Analyst's Terrace"**

A fan's seat with an analyst's view. Someone who follows the league should get the answer at a glance (who wins the title, who goes down, how Saturday's match is likely to go), and someone who wants to check the work should find the method, the backtest and the bookmaker comparison one step below, in the same calm room. The app is a night-match setting: a warm near-black ground, chalk-white type, and colour used only where it carries data.

The interface is stock Streamlit, deliberately. Its familiar sidebar, tables, sliders and metric tiles are the furniture of the terrace; the character comes from the dark theme, the fixed colour meaning in every chart, and plain-spoken captions that say how each number was made. Charts drawn for the app (Plotly) and charts saved as images (matplotlib, `output/`) share one palette, so a forecast image posted elsewhere still looks like the app.

Rejected on purpose: the betting-site look (neon greens, odds tickers, "hot tips", countdown urgency), club kit colours in the interface, a light theme, and decoration (gradients, glows, icons or illustrations that carry no data).

**Key Characteristics:**
- Dark only, warm rather than blue-black.
- Numbers first: tables, percentages and expected goals lead; prose explains underneath.
- Colour is encoding, never ornament: blue is the model, orange is the market.
- Every figure carries a caption saying what it is based on and how fresh it is.
- Familiar Streamlit controls, no custom CSS.

## Colors

A warm charcoal night with chalk text and two strong data colours that always mean the same thing.

### Primary
- **Model Blue** (#3987e5): the model's forecasts in every comparison chart, the app's primary accent (selected radio, slider, focus), and the bright end of probability heatmaps. In a single-match chart it also marks the home win.
- **Market Orange** (#d95926): the betting market and the bookmakers in every comparison chart. In a single-match chart it also marks the away win.

### Secondary
- **Results Aqua** (#199e70): the results-only model in backtest charts.
- **Series Amber / Rose / Violet** (#c98500, #d55181, #9085e9): extra lines when a chart needs more series than the named ones. They follow blue, orange and aqua in the Plotly colorway. Lines that are neither the model nor the market (clubs in the title race) use only these, Chalk Soft and Aqua; the reader's own club is drawn in Chalk.

### Neutral
- **Pitch Night** (#1a1a19): page and chart background, and the low end of heatmaps.
- **Stand Grey** (#262624): the sidebar and secondary surfaces.
- **Gridline** (#2c2c2a): axes and grid lines in image charts.
- **Chalk** (#f0efec): all primary text, and the text written inside heatmap cells.
- **Chalk Soft** (#c3c2b7): tick labels and axis labels in image charts.
- **Draw Grey** (#898781): the draw outcome, the naive baseline, reference lines (zero lines, the "perfect" calibration line).
- **Heat Deep / Heat Peak** (#104281, #cde2fb): the middle of the heatmap ramp, and its brightest end in image charts.
- **Notice** (background #1e2a3d, text #85b8f8): Streamlit's info notice, used for empty states.

### Named Rules
**The Fixed Meaning Rule.** Model Blue always means the model and Market Orange always means the market; Draw Grey means a draw or a baseline. Never swap them, and never use them for anything else except home win and away win in a single-match chart. Model forecasts shown alone (a club's chances, its finishing positions) are Model Blue.

**The No Club Colours Rule.** No club's kit colours appear in the interface or charts, so no club looks favoured.

## Typography

**Font:** Source Sans (sans-serif fallback), Streamlit's default, for everything: headings, body, tables, metrics and labels. It is neutral and highly legible at small sizes, which suits dense tables of percentages.

### Hierarchy
- **Display** (700, 44px, 1.2): the page title, one per page ("Süper Lig 2026/27 forecast").
- **Headline** (600, 28px, 1.2, -0.14px): section headings inside a page ("Chance of every final position").
- **Title** (600, 24px, 1.2): the app name in the sidebar.
- **Metric** (400, 36px): the big numbers in metric tiles (win chances, expected goals).
- **Body** (400, 16px, 1.6): explanatory paragraphs and notices.
- **Label** (400, 14px, 1.6): widget labels, table cells, captions and the sidebar footnote; captions render in a muted tone.

Image charts use 10px base text, 12px bold for the value written on a bar.

## Layout

Streamlit's wide layout: a bar of page links across the top, and a 300px sidebar on the left holding the app name, the season picker and the data-freshness note, and a main column that fills the rest (96px top, 80px side padding at desktop widths). Below 768px the sidebar starts collapsed behind its toggle, the page links move into it, and the main column takes the full width. Pages flow top to bottom: title, controls, a caption explaining the basis, then the main table or chart, then sections with headline headings. On the season forecast the title is the page's main message, written from the data ("Galatasaray are favourites for the title"), and expert tools (the date look-back, the full position heatmap) sit in closed expanders at the bottom. Side-by-side comparisons use two equal columns (match charts, next-matchweek cards, backtest charts); the match predictor uses a row of five metric tiles. Vertical rhythm is Streamlit's 16px gap between blocks. Chart heights are set per chart (230px for a fixture card, 420px default, 560px ratings, 620px position heatmap); tables are sized to show every club without scrolling.

## Elevation & Depth

Flat. There are no shadows; depth comes only from tonal layering: the Stand Grey sidebar sits beside the Pitch Night page, and tables and inputs are outlined, not lifted. Plotly charts use a transparent background so they sit directly on the page.

## Shapes

Gently rounded corners (8px) on inputs, tables and notices, all Streamlit defaults. Bars are plain rectangles; markers are circles. No custom shapes or clipping.

## Components

**Navigation.** The six pages as links in a top bar (`st.navigation(position="top")`); the current page sits on a Stand Grey pill. On a phone the links move into the sidebar. The sidebar keeps the app name, the season select box and a muted caption saying when results were last added.

**Select box and multiselect.** Streamlit defaults on Pitch Night with an 8px outline; selected clubs in a multiselect appear as tags.

**Date slider.** "Forecast as of", inside the closed "Look back to an earlier date" expander at the bottom of the season forecast: a Model Blue track and thumb with the chosen date written above it in Model Blue; a help icon explains that the model only sees earlier matches. When a past date is chosen, an info notice and a "Back to today" button appear at the top.

**Data table.** The workhorse. Streamlit's dataframe with 8px outer corners and hairline row dividers; numbers right-aligned, probabilities written with the `<1%` and `>99%` rule so nothing ever shows a misleading 0% or 100%. On the season forecast, chance cells are shaded in Model Blue with opacity growing with the chance (0.08 + 0.5 × p), chances under 1% are dimmed instead, and the reader's club is marked with a faint Chalk tint. Values stay numeric so columns sort by the chance, and column widths are set so the table fits a 390px phone.

**Metric tile.** A 14px label above a 36px number, no border or background; used in rows (five across on the match predictor; on the season forecast four, 140px wide, in a wrapping row so a phone shows two per line).

**Probability heatmap.** Signature component: a grid ramping from Pitch Night through Heat Deep to Model Blue, the percentage written in Chalk in each cell (blank under 0.5%), axis labels on top. Used for final positions and for exact scores.

**Comparison bar chart.** Grouped horizontal bars, Market Orange and Model Blue side by side, value written at the bar end, legend above the chart. Used for each upcoming fixture.

**Caption.** A muted 14px line under every control or chart saying what the numbers are based on (matches played, simulations run, data date).

**Info notice.** Streamlit's blue info box (#1e2a3d background, #85b8f8 text, 8px corners, 16px padding) for empty states, written as an explanation of when data will appear.

## Do's and Don'ts

### Do:
- **Do** keep the app dark: Pitch Night (#1a1a19) page, Stand Grey (#262624) sidebar, Chalk (#f0efec) text, set in `.streamlit/config.toml`.
- **Do** draw the model in Model Blue (#3987e5) and the market or bookmakers in Market Orange (#d95926) in every chart, in the app and in `output/` images alike.
- **Do** use Draw Grey (#898781) for draws, baselines and reference lines.
- **Do** format probabilities with the shared `percent()` helper, so tiny and near-certain chances read `<1%` and `>99%`.
- **Do** put a caption under each table or chart saying what it is based on and how current it is.
- **Do** style new Plotly charts through the shared `dark()` helper and image charts through `charts.apply_theme()`.

### Don't:
- **Don't** add a light theme or light-background charts.
- **Don't** use club kit colours anywhere in the interface or charts.
- **Don't** borrow the betting-site look: no neon greens, odds tickers, "tips", "value" badges or countdown urgency.
- **Don't** add gradients, glows, shadows, icons or illustrations that carry no data.
- **Don't** give Model Blue or Market Orange any new meaning beyond model, market, home win and away win.
