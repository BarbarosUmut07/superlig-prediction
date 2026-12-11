"""What the betting market expects: goals implied by bookmaker odds.

For every match we know two markets: home/draw/away and over/under 2.5 goals.
Together they say how many goals the market expects from each side. We find
the expected goals (lambda, mu) whose Dixon-Coles score probabilities give the
same home win, away win and over 2.5 chances as the market.

These "market goals" carry information that results alone do not have:
injuries, line-ups, transfers and the opinion of a very large crowd of bettors.
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson

from predictor.model import MAX_GOALS, tau

# Low-score correction used to turn goals into probabilities; about the value
# the Dixon-Coles model finds on Süper Lig results.
RHO = -0.08

GOALS = np.arange(MAX_GOALS + 1)
X, Y = np.meshgrid(GOALS, GOALS, indexing="ij")


def no_margin(odds):
    """Turn rows of decimal odds into probabilities that sum to 1."""
    inverse = 1 / np.asarray(odds, dtype=float)
    return inverse / inverse.sum(axis=1, keepdims=True)


def market_probs(matches):
    """Return a (matches x 4) array: P(home win), P(draw), P(away win), P(over 2.5).

    Rows with missing odds are NaN.
    """
    outcome = no_margin(matches[["odds_h", "odds_d", "odds_a"]])
    over = no_margin(matches[["odds_over", "odds_under"]])[:, :1]
    return np.hstack([outcome, over])


def score_matrices(lam, mu, rho=RHO):
    """Return a (matches x 11 x 11) array: [i, x, y] = probability that match i ends x-y.

    `lam` and `mu` are arrays with the expected goals of every match.
    """
    lam = np.asarray(lam, dtype=float)[:, None, None]
    mu = np.asarray(mu, dtype=float)[:, None, None]
    matrix = poisson.pmf(X, lam) * poisson.pmf(Y, mu)
    matrix = matrix * np.maximum(tau(X, Y, lam, mu, rho), 0.0)
    return matrix / matrix.sum(axis=(1, 2), keepdims=True)


def score_probs(lam, mu, rho=RHO):
    """Return a (matches x 4) array: P(home win), P(draw), P(away win), P(over 2.5)."""
    matrix = score_matrices(lam, mu, rho)
    return np.stack([
        (matrix * (X > Y)).sum(axis=(1, 2)),
        (matrix * (X == Y)).sum(axis=(1, 2)),
        (matrix * (X < Y)).sum(axis=(1, 2)),
        (matrix * (X + Y > 2.5)).sum(axis=(1, 2)),
    ], axis=1)


def implied_goals(probs, iterations=12):
    """Return the (lambda, mu) of every row of `market_probs`, as a (matches x 2) array.

    Two unknowns, three numbers to match (home win, away win, over 2.5), so we
    minimise the squared differences; the draw follows from the other two.
    This is done for all matches at once with Gauss-Newton steps on log(goals):
    the change of the three probabilities per small change of log(lambda) and
    log(mu) (the Jacobian) tells us which step brings them closest to the market.
    """
    target = probs[:, [0, 2, 3]]
    log_goals = np.tile(np.log([1.4, 1.1]), (len(probs), 1))

    def predicted(log_goals):
        goals = np.exp(log_goals)
        return score_probs(goals[:, 0], goals[:, 1])[:, [0, 2, 3]]

    h = 1e-5
    for _ in range(iterations):
        now = predicted(log_goals)
        residual = now - target
        jacobian = np.stack([
            (predicted(log_goals + [h, 0]) - now) / h,
            (predicted(log_goals + [0, h]) - now) / h,
        ], axis=2)  # matches x 3 probabilities x 2 unknowns
        jt = np.transpose(jacobian, (0, 2, 1))
        step = np.linalg.solve(jt @ jacobian + 1e-9 * np.eye(2), (jt @ residual[:, :, None]))
        log_goals = log_goals - np.clip(step[:, :, 0], -0.5, 0.5)
    return np.exp(log_goals)


def market_goals(matches):
    """Return a table with the market's expected goals `xg_h`, `xg_a` for every match.

    Matches without both kinds of odds get NaN.
    """
    probs = market_probs(matches)
    complete = ~np.isnan(probs).any(axis=1)
    goals = np.full((len(matches), 2), np.nan)
    if complete.any():
        goals[complete] = implied_goals(probs[complete])
    return pd.DataFrame(goals, index=matches.index, columns=["xg_h", "xg_a"])


def add_market_goals(matches):
    """Return a copy of `matches` with the market goals as columns `xg_h` and `xg_a`."""
    return matches.join(market_goals(matches))


def compare_fixtures(model, fixtures):
    """Model and market side by side for upcoming `fixtures` (with xg_h, xg_a columns).

    Returns one row per fixture: expected goals and home/draw/away chances of
    the model and of the market. Fixtures without odds have NaN market values.
    """
    rows = []
    for fixture in fixtures.itertuples():
        lam, mu = model.expected_goals(fixture.home, fixture.away)
        rows.append({
            "date": fixture.date, "home": fixture.home, "away": fixture.away,
            "model_xg_h": lam, "model_xg_a": mu,
            "market_xg_h": fixture.xg_h, "market_xg_a": fixture.xg_a,
        })
    table = pd.DataFrame(rows, columns=["date", "home", "away", "model_xg_h", "model_xg_a",
                                        "market_xg_h", "market_xg_a"])
    table[["model_h", "model_d", "model_a"]] = [
        model.outcome_probs(home, away) for home, away in zip(table["home"], table["away"])]
    table[["market_h", "market_d", "market_a"]] = market_probs(fixtures)[:, :3]
    return table
