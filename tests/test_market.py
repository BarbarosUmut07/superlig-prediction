"""Tests for predictor/market.py."""

import numpy as np
import pandas as pd
import pytest

from predictor import market


def test_no_margin_probabilities_sum_to_one():
    probs = market.no_margin([[2.0, 3.4, 3.6], [1.9, 1.9, np.nan]])
    assert probs[0].sum() == pytest.approx(1.0)
    assert np.isnan(probs[1]).all()


def test_score_probs_are_consistent():
    probs = market.score_probs([1.5, 0.8], [1.0, 2.2])
    assert probs[:, :3].sum(axis=1) == pytest.approx([1.0, 1.0])
    assert probs[0, 0] > probs[0, 2]  # more expected goals, more likely to win
    assert probs[1, 0] < probs[1, 2]
    assert probs[1, 3] > probs[0, 3]  # 3.0 expected goals: over 2.5 more likely than at 2.5


def test_implied_goals_recovers_the_expected_goals():
    true_goals = np.array([[1.5, 1.0], [0.7, 2.1], [2.8, 0.4], [1.1, 1.1]])
    probs = market.score_probs(true_goals[:, 0], true_goals[:, 1])
    assert market.implied_goals(probs) == pytest.approx(true_goals, rel=1e-3)


def test_market_goals_from_odds():
    matches = pd.DataFrame({
        "odds_h": [1.30, 4.50, 2.10], "odds_d": [5.50, 3.60, 3.30],
        "odds_a": [10.0, 1.80, 3.50], "odds_over": [1.50, 1.90, np.nan],
        "odds_under": [2.60, 1.95, np.nan],
    })
    goals = market.market_goals(matches)
    assert goals.loc[0, "xg_h"] > 2 * goals.loc[0, "xg_a"]  # a clear home favourite
    assert goals.loc[1, "xg_h"] < goals.loc[1, "xg_a"]      # an away favourite
    assert goals.loc[2].isna().all()                        # no over/under odds


def test_compare_fixtures_shows_model_and_market(league):
    from predictor.model import DixonColes
    model = DixonColes().fit(league)
    fixtures = pd.DataFrame({
        "date": pd.to_datetime(["2003-08-01", "2003-08-02"]),
        "home": ["Ada", "Fer"], "away": ["Fer", "Ada"],
        "odds_h": [1.3, 6.0], "odds_d": [5.5, 4.2], "odds_a": [10.0, 1.5],
        "odds_over": [1.5, 1.7], "odds_under": [2.6, 2.1],
    }).join(pd.DataFrame({"xg_h": [2.5, 0.9], "xg_a": [0.6, 1.9]}))
    table = market.compare_fixtures(model, fixtures)
    for who in ("model", "market"):
        probs = table[[f"{who}_h", f"{who}_d", f"{who}_a"]].to_numpy()
        assert probs.sum(axis=1) == pytest.approx([1.0, 1.0])
    assert table.loc[0, "model_h"] > table.loc[0, "model_a"]  # Ada is the strongest club
    assert table.loc[1, "market_a"] > table.loc[1, "market_h"]
