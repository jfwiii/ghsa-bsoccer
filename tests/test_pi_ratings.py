"""Tests for model/pi_ratings.py and the Pi path through simulate.py."""

import math

import numpy as np
import pandas as pd
import pytest

from model import pi_ratings as pr
from model import simulate as sim
from model.evaluate import log_loss_categorical, ranked_probability_score


def test_expected_gd_and_weighted_error_formulas():
    assert pr.expected_gd(0.0) == 0.0
    assert pr.expected_gd(3.0) == pytest.approx(9.0)       # 10^(3/3) - 1
    assert pr.expected_gd(-1.5) == pytest.approx(-(10 ** 0.5 - 1))
    assert pr.weighted_error(9.0) == pytest.approx(3.0)    # 3*log10(10)
    assert pr.weighted_error(-9.0) == pytest.approx(-3.0)
    assert pr.weighted_error(0.0) == 0.0


def test_update_matches_paper_rule():
    pi = pr.PiRatings(pr.PiParams(lam=0.1, gamma=0.5))
    e = pi.update(1, 2, gd_obs=3.0, neutral=False)
    assert e == pytest.approx(3.0)                         # both start at 0
    step = 0.1 * 3 * math.log10(4)
    assert pi.home[1] == pytest.approx(step)
    assert pi.away[1] == pytest.approx(0.5 * step)
    assert pi.away[2] == pytest.approx(-step)
    assert pi.home[2] == pytest.approx(-0.5 * step)
    # zero-sum across all ratings
    assert sum(pi.home.values()) + sum(pi.away.values()) == pytest.approx(0.0)


def test_neutral_uses_average_and_splits_update():
    pi = pr.PiRatings(pr.PiParams(lam=0.1, gamma=0.5))
    pi.home.update({1: 1.0, 2: 0.0})
    pi.away.update({1: 0.2, 2: 0.0})
    assert pi.predict_gd(1, 2, neutral=True) == pytest.approx(pr.expected_gd(0.6))
    assert pi.predict_gd(1, 2, neutral=False) == pytest.approx(pr.expected_gd(1.0))

    before_h, before_a = pi.home[1], pi.away[1]
    e = pi.update(1, 2, gd_obs=5.0, neutral=True)
    step = 0.1 * pr.weighted_error(e)
    split = step * 1.5 / 2
    assert pi.home[1] - before_h == pytest.approx(split)
    assert pi.away[1] - before_a == pytest.approx(split)


def test_duration_scaling_of_margin():
    assert pr.duration_scaled_gd(10, 0, 50) == pytest.approx(16.0)
    assert pr.duration_scaled_gd(2, 1, 80) == 1.0
    assert pr.duration_scaled_gd(2, 1, None) == 1.0


def test_season_regression_toward_mean():
    pi = pr.PiRatings(pr.PiParams(season_regression=0.5))
    pi.home.update({1: 1.0, 2: -1.0, 3: 0.3})
    pi.away.update({1: 0.5, 2: -0.5, 3: 0.3})
    mh = pi.mean_home()
    pi.new_season()
    assert pi.home[1] == pytest.approx(mh + 0.5 * (1.0 - mh))
    assert pi.mean_home() == pytest.approx(mh)


def test_rates_from_gd_preserves_difference_and_total():
    lam, mu = pr.rates_from_gd(1.2, 4.0)
    assert lam - mu == pytest.approx(1.2)
    assert lam + mu == pytest.approx(4.0)
    # very lopsided: difference kept exactly, weaker side floored
    lam, mu = pr.rates_from_gd(-7.0, 4.0)
    assert lam == pytest.approx(pr.MIN_RATE)
    assert mu - lam == pytest.approx(7.0)


def _games(rows):
    df = pd.DataFrame(rows, columns=["date", "home_team_id", "away_team_id",
                                     "home_goals_regulation", "away_goals_regulation",
                                     "neutral_site", "duration_used_min"])
    df["date"] = pd.to_datetime(df["date"])
    df["is_non_ghsa"] = False
    return df


def test_same_day_order_does_not_matter():
    rows = [("2026-02-10", 1, 2, 3, 0, False, 80), ("2026-02-10", 1, 3, 0, 1, False, 80)]
    a = pr.run_season(pr.PiRatings(), _games(rows))
    b = pr.run_season(pr.PiRatings(), _games(rows[::-1]))
    assert a.home == pytest.approx(b.home)
    assert a.away == pytest.approx(b.away)


def test_pi_model_feeds_simulation():
    rows = [("2026-02-%02d" % d, 1, 2, 3, 0, False, 80) for d in range(1, 20)]
    rows += [("2026-02-%02d" % d, 3, 4, 1, 1, False, 80) for d in range(1, 20)]
    games = _games(rows)
    pi = pr.fit([games])
    totals = pr.ScoringTotals({1: "AA", 2: "AA", 3: "AA", 4: "AA"}).add_games(games)
    model = pr.to_model(pi, totals)

    lam, mu = sim._match_rates(1, 2, True, model)
    assert lam - mu == pytest.approx(pi.predict_gd(1, 2, neutral=True))
    p = sim._win_prob(1, 2, True, model, {})
    assert 0.5 < p < 1.0
    assert sim._win_prob(2, 1, True, model, {}) == pytest.approx(1 - p, abs=1e-9)

    bracket = {"bracket": "T", "rounds": [{"round": 1, "matchups": [
        {"top_team_id": 1, "bottom_team_id": 4}, {"top_team_id": 2, "bottom_team_id": 3}]}]}
    out = sim.simulate_bracket(bracket, model, n_sims=2000)
    champ = {t["team_id"]: t["round_probabilities"]["Champ"] for t in out["teams"]}
    assert sum(champ.values()) == pytest.approx(1.0, abs=1e-9)
    assert champ[1] == max(champ.values())


def test_rps_and_categorical_log_loss():
    probs = np.array([[1.0, 0.0, 0.0], [0.2, 0.3, 0.5]])
    y = np.array([0, 2])
    rps = ranked_probability_score(probs, y)
    assert rps[0] == pytest.approx(0.0)
    assert rps[1] == pytest.approx((0.2 ** 2 + 0.5 ** 2) / 2)
    assert log_loss_categorical(probs, y)[1] == pytest.approx(-math.log(0.5))
