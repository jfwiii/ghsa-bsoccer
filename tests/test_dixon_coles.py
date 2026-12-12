"""Tests for dixon_coles.py — unit tests for likelihood and prediction."""

import numpy as np
import pytest

from model.dixon_coles import (
    _tau,
    _joint_pmf,
    log_likelihood_game,
    predict_matchup,
)


# ---------------------------------------------------------------------------
# tau correction
# ---------------------------------------------------------------------------

def test_tau_00():
    # tau(0,0) = 1 - lam*mu*rho
    lam, mu, rho = 2.0, 1.5, -0.1
    assert abs(_tau(0, 0, lam, mu, rho) - (1 - lam * mu * rho)) < 1e-9


def test_tau_01():
    lam, mu, rho = 2.0, 1.5, -0.1
    assert abs(_tau(0, 1, lam, mu, rho) - (1 + lam * rho)) < 1e-9


def test_tau_10():
    lam, mu, rho = 2.0, 1.5, -0.1
    assert abs(_tau(1, 0, lam, mu, rho) - (1 + mu * rho)) < 1e-9


def test_tau_11():
    lam, mu, rho = 2.0, 1.5, -0.1
    assert abs(_tau(1, 1, lam, mu, rho) - (1 - rho)) < 1e-9


def test_tau_other():
    assert _tau(3, 2, 2.0, 1.5, -0.1) == 1.0


# ---------------------------------------------------------------------------
# Joint PMF
# ---------------------------------------------------------------------------

def test_joint_pmf_sums_to_one():
    for lam, mu, rho in [(1.5, 1.2, -0.1), (3.0, 2.5, 0.0), (1.0, 1.0, 0.1)]:
        pmf = _joint_pmf(lam, mu, rho)
        assert abs(pmf.sum() - 1.0) < 1e-6, f"PMF sum={pmf.sum()} for lam={lam},mu={mu},rho={rho}"


def test_joint_pmf_non_negative():
    pmf = _joint_pmf(2.0, 1.5, -0.2)
    assert (pmf >= 0).all()


def test_joint_pmf_shape():
    pmf = _joint_pmf(2.0, 1.5, 0.0, max_goals=8)
    assert pmf.shape == (9, 9)


# ---------------------------------------------------------------------------
# Log likelihood
# ---------------------------------------------------------------------------

def test_log_likelihood_decreases_with_unlikely_score():
    """Higher-probability score should have better (less negative) LL."""
    alpha_h, beta_a, alpha_a, beta_h = 1.5, 0.8, 0.8, 1.2
    gamma, rho = 1.3, -0.05

    # Expected: lam ≈ 1.5*0.8*1.3=1.56, mu ≈ 0.8*1.2=0.96
    # Score 2-1 is near the mode; score 0-8 is very unlikely
    ll_likely = log_likelihood_game(alpha_h, beta_a, alpha_a, beta_h,
                                     gamma, rho, 2, 1, 80, False)
    ll_unlikely = log_likelihood_game(alpha_h, beta_a, alpha_a, beta_h,
                                       gamma, rho, 0, 8, 80, False)
    assert ll_likely > ll_unlikely


# ---------------------------------------------------------------------------
# predict_matchup
# ---------------------------------------------------------------------------

def _mock_dc_result(alpha_h=1.5, alpha_a=0.8, beta_h=0.9, beta_a=0.7,
                     gamma=1.2, rho=-0.05):
    return {
        "alpha": {1: alpha_h, 2: alpha_a},
        "beta": {1: beta_h, 2: beta_a},
        "gamma": gamma,
        "rho": rho,
        "rating": {1: 1.0, 2: 0.7},
    }


def test_predict_matchup_probs_sum_to_one():
    dc = _mock_dc_result()
    result = predict_matchup(1, 2, False, dc)
    total = result["p_home_win"] + result["p_draw"] + result["p_away_win"]
    assert abs(total - 1.0) < 1e-5


def test_predict_matchup_stronger_team_favored():
    dc = _mock_dc_result(alpha_h=2.0, alpha_a=0.5)  # team 1 much stronger
    result = predict_matchup(1, 2, False, dc)
    assert result["p_home_win"] > result["p_away_win"]


def test_predict_matchup_neutral_reduces_home_win():
    dc = _mock_dc_result()
    home = predict_matchup(1, 2, neutral=False, dc_result=dc)
    neutral = predict_matchup(1, 2, neutral=True, dc_result=dc)
    # Home advantage removed → home win prob should decrease
    assert neutral["p_home_win"] < home["p_home_win"]


def test_predict_matchup_duration_offset():
    """Shorter game → fewer goals → less spread in scores."""
    dc = _mock_dc_result()
    full = predict_matchup(1, 2, False, dc, duration_min=80)
    short = predict_matchup(1, 2, False, dc, duration_min=40)
    # Shorter game → higher draw probability
    assert short["p_draw"] > full["p_draw"]


# ---------------------------------------------------------------------------
# Fit: analytic gradient + strength prior
# ---------------------------------------------------------------------------

def _synthetic_games(seed=0, n_teams=12, n_games=150):
    import pandas as pd
    rng = np.random.default_rng(seed)
    strength = rng.normal(0, 0.5, n_teams)
    rows = []
    for i in range(n_games):
        h, a = rng.choice(n_teams, 2, replace=False)
        hg = rng.poisson(np.exp(0.4 + strength[h] - strength[a]))
        ag = rng.poisson(np.exp(0.3 + strength[a] - strength[h]))
        rows.append(dict(date=pd.Timestamp("2026-02-01") + pd.Timedelta(days=i // 6),
                         home_team_id=int(h) + 1, away_team_id=int(a) + 1,
                         home_goals_regulation=int(hg), away_goals_regulation=int(ag),
                         neutral_site=bool(i % 7 == 0), is_non_ghsa=False,
                         duration_used_min=80.0 if abs(hg - ag) < 7 else 60.0))
    return pd.DataFrame(rows)


def test_fit_gradient_matches_finite_differences(monkeypatch):
    from scipy.optimize import check_grad, minimize as real_minimize
    from model import dixon_coles

    errors = []

    def wrapped(fun, x0, **kw):
        f = lambda x: fun(x)[0]
        g = lambda x: fun(x)[1]
        x = x0 + np.random.default_rng(1).normal(0, 0.1, len(x0))
        x[-1] = 0.05  # rho inside bounds, non-zero so tau terms matter
        errors.append(check_grad(f, g, x, epsilon=1e-6) / max(1.0, np.linalg.norm(g(x))))
        return real_minimize(fun, x0, **kw)

    monkeypatch.setattr(dixon_coles, "minimize", wrapped)
    dixon_coles.fit(_synthetic_games(), {"ratings": {}})
    assert errors and errors[0] < 1e-4


def test_fit_stays_finite_for_unbeaten_shutout_team():
    import pandas as pd
    from model import dixon_coles

    games = _synthetic_games(seed=2)
    # Team 99 wins every game without conceding — unpenalised MLE diverges.
    extra = [dict(date=pd.Timestamp("2026-02-01") + pd.Timedelta(days=d),
                  home_team_id=99, away_team_id=(d % 12) + 1,
                  home_goals_regulation=4, away_goals_regulation=0,
                  neutral_site=False, is_non_ghsa=False, duration_used_min=80.0)
             for d in range(6)]
    games = pd.concat([games, pd.DataFrame(extra)], ignore_index=True)
    res = dixon_coles.fit(games, {"ratings": {}})
    assert np.isfinite(res["alpha"][99]) and res["alpha"][99] < 20
    assert res["beta"][99] > 0.01
    pm = predict_matchup(99, 1, False, res)
    assert 0.5 < pm["p_home_win"] < 0.999


def test_prior_center_pulls_early_fit_toward_preseason():
    from model import dixon_coles
    games = _synthetic_games(seed=3, n_teams=10, n_games=12)   # very few games
    ids = sorted(set(games.home_team_id) | set(games.away_team_id))
    flat = dixon_coles.fit(games, {"ratings": {}})
    gap = lambda r: r["rating"][ids[0]] / r["rating"][ids[1]]  # noqa: E731
    assert gap(flat) > 1                       # the few games favour ids[0]
    # preseason says the opposite: ids[0] weak, ids[1] strong
    pre = {"alpha": {t: 1.3 for t in ids}, "beta": {t: 1.3 for t in ids}}
    pre["alpha"][ids[0]], pre["beta"][ids[0]] = 0.6, 3.0
    pre["alpha"][ids[1]], pre["beta"][ids[1]] = 3.0, 0.6
    cen = dixon_coles.fit(games, {"ratings": {}}, prior_center=pre, prior_center_sigma=0.3)
    assert gap(cen) < 1                        # the preseason prior wins early on
    # with no centre for these teams the fit is unchanged
    same = dixon_coles.fit(games, {"ratings": {}}, prior_center={"alpha": {}, "beta": {}})
    assert abs(gap(same) - gap(flat)) < 1e-9


def test_gamma_prior_anchors_home_advantage_and_rho():
    from model import dixon_coles
    games = _synthetic_games(seed=5, n_teams=10, n_games=40)
    ids = sorted(set(games.home_team_id) | set(games.away_team_id))
    pre = {"alpha": {t: 1.3 for t in ids}, "beta": {t: 1.3 for t in ids},
           "gamma": 1.6, "rho": 0.12}
    free = dixon_coles.fit(games, {"ratings": {}}, prior_center=pre, prior_center_sigma=0.4)
    tied = dixon_coles.fit(games, {"ratings": {}}, prior_center=pre, prior_center_sigma=0.4,
                           prior_gamma_sigma=0.01)
    assert abs(tied["gamma"] - 1.6) < 0.05
    assert abs(tied["gamma"] - 1.6) < abs(free["gamma"] - 1.6)
    assert abs(tied["rho"] - 0.12) < abs(free["rho"] - 0.12)
    # without "gamma" in the centre the sigma is ignored
    pre.pop("gamma")
    same = dixon_coles.fit(games, {"ratings": {}}, prior_center=pre, prior_center_sigma=0.4,
                           prior_gamma_sigma=0.01)
    assert abs(same["gamma"] - free["gamma"]) < 1e-9
