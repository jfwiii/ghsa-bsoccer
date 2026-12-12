"""
Preseason ratings: carry last season's Dixon-Coles strengths into a new season.

Each returning team's log attack and log defence are pulled toward the mean of
its *new* class (classes change at reclassification):

    log a_pre = m_a(class) + k · (log a_prev − m_a(class))      (same for defence)

k is the carry-over: 1 keeps last season's rating, 0 makes every team its
class average. A team with no rating last season (new program, or one with too
few games) starts at a low percentile of its new class — new programs are
usually weak.

Choosing k: year-to-year persistence is symmetric in time, so regressing the
2025-26 final ratings by k and predicting *earlier* state-playoff games
(2024-25, 2023-24 — same classification cycle) measures how much of a final
rating survives a year; `calibrate_carryover` grid-searches k that way. Those
are playoff games between teams of the same class, so it checks separation
within a class, the thing a preseason class ranking needs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd

DEFAULT_CARRYOVER = 0.65
NEWCOMER_QUANTILE = 0.25        # new programs start at this percentile of their class
# In-season fits lean on the preseason through dixon_coles.fit's prior_center.
# Tuned by scripts/backtest_prior.py (2025-26 walk-forward, data/prior_backtest.json).
PRIOR_SIGMA = 0.4               # sd of each team's log attack/defence around its preseason value
PRIOR_GAMMA_SIGMA = 0.02        # sd of log home advantage around the preseason's


@dataclass
class PreseasonParams:
    carryover: float = DEFAULT_CARRYOVER
    newcomer_quantile: float = NEWCOMER_QUANTILE


def model_from_ratings(prev: dict) -> dict:
    """A Dixon-Coles model dict (as model.simulate expects) from a ratings.json."""
    hp = prev.get("hyperparams", {})
    alpha = {int(t["team_id"]): float(t["attack"]) for t in prev["teams"]
             if t.get("attack") and t.get("defense")}
    beta = {int(t["team_id"]): float(t["defense"]) for t in prev["teams"]
            if t.get("attack") and t.get("defense")}
    return {"alpha": alpha, "beta": beta,
            "gamma": math.exp(hp.get("home_advantage_log", 0.0)),
            "rho": hp.get("rho", 0.0),
            "rating": {t: math.sqrt(alpha[t] / beta[t]) for t in alpha}}


def prior_from_json(pre: dict) -> Optional[dict]:
    """
    The prior_center for dixon_coles.fit from a published preseason.json
    (None when it has no team strengths).
    """
    teams = [t for t in pre.get("teams", []) if t.get("attack") and t.get("defense")]
    if not teams:
        return None
    out = {"alpha": {int(t["team_id"]): float(t["attack"]) for t in teams},
           "beta": {int(t["team_id"]): float(t["defense"]) for t in teams}}
    if pre.get("home_advantage_log") is not None:
        out["gamma"] = math.exp(float(pre["home_advantage_log"]))
    if pre.get("rho") is not None:
        out["rho"] = float(pre["rho"])
    return out


def regress(model: dict, team_class: dict[int, str], k: float,
            teams: Optional[Iterable[int]] = None,
            newcomer_quantile: float = NEWCOMER_QUANTILE) -> dict:
    """
    Preseason model for `teams` (default: every rated team), classes from
    `team_class`. Class means come from that class's returning teams; a class
    with none falls back to the statewide mean.
    """
    la = {t: math.log(a) for t, a in model["alpha"].items()}
    lb = {t: math.log(b) for t, b in model["beta"].items()}
    teams = list(teams) if teams is not None else list(la)
    all_a, all_b = np.mean(list(la.values())), np.mean(list(lb.values()))

    by_class: dict[str, list[int]] = {}
    for t in teams:
        if t in la:
            by_class.setdefault(team_class.get(t, ""), []).append(t)
    means, low = {}, {}
    for c, ts in by_class.items():
        a = np.array([la[t] for t in ts]); b = np.array([lb[t] for t in ts])
        means[c] = (float(a.mean()), float(b.mean()))
        # a newcomer: low attack, leaky defence (rating at the class's low quantile)
        r = a - b
        cut = np.quantile(r, newcomer_quantile)
        near = np.argsort(np.abs(r - cut))[:max(1, len(r) // 10)]
        low[c] = (float(a[near].mean()), float(b[near].mean()))

    alpha, beta, carried = {}, {}, {}
    for t in teams:
        c = team_class.get(t, "")
        ma, mb = means.get(c, (all_a, all_b))
        if t in la:
            a_pre = ma + k * (la[t] - ma)
            b_pre = mb + k * (lb[t] - mb)
            carried[t] = True
        else:
            a_new, b_new = low.get(c, (all_a, all_b))
            a_pre = ma + k * (a_new - ma)
            b_pre = mb + k * (b_new - mb)
            carried[t] = False
        alpha[t], beta[t] = math.exp(a_pre), math.exp(b_pre)
    return {**{k_: v for k_, v in model.items() if k_ not in ("alpha", "beta", "rating")},
            "alpha": alpha, "beta": beta,
            "rating": {t: math.sqrt(alpha[t] / beta[t]) for t in alpha},
            "carried": carried, "carryover": k}


def calibrate_carryover(model: dict, team_class: dict[int, str],
                        games: pd.DataFrame,
                        ks: Iterable[float] = tuple(np.round(np.arange(0.0, 1.01, 0.05), 2))
                        ) -> pd.DataFrame:
    """
    Winner log loss / Brier of each carry-over k on `games` (rows with
    home_team_id, away_team_id, home_goals, away_goals, neutral). Shootout
    results count as the credited winner. Only games between two rated teams.
    """
    from model.simulate import _win_prob

    # Pull each team toward the class it played in *that* season (its bracket),
    # as the forward preseason does with the new season's classes.
    team_class = dict(team_class)
    for _, r in games.dropna(subset=["home_team_id", "away_team_id"]).iterrows():
        if "bracket" in r:
            team_class[int(r.home_team_id)] = team_class[int(r.away_team_id)] = r["bracket"]

    g = games.dropna(subset=["home_team_id", "away_team_id"]).copy()
    g = g[g.home_team_id.astype(int).isin(model["alpha"]) & g.away_team_id.astype(int).isin(model["alpha"])]
    y = (g.home_goals.astype(int) > g.away_goals.astype(int)).astype(float).values
    rows = []
    for k in ks:
        pre = regress(model, team_class, float(k))
        cache: dict = {}
        p = np.array([_win_prob(int(h), int(a), bool(n), pre, cache)
                      for h, a, n in zip(g.home_team_id, g.away_team_id, g.neutral_site)])
        p = np.clip(p, 1e-6, 1 - 1e-6)
        rows.append({"carryover": float(k), "n": len(y),
                     "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                     "brier": float(np.mean((p - y) ** 2)),
                     "accuracy": float(np.mean((p > 0.5) == (y == 1)))})
    return pd.DataFrame(rows)
