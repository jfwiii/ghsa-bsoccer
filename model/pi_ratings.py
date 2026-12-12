"""
Pi ratings — Constantinou & Fenton (2013).

Reference: A. C. Constantinou & N. E. Fenton, "Determining the level of
ability of football teams by dynamic ratings based on the relative
discrepancies in scores between adversaries", Journal of Quantitative
Analysis in Sports 9(1), 37-50 (2013).

Each team carries two ratings, one for home games (R_H) and one for away
games (R_A), on a log10-style scale where 0 is league average.

  Expected goal difference of a team with rating R (b = 10, c = 3):
      g(R) = sign(R) * (b ** (|R| / c) - 1)

  Predicted goal difference for home team h vs away team a:
      gd_pred = g(R_H[h]) - g(R_A[a])

  After the game, with e = gd_obs - gd_pred (home perspective), the error is
  weighted with diminishing returns:
      psi(e) = sign(e) * c * log10(1 + |e|)

  and ratings move (lambda = learning rate, gamma = cross-venue carry-over):
      R_H[h] += lambda * psi          R_A[h] += gamma * lambda * psi
      R_A[a] -= lambda * psi          R_H[a] -= gamma * lambda * psi

Repo-specific choices:

* psi() *is* the diminishing-returns transform on the margin, so the raw goal
  difference is used — the log(1+|d|) MOV transform used by Massey is NOT
  stacked on top of it.
* NFHS mercy-rule duration offsets are kept by scaling a shortened game's
  margin to an 80-minute equivalent: gd_obs = (hg - ag) * 80 / duration.
* Neutral-site games use the average of each team's home and away ratings for
  prediction; the update is split equally across both of a team's ratings, so
  the total rating movement equals that of a venue game (lambda*(1+gamma)*psi).
* Between seasons every rating is regressed a fraction r toward the pool mean
  (separately for home and away ratings, so league home advantage survives).
  New teams enter at the pool-mean home/away ratings.

Feeding the Monte Carlo (see match_rates): Poisson rates (lam, mu) are chosen
so that lam - mu equals Pi's predicted goal difference, while lam + mu equals
the scoring total from league/class averages.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

B = 10.0  # log base of the rating scale
C = 3.0   # rating units per factor-of-b in expected goal difference

FULL_GAME_MIN = 80.0
MIN_RATE = 0.10  # floor on a Poisson rate (goals / 80 min) when gd ~ total


# ---------------------------------------------------------------------------
# Core formulas
# ---------------------------------------------------------------------------

def expected_gd(rating: float) -> float:
    """Expected goal difference (vs an average team) for a rating."""
    return math.copysign(B ** (abs(rating) / C) - 1.0, rating)


def weighted_error(error: float) -> float:
    """psi(e): diminishing-returns weighting of a prediction error."""
    return math.copysign(C * math.log10(1.0 + abs(error)), error)


def duration_scaled_gd(home_goals: float, away_goals: float,
                       duration_min: Optional[float]) -> float:
    """Goal difference rescaled to an 80-minute equivalent (NFHS mercy rule)."""
    gd = float(home_goals) - float(away_goals)
    if duration_min is None or not np.isfinite(duration_min) or duration_min <= 0:
        return gd
    if duration_min >= FULL_GAME_MIN:
        return gd
    return gd * FULL_GAME_MIN / float(duration_min)


# ---------------------------------------------------------------------------
# Parameters & state
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PiParams:
    lam: float = 0.035          # learning rate (paper: 0.035)
    gamma: float = 0.7          # home<->away carry-over (paper: 0.7)
    season_regression: float = 0.25  # fraction pulled toward mean between seasons


@dataclass
class PiRatings:
    params: PiParams = field(default_factory=PiParams)
    home: dict[int, float] = field(default_factory=dict)
    away: dict[int, float] = field(default_factory=dict)

    # -- pool statistics -----------------------------------------------------
    def mean_home(self) -> float:
        return float(np.mean(list(self.home.values()))) if self.home else 0.0

    def mean_away(self) -> float:
        return float(np.mean(list(self.away.values()))) if self.away else 0.0

    def ensure(self, tid: int) -> None:
        if tid not in self.home:
            self.home[tid] = self.mean_home()
            self.away[tid] = self.mean_away()

    def _get(self, tid: int) -> tuple[float, float]:
        if tid in self.home:
            return self.home[tid], self.away[tid]
        return self.mean_home(), self.mean_away()

    def overall(self, tid: int) -> float:
        """Venue-neutral rating: average of home and away ratings."""
        h, a = self._get(tid)
        return 0.5 * (h + a)

    # -- prediction ----------------------------------------------------------
    def venue_ratings(self, h: int, a: int, neutral: bool) -> tuple[float, float]:
        if neutral:
            return self.overall(h), self.overall(a)
        return self._get(h)[0], self._get(a)[1]

    def predict_gd(self, h: int, a: int, neutral: bool = False) -> float:
        r_h, r_a = self.venue_ratings(h, a, neutral)
        return expected_gd(r_h) - expected_gd(r_a)

    # -- update --------------------------------------------------------------
    def update(self, h: int, a: int, gd_obs: float, neutral: bool = False) -> float:
        """Update ratings with one result. Returns the prediction error e."""
        self.ensure(h)
        self.ensure(a)
        e = gd_obs - self.predict_gd(h, a, neutral)
        self.apply_error(h, a, e, neutral)
        return e

    def apply_error(self, h: int, a: int, e: float, neutral: bool) -> None:
        """Move both teams' ratings for a home-perspective prediction error e."""
        step = self.params.lam * weighted_error(e)
        g = self.params.gamma
        if neutral:
            split = step * (1.0 + g) / 2.0
            self.home[h] += split
            self.away[h] += split
            self.home[a] -= split
            self.away[a] -= split
        else:
            self.home[h] += step
            self.away[h] += g * step
            self.away[a] -= step
            self.home[a] -= g * step

    # -- season boundary -----------------------------------------------------
    def new_season(self, regression: Optional[float] = None) -> None:
        """Regress all ratings a fraction r toward the pool mean."""
        r = self.params.season_regression if regression is None else regression
        if not self.home or r <= 0:
            return
        mh, ma = self.mean_home(), self.mean_away()
        for tid in self.home:
            self.home[tid] = mh + (1.0 - r) * (self.home[tid] - mh)
            self.away[tid] = ma + (1.0 - r) * (self.away[tid] - ma)


# ---------------------------------------------------------------------------
# Running over game tables
# ---------------------------------------------------------------------------

def _model_games(games_df: pd.DataFrame) -> pd.DataFrame:
    """Games usable by the rating models (same filter as Dixon-Coles)."""
    df = games_df.dropna(subset=["home_team_id", "away_team_id",
                                 "home_goals_regulation", "away_goals_regulation"])
    if "is_non_ghsa" in df.columns:
        df = df[~df["is_non_ghsa"].fillna(False).astype(bool)]
    return df.sort_values("date", kind="stable")


def iter_game_days(games_df: pd.DataFrame) -> Iterable[tuple[pd.Timestamp, pd.DataFrame]]:
    df = _model_games(games_df)
    for d, day in df.groupby(df["date"].dt.normalize(), sort=True):
        yield d, day


def game_gd(row) -> float:
    dur = row.get("duration_used_min") if hasattr(row, "get") else None
    return duration_scaled_gd(row["home_goals_regulation"],
                              row["away_goals_regulation"],
                              None if dur is None or pd.isna(dur) else float(dur))


def update_day(pi: PiRatings, day: pd.DataFrame) -> None:
    """
    Apply one day's games. Each game is predicted from the ratings as they
    stood at the start of the day so same-day ordering does not matter.
    """
    records = day.to_dict("records")
    # Register newcomers first so their starting ratings don't depend on
    # which same-day games happen to be processed before them.
    mh, ma = pi.mean_home(), pi.mean_away()
    for row in records:
        for tid in (int(row["home_team_id"]), int(row["away_team_id"])):
            if tid not in pi.home:
                pi.home[tid], pi.away[tid] = mh, ma
    snapshot = PiRatings(pi.params, dict(pi.home), dict(pi.away))
    for row in records:
        h, a = int(row["home_team_id"]), int(row["away_team_id"])
        neutral = bool(row.get("neutral_site") or False)
        e = game_gd(row) - snapshot.predict_gd(h, a, neutral)
        pi.apply_error(h, a, e, neutral)


def run_season(pi: PiRatings, games_df: pd.DataFrame,
               on_day: Optional[Callable[[pd.Timestamp, pd.DataFrame, PiRatings], None]] = None
               ) -> PiRatings:
    """
    Walk through a season day by day. on_day(date, games, pi) is called with
    the ratings *before* that day's games are applied (for walk-forward
    prediction), then the day's results are applied.
    """
    for d, day in iter_game_days(games_df):
        if on_day is not None:
            on_day(d, day, pi)
        update_day(pi, day)
    return pi


def fit(seasons: list[pd.DataFrame], params: PiParams = PiParams()) -> PiRatings:
    """Fit Pi ratings over seasons in chronological order (warm-up + current)."""
    pi = PiRatings(params)
    for i, season in enumerate(seasons):
        if i > 0:
            pi.new_season()
        run_season(pi, season)
    return pi


# ---------------------------------------------------------------------------
# Scoring totals (league / class averages) and Monte Carlo rates
# ---------------------------------------------------------------------------

class ScoringTotals:
    """
    Running average of total goals per 80 minutes, league-wide and by class.

    A game counts toward a class if either team belongs to it (once per team
    in the class). Totals are duration-scaled, matching the Dixon-Coles rate
    convention.
    """

    def __init__(self, team_class: Optional[dict[int, str]] = None):
        self.team_class = team_class or {}
        self._sum = 0.0
        self._n = 0
        self._cls_sum: dict[str, float] = {}
        self._cls_n: dict[str, int] = {}

    def add_games(self, games_df: pd.DataFrame) -> "ScoringTotals":
        df = _model_games(games_df)
        if df.empty:
            return self
        dur = df.get("duration_used_min", pd.Series(FULL_GAME_MIN, index=df.index))
        dur = dur.fillna(FULL_GAME_MIN).astype(float).clip(lower=1.0)
        tot = ((df["home_goals_regulation"] + df["away_goals_regulation"]).astype(float)
               * FULL_GAME_MIN / dur)
        self._sum += float(tot.sum())
        self._n += int(len(tot))
        for tid_col in ("home_team_id", "away_team_id"):
            for tid, t in zip(df[tid_col].astype(int), tot):
                cls = self.team_class.get(tid)
                if cls:
                    self._cls_sum[cls] = self._cls_sum.get(cls, 0.0) + float(t)
                    self._cls_n[cls] = self._cls_n.get(cls, 0) + 1
        return self

    @property
    def league(self) -> float:
        return self._sum / self._n if self._n else 4.6

    def for_class(self, cls: Optional[str]) -> float:
        n = self._cls_n.get(cls or "", 0)
        return self._cls_sum[cls] / n if n else self.league

    def matchup(self, h: int, a: int) -> float:
        return 0.5 * (self.for_class(self.team_class.get(h))
                      + self.for_class(self.team_class.get(a)))

    def to_dict(self) -> dict:
        return {
            "league": self.league,
            "by_class": {c: self._cls_sum[c] / self._cls_n[c] for c in self._cls_n},
            "team_class": dict(self.team_class),
        }


def rates_from_gd(gd: float, total: float, floor: float = MIN_RATE) -> tuple[float, float]:
    """
    Poisson rates with lam - mu == gd and lam + mu == total where possible.
    If |gd| exceeds what the total allows, the weaker side sits at `floor`
    and the difference is kept exact (the total rises instead).
    """
    total = max(float(total), 2.0 * floor)
    if abs(gd) <= total - 2.0 * floor:
        return (total + gd) / 2.0, (total - gd) / 2.0
    if gd > 0:
        return floor + gd, floor
    return floor, floor - gd


def to_model(pi: PiRatings, totals: ScoringTotals, rho: float = 0.0) -> dict:
    """
    Package Pi ratings as a model dict consumable by model.simulate.
    """
    tids = sorted(pi.home)
    return {
        "model": "pi",
        "home": dict(pi.home),
        "away": dict(pi.away),
        "default_home": pi.mean_home(),
        "default_away": pi.mean_away(),
        "rating": {t: pi.overall(t) for t in tids},
        "totals": totals.to_dict(),
        "rho": float(rho),
        "params": {"lam": pi.params.lam, "gamma": pi.params.gamma,
                   "season_regression": pi.params.season_regression},
        "team_ids": tids,
    }


def match_rates(model: dict, team_h: int, team_a: int, neutral: bool) -> tuple[float, float]:
    """(lam, mu) expected goals per 80 min for a Pi model dict."""
    home, away = model["home"], model["away"]
    dh, da = model.get("default_home", 0.0), model.get("default_away", 0.0)
    if neutral:
        r_h = 0.5 * (home.get(team_h, dh) + away.get(team_h, da))
        r_a = 0.5 * (home.get(team_a, dh) + away.get(team_a, da))
    else:
        r_h = home.get(team_h, dh)
        r_a = away.get(team_a, da)
    gd = expected_gd(r_h) - expected_gd(r_a)

    t = model["totals"]
    by_class, tc = t.get("by_class", {}), t.get("team_class", {})
    league = t.get("league", 4.6)
    total = 0.5 * (by_class.get(tc.get(team_h), league) + by_class.get(tc.get(team_a), league))
    return rates_from_gd(gd, total)
