"""
Walk-forward backtest: Pi ratings vs Dixon-Coles.

Every game is predicted using only results from earlier dates:

* Pi: ratings warmed up on prior seasons (regressed toward the mean at each
  season boundary), then updated day by day through the test season.
* Dixon-Coles: refit on the current season's games before date d every
  `dc_refit_days` days — the same current-season-only fit production uses.

Both models are scored on the same games with the same probability pipeline
the bracket Monte Carlo uses (model.simulate._win_prob: regulation + OT + PK).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from model import dixon_coles, massey, pi_ratings
from model import simulate as sim
from model.evaluate import log_loss_categorical, ranked_probability_score
from model.pi_ratings import PiParams, PiRatings, ScoringTotals

log = logging.getLogger(__name__)

PRED_COLS = ["p_home_reg", "p_draw_reg", "p_away_reg", "p_home_game", "gd_pred"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def games_from_ratings_json(path: str | Path) -> tuple[pd.DataFrame, dict[int, str]]:
    """
    Rebuild a season's games table from a published ratings.json.

    The per-team schedules carry date, opponent, venue (H/A/N) and the
    GHSA-reported score. Durations are imputed from margin exactly as the
    normalizer does when MaxPreps halftime data is absent.
    """
    from pipeline.normalize import impute_duration_minutes

    data = json.loads(Path(path).read_text())
    team_class = {int(t["team_id"]): t.get("class") or "" for t in data["teams"]}
    rows: dict[tuple, dict] = {}
    for t in data["teams"]:
        tid = int(t["team_id"])
        for s in t.get("schedule", []):
            opp = int(s["opponent_id"])
            key = (s["date"], min(tid, opp), max(tid, opp))
            if key in rows:
                continue
            if s["home_away"] == "A":
                h, a, hg, ag = opp, tid, s["goals_against"], s["goals_for"]
            else:
                h, a, hg, ag = tid, opp, s["goals_for"], s["goals_against"]
            rows[key] = {
                "date": s["date"],
                "home_team_id": h,
                "away_team_id": a,
                "home_goals": hg,
                "away_goals": ag,
                "home_goals_regulation": hg,
                "away_goals_regulation": ag,
                "neutral_site": s["home_away"] == "N",
                "is_non_ghsa": h < 0 or a < 0,
                "duration_used_min": impute_duration_minutes(abs(hg - ag)),
            }
    df = pd.DataFrame(list(rows.values()))
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date", kind="stable").reset_index(drop=True), team_class


def load_season(path: str | Path) -> tuple[pd.DataFrame, dict[int, str]]:
    """Load a season from ratings.json or games.parquet (+ sibling teams.parquet)."""
    path = Path(path)
    if path.suffix == ".json":
        return games_from_ratings_json(path)
    games = pd.read_parquet(path)
    games["date"] = pd.to_datetime(games["date"])
    team_class: dict[int, str] = {}
    teams_path = path.with_name(path.name.replace("games", "teams"))
    if teams_path != path and teams_path.exists():
        teams = pd.read_parquet(teams_path)
        team_class = {int(r.team_id): r["class"] for _, r in teams.iterrows()}
    return games, team_class


# ---------------------------------------------------------------------------
# Probability helpers (shared by both models)
# ---------------------------------------------------------------------------

def _predict_games(model: dict, day: pd.DataFrame) -> list[dict]:
    g = sim.MAX_GOALS + 1
    pmf_cache: dict = {}
    out = []
    for row in day.to_dict("records"):
        h, a = int(row["home_team_id"]), int(row["away_team_id"])
        neutral = bool(row.get("neutral_site") or False)
        mat = sim._get_flat_pmf(h, a, neutral, model, 1.0, pmf_cache).reshape(g, g)
        p_h = float(np.tril(mat, -1).sum())
        p_a = float(np.triu(mat, 1).sum())
        lam, mu = sim._match_rates(h, a, neutral, model)
        out.append({
            "p_home_reg": p_h,
            "p_draw_reg": max(0.0, 1.0 - p_h - p_a),
            "p_away_reg": p_a,
            "p_home_game": sim._win_prob(h, a, neutral, model, pmf_cache),
            "gd_pred": lam - mu,
        })
    return out


def _attach(day: pd.DataFrame, preds: list[dict]) -> pd.DataFrame:
    out = day.copy()
    for c in PRED_COLS:
        out[c] = [p[c] for p in preds]
    return out


# ---------------------------------------------------------------------------
# Walk-forward runners
# ---------------------------------------------------------------------------

def pi_walk_forward(test_games: pd.DataFrame,
                    params: PiParams,
                    team_class: dict[int, str],
                    history: Optional[list[pd.DataFrame]] = None,
                    rho: float = 0.0,
                    with_probs: bool = True) -> pd.DataFrame:
    """Predict each test-season game with Pi ratings as of the previous day."""
    history = history or []
    pi = pi_ratings.fit(history, params) if history else PiRatings(params)
    if history:
        pi.new_season()
    totals = ScoringTotals(team_class)
    if history:
        totals.add_games(history[-1])

    frames: list[pd.DataFrame] = []

    def on_day(d, day, state: PiRatings):
        if with_probs:
            model = pi_ratings.to_model(state, totals, rho=rho)
            frames.append(_attach(day, _predict_games(model, day)))
        else:
            out = day.copy()
            out["gd_pred"] = [state.predict_gd(int(r.home_team_id), int(r.away_team_id),
                                               bool(r.neutral_site))
                              for r in day.itertuples()]
            frames.append(out)
        totals.add_games(day)

    pi_ratings.run_season(pi, test_games, on_day=on_day)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


_UNSET = object()


def dc_walk_forward(test_games: pd.DataFrame,
                    refit_days: int = 1,
                    min_train_games: int = 50,
                    strength_prior_sigma=_UNSET) -> pd.DataFrame:
    """Predict each game with a Dixon-Coles fit on earlier current-season games.

    strength_prior_sigma: passed to dixon_coles.fit (None = unregularised);
    omitted → the module default.
    """
    fit_kw = {} if strength_prior_sigma is _UNSET else {"strength_prior_sigma": strength_prior_sigma}
    df = pi_ratings._model_games(test_games)
    frames: list[pd.DataFrame] = []
    dc_result: Optional[dict] = None
    last_fit: Optional[pd.Timestamp] = None
    for d, day in df.groupby(df["date"].dt.normalize(), sort=True):
        if last_fit is None or (d - last_fit).days >= refit_days:
            train = df[df["date"] < d]
            if len(train) >= min_train_games:
                log.info("DC refit as of %s on %d games", d.date(), len(train))
                m = massey.fit(train, None)
                dc_result = dixon_coles.fit(train, m, **fit_kw)
                last_fit = d
        if dc_result is None:
            continue
        frames.append(_attach(day, _predict_games(dc_result, day)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def outcome_index(df: pd.DataFrame) -> np.ndarray:
    """0 = home win, 1 = draw, 2 = away win (reported score)."""
    hg = df["home_goals_regulation"].astype(int).values
    ag = df["away_goals_regulation"].astype(int).values
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))


def per_game_scores(pred: pd.DataFrame) -> pd.DataFrame:
    """Per-game loss columns used for metrics and paired comparisons."""
    y = outcome_index(pred)
    probs = pred[["p_home_reg", "p_draw_reg", "p_away_reg"]].values
    p = np.clip(pred["p_home_game"].values, 1e-7, 1 - 1e-7)
    decisive = y != 1
    home_won = (y == 0).astype(float)
    gd_obs = (pred["home_goals_regulation"] - pred["away_goals_regulation"]).astype(float)
    return pd.DataFrame({
        "decisive": decisive,
        "winner_ll": np.where(decisive, -(home_won * np.log(p) + (1 - home_won) * np.log(1 - p)), np.nan),
        "winner_brier": np.where(decisive, (p - home_won) ** 2, np.nan),
        "rps3": ranked_probability_score(probs, y),
        "ll3": log_loss_categorical(probs, y),
        "gd_abs_err": (gd_obs - pred["gd_pred"]).abs().values,
    }, index=pred.index)


def summarize(scores: pd.DataFrame) -> dict:
    return {
        "n_games": int(len(scores)),
        "n_decisive": int(scores["decisive"].sum()),
        "winner_log_loss": float(np.nanmean(scores["winner_ll"])),
        "winner_brier": float(np.nanmean(scores["winner_brier"])),
        "rps_3way": float(scores["rps3"].mean()),
        "log_loss_3way": float(scores["ll3"].mean()),
        "gd_median_abs_err": float(scores["gd_abs_err"].median()),
    }


def paired_diff(a: pd.Series, b: pd.Series) -> dict:
    """Mean of (a - b) over games scored by both, with a standard error."""
    d = (a - b).dropna()
    return {"mean": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))), "n": int(len(d))}


def calibration_table(pred: pd.DataFrame, bins: int = 10) -> list[dict]:
    y = outcome_index(pred)
    mask = y != 1
    p = pred["p_home_game"].values[mask]
    won = (y[mask] == 0).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum():
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()),
                         "mean_pred": float(p[m].mean()), "mean_actual": float(won[m].mean())})
    return rows


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------

DEFAULT_LAMBDAS = (0.02, 0.035, 0.05, 0.07, 0.10, 0.14, 0.20, 0.28)
DEFAULT_GAMMAS = (0.3, 0.5, 0.7, 0.9)
DEFAULT_REGRESSIONS = (0.0, 0.25, 0.5)


@dataclass
class GridResult:
    params: PiParams
    winner_log_loss: float
    n: int


def grid_search(tune_seasons: list[pd.DataFrame],
                team_class: dict[int, str],
                warmup: Optional[list[pd.DataFrame]] = None,
                score_window: Optional[tuple[pd.Timestamp, pd.Timestamp]] = None,
                lambdas=DEFAULT_LAMBDAS, gammas=DEFAULT_GAMMAS,
                regressions=(0.25,)) -> list[GridResult]:
    """
    Score each (lambda, gamma[, regression]) combination by walk-forward winner
    log loss over `tune_seasons` (each season is predicted after warming up on
    `warmup` plus all earlier tune seasons). `score_window` restricts which
    game dates count (used when tuning inside a single season's burn-in).
    """
    warmup = warmup or []
    results: list[GridResult] = []
    for r in regressions:
        for lam in lambdas:
            for gam in gammas:
                params = PiParams(lam=lam, gamma=gam, season_regression=r)
                losses = []
                for i, season in enumerate(tune_seasons):
                    hist = warmup + tune_seasons[:i]
                    pred = pi_walk_forward(season, params, team_class, history=hist)
                    if score_window is not None:
                        lo, hi = score_window
                        pred = pred[(pred["date"] >= lo) & (pred["date"] < hi)]
                    s = per_game_scores(pred)
                    losses.append(s["winner_ll"].dropna())
                ll = pd.concat(losses)
                results.append(GridResult(params, float(ll.mean()), int(len(ll))))
                log.info("grid lam=%.3f gamma=%.2f r=%.2f -> winner LL %.4f (n=%d)",
                         lam, gam, r, ll.mean(), len(ll))
    results.sort(key=lambda g: g.winner_log_loss)
    return results


DEFAULT_DC_SIGMAS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, None)


def dc_sigma_search(games: pd.DataFrame,
                    score_window: tuple[pd.Timestamp, pd.Timestamp],
                    sigmas=DEFAULT_DC_SIGMAS, refit_days: int = 1) -> list[dict]:
    """Winner log loss of walk-forward Dixon-Coles per strength-prior sigma."""
    lo, hi = score_window
    out = []
    for sg in sigmas:
        pred = dc_walk_forward(games, refit_days=refit_days, strength_prior_sigma=sg)
        pred = pred[(pred["date"] >= lo) & (pred["date"] < hi)]
        ll = per_game_scores(pred)["winner_ll"].dropna()
        out.append({"sigma": sg, "winner_log_loss": float(ll.mean()), "n": int(len(ll))})
        log.info("DC sigma=%s -> winner LL %.4f (n=%d)", sg, ll.mean(), len(ll))
    return sorted(out, key=lambda r: r["winner_log_loss"])
