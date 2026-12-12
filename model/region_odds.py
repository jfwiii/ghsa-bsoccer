"""
Region title odds: simulate each region's round robin and rank it with GHSA's
tie-breaking procedure (pipeline.tiebreak).

Before schedules are posted the fixtures are assumed: every pair of region
teams meets twice in regions of six or fewer teams and once in larger ones
(the common pattern in 2025-26), at a neutral site (home edge was ~0 in
2025-26). Games already played, or real fixtures once they are known, can be
passed in instead.

Each simulated game is played like a region match: 80 minutes, then two
10-minute overtime periods, then penalty kicks; a shootout winner is credited
with one extra goal (as GHSA records it, and as the tiebreakers count it).
"""

from __future__ import annotations

import itertools
from typing import Iterable, Optional

import numpy as np

from model import dixon_coles
from model.simulate import MAX_GOALS, OT_DURATION, _match_rates, _pk_prob
from pipeline import tiebreak

DOUBLE_ROUND_ROBIN_MAX = 6


def games_per_opponent(n_teams: int) -> int:
    """Assumed meetings per pair before schedules are known."""
    return 2 if n_teams <= DOUBLE_ROUND_ROBIN_MAX else 1


def assumed_fixtures(teams: list[int], per_pair: Optional[int] = None) -> list[tuple[int, int]]:
    pairs = list(itertools.combinations(sorted(teams), 2))
    if (per_pair or games_per_opponent(len(teams))) >= 2:
        pairs += [(b, a) for a, b in pairs]
    return pairs


def _sample_games(h: int, a: int, model: dict, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """GHSA-reported scores for n simulated region games (neutral site)."""
    lam, mu = _match_rates(h, a, True, model)
    rho = model.get("rho", 0.0)
    g = MAX_GOALS + 1

    def draw(scale):
        pmf = dixon_coles._joint_pmf(lam * scale, mu * scale, rho, MAX_GOALS).ravel()
        pmf = np.clip(pmf, 0, None)
        idx = rng.choice(g * g, size=n, p=pmf / pmf.sum())
        return idx // g, idx % g

    hg, ag = draw(1.0)
    tied = hg == ag
    if tied.any():
        oh, oa = draw(OT_DURATION / 80.0)
        hg = np.where(tied, hg + oh, hg)
        ag = np.where(tied, ag + oa, ag)
        still = tied & (oh == oa)
        if still.any():
            home_pk = rng.random(n) < _pk_prob(h, a, model)
            hg = np.where(still & home_pk, hg + 1, hg)
            ag = np.where(still & ~home_pk, ag + 1, ag)
    return hg, ag


def simulate_region(teams: list[int], model: dict, n_sims: int = 5000,
                    fixtures: Optional[Iterable[tuple[int, int]]] = None,
                    played: Optional[list[tuple[int, int, int, int]]] = None,
                    seed: int = 0, per_pair: Optional[int] = None) -> dict[int, dict]:
    """
    {team_id: {"p_place": [P(1st), P(2nd), ...], "p_champion": P(1st),
               "exp_wins": E[region wins], "exp_losses": ...}}.
    `fixtures` are the games still to play (default: assumed_fixtures);
    `played` are finished region games (home, away, home_goals, away_goals).
    `per_pair` overrides the assumed meetings per pair (e.g. from a known
    schedule).
    """
    rng = np.random.default_rng(seed)
    teams = sorted(teams)
    fixtures = list(fixtures) if fixtures is not None else assumed_fixtures(teams, per_pair)
    played = list(played or [])
    sims = [(h, a, *_sample_games(h, a, model, n_sims, rng)) for h, a in fixtures]
    rating = model.get("rating", {})
    n_t = len(teams)
    place = {t: np.zeros(n_t) for t in teams}
    wins = {t: 0.0 for t in teams}
    losses = {t: 0.0 for t in teams}
    for s in range(n_sims):
        games = played + [(h, a, int(hg[s]), int(ag[s])) for h, a, hg, ag in sims]
        # a tie no GHSA step breaks is a coin toss
        coin = {t: rng.random() for t in teams}
        order = tiebreak.rank_region(teams, games, lambda t: coin[t])
        for i, t in enumerate(order):
            place[t][i] += 1
        for h, a, hs, as_ in games:
            if hs > as_:
                wins[h] += 1; losses[a] += 1
            elif as_ > hs:
                wins[a] += 1; losses[h] += 1
    out = {}
    for t in teams:
        p = place[t] / n_sims
        out[t] = {"p_place": [round(float(x), 4) for x in p],
                  "p_champion": round(float(p[0]), 4),
                  "exp_wins": round(wins[t] / n_sims, 2),
                  "exp_losses": round(losses[t] / n_sims, 2),
                  "n_region_games": sum(1 for g in fixtures + [x[:2] for x in played] if t in g)}
    return out


def simulate_all(regions: dict[str, list[int]], model: dict, n_sims: int = 5000,
                 seed: int = 0, per_pair: Optional[dict[str, int]] = None
                 ) -> dict[str, dict[int, dict]]:
    per_pair = per_pair or {}
    return {reg: simulate_region(ts, model, n_sims, seed=seed + i, per_pair=per_pair.get(reg))
            for i, (reg, ts) in enumerate(sorted(regions.items())) if len(ts) >= 2}
