"""
Season playoff odds under GHSA's 2026-27 format.

Each simulation plays out the games still to come (assumed or posted region
games, plus any posted non-region fixtures), then:
  1. ranks each region with GHSA's tiebreakers (pipeline.tiebreak); the
     winner is a champion in its own bracket. When a private school wins a
     public region, that class bracket gets no champion from the region (the
     runner-up public school isn't promoted): this reproduces all 16 of the
     2026 Class AA football first-round pairings, where private schools won
     five regions, and the alternative matches 5;
  2. computes PSR for every team (model.psr) and ranks each bracket's teams;
  3. seeds each 32-team bracket (champions take home seeds) and plays it out:
     the home seed hosts the first round, then the higher PSR-ranked team
     hosts until the neutral-site final (GHSA soccer rules, 2026-27).

Every game is played to a result, as GHSA requires for PSR sports: 80
minutes, two 10-minute overtime periods, then penalty kicks (a shootout win
is recorded as a one-goal win).

Until schedules are posted the only games known are region games, so PSR is
projected from those (plus played games): a team's non-region schedule
counts once it is known.
"""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict
from typing import Iterable, Optional

import numpy as np

from model import psr as psr_mod
from model import region_odds
from model.simulate import _win_prob
from pipeline import tiebreak

PRIVATE = "Private"
ROUND_KEYS = ["R32", "R16", "QF", "SF", "F", "Champ"]


def uses_psr_format(label: str) -> bool:
    """Region champions + PSR at-large, 32-team brackets: 2026-27 on."""
    return int(label[:4]) >= 2026


def remaining_region_fixtures(regions: dict[str, list[int]],
                              played: Iterable[tuple[int, int, int, int]],
                              per_pair: Optional[dict[str, int]] = None) -> list[tuple[int, int]]:
    """
    Region games still to play: each pair meets `per_pair` times (default
    region_odds.games_per_opponent), less the meetings already played.
    """
    per_pair = per_pair or {}
    met = Counter(frozenset((h, a)) for h, a, *_ in played)
    out = []
    for reg, ts in regions.items():
        k = per_pair.get(reg) or region_odds.games_per_opponent(len(ts))
        for a, b in itertools.combinations(sorted(ts), 2):
            for i in range(max(0, k - met[frozenset((a, b))])):
                out.append((a, b) if i % 2 == 0 else (b, a))
    return out


PSR_MIN_CONTESTS = 14


def season_fixtures(regions: dict[str, list[int]],
                    played: list[tuple[int, int, int, int]],
                    schedule=None, today=None,
                    team_ids: Optional[Iterable[int]] = None,
                    per_pair: Optional[dict[str, int]] = None) -> tuple[list[tuple[int, int]], dict]:
    """
    The games still to simulate, and how they were chosen.

    With GHSA's schedule posted widely enough (pipeline.ghsa_schedule:
    FULL_SCHEDULE_SHARE of teams with FULL_SCHEDULE_GAMES or more), every
    scheduled game counts — non-region and non-GHSA opponents included — and
    PSR's 14-game minimum applies. Until then only region games count, for
    every team alike, so a team whose schedule happens to be posted carries no
    extra games. Region meetings missing from the schedule are filled in as
    assumed games (how often a region's pairs meet comes from the schedule
    once every pair has a posted game, else region_odds.games_per_opponent);
    with full schedules, only for regions with nothing posted.

    Returns (fixtures, info) with info = {basis, coverage, scheduled,
    assumed_region, min_contests, per_pair}.
    """
    from pipeline import ghsa_schedule  # local: keep model importable alone

    region_of = {t: r for r, ts in regions.items() for t in ts}
    same_region = lambda h, a: region_of.get(h) is not None and region_of.get(h) == region_of.get(a)
    per_pair = dict(per_pair or {})
    remaining, coverage = [], 0.0
    if schedule is not None:
        today = today or __import__("datetime").date.today()
        remaining = schedule.remaining(played, today)
        ids = list(team_ids) if team_ids is not None else list(region_of)
        coverage = schedule.coverage(ids, played, today)
        meets: dict[str, Counter] = defaultdict(Counter)
        for g in schedule.games:
            if same_region(g["home_id"], g["away_id"]):
                meets[region_of[g["home_id"]]][frozenset((g["home_id"], g["away_id"]))] += 1
        for reg, c in meets.items():
            # only once every pair has a posted meeting (a half-entered
            # schedule would otherwise read as "once each"); the usual count,
            # not the most, since a pair may also meet outside region play
            n = len(regions.get(reg, []))
            if len(c) >= n * (n - 1) // 2:
                counts = Counter(c.values())
                per_pair.setdefault(reg, max(counts, key=lambda k: (counts[k], -k)))
    full = schedule is not None and coverage >= ghsa_schedule.FULL_SCHEDULE_SHARE
    scheduled = [(g["home_id"], g["away_id"]) for g in remaining
                 if full or same_region(g["home_id"], g["away_id"])]
    region_sched = [(h, a, 0, 0) for h, a in scheduled if same_region(h, a)]
    region_played = [g for g in played if same_region(g[0], g[1])]
    fill = regions
    if full:
        # With schedules posted, a pair with no posted meeting doesn't play
        # (large regions don't play full round robins); only regions with no
        # posted region games at all get assumed ones.
        posted = {region_of[g["home_id"]] for g in schedule.games
                  if same_region(g["home_id"], g["away_id"])}
        fill = {r: ts for r, ts in regions.items() if r not in posted}
    assumed = remaining_region_fixtures(fill, region_played + region_sched, per_pair)
    info = {"basis": "full schedule" if full else "region games only",
            "coverage": round(coverage, 3), "scheduled": len(scheduled),
            "assumed_region": len(assumed),
            "min_contests": PSR_MIN_CONTESTS if full else 0,
            "per_pair": per_pair}
    return scheduled + assumed, info


def bracket_of(team_class: str, is_private: bool) -> str:
    return PRIVATE if is_private else team_class


def simulate_season(model: dict,
                    teams: dict[int, dict],
                    regions: dict[str, list[int]],
                    played: list[tuple[int, int, int, int]],
                    fixtures: list[tuple[int, int]],
                    n_sims: int = 2000,
                    seed: int = 0,
                    min_contests: int = 0) -> dict:
    """
    teams: {team_id: {"bracket": "AAAAAAA" … "A" | "Private", "region": "7-AAAA" | None}}
    regions: {region: [team_id, ...]} (privates included where they play)
    played: finished games (home, away, home_goals, away_goals), any opponent
    fixtures: games still to play (home, away), simulated at a neutral site
    min_contests: PSR eligibility (GHSA: 14); 0 while schedules are unknown

    Returns {"teams": {team_id: {...}}, "brackets": {bracket: {...}}}.
    """
    rng = np.random.default_rng(seed)
    ghsa = sorted(teams)
    table = psr_mod.PSRTable(ghsa, psr_mod.scheduled_contests(played, fixtures))
    region_of = {t: v.get("region") for t, v in teams.items()}
    brackets: dict[str, list[int]] = defaultdict(list)
    for t, v in teams.items():
        brackets[v["bracket"]].append(t)

    # Draw every remaining game for all simulations at once.
    sampled = [(h, a, *region_odds._sample_games(h, a, model, n_sims, rng)) for h, a in fixtures]
    base = table.tallies(*table.encode(played))
    f_ih = np.array([table.index.get(h, -1) for h, _ in fixtures], dtype=int)
    f_ia = np.array([table.index.get(a, -1) for _, a in fixtures], dtype=int)
    f_hg = np.array([x[2] for x in sampled]).reshape(len(fixtures), n_sims)
    f_ag = np.array([x[3] for x in sampled]).reshape(len(fixtures), n_sims)
    played_region: dict[str, list] = defaultdict(list)
    for g in played:
        rh = region_of.get(g[0])
        if rh is not None and rh == region_of.get(g[1]):
            played_region[rh].append(g)
    fixture_region = [region_of.get(h) if region_of.get(h) is not None and region_of.get(h) == region_of.get(a)
                      else None for h, a in fixtures]

    wp_cache: dict = {}
    pmf_cache: dict = {}

    def p_home_wins(h: int, a: int, neutral: bool) -> float:
        key = (h, a, neutral)
        if key not in wp_cache:
            wp_cache[key] = _win_prob(h, a, neutral, model, pmf_cache)
        return wp_cache[key]

    n_round = {t: np.zeros(len(ROUND_KEYS)) for t in ghsa}
    n_champ_region = Counter()
    n_made = Counter()
    n_home = Counter()
    seed_sum = Counter()
    psr_sum = defaultdict(float)
    cut_psr: dict[str, list[float]] = defaultdict(list)

    for s in range(n_sims):
        hg_s, ag_s = f_hg[:, s], f_ag[:, s]
        res = np.where(hg_s > ag_s, 1.0, np.where(hg_s < ag_s, 0.0, 0.5))
        sim_t = table.tallies(f_ih, f_ia, res)
        vals = table.from_tallies(*(b + x for b, x in zip(base, sim_t)))
        for t, i in table.index.items():
            psr_sum[t] += vals["psr"][i]

        # region champions
        champions: set[int] = set()
        reg_games: dict[str, list] = {r: list(v) for r, v in played_region.items()}
        for (h, a), reg, x, y in zip(fixtures, fixture_region, hg_s.tolist(), ag_s.tolist()):
            if reg is not None:
                reg_games.setdefault(reg, []).append((h, a, x, y))
        for reg, ts in regions.items():
            if len(ts) < 2:
                continue
            coin = {t: rng.random() for t in ts}
            order = tiebreak.rank_region(ts, reg_games.get(reg, []), lambda t: coin[t])
            champions.add(order[0])     # a private winner's bid goes to the Private bracket
        for t in champions:
            n_champ_region[t] += 1

        # seed and play each bracket
        for key, ts in brackets.items():
            elig = [t for t in ts if vals["contests"][table.index[t]] >= min_contests]
            order = psr_mod.rank_order(elig, vals, table.index, rng)
            seeds = psr_mod.seed_field(order, champions)
            psr_rank = {t: i for i, t in enumerate(order)}
            if not seeds:
                continue
            last = max(seeds, key=seeds.get)
            cut_psr[key].append(vals["psr"][table.index[last]])
            by_seed = {sd: t for t, sd in seeds.items()}
            for t, sd in seeds.items():
                n_made[t] += 1
                seed_sum[t] += sd
                if sd <= psr_mod.HOME_SEEDS:
                    n_home[t] += 1
            slots = [by_seed.get(sd) for pair in psr_mod.first_round_pairs() for sd in pair]
            rnd = 0
            while len(slots) > 1:
                for t in slots:
                    if t is not None:
                        n_round[t][rnd] += 1
                final = len(slots) == 2
                nxt = []
                for a, b in zip(slots[0::2], slots[1::2]):
                    if a is None or b is None:
                        nxt.append(a if b is None else b)
                        continue
                    if rnd == 0:
                        h, aw = (a, b) if seeds[a] < seeds[b] else (b, a)
                    else:
                        h, aw = (a, b) if psr_rank[a] < psr_rank[b] else (b, a)
                    w = h if rng.random() < p_home_wins(h, aw, final) else aw
                    nxt.append(w)
                slots = nxt
                rnd += 1
            if slots[0] is not None:
                n_round[slots[0]][rnd] += 1

    out_teams = {}
    for t in ghsa:
        made = n_made[t]
        out_teams[t] = {
            "bracket": teams[t]["bracket"],
            "p_region_champion": round(n_champ_region[t] / n_sims, 4),
            "p_playoffs": round(made / n_sims, 4),
            "p_home": round(n_home[t] / n_sims, 4),
            "mean_seed": round(seed_sum[t] / made, 1) if made else None,
            "mean_psr": round(psr_sum[t] / n_sims, 4),
            "round_probabilities": {k: round(float(n_round[t][i]) / n_sims, 4)
                                    for i, k in enumerate(ROUND_KEYS)},
        }
    out_brackets = {
        key: {"n_teams": len(ts),
              # PSR of the last team in (seed 32) — the at-large cut line
              "median_cut_psr": round(float(np.median(cut_psr[key])), 4) if cut_psr[key] else None,
              "cut_psr_p10": round(float(np.quantile(cut_psr[key], 0.1)), 4) if cut_psr[key] else None,
              "cut_psr_p90": round(float(np.quantile(cut_psr[key], 0.9)), 4) if cut_psr[key] else None}
        for key, ts in brackets.items()
    }
    return {"n_simulations": n_sims, "teams": out_teams, "brackets": out_brackets}


def current_field(teams: dict[int, dict], regions: dict[str, list[int]],
                  played: list[tuple[int, int, int, int]],
                  fallback=None, min_contests: int = 0,
                  scheduled: Optional[dict[int, int]] = None) -> dict[str, dict[int, int]]:
    """
    "If the season ended today": {bracket: {team_id: seed}} from the games
    played so far — current region leaders (GHSA tiebreakers) and current PSR.
    """
    ghsa = sorted(teams)
    table = psr_mod.PSRTable(ghsa, scheduled)
    vals = table.compute(played)
    region_of = {t: v.get("region") for t, v in teams.items()}
    champions: set[int] = set()
    for reg, ts in regions.items():
        rg = [g for g in played if region_of.get(g[0]) == reg and region_of.get(g[1]) == reg]
        if len(ts) < 2 or not rg:
            continue
        order = tiebreak.rank_region(ts, rg, fallback or (lambda t: -vals["psr"][table.index[t]]))
        champions.add(order[0])
    out: dict[str, dict[int, int]] = {}
    by_bracket: dict[str, list[int]] = defaultdict(list)
    for t, v in teams.items():
        by_bracket[v["bracket"]].append(t)
    for key, ts in by_bracket.items():
        elig = [t for t in ts if vals["contests"][table.index[t]] >= max(1, min_contests)]
        out[key] = psr_mod.seed_field(psr_mod.rank_order(elig, vals, table.index), champions)
    return out
