"""
GHSA Post Season Ranking (PSR) and 2026-27 playoff seeding.

PSR (Constitution, Appendix PSR, 2026-28):
    PSR = 0.35·WP + 0.35·OWP + 0.30·OOWP
  - WP: weighted wins / contests. A win over a non-GHSA opponent counts 0.9,
    and at most 20% of a team's *scheduled* contests can be counted non-GHSA
    wins; any beyond that become "no contest" (dropped from wins and
    contests). Mid-season the cap is on the full schedule, not the games
    played so far (GHSA's live 2026-27 basketball table counts 3 non-GHSA
    wins in 8 games), so pass `scheduled` when the schedule is known.
  - Ties (from 2026-27 every game must be played to a result, so these are
    forfeits and oddities): against a non-GHSA opponent, no contest (GHSA's
    2026 football PSR dropped a 14-14 game with a Florida school); between
    two GHSA teams, a contest neither team won (a 0-0 "final", a double
    forfeit, counted as a loss for both).
  - OWP: the average, per game, of each opponent's WP with the games against
    the team removed, each opponent WP rounded to 5 decimals first (as GHSA's
    explain pages show them). Non-GHSA opponents have no GHSA record and are
    left out.
  - OOWP: the average, per game, of each opponent's OWP (rounded to 5
    decimals; the team itself included).
  - Ties on PSR (to GHSA's 5 decimals): head-to-head, WP, OWP, OOWP, coin
    toss. Head-to-head between two teams is their results against each
    other; among three or more it is each team's win % in games within the
    group, used only when every pair has met (else it falls to WP).

Checked against GHSA's final 2026 football PSR table (401 teams, from the
season schedule CSV): WP, OWP and OOWP match to all 5 decimals for every
team, PSR to within 0.00001 (GHSA's last digit isn't reproducible from its
own published parts). scripts/check_psr_ghsa.py re-runs the check.

Seeding (2026-27 on): every region (area) champion qualifies and hosts a
first-round game, so champions take home seeds (1-16). The 16 home seeds go
to the champions plus the best other teams by PSR, in PSR order; seeds 17-32
are the next teams by PSR. GHSA's example: champions ranked 1, 3, 8, 9 and 18
in PSR get seeds 1, 3, 8, 9 and 16.

Pairings follow GHSA's 32-team bracket (checked against the 2026-27 football
brackets and PSR table): 1-32, 16-17, 9-24, 8-25, 5-28, 12-21, 13-20, 4-29,
3-30, 14-19, 11-22, 6-27, 7-26, 10-23, 15-18, 2-31. A seed with no team (a
class with fewer than 32 qualifiers) is a bye for its opponent.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np

FIELD_SIZE = 32
HOME_SEEDS = 16
NON_GHSA_WIN = 0.9
NON_GHSA_CAP = 0.20
DOUBLE_LOSS = -1.0      # encoded result of a tie between two GHSA teams

# Top seed of each first-round game, in bracket order; its opponent is 33 - seed.
R1_TOP_SEEDS = [1, 16, 9, 8, 5, 12, 13, 4, 3, 14, 11, 6, 7, 10, 15, 2]

ROUND_NAMES = {32: "First Round", 16: "Second Round", 8: "Quarterfinals",
               4: "Semifinals", 2: "Finals"}


def first_round_pairs(field_size: int = FIELD_SIZE) -> list[tuple[int, int]]:
    """(top seed, bottom seed) for each first-round game, in bracket order."""
    if field_size != FIELD_SIZE:
        raise ValueError("only the 32-team bracket is known")
    return [(s, field_size + 1 - s) for s in R1_TOP_SEEDS]


# ---------------------------------------------------------------------------
# PSR
# ---------------------------------------------------------------------------

class PSRTable:
    """
    PSR for every GHSA team from a set of games.

    `teams` are the GHSA team ids; any other id in the games (e.g. MaxPreps'
    or a synthetic id for an out-of-state school) is a non-GHSA opponent.
    Games are (home, away, home_goals, away_goals).
    """

    def __init__(self, teams: Sequence[int], scheduled: Optional[dict[int, int]] = None):
        """scheduled: {team_id: contests on its full schedule}, for the non-GHSA cap."""
        self.teams = list(teams)
        self.index = {t: i for i, t in enumerate(self.teams)}
        sched = scheduled or {}
        self.scheduled = np.array([float(sched.get(t, 0)) for t in self.teams])

    def encode(self, games: Iterable[tuple[int, int, int, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Games as arrays: home index, away index (-1 = non-GHSA), home result."""
        ih, ia, res = [], [], []
        idx = self.index
        for h, a, hg, ag in games:
            i, j = idx.get(h, -1), idx.get(a, -1)
            if (i < 0 and j < 0) or (hg == ag and (i < 0 or j < 0)):
                continue                       # a tie with a non-GHSA team: no contest
            ih.append(i); ia.append(j)
            res.append(1.0 if hg > ag else 0.0 if hg < ag else DOUBLE_LOSS)
        return np.array(ih, dtype=int), np.array(ia, dtype=int), np.array(res, dtype=float)

    def tallies(self, ih: np.ndarray, ia: np.ndarray, res: np.ndarray) -> tuple:
        """(wins_vs, games_vs, non-GHSA wins, non-GHSA games) from encoded games."""
        n = len(self.teams)
        wins_vs = np.zeros((n, n))
        games_vs = np.zeros((n, n))
        # simulated draws (res 0.5) don't happen: every game is played to a result
        both = (ih >= 0) & (ia >= 0)
        h, a, r = ih[both], ia[both], res[both]
        lost_both = r == DOUBLE_LOSS
        np.add.at(wins_vs, (h, a), np.where(lost_both, 0.0, r))
        np.add.at(wins_vs, (a, h), np.where(lost_both, 0.0, 1.0 - r))
        np.add.at(games_vs, (h, a), 1.0)
        np.add.at(games_vs, (a, h), 1.0)
        ng_wins = np.zeros(n)
        ng_games = np.zeros(n)
        home_only = (ih >= 0) & (ia < 0) & (res != DOUBLE_LOSS)
        away_only = (ih < 0) & (ia >= 0) & (res != DOUBLE_LOSS)
        np.add.at(ng_wins, ih[home_only], res[home_only])
        np.add.at(ng_games, ih[home_only], 1.0)
        np.add.at(ng_wins, ia[away_only], 1.0 - res[away_only])
        np.add.at(ng_games, ia[away_only], 1.0)
        return wins_vs, games_vs, ng_wins, ng_games

    def compute(self, games: Iterable[tuple[int, int, int, int]]) -> dict[str, np.ndarray]:
        return self.from_tallies(*self.tallies(*self.encode(games)))

    def from_tallies(self, wins_vs, games_vs, ng_wins, ng_games) -> dict[str, np.ndarray]:
        n = len(self.teams)
        ghsa_wins = wins_vs.sum(1)
        ghsa_games = games_vs.sum(1)
        contests = ghsa_games + ng_games
        cap = np.floor(NON_GHSA_CAP * np.maximum(contests, self.scheduled) + 1e-9)
        counted = np.minimum(ng_wins, cap)
        dropped = ng_wins - counted            # wins past the cap: no contest
        played = contests - dropped
        num = ghsa_wins + NON_GHSA_WIN * counted
        wp = np.divide(num, played, out=np.zeros(n), where=played > 0)

        # WP of opponent j with its games against i removed (row i, column j).
        adj_num = num[None, :] - wins_vs.T
        adj_den = played[None, :] - games_vs
        adj_wp = _round5(np.divide(adj_num, adj_den, out=np.zeros((n, n)), where=adj_den > 0))
        owp = np.divide((games_vs * adj_wp).sum(1), ghsa_games,
                        out=np.zeros(n), where=ghsa_games > 0)
        oowp = np.divide(games_vs @ _round5(owp), ghsa_games, out=np.zeros(n), where=ghsa_games > 0)
        psr = 0.35 * wp + 0.35 * owp + 0.30 * oowp
        return {"wp": wp, "owp": owp, "oowp": oowp, "psr": psr,
                "contests": played, "wins": ghsa_wins + counted,
                "wins_vs": wins_vs, "games_vs": games_vs}


def _round5(x: np.ndarray) -> np.ndarray:
    return np.round(x + 1e-12, 5)


def scheduled_contests(*game_lists) -> dict[int, int]:
    """{team_id: games} over (home, away, ...) game lists, e.g. played + to play."""
    out: dict[int, int] = {}
    for games in game_lists:
        for g in games:
            for t in g[:2]:
                out[t] = out.get(t, 0) + 1
    return out


def psr_table(teams: Sequence[int], games,
              scheduled: Optional[dict[int, int]] = None) -> dict[int, dict[str, float]]:
    """{team_id: {"wp", "owp", "oowp", "psr", "contests"}} for each team."""
    t = PSRTable(teams, scheduled)
    r = t.compute(games)
    return {tid: {k: float(r[k][i]) for k in ("wp", "owp", "oowp", "psr", "contests")}
            for tid, i in t.index.items()}


def rank_order(team_ids: Sequence[int], values: dict[str, np.ndarray],
               index: dict[int, int], rng: Optional[np.random.Generator] = None) -> list[int]:
    """
    Team ids best-first by PSR (5 decimals, as GHSA publishes it), ties broken
    by head-to-head, then WP, OWP, OOWP, then a coin toss.
    """
    ids = list(team_ids)
    if not ids:
        return []
    ii = np.array([index[t] for t in ids])
    coin = rng.random(len(ids)) if rng is not None else np.arange(len(ids), dtype=float)
    psr5 = _round5(values["psr"][ii])
    keys = (coin, -values["oowp"][ii], -values["owp"][ii], -values["wp"][ii], -psr5)
    order = [int(k) for k in np.lexsort(keys)]
    if "wins_vs" not in values:
        return [ids[k] for k in order]
    out: list[int] = []
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and psr5[order[end]] == psr5[order[start]]:
            end += 1
        group = [ids[k] for k in order[start:end]]
        out += _head_to_head(group, values, index) if len(group) > 1 else group
        start = end
    return out


def _head_to_head(group: list[int], values: dict, index: dict[int, int]) -> list[int]:
    """Reorder teams tied on PSR by head-to-head; `group` is in fallback order."""
    ii = np.array([index[t] for t in group])
    w = values["wins_vs"][np.ix_(ii, ii)]
    g = values["games_vs"][np.ix_(ii, ii)]
    off = ~np.eye(len(group), dtype=bool)
    if not (g[off] > 0).all():
        return group                            # not everyone has met: skip to WP
    pct = w.sum(1) / g.sum(1)
    return [group[k] for k in sorted(range(len(group)), key=lambda k: -pct[k])]  # stable


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------

def seed_field(psr_order: Sequence[int], champions: Iterable[int],
               field_size: int = FIELD_SIZE, home_seeds: int = HOME_SEEDS) -> dict[int, int]:
    """
    {team_id: seed} for one class. `psr_order` is the class's teams best-first
    by PSR (only eligible teams); `champions` are its region/area champions.
    """
    champs = [t for t in psr_order if t in set(champions)]
    others = [t for t in psr_order if t not in set(champs)]
    n_home = max(home_seeds, len(champs))
    home = set(champs) | set(others[:max(0, n_home - len(champs))])
    home_order = [t for t in psr_order if t in home]
    away = [t for t in others if t not in home][:max(0, field_size - len(home_order))]
    seeded = home_order + away
    return {t: s for s, t in enumerate(seeded[:field_size], start=1)}


def projected_bracket(key: str, seeds: dict[int, int], names: Optional[dict[int, str]] = None,
                      field_size: int = FIELD_SIZE) -> dict:
    """
    A brackets.json entry from seeds: first-round games in GHSA's bracket
    order, empty later rounds wired with feeds_into / *_from_game, and a missing
    seed shown as a bye.
    """
    names = names or {}
    by_seed = {s: t for t, s in seeds.items()}
    rounds = []
    game_no = 1
    r1 = []
    for pos, (ts, bs) in enumerate(first_round_pairs(field_size), start=1):
        top, bot = by_seed.get(ts), by_seed.get(bs)
        r1.append({
            "game": game_no, "position": pos,
            "top_team_id": top, "bottom_team_id": bot,
            "top_seed": ts if top else None, "bottom_seed": bs if bot else None,
            "host_team_id": top or bot,
            "top_name_raw": names.get(top, "") if top else "BYE",
            "bot_name_raw": names.get(bot, "") if bot else "BYE",
            "played": False,
        })
        game_no += 1
    rounds.append({"round": 1, "round_name": ROUND_NAMES[field_size], "matchups": r1})
    prev = r1
    rn = 2
    while len(prev) > 1:
        cur = []
        for pos in range(len(prev) // 2):
            a, b = prev[2 * pos], prev[2 * pos + 1]
            m = {"game": game_no, "position": pos + 1,
                 "top_team_id": None, "bottom_team_id": None,
                 "top_seed": None, "bottom_seed": None, "host_team_id": None,
                 "top_name_raw": "", "bot_name_raw": "",
                 "top_from_game": a["game"], "bottom_from_game": b["game"],
                 "played": False}
            a["feeds_into"] = b["feeds_into"] = game_no
            cur.append(m)
            game_no += 1
        rounds.append({"round": rn, "round_name": ROUND_NAMES[len(cur) * 2], "matchups": cur})
        prev = cur
        rn += 1
    return {"bracket": key, "rounds": rounds, "source": "projected"}
