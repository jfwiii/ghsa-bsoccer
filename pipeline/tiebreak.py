"""
GHSA soccer region/area standings with the constitution's tie-breaking procedure.

GHSA Constitution, Soccer, "Region/Area Competition" (2025-26 and 2026-27):
  1. Record against all teams in the region/area.
  2. Winning team in head-to-head competition between the tied schools.
  3. Goals allowed in head-to-head competition between the tied schools.
  4. Goal differential in head-to-head competition between the tied schools
     (at most 3 goals per game).
  5. Goals allowed in all region/area games.
  6. Goal differential in all region/area games (at most 3 goals per game).
  A match decided on penalty kicks counts as a win, with one goal added to the
  winner's score and none to the loser's, for goals allowed and differential.
  "If two teams remain tied after a step is completed, revert back to
  head-to-head record to break the tie. If the tie cannot be broken, move to
  the next step."

So each step is applied to the teams still tied; as soon as a step splits a
group, every smaller group that is still tied starts over at step 2 among
just its own members. A tie no step can break is a coin toss at GHSA; here it
falls back to a caller-supplied key (PSR rank, then rating) and is flagged.

Games are (home_id, away_id, home_goals, away_goals) using GHSA-reported
scores, where a shootout winner already carries the extra goal.
"""

from __future__ import annotations

from typing import Callable, Hashable, Iterable, Optional, Sequence

Game = tuple[int, int, int, int]
CAP = 3


def _record(t: int, games: Iterable[Game], among: Optional[set] = None) -> tuple[int, int, int]:
    w = l = d = 0
    for h, a, hg, ag in games:
        if among is not None and not (h in among and a in among):
            continue
        if t == h:
            gf, ga = hg, ag
        elif t == a:
            gf, ga = ag, hg
        else:
            continue
        if gf > ga:
            w += 1
        elif ga > gf:
            l += 1
        else:
            d += 1
    return w, l, d


def _win_pct(w: int, l: int, d: int) -> Optional[float]:
    n = w + l + d
    return (w + 0.5 * d) / n if n else None


def _goals(t: int, games: Iterable[Game], among: Optional[set] = None) -> tuple[int, int]:
    """(goals allowed, capped goal differential) for team t."""
    ga_tot = gd = 0
    for h, a, hg, ag in games:
        if among is not None and not (h in among and a in among):
            continue
        if t == h:
            gf, ga = hg, ag
        elif t == a:
            gf, ga = ag, hg
        else:
            continue
        ga_tot += ga
        gd += max(-CAP, min(CAP, gf - ga))
    return ga_tot, gd


def record_key(t: int, games: Sequence[Game]) -> tuple:
    """Step 1: region win percentage (higher first), then W−L."""
    w, l, d = _record(t, games)
    pct = _win_pct(w, l, d)
    return (-(pct if pct is not None else 0.0), -(w - l))


def _step_keys(step: int, tied: list[int], games: Sequence[Game]) -> dict[int, Hashable]:
    """Sort key per team for one tie-breaking step (lower sorts first)."""
    among = set(tied)
    if step == 2:
        # Head-to-head among the tied teams. With 3+ teams, win percentage in
        # games among them; a team that played none of the others is neutral.
        out = {}
        for t in tied:
            pct = _win_pct(*_record(t, games, among))
            out[t] = -(pct if pct is not None else 0.5)
        return out
    if step == 3:
        return {t: _goals(t, games, among)[0] for t in tied}
    if step == 4:
        return {t: -_goals(t, games, among)[1] for t in tied}
    if step == 5:
        return {t: _goals(t, games)[0] for t in tied}
    if step == 6:
        return {t: -_goals(t, games)[1] for t in tied}
    raise ValueError(step)


def break_tie(tied: list[int], games: Sequence[Game],
              fallback: Callable[[int], Hashable],
              unresolved: Optional[set] = None) -> list[int]:
    """Order teams tied on region record (steps 2–6, restarting at 2)."""
    if len(tied) <= 1:
        return list(tied)
    for step in range(2, 7):
        keys = _step_keys(step, tied, games)
        if len(set(keys.values())) == 1:
            continue                                  # step can't separate: next step
        ordered = sorted(tied, key=lambda t: keys[t])
        out: list[int] = []
        i = 0
        while i < len(ordered):
            j = i
            while j < len(ordered) and keys[ordered[j]] == keys[ordered[i]]:
                j += 1
            group = ordered[i:j]
            # a smaller group still tied reverts to head-to-head among itself
            out.extend(break_tie(group, games, fallback, unresolved) if len(group) > 1 else group)
            i = j
        return out
    if unresolved is not None:
        unresolved.update(tied)
    return sorted(tied, key=fallback)                 # GHSA: coin toss


def rank_region(teams: Iterable[int], games: Sequence[Game],
                fallback: Callable[[int], Hashable],
                unresolved: Optional[set] = None) -> list[int]:
    """
    Final region order. `games` are the region games only (both teams in the
    region). Teams tied on step 1 go through break_tie().
    """
    teams = list(teams)
    keys = {t: record_key(t, games) for t in teams}
    ordered = sorted(teams, key=lambda t: keys[t])
    out: list[int] = []
    i = 0
    while i < len(ordered):
        j = i
        while j < len(ordered) and keys[ordered[j]] == keys[ordered[i]]:
            j += 1
        out.extend(break_tie(ordered[i:j], games, fallback, unresolved))
        i = j
    return out
