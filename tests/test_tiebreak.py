"""Tests for pipeline/tiebreak.py (GHSA soccer region tie-breaking)."""

from pipeline import tiebreak

A, B, C, D = 1, 2, 3, 4
FALLBACK = lambda t: t  # noqa: E731


def test_three_way_tie_restarts_at_head_to_head():
    # A, B, C all 2-1 in the region: a head-to-head circle, each beats D.
    games = [(A, B, 1, 0), (B, C, 1, 0), (C, A, 2, 1),
             (A, D, 5, 0), (B, D, 1, 0), (C, D, 1, 0)]
    # Step 2 (h2h record) can't separate the circle. Step 3 (h2h goals allowed):
    # B 1, A 2, C 2 -> B first. A and C remain tied, so they revert to step 2
    # between themselves: C beat A. (Carrying on to step 6 with the three-team
    # numbers would have put A ahead on capped region goal differential.)
    assert tiebreak.rank_region([A, B, C, D], games, FALLBACK) == [B, C, A, D]


def test_two_way_tie_head_to_head_and_record():
    games = [(A, B, 0, 1), (A, C, 3, 0), (B, C, 0, 1), (C, D, 2, 0), (A, D, 1, 0), (B, D, 4, 0)]
    # A, B, C 2-1; head-to-head circle, h2h goals allowed A 1, B 1, C 3 -> C last;
    # A vs B restart at h2h: B beat A.
    assert tiebreak.rank_region([A, B, C, D], games, FALLBACK) == [B, A, C, D]


def test_goal_differential_is_capped_and_coin_toss_flagged():
    # A and B split; same h2h goals; region GD capped at 3 per game.
    games = [(A, B, 1, 0), (B, A, 1, 0), (A, C, 9, 0), (B, C, 3, 0)]
    unresolved: set = set()
    assert tiebreak.rank_region([A, B, C], games, lambda t: -t, unresolved) == [B, A, C]
    assert unresolved == {A, B}          # 9-0 and 3-0 both count +3: a coin toss


def test_region_goals_allowed_breaks_tie():
    games = [(A, B, 1, 0), (B, A, 1, 0), (A, C, 1, 0), (B, C, 2, 1)]
    # h2h even; goals allowed in all region games: A 1, B 2
    assert tiebreak.rank_region([A, B, C], games, FALLBACK) == [A, B, C]
