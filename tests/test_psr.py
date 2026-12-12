import numpy as np
import pytest

from model import playoff_odds, psr


def test_wp_owp_oowp_by_hand():
    # A beat B twice, B beat C, C beat A.
    games = [(1, 2, 2, 0), (2, 1, 0, 1), (2, 3, 1, 0), (3, 1, 2, 1)]
    t = psr.psr_table([1, 2, 3], games)
    assert t[1]["wp"] == pytest.approx(2 / 3)
    assert t[2]["wp"] == pytest.approx(1 / 3)
    assert t[3]["wp"] == pytest.approx(1 / 2)
    # OWP(A): B twice with A's games removed (1-0 → 1.0), C once without A (0-1 → 0.0)
    assert t[1]["owp"] == pytest.approx((1.0 + 1.0 + 0.0) / 3)
    # OOWP(A): per game average of the opponents' OWP (GHSA rounds those to 5 dp)
    assert t[1]["oowp"] == pytest.approx((2 * t[2]["owp"] + t[3]["owp"]) / 3, abs=1e-5)
    for v in t.values():
        assert v["psr"] == pytest.approx(0.35 * v["wp"] + 0.35 * v["owp"] + 0.30 * v["oowp"])


def test_non_ghsa_wins_weighted_and_capped():
    # Team 1: 10 contests, 3 non-GHSA wins; cap = 20% of 10 = 2 counted at 0.9,
    # the third becomes no contest (dropped from wins and contests).
    games = [(1, -5, 3, 0), (1, -6, 3, 0), (1, -7, 3, 0)]
    games += [(1, 2, 1, 0)] * 2 + [(1, 2, 0, 1)] * 5
    t = psr.psr_table([1, 2], games)
    assert t[1]["contests"] == 9
    assert t[1]["wp"] == pytest.approx((2 + 2 * 0.9) / 9)


def test_non_ghsa_cap_uses_the_scheduled_contests():
    # 3 non-GHSA wins in 5 games played: over 20% of 5, but not of 18 scheduled
    games = [(1, -5, 3, 0), (1, -6, 3, 0), (1, -7, 3, 0), (1, 2, 1, 0), (1, 2, 0, 1)]
    t = psr.psr_table([1, 2], games, scheduled={1: 18, 2: 18})
    assert t[1]["contests"] == 5
    assert t[1]["wp"] == pytest.approx((1 + 3 * 0.9) / 5)
    sched = psr.scheduled_contests(games, [(1, 2)] * 13)
    assert sched[1] == 18 and sched[2] == 15


def test_ties_follow_ghsa_football():
    # vs a non-GHSA team: no contest; between GHSA teams: a loss for both
    games = [(1, 2, 1, 0), (1, 2, 0, 0), (1, -9, 1, 1)]
    t = psr.psr_table([1, 2], games)
    assert t[1]["contests"] == 2 and t[1]["wp"] == 0.5
    assert t[2]["contests"] == 2 and t[2]["wp"] == 0.0


def test_opponent_wp_rounded_like_ghsa():
    # B: 1 win in 3 vs others → 0.33333 (rounded) as A's opponent
    games = [(1, 2, 1, 0), (2, 3, 1, 0), (3, 2, 1, 0), (3, 2, 1, 0)]
    t = psr.psr_table([1, 2, 3], games)
    assert t[1]["owp"] == 0.33333


def test_seed_field_matches_ghsa_example():
    # Champions ranked 1, 3, 8, 9 and 18 by PSR get seeds 1, 3, 8, 9 and 16.
    order = list(range(1, 41))
    seeds = psr.seed_field(order, champions={1, 3, 8, 9, 18})
    assert [seeds[c] for c in (1, 3, 8, 9, 18)] == [1, 3, 8, 9, 16]
    assert seeds[16] == 17 and seeds[17] == 18
    assert sorted(seeds.values()) == list(range(1, 33))
    assert 33 not in seeds


def test_first_round_pairs_and_projected_bracket():
    pairs = psr.first_round_pairs()
    assert pairs[:4] == [(1, 32), (16, 17), (9, 24), (8, 25)]
    assert sorted(s for p in pairs for s in p) == list(range(1, 33))
    seeds = {100 + s: s for s in range(1, 28)}          # 27 teams: seeds 28-32 are byes
    b = psr.projected_bracket("A", seeds)
    r1 = b["rounds"][0]["matchups"]
    assert len(r1) == 16 and [len(r["matchups"]) for r in b["rounds"]] == [16, 8, 4, 2, 1]
    assert r1[0]["top_team_id"] == 101 and r1[0]["bottom_team_id"] is None
    assert r1[0]["bot_name_raw"] == "BYE"
    assert r1[1]["top_seed"] == 16 and r1[1]["bottom_seed"] == 17
    assert r1[0]["feeds_into"] == r1[1]["feeds_into"] == b["rounds"][1]["matchups"][0]["game"]


def _toy_model(teams):
    rating = {t: 1.0 + (t % 7) * 0.3 for t in teams}
    return {"alpha": {t: 1.2 * rating[t] for t in teams},
            "beta": {t: 1.0 / rating[t] for t in teams},
            "gamma": 1.0, "rho": 0.0, "rating": rating}


def test_simulate_season_fills_brackets():
    teams, regions = {}, {}
    for r in range(6):
        ids = [r * 10 + i for i in range(1, 8)]
        regions[f"{r + 1}-AAA"] = ids
        for t in ids:
            teams[t] = {"bracket": "AAA", "region": f"{r + 1}-AAA"}
    teams[3]["bracket"] = "Private"                     # a private school in region 1
    model = _toy_model(teams)
    fixtures = playoff_odds.remaining_region_fixtures(regions, [])
    out = playoff_odds.simulate_season(model, teams, regions, [], fixtures, n_sims=200, seed=1)
    tt = out["teams"]
    pub = [t for t in teams if teams[t]["bracket"] == "AAA"]
    assert sum(tt[t]["p_playoffs"] for t in pub) == pytest.approx(32)
    assert sum(tt[t]["round_probabilities"]["Champ"] for t in pub) == pytest.approx(1)
    assert sum(tt[t]["p_region_champion"] for t in teams) == pytest.approx(6)
    # when the private school wins region 1, no public school there is promoted
    assert 0 < tt[3]["p_region_champion"] < 1
    reg1_pub = sum(tt[t]["p_region_champion"] for t in regions["1-AAA"] if t != 3)
    assert reg1_pub == pytest.approx(1 - tt[3]["p_region_champion"])
    for t in pub:                                       # champions always host
        assert tt[t]["p_home"] >= tt[t]["p_region_champion"] - 1e-9
    assert tt[3]["round_probabilities"]["Champ"] == pytest.approx(1)   # alone in Private


def test_remaining_region_fixtures_subtracts_played():
    regions = {"1-AA": [1, 2, 3]}
    played = [(1, 2, 1, 0)]
    fx = playoff_odds.remaining_region_fixtures(regions, played, per_pair={"1-AA": 2})
    assert len(fx) == 5
    assert sum(1 for h, a in fx if {h, a} == {1, 2}) == 1


def test_current_field_seeds_leaders():
    teams = {t: {"bracket": "AA", "region": "1-AA" if t < 4 else "2-AA"} for t in range(1, 7)}
    regions = {"1-AA": [1, 2, 3], "2-AA": [4, 5, 6]}
    played = [(1, 2, 2, 0), (1, 3, 1, 0), (2, 3, 1, 0), (4, 5, 0, 1), (5, 6, 3, 0), (4, 6, 1, 0)]
    field = playoff_odds.current_field(teams, regions, played)["AA"]
    assert set(field) == set(teams)
    assert field[1] <= 2 and field[5] <= 2
