"""Tests for model/preseason.py and model/region_odds.py."""

import math

import numpy as np
import pandas as pd

from model import preseason as ps, region_odds


def _model():
    # class X: 1 strong, 2 average, 3 weak; class Y: 4
    a = {1: 3.0, 2: 1.5, 3: 0.75, 4: 1.0}
    b = {1: 0.6, 2: 1.2, 3: 2.4, 4: 1.0}
    return {"alpha": a, "beta": b, "gamma": 1.0, "rho": 0.0,
            "rating": {t: math.sqrt(a[t] / b[t]) for t in a}}


def test_regress_toward_new_class_mean():
    m = _model()
    cls = {1: "X", 2: "X", 3: "X", 4: "Y"}
    keep = ps.regress(m, cls, 1.0)
    assert all(abs(keep["alpha"][t] - m["alpha"][t]) < 1e-9 for t in m["alpha"])
    flat = ps.regress(m, cls, 0.0)
    assert len({round(flat["rating"][t], 9) for t in (1, 2, 3)}) == 1     # class X all equal
    half = ps.regress(m, cls, 0.5)
    assert flat["rating"][1] < half["rating"][1] < m["rating"][1]
    assert flat["rating"][3] > half["rating"][3] > m["rating"][3]


def test_newcomer_starts_low_in_class():
    m = _model()
    cls = {1: "X", 2: "X", 3: "X", 9: "X"}
    pre = ps.regress(m, cls, 0.6, teams=[1, 2, 3, 9])
    assert not pre["carried"][9] and pre["carried"][1]
    assert pre["rating"][9] <= pre["rating"][2] < pre["rating"][1]


def test_calibration_prefers_some_carryover():
    m = _model()
    games = pd.DataFrame({"home_team_id": [1, 1, 2, 2, 3], "away_team_id": [2, 3, 3, 1, 1],
                          "home_goals": [2, 3, 1, 2, 0], "away_goals": [0, 0, 0, 1, 1],
                          "neutral_site": True, "bracket": "X"})
    tab = ps.calibrate_carryover(m, {1: "X", 2: "X", 3: "X"}, games, ks=(0.0, 0.5, 1.0))
    assert abs(tab.loc[tab.carryover == 0.0, "log_loss"].iloc[0] - math.log(2)) < 1e-6
    assert tab.log_loss.idxmin() != 0


def test_region_odds_sum_and_order():
    m = _model()
    out = region_odds.simulate_region([1, 2, 3], m, n_sims=2000, seed=1)
    assert abs(sum(v["p_champion"] for v in out.values()) - 1) < 1e-6
    for v in out.values():
        assert abs(sum(v["p_place"]) - 1) < 1e-3
        assert v["n_region_games"] == 4                       # 3 teams: double round robin
    assert out[1]["p_champion"] > out[2]["p_champion"] > out[3]["p_champion"]
    single = region_odds.simulate_region([1, 2, 3], m, n_sims=200, per_pair=1)
    assert all(v["n_region_games"] == 2 for v in single.values())


def test_simulated_region_games_have_no_ties():
    rng = np.random.default_rng(0)
    hg, ag = region_odds._sample_games(2, 4, _model(), 5000, rng)
    assert (hg != ag).all()


def test_prior_from_published_preseason():
    pre = {"season": "2026-27", "home_advantage_log": 0.1, "rho": 0.15,
           "teams": [{"team_id": 5, "attack": 1.4, "defense": 1.1},
                     {"team_id": 9, "attack": None, "defense": None}]}
    c = ps.prior_from_json(pre)
    assert c["alpha"] == {5: 1.4} and c["beta"] == {5: 1.1}
    assert abs(c["gamma"] - math.exp(0.1)) < 1e-12 and c["rho"] == 0.15
    assert ps.prior_from_json({"teams": []}) is None


def test_pipeline_uses_prior_only_for_its_season(tmp_path, monkeypatch):
    import json
    import scripts.run_full_pipeline as rfp
    monkeypatch.setattr(rfp.archive_module, "SEASONS_DIR", tmp_path / "seasons")
    monkeypatch.setattr(rfp, "PUBLIC_DIR", tmp_path / "public")
    (tmp_path / "public").mkdir()
    (tmp_path / "public" / "preseason.json").write_text(json.dumps(
        {"season": "2026-27", "teams": [{"team_id": 1, "attack": 1.2, "defense": 1.0}]}))
    got = rfp.load_season_prior("2026-27")
    assert got["prior_center"]["alpha"] == {1: 1.2}
    assert got["prior_center_sigma"] == ps.PRIOR_SIGMA
    assert got["prior_gamma_sigma"] == ps.PRIOR_GAMMA_SIGMA
    assert rfp.load_season_prior("2027-28") is None


def test_provisional_ids_map_to_live_ids_by_name():
    import scripts.run_full_pipeline as rfp
    import scripts.build_preseason as bp
    pid = bp.provisional_id("Baconton")
    assert pid >= rfp.PROVISIONAL_BASE and pid == bp.provisional_id("Baconton")
    pre = [{"team_id": 5, "name": "Alpha", "attack": 1.0, "defense": 1.0},
           {"team_id": pid, "name": "Baconton", "attack": 0.5, "defense": 2.0},
           {"team_id": bp.provisional_id("Nowhere"), "name": "Nowhere", "attack": 0.5, "defense": 2.0}]
    live = pd.DataFrame({"team_id": [5, 777], "name": ["Alpha", "Baconton"]})
    assert [t["team_id"] for t in rfp.remap_provisional(pre, live)] == [5, 777]


def test_new_programs_need_soccer_evidence(monkeypatch, tmp_path):
    import scripts.build_preseason as bp
    from pipeline import playoff_history as ph
    monkeypatch.setattr(bp.archive, "SEASONS_DIR", tmp_path)
    (tmp_path / "2025-26").mkdir()
    (tmp_path / "2025-26" / "ghsa_schedule.csv").write_text(
        "Class, Region, Area, School, Home, Visitor, Date/Time, Location, Home Score, Vistor Score, Final\n"
        "AAA,4,,Cross Creek,Cross Creek,Other,02/01/2026 7:00pm,,1,0,Y\n")
    align = {"Old School": ("1-AAA", "AAA"), "Cross Creek": ("4-AAA", "AAA"),
             "No Soccer High": ("4-AAA", "AAA"), "Area School": ("2-A", "A")}
    areas = {"Area School": ("2-A", "A")}
    resolver = ph.NameResolver(pd.DataFrame({"team_id": [1], "name": ["Old School"], "class": ["AAA"]}))
    schools = {359: {"name": "Cross Creek", "class": "AAA"}}
    got = {n["name"]: n for n in bp.find_new_programs("2026-27", align, areas, resolver, schools, {1})}
    assert set(got) == {"Cross Creek", "Area School"}
    assert got["Cross Creek"]["team_id"] == 359 and not got["Cross Creek"]["provisional_id"]
    assert got["Area School"]["provisional_id"]
