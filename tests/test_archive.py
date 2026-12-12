"""Tests for pipeline/archive.py."""

import json
from datetime import date

from pipeline import archive


def test_season_label():
    assert archive.season_label(archive.season_end_year(date(2026, 3, 1))) == "2025-26"
    assert archive.season_label(archive.season_end_year(date(2026, 6, 30))) == "2025-26"
    assert archive.season_label(archive.season_end_year(date(2026, 8, 1))) == "2026-27"


def _ratings(tmp_path):
    data = {"enrichment_coverage": {"n_games_total": 2}, "teams": [
        {"team_id": 1, "name": "A", "class": "AA", "region_or_area": "1-AA",
         "playoff_bracket": "AA", "psr_rank": 3, "maxpreps_state_rank": None,
         "schedule": [
             {"date": "2026-02-10", "opponent_id": 2, "opponent_name": "B",
              "goals_for": 9, "goals_against": 0, "home_away": "H"},
             {"date": "2026-02-12", "opponent_id": -5, "opponent_name": "Out Of State",
              "goals_for": 1, "goals_against": 2, "home_away": "N"}]},
        {"team_id": 2, "name": "B", "class": "AA", "region_or_area": "1-AA",
         "playoff_bracket": "AA", "psr_rank": 9, "maxpreps_state_rank": None,
         "schedule": [
             {"date": "2026-02-10", "opponent_id": 1, "opponent_name": "A",
              "goals_for": 0, "goals_against": 9, "home_away": "A"}]},
    ]}
    p = tmp_path / "ratings.json"
    p.write_text(json.dumps(data))
    return p


def test_load_season_ratings_rebuilds_games(tmp_path):
    teams, games, regions, cov = archive.load_season_ratings(_ratings(tmp_path))
    assert len(teams) == 2 and regions == {1: "1-AA", 2: "1-AA"}
    assert len(games) == 2                      # A–B deduplicated
    g = games.iloc[0]
    assert (g.home_team_id, g.away_team_id, g.home_goals, g.away_goals) == (1, 2, 9, 0)
    assert g.duration_used_min == 60            # mercy-rule imputation for MOV 9
    ng = games.iloc[1]
    assert ng.is_non_ghsa and ng.neutral_site and ng.non_ghsa_opponent_name == "Out Of State"
    assert cov == {"n_games_total": 2}


def test_archive_season_copies_public_files(tmp_path):
    pub = tmp_path / "public"
    pub.mkdir()
    (pub / "ratings.json").write_text("{}")
    dest = archive.archive_season("2030-31", public_dir=pub, seasons_dir=tmp_path / "seasons")
    assert (dest / "ratings.json").read_text() == "{}"
    assert not (dest / "brackets.json").exists()


def test_load_season_ratings_skips_playoff_rows(tmp_path):
    p = _ratings(tmp_path)
    data = json.loads(p.read_text())
    data["teams"][0]["schedule"].append(
        {"date": "2026-05-09", "opponent_id": 2, "opponent_name": "B", "goals_for": 2,
         "goals_against": 1, "home_away": "", "playoff_round": "Final"})
    p.write_text(json.dumps(data))
    _, games, _, _ = archive.load_season_ratings(p)
    assert len(games) == 2          # playoff rows come from playoff_games.csv instead


def test_soccer_index_guard():
    import scripts.run_full_pipeline as r
    bball = "<h2>2026-2027 GHSA Boys Basketball Schedule</h2>"
    assert r.soccer_index_status("2026-27", bball) == (False, "2026-2027 GHSA Boys Basketball Schedule")
    assert r.soccer_index_status("2026-27", "<h2>2026-2027 GHSA Boys Soccer Schedule</h2>")[0]
    assert not r.soccer_index_status("2026-27", "<h2>2025-2026 GHSA Boys Soccer Schedule</h2>")[0]
    assert not r.soccer_index_status("2026-27", "nothing here")[0]


def _publish(pub, season, tag):
    import json
    (pub / "ratings.json").write_text(json.dumps({"season": season, "tag": tag}))
    (pub / "bracket_odds.json").write_text(json.dumps([tag]))
    (pub / "brackets.json").write_text(json.dumps([tag]))


def test_roll_keeps_previous_season_viewable(tmp_path):
    import json
    from pipeline import archive
    pub = tmp_path / "public"
    pub.mkdir()
    _publish(pub, "2025-26", "old")
    assert archive.roll_public_season("2025-26", pub) is None        # same season: nothing
    dest = archive.roll_public_season("2026-27", pub)
    assert json.loads((dest / "ratings.json").read_text())["tag"] == "old"
    _publish(pub, "2026-27", "new")
    archive.write_season_index(pub)
    assert json.loads((pub / "seasons" / "index.json").read_text()) == \
        {"current": "2026-27", "archived": ["2025-26"]}


def test_publish_past_season_leaves_current_in_place(tmp_path):
    import json
    from pipeline import archive
    pub = tmp_path / "public"
    pub.mkdir()
    _publish(pub, "2026-27", "current")
    with archive.publish_past_season("2025-26", pub) as past:
        assert past.active
        _publish(pub, "2025-26", "refit")
    assert json.loads((pub / "ratings.json").read_text())["tag"] == "current"
    assert json.loads((pub / "seasons" / "2025-26" / "ratings.json").read_text())["tag"] == "refit"
    assert json.loads((pub / "seasons" / "index.json").read_text())["archived"] == ["2025-26"]
    # the same season as the site's: a normal publish
    with archive.publish_past_season("2026-27", pub) as same:
        assert not same.active
