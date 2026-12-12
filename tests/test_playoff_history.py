"""Tests for pipeline/playoff_history.py."""

import pandas as pd

from pipeline import playoff_history as ph

EXPORT = """2024-2025 GHSA Class AAAAAA Boys State Soccer Championship

Round 1
Dacula: 6, Douglas Co: 0
Pebblebrook: 3(4), S Gwinnett: 3(3)
Campbell: 3, "Heritage,Con: 2"
Fugees Academy, 

Round 2
Dacula: 1, Pebblebrook: 0
Campbell, Fugees Academy

Finals
Dacula: 2, Campbell: 1

Results
1. Dacula
2024-2025
"""


def test_parse_results():
    games = ph.parse_results(EXPORT)
    assert len(games) == 5                       # bye and unplayed game skipped
    assert [g["round_index"] for g in games] == [0, 0, 0, 1, 2]
    assert all(g["rounds_total"] == 3 for g in games)
    so = games[1]
    assert (so["a_goals"], so["a_pk"], so["b_goals"], so["b_pk"]) == (3, 4, 3, 3)
    assert games[2]["b_name"] == "Heritage,Con" and games[2]["b_goals"] == 2


def _teams():
    rows = [(1, "Dacula", "AAAAAA"), (2, "Douglas County", "AAAAAA"),
            (3, "Pebblebrook", "AAAAAA"), (4, "South Gwinnett", "AAAAAA"),
            (5, "North Gwinnett", "AAAAAA"), (6, "Campbell", "AAAAAA"),
            (7, "Heritage, Conyers", "AAAAA"), (8, "Calvary Day School (Private)", "Private"),
            (9, "Starrs Mill", "AAAA"), (10, "North Paulding", "AAAAAA")]
    return pd.DataFrame(rows, columns=["team_id", "name", "class"])


def test_resolver_whole_name_only():
    r = ph.NameResolver(_teams())
    assert r.resolve("S Gwinnett")[0] == 4
    assert r.resolve("Heritage,Con")[0] == 7
    assert r.resolve("Calvary Day")[0] == 8                 # unique prefix
    assert r.resolve("Starr&#039;s Mill")[0] == 9           # HTML entity + apostrophe
    assert r.resolve("S Paulding")[0] is None               # not North Paulding
    assert r.resolve("Tallulah Falls")[0] is None


def test_build_and_merge(tmp_path):
    d = tmp_path / "2024-25" / "playoff_brackets"
    d.mkdir(parents=True)
    (d / "AAAAAA.txt").write_text(EXPORT)
    g = ph.build_playoff_games("2024-25", _teams(), seasons_dir=tmp_path)
    so = g[g["went_to_shootout"]].iloc[0]
    assert (so.home_goals_regulation, so.away_goals_regulation) == (3, 3)
    assert (so.home_goals, so.away_goals) == (4, 3)           # SO winner credited +1
    assert g["neutral_site"].all() and g["date_approximate"].all()
    assert list(g.sort_values("date")["round_index"]) == sorted(g["round_index"])
    assert g["date"].max() == pd.Timestamp("2025-05-09").date()

    ph.save_playoff_games(g, "2024-25", seasons_dir=tmp_path)
    po = ph.load_playoff_games(tmp_path / "2024-25")
    assert len(po) == 5 and po["is_playoff"].all()

    regular = pd.DataFrame([
        dict(date=pd.Timestamp("2025-04-25"), home_team_id=2, away_team_id=1, home_goals=0,
             away_goals=6, home_goals_regulation=0, away_goals_regulation=6,
             neutral_site=False, is_non_ghsa=False, duration_used_min=80),
        dict(date=pd.Timestamp("2025-03-01"), home_team_id=1, away_team_id=6, home_goals=2,
             away_goals=1, home_goals_regulation=2, away_goals_regulation=1,
             neutral_site=False, is_non_ghsa=False, duration_used_min=80),
    ])
    merged = ph.merge_with_regular_season(regular, po)
    # Dacula 6-0 Douglas Co duplicates the 4/25 schedule entry (window opens
    # 7 days before the nominal 4/28 first round of a 3-round bracket); the March
    # Dacula–Campbell 2-1 is outside the window, so the final is kept.
    assert len(merged) == 2 + 5 - 1
    assert merged["date"].is_monotonic_increasing


def test_bracket_from_export_keeps_byes_and_results():
    br = ph.bracket_from_export(EXPORT, "AAAAAA", ph.NameResolver(_teams()))
    assert br is not None
    assert [len(r["matchups"]) for r in br["rounds"]] == [4, 2, 1]
    assert [r["round_name"] for r in br["rounds"]] == ["Quarterfinals", "Semifinals", "Final"]
    r1 = br["rounds"][0]["matchups"]
    # slot order follows the export; the bye stays in its slot
    assert r1[3]["bot_name_raw"] == "BYE" and r1[3]["bottom_team_id"] is None
    assert not r1[3]["played"]
    so = r1[1]
    assert so["played"] and so["top_pk"] == 4 and so["winner_team_id"] == so["top_team_id"] == 3
    assert r1[2]["bot_name_raw"] == "Heritage,Con" and r1[2]["bottom_goals"] == 2
    # tree links: slot i of round r feeds game i // 2 of round r + 1
    sf = br["rounds"][1]["matchups"]
    assert r1[0]["feeds_into"] == r1[1]["feeds_into"] == sf[0]["game"]
    assert (sf[1]["top_from_game"], sf[1]["bottom_from_game"]) == (r1[2]["game"], r1[3]["game"])
    assert not sf[1]["played"]                   # "Campbell, Fugees Academy": no score
    final = br["rounds"][2]["matchups"][0]
    assert final["winner_team_id"] == 1          # Dacula


def test_bracket_from_export_rejects_odd_shape():
    odd = "Title\n\nRound 1\nA: 1, B: 0\nC: 1, D: 0\nE: 1, F: 0\n"
    assert ph.bracket_from_export(odd, "X", ph.NameResolver(_teams())) is None
    assert ph.bracket_from_export("", "X", ph.NameResolver(_teams())) is None


def test_class_slugs_follow_reclassification():
    assert list(ph.class_slugs("2025-26")) == ["AAAAAA", "AAAAA", "AAAA", "AAA", "AA",
                                               "A DI", "A DII", "Private"]
    assert list(ph.class_slugs("2026-27")) == ["AAAAAAA", "AAAAAA", "AAAAA", "AAAA", "AAA",
                                               "AA", "A", "Private"]
    assert ph.bracket_path("2026-27", "AAAAAAA") == \
        "/2026-2027-ghsa-class-aaaaaaa-boys-state-soccer-championship-bracket"
    assert ph.bracket_path("2024-25", "A DII") == \
        "/2024-2025-ghsa-class-a-division-ii-boys-state-soccer-championship-bracket"


def test_discover_class_slugs_reads_listing():
    class Resp:
        text = ('<a href="2026-2027-ghsa-private-boys-state-soccer-championship-bracket">'
                '<a href="2026-2027-ghsa-class-a-boys-state-soccer-championship-bracket">'
                '<a href="2026-2027-ghsa-class-aaaaaaa-boys-state-soccer-championship-bracket">'
                '<a href="2026-2027-ghsa-class-a-girls-state-soccer-championship-bracket">')

        def raise_for_status(self):
            pass

    class Sess:
        def get(self, url, timeout):
            assert url.endswith("/2026-2027-championship-brackets")
            return Resp()

    assert ph.discover_class_slugs("2026-27", session=Sess()) == {
        "AAAAAAA": "class-aaaaaaa", "A": "class-a", "Private": "private"}
