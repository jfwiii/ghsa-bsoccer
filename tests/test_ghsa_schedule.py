import datetime as dt
import json

import pandas as pd

from model import playoff_odds
from pipeline import ghsa_schedule, playoff_history as ph

HEADER = "Class, Region, Area, School, Home, Visitor, Date/Time, Location, Home Score, Vistor Score, Final\n"


def _resolver(names):
    return ph.NameResolver(pd.DataFrame([{"team_id": i + 1, "name": n, "class": "AAAA"}
                                         for i, n in enumerate(names)]))


def test_parse_dedupes_and_reads_regions():
    text = HEADER + "\n".join([
        'AAAA,7,,"Heritage, Catoosa","Heritage, Catoosa",Ringgold,02/10/2027,,2,1,Y',
        'AAA,6,,Ringgold,"Heritage, Catoosa",Ringgold,02/10/2027,,2,1,Y',
        'AAAA,7,,"Heritage, Catoosa",Dalton,"Heritage, Catoosa",02/20/2027,,,,N',
        'A,,3,Trion,Trion,Out Of State (TN),03/01/2027,,,,N',
        'AAAA,7,,"Heritage, Catoosa","Heritage, Catoosa",TBA,03/05/2027,,,,N',
    ])
    sch = ghsa_schedule.build_schedule(ghsa_schedule.read_rows(text),
                                       _resolver(["Heritage, Catoosa", "Ringgold", "Dalton", "Trion"]))
    assert len(sch.games) == 3                        # the Ringgold game once, TBA dropped
    assert sch.school_region == {1: "7-AAAA", 2: "6-AAA", 4: "3-A"}   # Class A: area
    g = next(g for g in sch.games if g["away_id"] == 2)
    assert g["final"] and (g["home_goals"], g["away_goals"]) == (2, 1)
    oos = next(g for g in sch.games if g["home_id"] == 4)
    assert oos["away_id"] < 0                         # non-GHSA opponent


def test_remaining_skips_played_and_past():
    sch = ghsa_schedule.Schedule(games=[
        {"date": dt.date(2027, 2, 10), "home_id": 1, "away_id": 2, "final": True},
        {"date": dt.date(2027, 3, 1), "home_id": 1, "away_id": 3, "final": False},   # played early (scrape has it)
        {"date": dt.date(2027, 3, 5), "home_id": 2, "away_id": 3, "final": False},
        {"date": dt.date(2027, 2, 20), "home_id": 3, "away_id": 4, "final": False},  # past, no result
    ], school_region={}, school_class={})
    played = [(1, 2, 1, 0), (1, 3, 0, 1)]
    rem = sch.remaining(played, dt.date(2027, 2, 25))
    assert [(g["home_id"], g["away_id"]) for g in rem] == [(2, 3)]


def _games(pairs, start=dt.date(2027, 3, 1)):
    return [{"date": start + dt.timedelta(days=i), "home_id": h, "away_id": a, "final": False}
            for i, (h, a) in enumerate(pairs)]


def test_season_fixtures_region_only_until_schedules_are_broad():
    regions = {"1-AA": [1, 2, 3], "2-AA": [4, 5, 6]}
    # only team 1 has non-region games posted
    sched = ghsa_schedule.Schedule(_games([(1, 4), (1, 5), (1, -9), (1, 2)]), {}, {})
    fx, info = playoff_odds.season_fixtures(regions, [], sched, dt.date(2027, 2, 1), team_ids=range(1, 7))
    assert info["basis"] == "region games only" and info["min_contests"] == 0
    assert all({h, a} <= {1, 2, 3} or {h, a} <= {4, 5, 6} for h, a in fx)
    assert sum(1 for h, a in fx if {h, a} == {1, 2}) == 2          # posted game + one assumed
    # regions of three meet twice (assumed): the posted 1-2 game plus five assumed
    # in 1-AA (a half-posted region doesn't set the format), six in 2-AA
    assert len(fx) == 12


def test_season_fixtures_full_schedule_when_most_teams_posted(monkeypatch):
    monkeypatch.setattr(ghsa_schedule, "FULL_SCHEDULE_GAMES", 3)
    regions = {"1-AA": [1, 2, 3], "2-AA": [4, 5, 6]}
    pairs = [(1, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 6), (1, 4), (2, 5), (3, 6), (1, -9)]
    sched = ghsa_schedule.Schedule(_games(pairs), {}, {})
    fx, info = playoff_odds.season_fixtures(regions, [], sched, dt.date(2027, 2, 1), team_ids=range(1, 7))
    assert info["basis"] == "full schedule" and info["min_contests"] == playoff_odds.PSR_MIN_CONTESTS
    assert sorted(fx) == sorted(pairs) and info["assumed_region"] == 0
    assert info["per_pair"] == {"1-AA": 1, "2-AA": 1}             # full round robins posted


def test_refresh_preseason_skips_when_season_started_or_unchanged(tmp_path, monkeypatch):
    import scripts.run_full_pipeline as rp
    import scripts.build_preseason as bp
    monkeypatch.setattr(rp, "PUBLIC_DIR", tmp_path)
    monkeypatch.setattr(rp.archive_module, "SEASONS_DIR", tmp_path / "seasons")
    calls = []
    monkeypatch.setattr(bp, "main", lambda argv=None: calls.append(argv))
    fetched = []

    def fake_fetch(label, dest):
        dest.mkdir(parents=True, exist_ok=True)
        (dest / ghsa_schedule.FILE_NAME).write_text(HEADER)
        fetched.append(label)
        return dest / ghsa_schedule.FILE_NAME
    monkeypatch.setattr(rp.ghsa_schedule, "fetch_schedule_csv", fake_fetch)

    (tmp_path / "ratings.json").write_text(json.dumps({"season": "2025-26"}))
    (tmp_path / "preseason.json").write_text(json.dumps({"season": "2026-27", "schedule": None}))
    rp.refresh_preseason("2026-27")
    assert calls == [[]]                                   # schedule appeared → rebuild

    sha = bp.schedule_hash(tmp_path / "seasons" / "2026-27")
    (tmp_path / "preseason.json").write_text(json.dumps({"season": "2026-27", "schedule": {"sha1": sha}}))
    rp.refresh_preseason("2026-27")
    assert calls == [[]]                                   # unchanged → no rebuild

    (tmp_path / "ratings.json").write_text(json.dumps({"season": "2026-27"}))
    rp.refresh_preseason("2026-27")
    assert len(fetched) == 2 and calls == [[]]             # season under way → nothing
