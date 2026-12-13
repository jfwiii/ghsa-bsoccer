"""
Rehearse an in-season pipeline run before the season starts.

Copies the repository to a scratch directory, makes up a coherent season
from the published preseason (region round robins on the new alignment,
last season's non-region and out-of-state pairings a year later, results
drawn from the preseason ratings plus noise up to a pretend "today"), writes
it as GHSA's schedule CSV, and runs scripts/run_full_pipeline.main() there
with only the network and the scrape replaced. Then checks what it wrote.

  python scripts/rehearse_season.py                       # schedule posted, Mar 10
  python scripts/rehearse_season.py --today 2027-02-20 --no-schedule
  python scripts/rehearse_season.py --keep /tmp/rehearsal # keep the copy to look at the site

Nothing in the real repository is touched.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent


def make_season(root: Path, label: str, today: dt.date, seed: int = 3):
    """(teams_raw, teams_df, games_df, schedule rows, live_id of provisional teams)."""
    sys.path.insert(0, str(root))
    from model import region_odds
    from pipeline import archive, ghsa_schedule

    rng = np.random.default_rng(seed)
    pre = json.loads((root / "public" / "preseason.json").read_text())
    assert pre["season"] == label, f"public/preseason.json is {pre['season']}, not {label}"
    start = int(label[:4])
    shift = pd.DateOffset(years=1)

    # live ids: GHSA's for most; provisional preseason ids become made-up "real" ones
    live = {}
    for i, t in enumerate(pre["teams"]):
        live[t["team_id"]] = t["team_id"] if t["team_id"] < 9_000_000 else 990_000 + i
    teams = []
    for t in pre["teams"]:
        reg = t["region"]
        teams.append({"team_id": live[t["team_id"]], "name": t["name"], "class": t["class"],
                      "region_or_area": reg, "structure_type": "area" if reg and reg.endswith("-A") else "region",
                      "is_private": t["class"] == "Private", "is_ghsa": True, "maxpreps_url_slug": None,
                      "maxpreps_ranking": None, "psr_rank": None})
    teams_df = pd.DataFrame(teams)
    region = {r["team_id"]: r["region_or_area"] for r in teams}
    name = {r["team_id"]: r["name"] for r in teams}

    # "true" strengths: the preseason plus noise
    alpha = {live[t["team_id"]]: t["attack"] * float(np.exp(rng.normal(0, 0.25))) for t in pre["teams"]}
    beta = {live[t["team_id"]]: t["defense"] * float(np.exp(rng.normal(0, 0.25))) for t in pre["teams"]}
    truth = {"alpha": alpha, "beta": beta, "gamma": float(np.exp(pre["home_advantage_log"] or 0)),
             "rho": pre.get("rho") or 0.0, "rating": {t: (alpha[t] / beta[t]) ** 0.5 for t in alpha}}

    # fixtures: region round robins (Jan 27 - Apr 9), then last season's other games a year on
    fixtures = []
    by_reg: dict[str, list[int]] = {}
    for t, r in region.items():
        if r:
            by_reg.setdefault(r, []).append(t)
    days = pd.date_range(f"{start + 1}-01-27", f"{start + 1}-04-09", freq="D")
    for r, ts in by_reg.items():
        per = region_odds.games_per_opponent(len(ts))
        for h, a in region_odds.assumed_fixtures(ts, per):
            fixtures.append((pd.Timestamp(rng.choice(days)), h, a))
    prev, _ = archive.load_season_games(root / "seasons" / pre["previous_season"], include_playoffs=False)
    for g in prev.itertuples():
        h, a = int(g.home_team_id), int(g.away_team_id)
        known_h, known_a = h in region, a in region
        if h > 0 and a > 0 and not (known_h and known_a):
            continue
        if known_h and known_a and region[h] and region[h] == region[a]:
            continue                                  # region games come from the round robin
        if (h < 0 and not known_a) or (a < 0 and not known_h):
            continue
        fixtures.append((pd.Timestamp(g.date) + shift, h, a))
    nonghsa_name = {}
    for g in prev[prev.is_non_ghsa].itertuples():
        other = int(g.away_team_id) if int(g.home_team_id) > 0 else int(g.home_team_id)
        nonghsa_name[other] = str(g.non_ghsa_opponent_name).replace(" (Non-GHSA)", "").strip()

    rows, games, sched = [], [], []
    first_tie = True
    for d, h, a in sorted(fixtures, key=lambda x: (x[0], x[1], x[2])):
        played = d.date() < today
        hg = ag = None
        if played:
            if h > 0 and a > 0:
                x, y = region_odds._sample_games(h, a, truth, 1, rng)
                hg, ag = int(x[0]), int(y[0])
                if first_tie and region.get(h) == region.get(a):
                    hg = ag = 0                       # one double forfeit, to see the warning
                    first_tie = False
            else:
                win = rng.random() < 0.7
                hg, ag = (3, 1) if (win == (h > 0)) else (1, 2)
        hn = name.get(h) or nonghsa_name.get(h, f"Out of state {abs(h)}")
        an = name.get(a) or nonghsa_name.get(a, f"Out of state {abs(a)}")
        if played:
            hid = h if h > 0 else ghsa_schedule.non_ghsa_id(hn)
            aid = a if a > 0 else ghsa_schedule.non_ghsa_id(an)
            games.append({"date": d, "home_team_id": hid, "away_team_id": aid,
                          "home_goals": hg, "away_goals": ag, "home_goals_regulation": hg,
                          "away_goals_regulation": ag, "neutral_site": False,
                          "is_non_ghsa": h < 0 or a < 0,
                          "non_ghsa_opponent_name": (f"{hn} (Non-GHSA)" if h < 0 else f"{an} (Non-GHSA)" if a < 0 else None),
                          "duration_used_min": 80, "observed_duration_min": None, "maxpreps_matched": False,
                          "score_discrepancy": False})
        for school in (h, a):
            if school <= 0:
                continue
            reg = region.get(school)
            num, cls = (reg.split("-", 1) if reg else ("", teams_df.set_index("team_id").loc[school, "class"]))
            rows.append({"Class": cls, "Region": "" if cls == "A" else num, "Area": num if cls == "A" else "",
                         "School": name[school], "Home": hn, "Visitor": an,
                         "Date/Time": d.strftime("%m/%d/%Y") + " 7:00pm", "Location": "",
                         "Home Score": "" if hg is None else hg, "Vistor Score": "" if ag is None else ag,
                         "Final": "Y" if played else "N"})
    games_df = pd.DataFrame(games)
    teams_raw = [{"team_id": r["team_id"], "name": r["name"], "class": r["class"]} for r in teams]
    provisional = {t["name"]: live[t["team_id"]] for t in pre["teams"] if t["team_id"] >= 9_000_000}
    return teams_raw, teams_df, games_df, rows, provisional


def write_csv(rows: list[dict], path: Path) -> None:
    cols = ["Class", "Region", "Area", "School", "Home", "Visitor", "Date/Time", "Location",
            "Home Score", "Vistor Score", "Final"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def run(root: Path, label: str, today: dt.date, with_schedule: bool, n_playoff_sims: int) -> dict:
    os.chdir(root)
    sys.path.insert(0, str(root))
    teams_raw, teams_df, games_df, rows, provisional = make_season(root, label, today)
    season_dir = root / "seasons" / label
    mock_csv = root / "rehearsal_schedule.csv"
    write_csv(rows, mock_csv)

    import scripts.run_full_pipeline as rfp
    import scripts.build_preseason as bp
    from pipeline import archive, ghsa_schedule, regions

    end_year = int(label[:4]) + 1
    archive.season_end_year = lambda today=None: end_year

    class FakeDate(dt.date):
        @classmethod
        def today(cls):
            return today
    rfp.datetime = types.SimpleNamespace(date=FakeDate, datetime=dt.datetime, timezone=dt.timezone)
    rfp.soccer_index_status = lambda label, page_text=None: (True, f"{label} boys soccer (rehearsal)")
    rfp.scrape_all_teams = lambda playoffs=False, team_ids=None: (teams_raw, [])
    saved_align = bp.load_alignment(label, season_dir, True)
    regions.fetch_alignment_page = lambda label: saved_align
    _load_areas = regions.load_areas
    regions.load_areas = lambda label, season_dir, offline=False: _load_areas(label, season_dir, True)
    rfp.ingest_season_brackets = lambda teams_df: None

    class FakeNormalizer:
        def __init__(self, *a, **k):
            pass

        def run(self):
            return teams_df.copy(), games_df.copy()
    rfp.Normalizer = FakeNormalizer

    def fake_fetch(label, dest_dir):
        if not with_schedule:
            return None
        dest = Path(dest_dir) / ghsa_schedule.FILE_NAME
        shutil.copy(mock_csv, dest)
        return dest
    ghsa_schedule.fetch_schedule_csv = fake_fetch
    if not with_schedule:
        (season_dir / ghsa_schedule.FILE_NAME).unlink(missing_ok=True)

    sys.argv = ["run_full_pipeline.py", "--no-maxpreps", "--n-playoff-sims", str(n_playoff_sims)]
    rfp.main()
    return {"provisional": provisional, "n_games": len(games_df), "n_fixtures_rows": len(rows)}


def check(root: Path, label: str, info: dict, with_schedule: bool) -> list[str]:
    """Problems found in what the run wrote (empty = all good)."""
    pub = root / "public"
    bad = []
    r = json.loads((pub / "ratings.json").read_text())
    if r.get("season") != label:
        bad.append(f"ratings.json season {r.get('season')}")
    hp = r.get("hyperparams", {})
    if "preseason_prior_sigma" not in hp:
        bad.append("ratings.json: fit didn't use the preseason prior")
    ids = {t["team_id"] for t in r["teams"]}
    for nm, tid in info["provisional"].items():
        if tid not in ids:
            bad.append(f"provisional team {nm} ({tid}) missing from ratings")
    po = json.loads((pub / "playoff_odds.json").read_text())
    if po.get("season") != label:
        bad.append(f"playoff_odds.json season {po.get('season')}")
    want = "full schedule" if with_schedule else "region games only"
    if po.get("schedule_basis") != want:
        bad.append(f"schedule basis {po.get('schedule_basis')}, expected {want}")
    for key, b in po["brackets"].items():
        champs = sum(t["round_probabilities"]["Champ"] for t in po["teams"] if t["bracket"] == key)
        made = sum(t["p_playoffs"] for t in po["teams"] if t["bracket"] == key)
        if abs(champs - 1) > 1e-6:
            bad.append(f"{key}: champion odds sum to {champs:.4f}")
        if made > 32 + 1e-6:
            bad.append(f"{key}: {made:.2f} expected playoff teams")
        if b["n_teams"] > 32 and b.get("median_cut_psr") is None:
            bad.append(f"{key}: no cut line")
    br = json.loads((pub / "brackets.json").read_text())
    brs = br if isinstance(br, list) else br.get("brackets", [])
    if not brs or any(b.get("source") != "projected" for b in brs):
        bad.append("brackets.json isn't the projected field")
    idx = json.loads((pub / "seasons" / "index.json").read_text()) if (pub / "seasons" / "index.json").exists() else None
    if idx is not None and label not in json.dumps(idx):
        bad.append("season index doesn't list the season")
    if not (root / "seasons" / label / "ratings.json").exists():
        bad.append("season not archived")
    return bad


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--today", default="2027-03-10")
    ap.add_argument("--no-schedule", action="store_true", help="GHSA hasn't posted the schedule")
    ap.add_argument("--n-playoff-sims", type=int, default=500)
    ap.add_argument("--keep", type=Path, default=None, help="copy the repo here and keep it")
    args = ap.parse_args(argv)
    root = args.keep or Path(tempfile.mkdtemp(prefix="rehearsal-"))
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(REPO, root, ignore=shutil.ignore_patterns(".git", "__pycache__", "node_modules"))
    today = dt.date.fromisoformat(args.today)
    info = run(root, args.season, today, not args.no_schedule, args.n_playoff_sims)
    problems = check(root, args.season, info, not args.no_schedule)
    print(f"\nrehearsal in {root}: {info['n_games']} games played by {today}")
    print("OK" if not problems else "PROBLEMS:\n  " + "\n  ".join(problems))
    if not args.keep:
        shutil.rmtree(root, ignore_errors=True)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
