"""
Build preseason ratings and region title odds for a new season.

Usage:
  python scripts/build_preseason.py                       # 2026-27 from 2025-26
  python scripts/build_preseason.py --offline             # reuse saved GHSA pages
  python scripts/build_preseason.py --carryover 0.6 --n-sims 20000

Inputs
  seasons/<prev>/final_ratings.json    last season's final Dixon-Coles fit
  seasons/<prev-1>/playoff_games.csv   earlier playoffs, to calibrate carry-over
  GHSA /<season>-region-alignments     new classes and regions (saved to
                                       seasons/<season>/region_alignments.json)
  GHSA rankings index                  every school's new classification
                                       (school-wide, whatever sport is showing;
                                       saved to seasons/<season>/school_classes.json)
  GHSA season schedule (CSV)           every school's posted games, and its
                                       soccer region/area (saved to
                                       seasons/<season>/ghsa_schedule.csv)
  seasons/<season>/schedules_manual.csv  fixtures known from elsewhere (optional)

Schedules: once GHSA's schedule is posted widely (see
pipeline/ghsa_schedule.FULL_SCHEDULE_SHARE), the playoff projection uses every
team's full schedule and PSR's 14-game minimum; before that it uses region
games only, for every team. The live pipeline re-runs this build each day
until the season's first games, whenever GHSA's schedule changes.

Output: public/preseason.json (and a copy in seasons/<season>/).

Teams are last season's boys-soccer teams that are still GHSA schools; new
programs appear once GHSA's boys-soccer page goes live for the season.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd  # noqa: E402

from model import playoff_odds, preseason as ps, region_odds  # noqa: E402
from model.simulate import _win_prob  # noqa: E402
from pipeline import archive, ghsa_schedule, playoff_history as ph, regions  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("preseason")

CLASS_ORDER = ["A", "A DII", "A DI", "AA", "AAA", "AAAA", "AAAAA", "AAAAAA", "AAAAAAA"]


def prev_label(label: str) -> str:
    y = int(label[:4]) - 1
    return f"{y}-{(y + 1) % 100:02d}"


def class_move(old: str, new: str) -> int | None:
    """+1 = moved up a class, −1 down, 0 same, None = not comparable (Private)."""
    if old not in CLASS_ORDER or new not in CLASS_ORDER:
        return None
    norm = lambda c: "A" if c.startswith("A D") else c  # noqa: E731
    a, b = CLASS_ORDER.index(norm(old)), CLASS_ORDER.index(norm(new))
    return (b > a) - (b < a)


def soccer_schools(season_dir: Path) -> set[str]:
    """School names in a saved GHSA boys-soccer schedule CSV (empty if none)."""
    path = season_dir / ghsa_schedule.FILE_NAME
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {r["School"].strip() for r in csv.DictReader(f, skipinitialspace=True) if r.get("School")}


def find_new_programs(label: str, align: dict, areas: dict, resolver: "ph.NameResolver",
                      schools: dict[int, dict], known: set[int]) -> list[dict]:
    """
    Schools in the season's regions/areas with no rating last season, where
    something says they play boys soccer: a Class A soccer area (soccer's own
    list), or a GHSA boys-soccer schedule this season or either of the last
    two. (The region alignment covers every sport, so a school in it may have
    no soccer team.) The id is GHSA's school id from the rankings index when
    the name is there, else a provisional id that the live pipeline maps back
    to GHSA's id by name (`provisional_id`).
    """
    evidence = set(areas)
    lab = label
    for _ in range(3):
        evidence |= soccer_schools(archive.SEASONS_DIR / lab)
        lab = prev_label(lab)
    by_name = {r["name"]: (t, r) for t, r in schools.items()}
    out = []
    for school, (reg, cls) in sorted(align.items()):
        if school not in evidence or resolver.resolve(school)[0] is not None:
            continue
        tid, row = by_name.get(school, (None, None))
        if tid is not None and tid in known:
            continue
        out.append({"team_id": tid if tid is not None else provisional_id(school), "name": school,
                    "class": (row or {}).get("class") or cls, "region": reg,
                    "provisional_id": tid is None})
    return out


PROVISIONAL_BASE = 9_000_000


def provisional_id(name: str) -> int:
    """A stable stand-in id (above GHSA's range) for a school GHSA hasn't listed yet."""
    import hashlib
    return PROVISIONAL_BASE + int(hashlib.md5(name.encode()).hexdigest()[:8], 16) % 1_000_000


def load_alignment(label: str, season_dir: Path, offline: bool) -> dict:
    path = season_dir / "region_alignments.json"
    if not offline:
        page = regions.fetch_alignment_page(label)
        if page:
            regions.save_region_map(page, season_dir)
            return page
        log.warning("couldn't fetch the %s alignment page; using the saved copy", label)
    return {k: tuple(v) for k, v in json.loads(path.read_text()).items()}


def load_school_classes(label: str, season_dir: Path, offline: bool) -> dict[int, dict]:
    """{team_id: {name, class}} from GHSA's rankings index (school classification)."""
    path = season_dir / "school_classes.json"
    if not offline:
        try:
            import pipeline.scrape_ghsa as sg
            sg.SEASON_YEAR = int(label[:4]) + 1
            rows = sg.scrape_index(sg._session())
            if rows:
                keep = [{"team_id": int(r["team_id"]), "name": r["name"], "class": r["class"]}
                        for r in rows]
                path.write_text(json.dumps(keep, indent=1))
        except Exception as e:  # noqa: BLE001
            log.warning("couldn't read GHSA's rankings index (%s); using the saved copy", e)
    if not path.exists():
        return {}
    return {r["team_id"]: r for r in json.loads(path.read_text())}


def load_fixtures(season_dir: Path, resolver: ph.NameResolver) -> list[dict]:
    path = season_dir / "schedules_manual.csv"
    if not path.exists():
        return []
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            h, a = resolver.resolve(r["home"])[0], resolver.resolve(r["away"])[0]
            out.append({**r, "home_id": h, "away_id": a, "neutral": r.get("neutral") in ("1", "true", "True")})
    return out


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", default=None, help="e.g. 2026-27 (default: the coming season)")
    ap.add_argument("--carryover", type=float, default=None,
                    help="override the calibrated carry-over k")
    ap.add_argument("--n-sims", type=int, default=10000)
    ap.add_argument("--n-playoff-sims", type=int, default=5000)
    ap.add_argument("--offline", action="store_true", help="use saved GHSA pages")
    ap.add_argument("--out", type=Path, default=Path("public/preseason.json"))
    args = ap.parse_args(argv)

    label = args.season or archive.season_label()
    prev = prev_label(label)
    season_dir = archive.SEASONS_DIR / label
    season_dir.mkdir(parents=True, exist_ok=True)
    prev_json = json.loads((archive.SEASONS_DIR / prev / "final_ratings.json").read_text())
    prev_teams = {int(t["team_id"]): t for t in prev_json["teams"]}
    model = ps.model_from_ratings(prev_json)

    # --- carry-over: calibrate on earlier playoffs (lag 1 and 2) -------------
    prev_class = {t: r["class"] for t, r in prev_teams.items()}
    calibration = []
    for lag in (1, 2):
        lab = prev
        for _ in range(lag):
            lab = prev_label(lab)
        gpath = archive.SEASONS_DIR / lab / "playoff_games.csv"
        if not gpath.exists():
            continue
        tab = ps.calibrate_carryover(model, prev_class, pd.read_csv(gpath))
        best = tab.loc[tab.log_loss.idxmin()]
        calibration.append({"lag_seasons": lag, "season": lab, "n_games": int(best.n),
                            "best_carryover": float(best.carryover),
                            "log_loss_best": round(float(best.log_loss), 4),
                            "log_loss_k1": round(float(tab[tab.carryover == 1.0].log_loss.iloc[0]), 4),
                            "table": tab.round(4).to_dict(orient="records")})
        log.info("carry-over calibration on %s (%d games, %d season back): best k = %.2f",
                 lab, int(best.n), lag, best.carryover)
    lag1 = [c for c in calibration if c["lag_seasons"] == 1]
    k = args.carryover if args.carryover is not None else (
        lag1[0]["best_carryover"] if lag1 else ps.DEFAULT_CARRYOVER)
    log.info("using carry-over k = %.2f", k)

    # --- new classes and regions --------------------------------------------
    align = load_alignment(label, season_dir, args.offline)
    # Class A soccer plays in areas, posted separately from the football regions
    areas = regions.load_areas(label, season_dir, args.offline)
    align = regions.apply_areas(align, areas)
    log.info("Class A: %s", f"{len(areas)} schools in {len(set(v[0] for v in areas.values()))} soccer areas"
             if areas else "no soccer areas posted; using the football regions")
    schools = load_school_classes(label, season_dir, args.offline)
    for t, r in prev_teams.items():        # placeholder rows (name = the id): GHSA's name
        if (not r.get("name") or str(r["name"]).isdigit()) and t in schools:
            r["name"] = schools[t]["name"]
    names = pd.DataFrame([{"team_id": t, "name": r["name"], "class": r["class"]}
                          for t, r in prev_teams.items()])
    resolver = ph.NameResolver(names)                      # whole names only
    align_by_team: dict[int, tuple[str, str]] = {}
    for school, (reg, cls) in align.items():
        tid = resolver.resolve(school)[0]
        if tid is not None and tid not in align_by_team:
            align_by_team[tid] = (reg, cls)

    teams, dropped, mismatch = [], [], []
    new_class: dict[int, str] = {}
    team_region: dict[int, str] = {}
    for t, r in prev_teams.items():
        if not r.get("name") or str(r["name"]).isdigit():
            continue                       # placeholder rows in the scrape
        idx_cls = (schools.get(t) or {}).get("class")
        reg, reg_cls = align_by_team.get(t, (None, None))
        cls = idx_cls or reg_cls
        if not cls:
            dropped.append(r["name"])
            continue
        if reg and idx_cls not in (None, "Private", reg_cls):
            mismatch.append(f"{r['name']} ({idx_cls} vs region {reg})")
            reg = None
        new_class[t] = cls
        teams.append(t)
        if reg:
            team_region[t] = reg
    log.info("%d of %d %s teams carry into %s; not found as %s schools: %s",
             len(teams), len(prev_teams), prev, label, label, ", ".join(sorted(dropped)) or "none")
    log.info("%d teams placed in regions; class/region disagreements left unplaced: %s",
             len(team_region), "; ".join(mismatch) or "none")

    # New programs: start low in their class (preseason.regress's newcomer rule).
    new_programs = find_new_programs(label, align, areas, resolver, schools, set(prev_teams))
    for n in new_programs:
        t = n["team_id"]
        prev_teams[t] = {"name": n["name"], "class": None, "new_program": True}
        new_class[t] = n["class"]
        teams.append(t)
        if n["class"] == "Private" or n["region"].split("-", 1)[1] == n["class"]:
            team_region[t] = n["region"]
    log.info("%d new programs: %s", len(new_programs),
             ", ".join(f"{n['name']} ({n['region']}{', provisional id' if n['provisional_id'] else ''})"
                       for n in new_programs) or "none")
    if new_programs:
        names = pd.concat([names, pd.DataFrame([{"team_id": n["team_id"], "name": n["name"], "class": n["class"]}
                                                for n in new_programs])], ignore_index=True)
        resolver = ph.NameResolver(names)

    pre = ps.regress(model, new_class, k, teams)

    # --- GHSA's posted schedule: soccer regions/areas and fixtures -----------
    schedule = ghsa_schedule.load(label, season_dir, resolver, offline=args.offline)
    if schedule is not None:
        moved = 0
        for t in teams:
            reg = schedule.school_region.get(t)
            if reg and reg != team_region.get(t):
                team_region[t] = reg
                moved += 1
        log.info("GHSA schedule: %d games; %d teams' regions/areas taken from it", len(schedule.games), moved)

    # --- fixtures known so far ------------------------------------------------
    fixtures = load_fixtures(season_dir, resolver)
    if schedule is not None:
        # GHSA's schedule replaces a team's manual rows once that team's
        # schedule is posted there (dates rarely match exactly, so matching
        # game by game would double-count).
        posted = set(schedule.school_class)
        fixtures = [f for f in fixtures if f["home_id"] not in posted and f["away_id"] not in posted]
        fixtures += [{"date": str(g["date"]), "home": g["home"], "away": g["away"],
                      "home_id": g["home_id"] if g["home_id"] > 0 else None,
                      "away_id": g["away_id"] if g["away_id"] > 0 else None,
                      "neutral": False, "kind": "regular" if min(g["home_id"], g["away_id"]) > 0 else "non-ghsa",
                      "source": "GHSA schedule"} for g in schedule.games if g["date"]]
    by_team: dict[int, list] = {}
    cache: dict = {}
    for f in fixtures:
        h, a = f["home_id"], f["away_id"]
        for me, opp, side in ((h, a, "H"), (a, h, "A")):
            if me is None or me not in pre["alpha"]:
                continue
            p = None
            if opp in pre["alpha"] and f.get("kind") != "scrimmage":
                ph_win = _win_prob(h, a, f["neutral"], pre, cache)
                p = round(ph_win if side == "H" else 1 - ph_win, 3)
            by_team.setdefault(me, []).append({
                "date": f["date"], "opponent_id": opp,
                "opponent_name": prev_teams[opp]["name"] if opp in prev_teams else (f["away"] if side == "H" else f["home"]),
                "home_away": "N" if f["neutral"] else side, "kind": f.get("kind", "regular"),
                "p_win": p, "same_region": bool(opp and team_region.get(opp) and team_region.get(opp) == team_region.get(me))})

    # --- region odds ----------------------------------------------------------
    groups: dict[str, list[int]] = {}
    for t in teams:
        if team_region.get(t):
            groups.setdefault(team_region[t], []).append(t)
    # A posted schedule decides how often region opponents meet (once or twice).
    per_pair: dict[str, int] = {}
    for reg in groups:
        counts: dict = {}
        for f in fixtures:
            h, a = f["home_id"], f["away_id"]
            if f.get("kind") == "regular" and h and a and team_region.get(h) == reg == team_region.get(a):
                key = frozenset((h, a))
                counts[key] = counts.get(key, 0) + 1
        if counts:
            per_pair[reg] = max(counts.values())
    season_teams = {t: {"bracket": new_class[t], "region": team_region.get(t)} for t in teams}
    season_fx, basis = playoff_odds.season_fixtures(
        groups, [], schedule=schedule, today=datetime.date.today(),
        team_ids=list(season_teams), per_pair=per_pair)
    per_pair = basis["per_pair"]
    log.info("simulating %d regions (%d sims each); meetings per pair from schedules: %s",
             len(groups), args.n_sims, per_pair or "none")
    odds = region_odds.simulate_all(groups, pre, n_sims=args.n_sims, per_pair=per_pair)

    # --- playoff odds (2026-27 format) ---------------------------------------
    # playoff_odds.season_fixtures chose the games: every posted game once
    # GHSA's schedule covers most teams, else region games only for everyone
    # (so a team whose schedule we happen to know, like Heritage's from its
    # calendar, carries no extra games). Known fixtures show in the team panel
    # with win chances either way.
    log.info("simulating the season and playoffs (%s, coverage %.0f%%): %d games to play, %d sims",
             basis["basis"], 100 * basis["coverage"], len(season_fx), args.n_playoff_sims)
    po = playoff_odds.simulate_season(pre, season_teams, groups, [], season_fx,
                                      n_sims=args.n_playoff_sims, seed=7,
                                      min_contests=basis["min_contests"])

    # --- assemble -------------------------------------------------------------
    rating = pre["rating"]
    order = sorted(teams, key=lambda t: -rating[t])
    rank_all = {t: i + 1 for i, t in enumerate(order)}
    rank_cls, rank_reg = {}, {}
    for key_fn, dest in ((lambda t: new_class[t], rank_cls), (lambda t: team_region.get(t), rank_reg)):
        seen: dict = {}
        for t in order:
            g = key_fn(t)
            if g is None:
                continue
            seen[g] = seen.get(g, 0) + 1
            dest[t] = seen[g]
    out_teams = []
    for t in order:
        r = prev_teams[t]
        reg = team_region.get(t)
        o = odds.get(reg, {}).get(t) if reg else None
        out_teams.append({
            "team_id": t, "name": r["name"], "class": new_class[t],
            "region": reg, "region_class": reg.split("-", 1)[1] if reg else None,
            "rating": round(rating[t], 4), "attack": round(pre["alpha"][t], 4),
            "defense": round(pre["beta"][t], 4),
            "rank_overall": rank_all[t], "rank_class": rank_cls.get(t), "rank_region": rank_reg.get(t),
            "carried": bool(pre["carried"][t]),
            "new_program": bool(r.get("new_program")),
            "class_move": class_move(r["class"], new_class[t]),
            "prev": {"class": r["class"], "region": r.get("region_or_area"), "record": r.get("record"),
                     "region_record": r.get("region_record"), "region_seed": r.get("region_seed"),
                     "rating": r.get("rating"), "rank_overall": r.get("rating_rank_overall"),
                     "rank_class": r.get("rating_rank_class"), "playoff_bracket": r.get("playoff_bracket")},
            "region_odds": o,
            "playoff_odds": po["teams"].get(t),
            "fixtures": sorted(by_team.get(t, []), key=lambda x: x["date"]),
        })

    region_info = {reg: {"class": reg.split("-", 1)[1], "n_teams": len(ts),
                         "games_per_opponent": per_pair.get(reg, region_odds.games_per_opponent(len(ts))),
                         "format_from": "schedule" if reg in per_pair else "assumed"}
                   for reg, ts in sorted(groups.items())}
    payload = {
        "season": label, "previous_season": prev,
        "built_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "carryover": k, "calibration": calibration,
        "n_sims": args.n_sims, "home_advantage_log": prev_json.get("hyperparams", {}).get("home_advantage_log"),
        "rho": pre.get("rho"),
        "notes": [
            f"Preseason rating = last season's final rating, regressed {round((1 - k) * 100)}% toward the average of the team's {label} class.",
            "Region odds: how often region opponents meet comes from GHSA's posted schedule where it shows; otherwise twice in regions of six or fewer and once in larger ones.",
            ("Regions and Class A areas are from GHSA's posted soccer schedule." if schedule is not None else
             "Regions are GHSA's 2026-28 alignment; Class A plays in GHSA's 2026-28 soccer areas." if areas else
             "Regions are GHSA's 2026-28 alignment (football regions). Class A soccer is an area sport; its areas may be grouped differently."),
            ("Playoff odds follow GHSA's 2026-27 format: region champions get home seeds (1-16), everyone else is seeded by PSR into 32-team brackets. " +
             ("PSR is projected from every team's full posted schedule (non-region and non-GHSA games included), with the 14-game minimum."
              if basis["basis"] == "full schedule" else
              "Until most teams' schedules are posted, PSR is projected from region games only, for every team (known non-region fixtures are left out so no team gets games the others don't). Within a region every opponent plays the same pool, so opponents' and opponents' opponents' win % sit near .500 and projected PSR is essentially region win %: good teams in weaker regions rise, teams in strong regions sink.")),
            f"Teams are {prev} boys-soccer teams, plus {len(new_programs)} schools new to our ratings that GHSA places in a {label} region or soccer area and that have played GHSA soccer recently or are in a Class A soccer area; they start in the lower part of their class."
            if new_programs else f"Teams are {prev} boys-soccer teams; new programs appear once GHSA's {label} boys-soccer page is live.",
        ],
        "regions": region_info,
        "playoffs": {"n_sims": args.n_playoff_sims, "field_size": 32, "home_seeds": 16,
                     "schedule_basis": basis["basis"], "schedule_coverage": basis["coverage"],
                     "scheduled_games": basis["scheduled"], "assumed_region_games": basis["assumed_region"],
                     "min_contests": basis["min_contests"],
                     "brackets": po["brackets"]},
        "schedule": ({"source": "GHSA", "games": len(schedule.games),
                      "sha1": schedule_hash(season_dir)} if schedule is not None else None),
        "teams": out_teams,
    }
    text = json.dumps(payload, indent=1, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    (season_dir / "preseason.json").write_text(text)
    log.info("wrote %s (%d teams, %d regions)", args.out, len(out_teams), len(region_info))
    return args.out


def schedule_hash(season_dir: Path) -> str | None:
    """Fingerprint of the saved GHSA schedule, to skip rebuilding when it hasn't changed."""
    import hashlib
    path = season_dir / ghsa_schedule.FILE_NAME
    return hashlib.sha1(path.read_bytes()).hexdigest() if path.exists() else None


if __name__ == "__main__":
    main()
