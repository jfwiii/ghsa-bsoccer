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
  seasons/<season>/schedules_manual.csv  fixtures known so far (optional)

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
from pipeline import archive, playoff_history as ph, regions  # noqa: E402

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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", default=None, help="e.g. 2026-27 (default: the coming season)")
    ap.add_argument("--carryover", type=float, default=None,
                    help="override the calibrated carry-over k")
    ap.add_argument("--n-sims", type=int, default=10000)
    ap.add_argument("--n-playoff-sims", type=int, default=5000)
    ap.add_argument("--offline", action="store_true", help="use saved GHSA pages")
    ap.add_argument("--out", type=Path, default=Path("public/preseason.json"))
    args = ap.parse_args()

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
    schools = load_school_classes(label, season_dir, args.offline)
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

    pre = ps.regress(model, new_class, k, teams)

    # --- fixtures known so far ------------------------------------------------
    fixtures = load_fixtures(season_dir, resolver)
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
    log.info("simulating %d regions (%d sims each); meetings per pair from schedules: %s",
             len(groups), args.n_sims, per_pair or "none")
    odds = region_odds.simulate_all(groups, pre, n_sims=args.n_sims, per_pair=per_pair)

    # --- playoff odds (2026-27 format) ---------------------------------------
    season_teams = {t: {"bracket": new_class[t], "region": team_region.get(t)} for t in teams}
    # Region games only, for every team: a team whose non-region schedule we
    # happen to know (Heritage, from its calendar) would otherwise carry extra,
    # mostly winnable games into PSR that no other team has. Known fixtures
    # still show in the team panel with win chances.
    season_fixtures = playoff_odds.remaining_region_fixtures(groups, [], per_pair)
    log.info("simulating the season and playoffs: %d games to play, %d sims",
             len(season_fixtures), args.n_playoff_sims)
    po = playoff_odds.simulate_season(pre, season_teams, groups, [], season_fixtures,
                                      n_sims=args.n_playoff_sims, seed=7)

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
            "Region odds assume every pair of region teams meets twice in regions of six or fewer and once otherwise, until schedules are posted.",
            "Regions are GHSA's 2026-28 alignment (football regions). Class A soccer is an area sport; its areas may be grouped differently.",
            "Playoff odds follow GHSA's 2026-27 format: region champions get home seeds (1-16), everyone else is seeded by PSR into 32-team brackets. Until schedules are posted, PSR is projected from region games only, for every team (known non-region fixtures are left out so no team gets games the others don't). Within a region every opponent plays the same pool, so opponents' and opponents' opponents' win % sit near .500 and projected PSR is essentially region win %: good teams in weaker regions rise, teams in strong regions sink.",
            f"Teams are {prev} boys-soccer teams; new programs appear once GHSA's {label} boys-soccer page is live.",
        ],
        "regions": region_info,
        "playoffs": {"n_sims": args.n_playoff_sims, "field_size": 32, "home_seeds": 16,
                     "brackets": po["brackets"]},
        "teams": out_teams,
    }
    text = json.dumps(payload, indent=1, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    (season_dir / "preseason.json").write_text(text)
    log.info("wrote %s (%d teams, %d regions)", args.out, len(out_teams), len(region_info))


if __name__ == "__main__":
    main()
