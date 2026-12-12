"""
Full pipeline runner.

Usage:
  python scripts/run_full_pipeline.py
  python scripts/run_full_pipeline.py --mini            # small test run with cached fixtures
  python scripts/run_full_pipeline.py --no-maxpreps     # GHSA-only, graceful degradation
  python scripts/run_full_pipeline.py --playoffs        # shorter cache TTL
  python scripts/run_full_pipeline.py --skip-sim        # skip bracket simulation
  python scripts/run_full_pipeline.py --from-season seasons/2025-26
        # re-model an archived season (no scraping): rebuilds games from its
        # ratings.json, reuses its brackets.json, republishes public/*.json

Each scraping run also copies public/*.json to seasons/<season>/ (see
pipeline/archive.py).
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import sys
from pathlib import Path

ENRICHMENT_CACHE_PATH = Path("pipeline/maxpreps_enrichment.json")

# Ensure repo root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline import normalize as norm_module
from pipeline.normalize import Normalizer, save_parquets
from pipeline.scrape_ghsa import scrape_all_teams, scrape_region_alignments
from pipeline.scrape_maxpreps import MaxPrepsAbort, MaxPrepsClient, discover_slugs, enrich_games
from pipeline.brackets import ingest_all_brackets, save_brackets, load_brackets
from pipeline import archive as archive_module
from pipeline import playoff_history
from model import massey as massey_module
from model import dixon_coles
from model import simulate as sim_module
from model import evaluate as eval_module

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("pipeline")

PUBLIC_DIR = Path("public")
DATA_DIR = Path("data")

# Mini-mode: a handful of team IDs for fast integration testing
MINI_TEAM_IDS = [76, 38, 611, 100, 200, 300, 400, 500, 600, 700]


def _resolve_region_alignments(region_map: dict, teams_raw: list[dict]) -> dict[int, str]:
    """Fuzzy-match region alignment school names to team_ids, class-scoped."""
    from rapidfuzz import fuzz, process as fz_process
    class_teams: dict[str, list[tuple[str, int]]] = {}
    for t in teams_raw:
        cls = t.get("class", "")
        if cls and t.get("name"):
            class_teams.setdefault(cls, []).append((t["name"], int(t["team_id"])))

    result: dict[int, str] = {}
    for school_name, (region_label, school_class) in region_map.items():
        candidates = class_teams.get(school_class, [])
        if not candidates:
            continue
        names = [n for n, _ in candidates]
        match = fz_process.extractOne(school_name, names, scorer=fuzz.WRatio)
        if match and match[1] >= 80:
            tid = candidates[names.index(match[0])][1]
            result[tid] = region_label
    log.info("region alignment: matched %d/%d teams", len(result), len(region_map))
    return result


def _ghsa_region_sort(
    tids: list,
    region_records: dict,
    region_game_list: list,
    id_to_meta: dict,
    dc_ratings: dict,
    _visited: frozenset = frozenset(),
) -> list:
    """Sort tied region teams by GHSA tiebreaker steps 2–7."""
    if len(tids) <= 1:
        return list(tids)
    key = frozenset(tids)
    if key in _visited:
        return sorted(tids, key=lambda t: (
            id_to_meta.get(t, {}).get("psr_rank") is None,
            id_to_meta.get(t, {}).get("psr_rank") or 0,
            -(dc_ratings.get(t) or 0),
        ))
    _visited = _visited | {key}
    tid_set = set(tids)

    h2h_games = [(h, a, hg, ag) for h, a, hg, ag in region_game_list
                 if h in tid_set and a in tid_set]

    h2h_w:      dict = {t: 0 for t in tids}
    h2h_l:      dict = {t: 0 for t in tids}
    h2h_ga:     dict = {t: 0 for t in tids}
    h2h_gd_cap: dict = {t: 0 for t in tids}
    for h, a, hg, ag in h2h_games:
        if hg > ag:
            h2h_w[h] += 1; h2h_l[a] += 1
        elif ag > hg:
            h2h_w[a] += 1; h2h_l[h] += 1
        cap = 3
        h2h_ga[h] += ag;  h2h_ga[a] += hg
        h2h_gd_cap[h] += max(-cap, min(cap, hg - ag))
        h2h_gd_cap[a] += max(-cap, min(cap, ag - hg))

    rgn_ga:     dict = {t: 0 for t in tids}
    rgn_gd_cap: dict = {t: 0 for t in tids}
    for h, a, hg, ag in region_game_list:
        cap = 3
        if h in tid_set:
            rgn_ga[h] += ag
            rgn_gd_cap[h] += max(-cap, min(cap, hg - ag))
        if a in tid_set:
            rgn_ga[a] += hg
            rgn_gd_cap[a] += max(-cap, min(cap, ag - hg))

    def _step_key(t: int) -> tuple:
        tot = h2h_w[t] + h2h_l[t]
        wpct = h2h_w[t] / tot if tot else 0.0
        return (
            -wpct,
            -(h2h_w[t] - h2h_l[t]),
            h2h_ga[t],
            -h2h_gd_cap[t],
            rgn_ga[t],
            -rgn_gd_cap[t],
        )

    sorted_tids = sorted(tids, key=_step_key)

    result: list = []
    i = 0
    while i < len(sorted_tids):
        j = i + 1
        while j < len(sorted_tids) and _step_key(sorted_tids[j]) == _step_key(sorted_tids[i]):
            j += 1
        group = sorted_tids[i:j]
        if len(group) > 1:
            group = _ghsa_region_sort(group, region_records, region_game_list,
                                      id_to_meta, dc_ratings, _visited)
        result.extend(group)
        i = j
    return result


def _is_playoff(g) -> bool:
    v = g.get("is_playoff", False)
    return bool(v) if v is not None and not (isinstance(v, float) and v != v) else False


def _playoff_round_label(g) -> str | None:
    """'Rd 1', 'Rd 2', ..., 'QF', 'SF', 'Final' for a playoff game row."""
    if not _is_playoff(g):
        return None
    total, idx = int(g["rounds_total"]), int(g["round_index"])
    from_end = total - 1 - idx
    return {0: "Final", 1: "SF", 2: "QF"}.get(from_end, f"Rd {idx + 1}")


def build_ratings_json(teams_df: pd.DataFrame, games_df: pd.DataFrame,
                       dc_result: dict, massey_result: dict,
                       enrichment_coverage: dict,
                       team_regions: dict[int, str] | None = None) -> dict:
    # pandas turns missing values into NaN (float, truthy, not valid JSON);
    # normalise them to None so regions/ranks stay "absent" downstream.
    def _clean(k, v):
        if isinstance(v, float):
            if v != v:
                return None
            if k in ("psr_rank", "maxpreps_ranking") and v.is_integer():
                return int(v)
        return v

    id_to_meta: dict[int, dict] = {
        int(r["team_id"]): {k: _clean(k, v) for k, v in r.items()}
        for r in teams_df.to_dict("records")
    }

    # Compute ranks
    alpha = dc_result.get("alpha", {})
    beta = dc_result.get("beta", {})
    rating = dc_result.get("rating", {})

    sorted_by_rating = sorted(rating.items(), key=lambda x: -x[1])
    overall_rank = {tid: i + 1 for i, (tid, _) in enumerate(sorted_by_rating)}

    # Per-class rank
    class_teams: dict[str, list[tuple[int, float]]] = {}
    for tid, r in sorted_by_rating:
        meta = id_to_meta.get(tid, {})
        cls = meta.get("class", "")
        class_teams.setdefault(cls, []).append((tid, r))
    class_rank: dict[int, int] = {}
    for cls, lst in class_teams.items():
        for i, (tid, _) in enumerate(lst):
            class_rank[tid] = i + 1

    massey_ratings = massey_result.get("ratings", {})
    n_teams = len(sorted_by_rating)

    # Build team → (class, region) lookup — must come before region_rank so the
    # reconciled region (from team_regions alignment scrape) is used everywhere.
    team_class_region: dict[int, tuple[str, str]] = {}
    for tid_r, _ in sorted_by_rating:
        meta_r = id_to_meta.get(tid_r, {})
        cls_r = meta_r.get("class", "")
        rgn_r = (team_regions or {}).get(tid_r) or meta_r.get("region_or_area") or ""
        team_class_region[tid_r] = (cls_r, rgn_r)

    # Per-region rank (uses reconciled region, not raw meta only)
    region_teams: dict[str, list[tuple[int, float]]] = {}
    for tid, r in sorted_by_rating:
        region = team_class_region.get(tid, ("", ""))[1]
        if region:
            region_teams.setdefault(region, []).append((tid, r))
    region_rank: dict[int, int] = {}
    for region, lst in region_teams.items():
        for i, (tid, _) in enumerate(lst):
            region_rank[tid] = i + 1

    # Records from games_df — use GHSA-reported scores so SO wins count as wins
    records: dict[int, tuple[int, int, int]] = {}  # team_id → (W, L, T)
    for _, g in games_df.iterrows():
        h, a = int(g["home_team_id"]), int(g["away_team_id"])
        hg, ag = g["home_goals"], g["away_goals"]
        if pd.isna(hg) or pd.isna(ag):
            continue
        hg, ag = int(hg), int(ag)
        for tid, gf, ga in [(h, hg, ag), (a, ag, hg)]:
            w, l, t = records.get(tid, (0, 0, 0))
            if gf > ga:
                records[tid] = (w + 1, l, t)
            elif ga > gf:
                records[tid] = (w, l + 1, t)
            else:
                records[tid] = (w, l, t + 1)

    # Compute region records (W-L vs same class+region opponents)
    # Use GHSA-reported scores: SO wins count as wins, phantom goal preserved for tiebreaker goals
    region_records: dict[int, tuple[int, int, int]] = {}
    for _, g in games_df.iterrows():
        if _is_playoff(g):
            continue  # state playoffs are not region games
        h, a = int(g["home_team_id"]), int(g["away_team_id"])
        hg, ag = g["home_goals"], g["away_goals"]
        if pd.isna(hg) or pd.isna(ag):
            continue
        hg, ag = int(hg), int(ag)
        h_cr = team_class_region.get(h, ("", ""))
        a_cr = team_class_region.get(a, ("", ""))
        if h_cr[0] != a_cr[0] or not h_cr[1] or h_cr[1] != a_cr[1]:
            continue
        for tid, gf, ga in [(h, hg, ag), (a, ag, hg)]:
            w, l, t = region_records.get(tid, (0, 0, 0))
            if gf > ga:
                region_records[tid] = (w + 1, l, t)
            elif ga > gf:
                region_records[tid] = (w, l + 1, t)
            else:
                region_records[tid] = (w, l, t + 1)

    # Compute region seeds — full GHSA 7-step tiebreaker
    # Use GHSA-reported scores: GHSA rules treat SO wins as one-goal wins (phantom goal = correct delta)
    region_game_list: list = []
    for _, _g in games_df.iterrows():
        if _is_playoff(_g):
            continue
        _h, _a = int(_g["home_team_id"]), int(_g["away_team_id"])
        _hg, _ag = _g["home_goals"], _g["away_goals"]
        if pd.isna(_hg) or pd.isna(_ag):
            continue
        _hg, _ag = int(_hg), int(_ag)
        _h_cr = team_class_region.get(_h, ("", ""))
        _a_cr = team_class_region.get(_a, ("", ""))
        if _h_cr[0] != _a_cr[0] or not _h_cr[1] or _h_cr[1] != _a_cr[1]:
            continue
        region_game_list.append((_h, _a, _hg, _ag))

    dc_ratings = dc_result.get("rating", {})

    region_groups: dict = {}
    for tid_r, _r_r in sorted_by_rating:
        cr = team_class_region.get(tid_r, ("", ""))
        if not cr[1]:
            continue
        region_groups.setdefault(cr, []).append(tid_r)

    region_seed: dict[int, int] = {}
    for cr, group_tids in region_groups.items():
        def _wl_key(t: int) -> tuple:
            rw, rl, rt = region_records.get(t, (0, 0, 0))
            tot = rw + rl + rt
            return (-(rw / tot) if tot else 0.0, -(rw - rl))

        sorted_wl = sorted(group_tids, key=_wl_key)
        final: list = []
        i = 0
        while i < len(sorted_wl):
            j = i + 1
            while j < len(sorted_wl) and _wl_key(sorted_wl[j]) == _wl_key(sorted_wl[i]):
                j += 1
            tied = sorted_wl[i:j]
            if len(tied) > 1:
                tied = _ghsa_region_sort(tied, region_records, region_game_list,
                                         id_to_meta, dc_ratings)
            final.extend(tied)
            i = j

        for i, tid_r in enumerate(final):
            region_seed[tid_r] = i + 1

    # Build per-team schedules
    def _fmt_rec(wlt: tuple) -> str:
        w, l, t = wlt
        return f"{w}-{l}" + (f"-{t}" if t else "")

    # Build non-GHSA name lookup (synthetic negative IDs not in id_to_meta)
    non_ghsa_names: dict[int, str] = {}
    for _, g in games_df.iterrows():
        name = g.get("non_ghsa_opponent_name")
        if name:
            h, a = int(g["home_team_id"]), int(g["away_team_id"])
            for tid in (h, a):
                if tid < 0:
                    non_ghsa_names[tid] = name

    pmf_cache: dict = {}
    schedules: dict[int, list] = {}
    for _, g in games_df.iterrows():
        h, a = int(g["home_team_id"]), int(g["away_team_id"])
        # Use GHSA-reported scores for display/result/impact — SO wins count as wins,
        # scores match what GHSA publishes. Regulation scores are only for model fitting.
        hg = int(g["home_goals"])
        ag = int(g["away_goals"])
        date_str = str(g["date"])[:10]
        neutral = bool(g.get("neutral_site", False))
        playoff_round = _playoff_round_label(g)
        # P(home team wins) — used to compute both teams' impact scores
        p_h_wins = sim_module._win_prob(h, a, neutral, dc_result, pmf_cache)
        for tid, gf, ga, opp_id, is_home in [
            (h, hg, ag, a, True), (a, ag, hg, h, False)
        ]:
            if tid not in id_to_meta:
                continue  # skip non-GHSA synthetic team entries
            result = "W" if gf > ga else ("L" if ga > gf else "T")
            outcome = 1.0 if gf > ga else (0.5 if gf == ga else 0.0)
            p_win = p_h_wins if is_home else (1.0 - p_h_wins)
            # Impact = how much the result exceeded/fell short of expectation, ×10
            impact = round((outcome - p_win) * 10, 1)
            home_away = "N" if neutral else ("H" if is_home else "A")
            if playoff_round:
                home_away = ""  # bracket exports don't name the host
            opp_meta = id_to_meta.get(opp_id, {})
            opp_name = opp_meta.get("name") or non_ghsa_names.get(opp_id, str(opp_id))
            schedules.setdefault(tid, []).append({
                "date": date_str,
                "opponent_id": opp_id,
                "opponent_name": opp_name,
                "opponent_record": _fmt_rec(records.get(opp_id, (0, 0, 0))),
                "opponent_rating": round(rating.get(opp_id, 0.0), 4),
                "goals_for": gf,
                "goals_against": ga,
                "result": result,
                "home_away": home_away,
                "impact": impact,
            })
            if playoff_round:
                # date is nominal for the round; show the round instead
                schedules[tid][-1]["playoff_round"] = playoff_round

    teams_out = []
    for tid, r in sorted_by_rating:
        meta = id_to_meta.get(tid, {})
        w, l, t = records.get(tid, (0, 0, 0))
        rec = f"{w}-{l}" + (f"-{t}" if t else "")

        rw, rl, rt = region_records.get(tid, (0, 0, 0))
        region_rec = f"{rw}-{rl}" + (f"-{rt}" if rt else "") if (rw or rl or rt) else None

        # Playoff bracket assignment
        cls = meta.get("class", "")
        is_private = meta.get("is_private", False)
        bracket = "Private" if is_private else cls

        teams_out.append({
            "team_id": tid,
            "name": meta.get("name", str(tid)),
            "class": cls,
            "region_or_area": (team_regions or {}).get(tid) or meta.get("region_or_area"),
            "playoff_bracket": bracket,
            "record": rec,
            "region_record": region_rec,
            "region_seed": region_seed.get(tid),
            "attack": round(alpha.get(tid, 1.0), 4),
            "defense": round(beta.get(tid, 1.0), 4),
            "rating": round(r, 4),
            "rating_rank_overall": overall_rank.get(tid),
            "rating_rank_class": class_rank.get(tid),
            "rating_rank_region": region_rank.get(tid),
            "maxpreps_state_rank": meta.get("maxpreps_ranking"),
            "psr_rank": meta.get("psr_rank"),
            "schedule": sorted(schedules.get(tid, []), key=lambda x: x["date"]),
        })

    return {
        "fit_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hyperparams": {
            "xi": 0.015,
            "home_advantage_log": round(dc_result.get("log_gamma", 0.18), 4),
            "rho": round(dc_result.get("rho", -0.08), 4),
            "strength_prior_sigma": dixon_coles.STRENGTH_PRIOR_SIGMA,
        },
        "enrichment_coverage": enrichment_coverage,
        "n_playoff_games": int(games_df["is_playoff"].fillna(False).astype(bool).sum())
                           if "is_playoff" in games_df.columns else 0,
        "teams": teams_out,
    }


def model_and_publish(teams_df: pd.DataFrame, games_df: pd.DataFrame,
                      team_regions: dict[int, str], enrichment_coverage: dict,
                      brackets: list[dict] | None, args,
                      maxpreps_rankings: dict[int, int] | None = None) -> None:
    """M4–M6: fit models, evaluate, write public/ratings.json and bracket odds."""
    # -----------------------------------------------------------------------
    # M4: Massey warm start
    # -----------------------------------------------------------------------
    log.info("=== M4: Massey fit ===")
    massey_result = massey_module.fit(games_df, teams_df,
                                      maxpreps_rankings=maxpreps_rankings or None)

    # -----------------------------------------------------------------------
    # M5: Dixon-Coles fit
    # -----------------------------------------------------------------------
    log.info("=== M5: Dixon-Coles fit ===")
    # Held-out evaluation: fit on the oldest 85%, score the newest 15%.
    train_df, test_df = eval_module.split_holdout(games_df)
    train_massey = massey_module.fit(train_df, teams_df,
                                     maxpreps_rankings=maxpreps_rankings or None)
    eval_fit = dixon_coles.fit(train_df, train_massey)
    eval_report = eval_module.evaluate(eval_fit, test_df, train_massey, teams_df)
    eval_module.save_eval_report(eval_report)

    # Published ratings use every game, including the newest (and any state
    # playoff games already played).
    dc_result = dixon_coles.fit(games_df, massey_result)

    # Bracket odds are a pre-tournament forecast: when playoff results are in
    # the data, simulate from a fit that excludes them so the odds don't see
    # the outcomes they forecast.
    playoff_mask = games_df.get("is_playoff", pd.Series(False, index=games_df.index))
    playoff_mask = playoff_mask.fillna(False).astype(bool)
    if playoff_mask.any():
        pre = games_df[~playoff_mask]
        sim_fit = dixon_coles.fit(pre, massey_module.fit(pre, teams_df,
                                                        maxpreps_rankings=maxpreps_rankings or None))
        log.info("ratings include %d playoff games; bracket odds use the pre-playoff fit",
                 int(playoff_mask.sum()))
    else:
        sim_fit = dc_result

    # Build and save ratings.json
    ratings_json = build_ratings_json(teams_df, games_df, dc_result, massey_result,
                                       enrichment_coverage, team_regions=team_regions)
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    (PUBLIC_DIR / "ratings.json").write_text(json.dumps(ratings_json, indent=2, allow_nan=False))
    log.info("saved ratings.json with %d teams", len(ratings_json["teams"]))

    # -----------------------------------------------------------------------
    # M6: Bracket simulation
    # -----------------------------------------------------------------------
    if args.skip_sim:
        log.info("Skipping bracket simulation (--skip-sim)")
    elif not brackets:
        log.warning("No brackets available — bracket simulation skipped")
    else:
        log.info("=== M6: Bracket simulation ===")
        try:
            odds = sim_module.simulate_all_brackets(brackets, sim_fit,
                                                     n_sims=args.n_sims)
            sim_module.save_bracket_odds(odds)
        except Exception as e:
            log.error("Bracket simulation failed: %s", e)


def run_from_season(season_dir: Path, args) -> None:
    """Re-model an archived season without scraping."""
    teams_df, _, team_regions, coverage = archive_module.load_season_ratings(
        season_dir / "ratings.json")
    games_df, _ = archive_module.load_season_games(season_dir)  # + state playoffs, if ingested
    log.info("loaded archived season %s: %d teams, %d games",
             season_dir, len(teams_df), len(games_df))
    brackets = None
    bpath = season_dir / "brackets.json"
    if bpath.exists():
        # Rebuild each bracket from its saved GHSA export (byes, true draw
        # order, scores); fall back to annotating the scraped bracket.
        brackets = playoff_history.brackets_with_results(
            season_dir.name, teams_df, scraped=json.loads(bpath.read_text()),
            seasons_dir=season_dir.parent)
        PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
        (PUBLIC_DIR / "brackets.json").write_text(json.dumps(brackets, indent=2, default=str))
    model_and_publish(teams_df, games_df, team_regions, coverage, brackets, args)
    log.info("=== Re-model of %s complete ===", season_dir)


def main():
    parser = argparse.ArgumentParser(description="GHSA Soccer pipeline")
    parser.add_argument("--mini", action="store_true", help="Mini test run")
    parser.add_argument("--no-maxpreps", action="store_true", help="Skip MaxPreps")
    parser.add_argument("--fetch-details", action="store_true", help="Fetch per-game detail pages (slow)")
    parser.add_argument("--playoffs", action="store_true", help="Shorter cache TTL")
    parser.add_argument("--skip-sim", action="store_true", help="Skip Monte Carlo")
    parser.add_argument("--n-sims", type=int, default=sim_module.N_SIMS)
    parser.add_argument("--from-season", type=Path, default=None,
                        help="Re-model an archived season dir (seasons/<label>) without scraping")
    args = parser.parse_args()

    if args.from_season is not None:
        run_from_season(args.from_season, args)
        return

    no_maxpreps = args.no_maxpreps
    playoffs = args.playoffs
    mini = args.mini
    team_ids = MINI_TEAM_IDS if mini else None

    # The scraper turns "M/D" dates into full dates using SEASON_YEAR; derive it
    # from today so a new season doesn't inherit last spring's year.
    import pipeline.scrape_ghsa as scrape_ghsa_module
    scrape_ghsa_module.SEASON_YEAR = archive_module.season_end_year()

    # -----------------------------------------------------------------------
    # M1: GHSA scrape
    # -----------------------------------------------------------------------
    log.info("=== M1: GHSA scrape (season ending %d) ===", scrape_ghsa_module.SEASON_YEAR)
    teams_raw, games_raw = scrape_all_teams(playoffs=playoffs, team_ids=team_ids)
    log.info("GHSA: %d teams, %d raw game records", len(teams_raw), len(games_raw))

    log.info("=== M1b: Region alignments ===")
    try:
        region_map = scrape_region_alignments()
        team_regions = _resolve_region_alignments(region_map, teams_raw)
    except Exception as e:
        log.warning("Region alignment scrape failed: %s — regions will be unassigned", e)
        team_regions = {}

    # -----------------------------------------------------------------------
    # M2: MaxPreps slug discovery & enrichment
    # -----------------------------------------------------------------------
    enrichments = []
    maxpreps_rankings: dict[int, int] = {}

    if not no_maxpreps:
        log.info("=== M2: MaxPreps slug discovery ===")
        mp_client = MaxPrepsClient(playoffs=playoffs)
        try:
            slug_map = discover_slugs(teams_raw, mp_client)

            # Store slugs back on team dicts
            for t in teams_raw:
                t["maxpreps_url_slug"] = slug_map.get(t["team_id"])

            # M3 enrichment
            log.info("=== M2/M3: MaxPreps game enrichment ===")
            # Build preliminary games df for enrichment
            pre_norm = Normalizer(teams_raw, games_raw, no_maxpreps=True)
            _, pre_games = pre_norm.run()

            if not pre_games.empty:
                enrichments = enrich_games(pre_games, slug_map, mp_client,
                                           fetch_details=args.fetch_details)

            # Persist enrichment for CI reuse (Option A)
            cache = {
                "slug_map": {str(k): v for k, v in slug_map.items()},
                "enrichments": enrichments,
            }
            ENRICHMENT_CACHE_PATH.write_text(json.dumps(cache, indent=2, default=str))
            log.info("saved MaxPreps enrichment cache → %s (%d games)",
                     ENRICHMENT_CACHE_PATH, len(enrichments))

        except MaxPrepsAbort as e:
            log.error("MaxPreps aborted: %s — continuing with GHSA-only data", e)
            no_maxpreps = True
    else:
        log.info("Skipping MaxPreps (--no-maxpreps)")

    # Load cached enrichment when skipping live scrape
    if no_maxpreps and ENRICHMENT_CACHE_PATH.exists():
        try:
            cache = json.loads(ENRICHMENT_CACHE_PATH.read_text())
            enrichments = cache.get("enrichments", [])
            slug_map_cached = {int(k): v for k, v in cache.get("slug_map", {}).items()}
            for t in teams_raw:
                if t["team_id"] in slug_map_cached:
                    t["maxpreps_url_slug"] = slug_map_cached[t["team_id"]]
            log.info("loaded MaxPreps enrichment cache: %d games, %d slugs",
                     len(enrichments), len(slug_map_cached))
        except Exception as e:
            log.warning("failed to load MaxPreps enrichment cache: %s", e)

    # -----------------------------------------------------------------------
    # M3: Normalize & merge
    # -----------------------------------------------------------------------
    log.info("=== M3: Normalize & merge ===")
    normalizer = Normalizer(teams_raw, games_raw, enrichments=enrichments,
                            no_maxpreps=no_maxpreps)
    teams_df, games_df = normalizer.run()

    # Validation checks
    log.info("games.parquet: %d rows", len(games_df))
    assert len(games_df) > 0, "No games produced — check scraper"
    assert games_df["duration_used_min"].notna().all(), "duration_used_min has nulls"

    if not games_df.empty:
        mov = (games_df["home_goals"] - games_df["away_goals"]).abs()
        mean_mov = mov.mean()
        mean_goals = ((games_df["home_goals"] + games_df["away_goals"]) / 2).mean()
        log.info("mean MOV=%.2f (ref 3.12), mean goals/team=%.2f (ref 2.32)", mean_mov, mean_goals)

    # Enrichment coverage for ratings.json
    n_total = len(games_df)
    n_mp_matched = int(games_df["maxpreps_matched"].sum()) if "maxpreps_matched" in games_df.columns else 0
    n_obs_duration = int(games_df["observed_duration_min"].notna().sum())
    n_reg_correction = int(
        (games_df["home_goals_regulation"] != games_df["home_goals"]).sum()
        if not games_df.empty else 0
    )
    n_score_disc = int(games_df.get("score_discrepancy", pd.Series(False)).sum())

    enrichment_coverage = {
        "n_games_total": n_total,
        "n_games_maxpreps_matched": n_mp_matched,
        "n_games_with_observed_duration": n_obs_duration,
        "n_games_with_regulation_correction": n_reg_correction,
        "n_score_discrepancies_logged": n_score_disc,
    }

    save_parquets(teams_df, games_df)

    brackets = None
    if not args.skip_sim:
        log.info("=== M6a: Bracket ingest ===")
        try:
            brackets = ingest_all_brackets(teams_df)
            # Rebuild from GHSA's bracket exports where they fit (keeps byes
            # and draw order, attaches scores, fixes ids the scrape guessed);
            # otherwise annotate the scraped bracket with parsed results.
            label = archive_module.season_label()
            playoff_history.fetch_exports(label, refresh=True)
            brackets = playoff_history.brackets_with_results(label, teams_df, scraped=brackets)
            save_brackets(brackets)
        except Exception as e:
            log.error("Bracket ingest failed: %s", e)

    model_and_publish(teams_df, games_df, team_regions, enrichment_coverage,
                      brackets, args, maxpreps_rankings=maxpreps_rankings)

    if mini:
        log.info("Mini run — season archive not updated")
    else:
        archive_module.archive_season(archive_module.season_label())

    log.info("=== Pipeline complete ===")


if __name__ == "__main__":
    main()
