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
from pipeline import regions as regions_module
from pipeline import ghsa_schedule
from pipeline import tiebreak
from model import massey as massey_module
from model import dixon_coles
from model import simulate as sim_module
from model import playoff_odds as playoff_odds_module
from model import psr as psr_module
from model import evaluate as eval_module
from model import preseason as preseason_module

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

    # GHSA tie-breaking procedure (pipeline/tiebreak.py). A tie no step can
    # break is a coin toss at GHSA; here PSR rank, then rating, decides it.
    def _fallback(t: int) -> tuple:
        psr = id_to_meta.get(t, {}).get("psr_rank")
        return (psr is None, psr or 0, -(dc_ratings.get(t) or 0))

    region_seed: dict[int, int] = {}
    coin_toss: set = set()
    for cr, group_tids in region_groups.items():
        games_in = [g for g in region_game_list if g[0] in group_tids or g[1] in group_tids]
        for i, tid_r in enumerate(tiebreak.rank_region(group_tids, games_in, _fallback, coin_toss)):
            region_seed[tid_r] = i + 1
    if coin_toss:
        log.info("region standings: %d teams in ties no GHSA step breaks (PSR/rating used)",
                 len(coin_toss))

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


PROVISIONAL_BASE = 9_000_000     # scripts/build_preseason.provisional_id


def remap_provisional(pre_teams: list[dict], teams_df: pd.DataFrame) -> list[dict]:
    """Give preseason rows with provisional ids the live team id of the same name."""
    by_name = {str(n).strip().lower(): int(t) for t, n in zip(teams_df["team_id"], teams_df["name"])}
    out = []
    for t in pre_teams:
        tid = int(t["team_id"])
        if tid >= PROVISIONAL_BASE:
            live = by_name.get(str(t.get("name", "")).strip().lower())
            if live is None:
                continue
            t = {**t, "team_id": live}
        out.append(t)
    return out


def load_season_prior(label: str, teams_df: pd.DataFrame | None = None) -> dict | None:
    """
    The season's preseason as dixon_coles.fit keyword arguments, or None when
    there is no preseason for `label` (archived copy first, then public/).
    New programs the preseason rated under a provisional id (GHSA hadn't
    listed them yet) are matched to `teams_df` by name.
    """
    for path in (archive_module.SEASONS_DIR / label / "preseason.json",
                 PUBLIC_DIR / "preseason.json"):
        try:
            pre = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if pre.get("season") != label:
            continue
        if teams_df is not None and len(teams_df):
            pre = {**pre, "teams": remap_provisional(pre.get("teams", []), teams_df)}
        center = preseason_module.prior_from_json(pre)
        if center:
            log.info("fits lean on the %s preseason (%s, %d teams)", label, path,
                     len(center["alpha"]))
            return {"prior_center": center,
                    "prior_center_sigma": preseason_module.PRIOR_SIGMA,
                    "prior_gamma_sigma": preseason_module.PRIOR_GAMMA_SIGMA}
    return None


def level_finals(games_df: pd.DataFrame, teams_df: pd.DataFrame) -> list[str]:
    """
    Games recorded level. From 2026-27 every game is played to a result
    (overtime, then penalty kicks), so a level final is a forfeit, a shootout
    entered without its winner, a game against an out-of-state team that
    allowed a draw, or a called game. (A shootout winner is credited one goal,
    so a level shootout game means the winner wasn't recorded.) PSR treats a level game between two GHSA
    teams as a loss for both and against a non-GHSA team as no contest.
    """
    if games_df.empty:
        return []
    names = dict(zip(teams_df["team_id"].astype(int), teams_df["name"])) if "name" in teams_df else {}
    level = games_df[games_df["home_goals"].notna() & (games_df["home_goals"] == games_df["away_goals"])]
    out = []
    for g in level.itertuples():
        def nm(tid, raw):
            return names.get(int(tid)) if pd.notna(tid) and int(tid) in names else (raw or f"team {tid}")
        flag = getattr(g, "went_to_shootout", None)
        so = " (shootout, winner missing)" if flag is not None and not pd.isna(flag) and bool(flag) else ""
        out.append(f"{pd.Timestamp(g.date).date()} {nm(g.home_team_id, getattr(g, 'home_name_raw', None))} "
                   f"{int(g.home_goals)}-{int(g.away_goals)} {nm(g.away_team_id, getattr(g, 'away_name_raw', None))}{so}")
    return out


def warn_level_finals(games_df: pd.DataFrame, teams_df: pd.DataFrame) -> None:
    level = level_finals(games_df, teams_df)
    if level:
        log.warning("%d game(s) recorded level, though 2026-27 games are played to a result "
                    "(PSR counts a level game between GHSA teams as a loss for both): %s",
                    len(level), "; ".join(level))


def model_and_publish(teams_df: pd.DataFrame, games_df: pd.DataFrame,
                      team_regions: dict[int, str], enrichment_coverage: dict,
                      brackets: list[dict] | None, args,
                      maxpreps_rankings: dict[int, int] | None = None,
                      season: str | None = None, roll: bool = True,
                      schedule: "ghsa_schedule.Schedule | None" = None) -> None:
    """M4–M6: fit models, evaluate, write public/ratings.json and bracket odds."""
    if playoff_odds_module.uses_psr_format(season or archive_module.season_label()):
        warn_level_finals(games_df, teams_df)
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
    prior = load_season_prior(season or archive_module.season_label(), teams_df) or {}
    # Held-out evaluation: fit on the oldest 85%, score the newest 15%.
    train_df, test_df = eval_module.split_holdout(games_df)
    train_massey = massey_module.fit(train_df, teams_df,
                                     maxpreps_rankings=maxpreps_rankings or None)
    eval_fit = dixon_coles.fit(train_df, train_massey, **prior)
    eval_report = eval_module.evaluate(eval_fit, test_df, train_massey, teams_df)
    eval_module.save_eval_report(eval_report)

    # Published ratings use every game, including the newest (and any state
    # playoff games already played).
    dc_result = dixon_coles.fit(games_df, massey_result, **prior)

    # Bracket odds are a pre-tournament forecast: when playoff results are in
    # the data, simulate from a fit that excludes them so the odds don't see
    # the outcomes they forecast.
    playoff_mask = games_df.get("is_playoff", pd.Series(False, index=games_df.index))
    playoff_mask = playoff_mask.fillna(False).astype(bool)
    if playoff_mask.any():
        pre = games_df[~playoff_mask]
        sim_fit = dixon_coles.fit(pre, massey_module.fit(pre, teams_df,
                                                        maxpreps_rankings=maxpreps_rankings or None),
                                  **prior)
        log.info("ratings include %d playoff games; bracket odds use the pre-playoff fit",
                 int(playoff_mask.sum()))
    else:
        sim_fit = dc_result

    # Build and save ratings.json
    ratings_json = build_ratings_json(teams_df, games_df, dc_result, massey_result,
                                       enrichment_coverage, team_regions=team_regions)
    # Season label ("2025-26"); the site uses it to tell a new season's ratings
    # from last season's (e.g. to stop leading with the preseason view).
    ratings_json = {"season": season or archive_module.season_label(), **ratings_json}
    if prior:
        ratings_json["hyperparams"].update({
            "preseason_prior_sigma": prior["prior_center_sigma"],
            "preseason_prior_gamma_sigma": prior["prior_gamma_sigma"]})
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    # A new season replacing the old one: keep the old one viewable first.
    if roll:
        archive_module.roll_public_season(ratings_json["season"], PUBLIC_DIR)
    (PUBLIC_DIR / "ratings.json").write_text(json.dumps(ratings_json, indent=2, allow_nan=False))
    log.info("saved ratings.json with %d teams", len(ratings_json["teams"]))

    # -----------------------------------------------------------------------
    # M6: Season playoff odds (2026-27 format) and a projected bracket until
    # GHSA posts the real ones
    # -----------------------------------------------------------------------
    if not args.skip_sim and playoff_odds_module.uses_psr_format(ratings_json["season"]):
        try:
            projected = publish_playoff_odds(ratings_json, games_df[~playoff_mask], sim_fit,
                                             n_sims=getattr(args, "n_playoff_sims", 2000),
                                             schedule=schedule)
            if not brackets and projected:
                brackets = projected
                (PUBLIC_DIR / "brackets.json").write_text(json.dumps(brackets, indent=2, default=str))
                log.info("no GHSA brackets yet: published the projected field (%d brackets)",
                         len(brackets))
        except Exception as e:
            log.error("Playoff odds failed: %s", e)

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


def publish_playoff_odds(ratings_json: dict, games_df: pd.DataFrame, model: dict,
                         n_sims: int = 2000,
                         schedule: "ghsa_schedule.Schedule | None" = None) -> list[dict] | None:
    """
    Write public/playoff_odds.json — P(region title), P(make the field), P(home
    game), P(each round) from simulating the rest of the season under GHSA's
    2026-27 format — and return "if the season ended today" brackets (current
    region leaders and PSR), or None before any games count.
    """
    label = ratings_json["season"]
    keys = set(playoff_history.class_slugs(label))
    meta = {t["team_id"]: t for t in ratings_json["teams"] if t.get("playoff_bracket") in keys}
    teams = {t: {"bracket": m["playoff_bracket"], "region": m.get("region_or_area")}
             for t, m in meta.items()}
    regions: dict[str, list[int]] = {}
    for t, v in teams.items():
        if v["region"]:
            regions.setdefault(v["region"], []).append(t)
    played = [(int(g.home_team_id), int(g.away_team_id), int(g.home_goals), int(g.away_goals))
              for g in games_df.itertuples() if pd.notna(g.home_goals) and pd.notna(g.away_goals)]
    # Games still to play: GHSA's posted schedule (all of it once most teams'
    # schedules are in, else region games only) plus assumed region games.
    fixtures, basis = playoff_odds_module.season_fixtures(
        regions, played, schedule=schedule, today=datetime.date.today(), team_ids=list(teams))
    log.info("=== M6p: season playoff odds (%d games played; %d to play: %d scheduled, %d assumed "
             "region games; %s, schedule coverage %.0f%%; %d sims) ===",
             len(played), len(fixtures), basis["scheduled"], basis["assumed_region"],
             basis["basis"], 100 * basis["coverage"], n_sims)
    out = playoff_odds_module.simulate_season(model, teams, regions, played, fixtures,
                                              n_sims=n_sims, seed=11,
                                              min_contests=basis["min_contests"])
    scheduled = psr_module.scheduled_contests(played, fixtures)
    now = psr_module.psr_table(sorted(teams), played, scheduled)
    rows = []
    for t, o in out["teams"].items():
        m = meta[t]
        rows.append({"team_id": t, "name": m.get("name"), "class": m.get("class"),
                     "region": m.get("region_or_area"), "rating": m.get("rating"),
                     "psr_now": round(now[t]["psr"], 4), "contests": int(now[t]["contests"]), **o})
    rows.sort(key=lambda r: -r["round_probabilities"]["Champ"])
    payload = {"season": label,
               "built_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "n_simulations": n_sims, "field_size": psr_module.FIELD_SIZE,
               "home_seeds": psr_module.HOME_SEEDS, "games_played": len(played),
               "games_to_play": len(fixtures),
               "region_games_to_play": sum(1 for h, a in fixtures
                                           if teams.get(h, {}).get("region")
                                           and teams[h]["region"] == teams.get(a, {}).get("region")),
               "schedule_basis": basis["basis"], "schedule_coverage": basis["coverage"],
               "min_contests": basis["min_contests"],
               "brackets": out["brackets"], "teams": rows}
    (PUBLIC_DIR / "playoff_odds.json").write_text(json.dumps(payload, indent=1, allow_nan=False))
    log.info("saved playoff_odds.json (%d teams)", len(rows))

    if not played:
        return None
    field = playoff_odds_module.current_field(teams, regions, played, scheduled=scheduled)
    names = {t: m.get("name") for t, m in meta.items()}
    order = list(playoff_history.class_slugs(label))
    return [psr_module.projected_bracket(k, field[k], names) for k in order if field.get(k)]


def refresh_preseason(label: str) -> None:
    """
    Before the season's first games: rebuild public/preseason.json when GHSA's
    posted schedule has changed since the last build (the preseason then
    projects from full schedules once most teams' are in). Does nothing once
    the season's own ratings are published, or before any schedule is posted.
    """
    pre_path, ratings_path = PUBLIC_DIR / "preseason.json", PUBLIC_DIR / "ratings.json"
    try:
        pre = json.loads(pre_path.read_text()) if pre_path.exists() else None
        current = json.loads(ratings_path.read_text()).get("season") if ratings_path.exists() else None
    except (OSError, ValueError) as e:
        log.warning("preseason refresh: can't read the published files (%s)", e)
        return
    if not pre or pre.get("season") != label or current == label:
        return
    season_dir = archive_module.SEASONS_DIR / label
    if ghsa_schedule.fetch_schedule_csv(label, season_dir) is None:
        log.info("preseason refresh: GHSA hasn't posted the %s schedule yet", label)
        return
    import scripts.build_preseason as build_preseason
    if (pre.get("schedule") or {}).get("sha1") == build_preseason.schedule_hash(season_dir):
        log.info("preseason refresh: GHSA's %s schedule is unchanged", label)
        return
    log.info("=== Preseason refresh: GHSA's %s schedule changed ===", label)
    try:
        build_preseason.main([])
    except Exception as e:  # noqa: BLE001 — never fail the daily run over this
        log.error("preseason refresh failed: %s", e)


def soccer_index_status(label: str, page_text: str | None = None) -> tuple[bool, str]:
    """
    Is GHSA's boys-soccer rankings page showing this season's boys soccer?

    Out of season the boys-soccer URL redirects to the general rankings page,
    which shows whatever sport is current (boys basketball in December), so a
    scrape would silently rate the wrong sport. Returns (ok, heading seen).
    """
    import re as _re
    import requests
    import pipeline.scrape_ghsa as sg
    if page_text is None:
        try:
            resp = requests.get(sg.INDEX_URL, timeout=30,
                                headers={"User-Agent": playoff_history.USER_AGENT})
            resp.raise_for_status()
            page_text = resp.text
        except requests.RequestException as e:
            return False, f"fetch failed: {e}"
    heads = _re.findall(r"\d{4}-\d{4} GHSA [A-Za-z' ]+", page_text)
    season = playoff_history.season_long(label)
    ok = any(h.startswith(season) and "Boys Soccer" in h for h in heads)
    return ok, (heads[0].strip() if heads else "no season heading")


def ingest_season_brackets(teams_df: pd.DataFrame) -> list[dict] | None:
    """
    This season's brackets with any results. The classes and bracket URLs come
    from the season (7A-era classes from 2026-27), checked against GHSA's
    bracket listing; the scraper's hard-coded paths are replaced at runtime.
    Each bracket is rebuilt from GHSA's export where that fits (draw order,
    byes, scores, ids by whole name), else the scraped bracket is annotated.
    """
    import pipeline.brackets as brackets_module
    label = archive_module.season_label()
    slugs = playoff_history.season_class_slugs(label, discover=True)
    brackets_module.BRACKET_PATHS = {k: playoff_history.bracket_path(label, k, slugs) for k in slugs}
    scraped = None
    try:
        scraped = ingest_all_brackets(teams_df)
    except Exception as e:
        log.warning("bracket scrape failed (%s); using GHSA's exports only", e)
    try:
        playoff_history.fetch_exports(label, refresh=True, slugs=slugs)
        brackets = playoff_history.brackets_with_results(label, teams_df, scraped=scraped)
    except Exception as e:
        log.error("bracket export ingest failed: %s", e)
        brackets = scraped
    brackets = [b for b in (brackets or []) if b.get("rounds")]
    if not brackets:
        log.info("no %s brackets posted yet", label)
        return None
    save_brackets(brackets)
    return brackets


def run_from_season(season_dir: Path, args) -> None:
    """Re-model an archived season without scraping."""
    teams_df, _, team_regions, coverage = archive_module.load_season_ratings(
        season_dir / "ratings.json")
    games_df, _ = archive_module.load_season_games(season_dir)  # + state playoffs, if ingested
    # Re-resolve regions from the season's saved alignment page when there is
    # one, so fixes to the alignment parsing reach archived seasons too.
    align = season_dir / "region_alignments.json"
    if align.exists():
        team_regions = regions_module.resolve_region_alignments(
            json.loads(align.read_text()), teams_df)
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
    # If the site shows a newer season, publish this one under
    # public/seasons/<label>/ and leave the current season in place.
    with archive_module.publish_past_season(season_dir.name, PUBLIC_DIR) as past:
        if brackets is not None:
            (PUBLIC_DIR / "brackets.json").write_text(json.dumps(brackets, indent=2, default=str))
        model_and_publish(teams_df, games_df, team_regions, coverage, brackets, args,
                          season=season_dir.name, roll=not past.active)
    log.info("=== Re-model of %s complete ===", season_dir)


def main():
    parser = argparse.ArgumentParser(description="GHSA Soccer pipeline")
    parser.add_argument("--mini", action="store_true", help="Mini test run")
    parser.add_argument("--no-maxpreps", action="store_true", help="Skip MaxPreps")
    parser.add_argument("--fetch-details", action="store_true", help="Fetch per-game detail pages (slow)")
    parser.add_argument("--playoffs", action="store_true", help="Shorter cache TTL")
    parser.add_argument("--skip-sim", action="store_true", help="Skip Monte Carlo")
    parser.add_argument("--n-sims", type=int, default=sim_module.N_SIMS)
    parser.add_argument("--n-playoff-sims", type=int, default=2000,
                        help="season simulations for playoff_odds.json (2026-27 on)")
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

    if not mini:
        ok, seen = soccer_index_status(archive_module.season_label())
        if not ok:
            log.warning("GHSA's boys-soccer rankings page isn't showing %s boys soccer yet "
                        "(it shows: %s). Nothing scraped; the site is left as it is.",
                        archive_module.season_label(), seen)
            refresh_preseason(archive_module.season_label())
            return

    # -----------------------------------------------------------------------
    # M1: GHSA scrape
    # -----------------------------------------------------------------------
    log.info("=== M1: GHSA scrape (season ending %d) ===", scrape_ghsa_module.SEASON_YEAR)
    teams_raw, games_raw = scrape_all_teams(playoffs=playoffs, team_ids=team_ids)
    log.info("GHSA: %d teams, %d raw game records", len(teams_raw), len(games_raw))

    log.info("=== M1b: Region alignments ===")
    try:
        # GHSA's own alignment page for the season (2026-27 on); the older
        # alignment scraper, whose Class A headings need repair, as fallback.
        region_map = regions_module.fetch_alignment_page(archive_module.season_label())
        if region_map is None:
            region_map = scrape_region_alignments()
        if not mini:
            regions_module.save_region_map(
                region_map, archive_module.SEASONS_DIR / archive_module.season_label())
        # Class A soccer plays in areas, posted apart from the football regions
        region_map = regions_module.apply_areas(region_map, regions_module.load_areas(
            archive_module.season_label(),
            archive_module.SEASONS_DIR / archive_module.season_label(), offline=mini))
        team_regions = regions_module.resolve_region_alignments(
            region_map, pd.DataFrame(teams_raw))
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
    if games_df.empty and not mini:
        # The season's page is up but nothing has been played: keep last
        # season (and the preseason) on the site; refresh the preseason from
        # GHSA's schedule.
        log.warning("no %s games played yet; the site is left as it is", archive_module.season_label())
        refresh_preseason(archive_module.season_label())
        return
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

    # GHSA's posted schedule: upcoming games for the playoff projection, and
    # each school's soccer region/area (Class A areas differ from the
    # football regions on the alignment page).
    schedule = None
    try:
        schedule = ghsa_schedule.load(archive_module.season_label(),
                                      archive_module.SEASONS_DIR / archive_module.season_label(),
                                      playoff_history.NameResolver(teams_df), offline=mini)
    except Exception as e:  # noqa: BLE001
        log.warning("GHSA schedule unavailable: %s", e)
    if schedule is not None:
        moved = {t: r for t, r in schedule.school_region.items() if team_regions.get(t) != r}
        team_regions = {**team_regions, **schedule.school_region}
        log.info("GHSA schedule: %d games; regions/areas from it for %d teams (%d changed)",
                 len(schedule.games), len(schedule.school_region), len(moved))

    brackets = None
    if not args.skip_sim:
        log.info("=== M6a: Bracket ingest ===")
        brackets = ingest_season_brackets(teams_df)

    model_and_publish(teams_df, games_df, team_regions, enrichment_coverage,
                      brackets, args, maxpreps_rankings=maxpreps_rankings, schedule=schedule)

    archive_module.write_season_index(PUBLIC_DIR)
    if mini:
        log.info("Mini run — season archive not updated")
    else:
        archive_module.archive_season(archive_module.season_label())

    log.info("=== Pipeline complete ===")


if __name__ == "__main__":
    main()
