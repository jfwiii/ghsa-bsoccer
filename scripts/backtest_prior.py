"""
Tune how strongly early-season ratings lean on the preseason
(dixon_coles.fit prior_center_sigma).

Forward test on 2025-26:
  1. fit 2024-25 from GHSA's 2024-25 schedule CSV (every final score) plus
     the archived 2024-25 state playoffs;
  2. build a 2025-26 preseason from it exactly as build_preseason does
     (carry-over k toward each team's 2025-26 class mean);
  3. walk forward through 2025-26: at each weekly cutoff, fit on the games
     before it — plain (as the pipeline does today) and with the preseason as
     the prior centre at several sigmas — and score the next week's games.

Usage: python scripts/backtest_prior.py [--offline] [--sigmas 0.3,0.5,...]
Writes data/prior_backtest.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from model import dixon_coles, massey, preseason as ps  # noqa: E402
from model.evaluate import log_loss_categorical  # noqa: E402
from pipeline import archive, ghsa_schedule, playoff_history as ph  # noqa: E402
from pipeline.normalize import impute_duration_minutes  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("prior-backtest")
logging.getLogger("model").setLevel(logging.WARNING)

SEASONS = archive.SEASONS_DIR


def schedule_games(label: str, teams_df: pd.DataFrame, offline: bool) -> pd.DataFrame:
    """Final results from GHSA's schedule CSV as a games DataFrame."""
    season_dir = SEASONS / label
    sch = ghsa_schedule.load(label, season_dir, ph.NameResolver(teams_df), offline=offline)
    if sch is None:
        raise SystemExit(f"no {label} schedule CSV")
    rows = []
    for g in sch.games:
        if not g["final"] or g["date"] is None:
            continue
        h, a, hg, ag = g["home_id"], g["away_id"], g["home_goals"], g["away_goals"]
        rows.append({"date": pd.Timestamp(g["date"]), "home_team_id": h, "away_team_id": a,
                     "home_goals": hg, "away_goals": ag,
                     "home_goals_regulation": hg, "away_goals_regulation": ag,
                     "neutral_site": False, "is_non_ghsa": h < 0 or a < 0,
                     "duration_used_min": impute_duration_minutes(abs(hg - ag))})
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def fit(train: pd.DataFrame, teams_df: pd.DataFrame, prior=None, sigma=None,
        gamma_sigma=None) -> dict:
    m = massey.fit(train, teams_df)
    return dixon_coles.fit(train, m, prior_center=prior, prior_center_sigma=sigma,
                           prior_gamma_sigma=gamma_sigma)


def score(model: dict, test: pd.DataFrame) -> tuple[float, int]:
    probs, outcome = [], []
    for r in test.itertuples():
        p = dixon_coles.predict_matchup(int(r.home_team_id), int(r.away_team_id),
                                        bool(r.neutral_site), model)
        probs.append([p["p_home_win"], p["p_draw"], p["p_away_win"]])
        hg, ag = r.home_goals_regulation, r.away_goals_regulation
        outcome.append(0 if hg > ag else 1 if hg == ag else 2)
    probs = np.clip(np.array(probs), 1e-9, None)
    probs /= probs.sum(1, keepdims=True)
    return float(np.mean(log_loss_categorical(probs, np.array(outcome)))), len(outcome)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--sigmas", default="0.2,0.3,0.4,0.5,0.75,1.0")
    ap.add_argument("--gamma-sigmas", default="",
                    help="also try each sigma with a gamma/rho prior of these sds, e.g. 0.03,0.05")
    ap.add_argument("--carryover", type=float, default=0.6)
    ap.add_argument("--weeks", type=int, default=8)
    args = ap.parse_args(argv)
    sigmas = [float(x) for x in args.sigmas.split(",")]
    gsigs = [float(x) for x in args.gamma_sigmas.split(",") if x]
    variants = [(f"sigma_{s}", s, None) for s in sigmas] + \
        [(f"sigma_{s}_g{g}", s, g) for s in sigmas for g in gsigs]

    # teams and classes: 2025-26 (GHSA team ids are stable across seasons)
    teams_df, _, _, _ = archive.load_season_ratings(SEASONS / "2025-26" / "ratings.json")
    cls_2526 = {int(r.team_id): r["class"] for _, r in teams_df.iterrows()}

    # 1. 2024-25 final fit (regular season from the schedule CSV + playoffs)
    reg_2425 = schedule_games("2024-25", teams_df, args.offline)
    games_2425 = ph.merge_with_regular_season(reg_2425, ph.load_playoff_games(SEASONS / "2024-25"))
    log.info("2024-25: %d games (%d regular season)", len(games_2425), len(reg_2425))
    final_2425 = fit(games_2425, teams_df)

    # 2. 2025-26 preseason
    teams_2526 = [t for t in cls_2526 if t > 0]
    pre = ps.regress(final_2425, cls_2526, args.carryover, teams_2526)

    # 3. walk forward through 2025-26 regular season
    games, _ = archive.load_season_games(SEASONS / "2025-26", include_playoffs=False)
    games = games[~games["is_non_ghsa"].fillna(False).astype(bool)].copy()
    start = games["date"].min().normalize()
    results = []
    for w in range(1, args.weeks + 1):
        cut = start + pd.Timedelta(days=7 * w)
        train = games[games["date"] < cut]
        test = games[(games["date"] >= cut) & (games["date"] < cut + pd.Timedelta(days=7))]
        if test.empty:
            break
        row = {"cutoff": str(cut.date()), "n_train": len(train), "n_test": len(test)}
        row["preseason_only"] = score(pre, test)[0]
        row["plain"] = score(fit(train, teams_df), test)[0]
        for name, s, g in variants:
            row[name] = score(fit(train, teams_df, pre, s, g), test)[0]
        results.append(row)
        log.info("%s train %4d test %3d | pre %.4f plain %.4f | %s", row["cutoff"], len(train), len(test),
                 row["preseason_only"], row["plain"],
                 " ".join(f"{name[6:]}:{row[name]:.4f}" for name, _, _ in variants))

    df = pd.DataFrame(results)
    cols = ["preseason_only", "plain"] + [name for name, _, _ in variants]
    weighted = {c: float((df[c] * df["n_test"]).sum() / df["n_test"].sum()) for c in cols}
    early = df.head(3)
    weighted_early = {c: float((early[c] * early["n_test"]).sum() / early["n_test"].sum()) for c in cols}
    best = min((c for c in cols if c.startswith("sigma_")), key=weighted.get)
    out = {"built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "carryover": args.carryover, "gamma_sigmas": gsigs, "weeks": results,
           "log_loss_all_weeks": weighted, "log_loss_first_3_weeks": weighted_early,
           "best": best}
    Path("data").mkdir(exist_ok=True)
    Path("data/prior_backtest.json").write_text(json.dumps(out, indent=1))
    log.info("weighted log loss, all weeks: %s", {k: round(v, 4) for k, v in weighted.items()})
    log.info("weighted log loss, first 3 weeks: %s", {k: round(v, 4) for k, v in weighted_early.items()})
    log.info("best: %s", best)


if __name__ == "__main__":
    main()
