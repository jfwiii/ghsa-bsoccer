"""
Backtest Pi ratings against Dixon-Coles on the last season.

Usage:
  python scripts/backtest_pi.py
  python scripts/backtest_pi.py --test public/ratings.json \\
      --history seasons/2024/ratings.json seasons/2025/ratings.json

--test / --history accept a published ratings.json (schedules are rebuilt from
it) or a games.parquet with a sibling teams.parquet. History seasons must be
given oldest first. With >=2 history seasons, lambda/gamma/regression are
grid-searched on history (the first season is warm-up only). With fewer, the
grid search falls back to the test season's burn-in window, which is never
scored.

Writes reports/pi_backtest.md and reports/pi_backtest.json. Does not touch
anything the site serves.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from model import backtest as bt  # noqa: E402
from model.pi_ratings import PiParams  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
logging.getLogger("model.dixon_coles").setLevel(logging.WARNING)
logging.getLogger("model.massey").setLevel(logging.WARNING)
log = logging.getLogger("backtest")

PAPER = PiParams(lam=0.035, gamma=0.7, season_regression=0.25)


def _fmt(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", default="public/ratings.json")
    ap.add_argument("--history", nargs="*", default=[])
    ap.add_argument("--burn-in-days", type=int, default=21,
                    help="days at the start of the test season that are not scored")
    ap.add_argument("--dc-refit-days", type=int, default=1)
    ap.add_argument("--out-dir", default="reports")
    args = ap.parse_args()

    test, team_class = bt.load_season(args.test)
    history = []
    for p in args.history:
        g, tc = bt.load_season(p)
        history.append(g)
        for k, v in tc.items():
            team_class.setdefault(k, v)

    model_games = test[~test["is_non_ghsa"].astype(bool)]
    start = model_games["date"].min().normalize()
    score_from = start + pd.Timedelta(days=args.burn_in_days)
    log.info("test season: %d games (%d GHSA-vs-GHSA), %s → %s; scoring from %s",
             len(test), len(model_games), start.date(), model_games["date"].max().date(),
             score_from.date())

    # ---- 1. Grid search --------------------------------------------------
    if len(history) >= 2:
        tune_desc = (f"walk-forward over {len(history) - 1} history season(s) "
                     f"after warming up on 1")
        grid = bt.grid_search(history[1:], team_class, warmup=history[:1],
                              regressions=bt.DEFAULT_REGRESSIONS)
    elif len(history) == 1:
        h0 = history[0]
        hs = h0["date"].min().normalize()
        tune_desc = "walk-forward over the single history season (cold start, burn-in excluded)"
        grid = bt.grid_search([h0], team_class,
                              score_window=(hs + pd.Timedelta(days=args.burn_in_days),
                                            h0["date"].max() + pd.Timedelta(days=1)))
    else:
        tune_desc = (f"NO prior seasons available — tuned on the test season's unscored "
                     f"burn-in window ({start.date()} → {(score_from - pd.Timedelta(days=1)).date()}), "
                     f"cold start")
        grid = bt.grid_search([test], team_class, score_window=(start, score_from))
    best = grid[0].params
    log.info("best Pi params: lam=%.3f gamma=%.2f r=%.2f", best.lam, best.gamma, best.season_regression)

    # ---- 2. Walk-forward on the test season ------------------------------
    preds = {
        "Pi (tuned)": bt.pi_walk_forward(test, best, team_class, history=history),
        "Pi (paper λ=0.035, γ=0.7)": bt.pi_walk_forward(test, PAPER, team_class, history=history),
        "Dixon-Coles": bt.dc_walk_forward(test, refit_days=args.dc_refit_days),
        "Dixon-Coles (unregularised, previous)": bt.dc_walk_forward(
            test, refit_days=args.dc_refit_days, strength_prior_sigma=None),
    }
    keycols = ["date", "home_team_id", "away_team_id"]
    common = None
    for p in preds.values():
        k = p[p["date"] >= score_from][keycols].apply(tuple, axis=1)
        common = set(k) if common is None else common & set(k)

    scored, scores = {}, {}
    for name, p in preds.items():
        p = p[p[keycols].apply(tuple, axis=1).isin(common)].sort_values(keycols).reset_index(drop=True)
        scored[name] = p
        scores[name] = bt.per_game_scores(p)

    # Naive baseline: 50/50 winner, league H/D/A frequencies from burn-in
    ref = scored["Dixon-Coles"]
    burn = model_games[model_games["date"] < score_from]
    yb = bt.outcome_index(burn)
    freq = np.bincount(yb, minlength=3) / len(yb)
    naive = ref.copy()
    naive["p_home_reg"], naive["p_draw_reg"], naive["p_away_reg"] = freq
    naive["p_home_game"] = 0.5
    naive["gd_pred"] = 0.0
    scores["Naive (50/50; burn-in H/D/A rates)"] = bt.per_game_scores(naive)

    summary = {n: bt.summarize(s) for n, s in scores.items()}
    dc_s = scores["Dixon-Coles"]
    paired = {
        n: {m: bt.paired_diff(scores[n][m], dc_s[m]) for m in ("winner_ll", "rps3", "ll3")}
        for n in preds if n != "Dixon-Coles"
    }

    by_month = {}
    for n in preds:
        s = scores[n].copy()
        s["month"] = scored[n]["date"].dt.strftime("%Y-%m").values
        by_month[n] = {m: bt.summarize(g) for m, g in s.groupby("month")}

    # Dixon-Coles strength-prior sigma by window (selection: March; check: April)
    from model import dixon_coles
    dc_windows = {"burn-in (Feb)": (start, score_from)}
    for m, g in model_games[model_games["date"] >= score_from].groupby(
            model_games["date"].dt.strftime("%Y-%m")):
        dc_windows[m] = (g["date"].min().normalize(), g["date"].max() + pd.Timedelta(days=1))
    dc_sigma_table = []
    for sg in bt.DEFAULT_DC_SIGMAS:
        p = bt.dc_walk_forward(test, refit_days=args.dc_refit_days, strength_prior_sigma=sg)
        s_ = bt.per_game_scores(p)
        dc_sigma_table.append({"sigma": sg, **{
            w: float(s_["winner_ll"][(p["date"] >= lo) & (p["date"] < hi)].mean())
            for w, (lo, hi) in dc_windows.items()}})

    # In-sample sensitivity on the scoring window (NOT used for selection)
    sens = []
    for lam in bt.DEFAULT_LAMBDAS:
        for gam in bt.DEFAULT_GAMMAS:
            p = bt.pi_walk_forward(test, PiParams(lam, gam, best.season_regression),
                                   team_class, history=history)
            p = p[p[keycols].apply(tuple, axis=1).isin(common)]
            sens.append({"lam": lam, "gamma": gam,
                         "winner_log_loss": float(bt.per_game_scores(p)["winner_ll"].mean())})

    report = {
        "test_source": args.test,
        "history_sources": args.history,
        "scoring_window": [str(score_from.date()), str(model_games["date"].max().date())],
        "tuning": tune_desc,
        "best_params": vars(best),
        "grid": [{"lam": g.params.lam, "gamma": g.params.gamma,
                  "regression": g.params.season_regression,
                  "winner_log_loss": g.winner_log_loss, "n": g.n} for g in grid],
        "summary": summary,
        "paired_vs_dixon_coles": paired,
        "by_month": by_month,
        "calibration": {n: bt.calibration_table(scored[n]) for n in preds},
        "sensitivity_in_sample": sens,
        "dc_strength_prior_sigma": dixon_coles.STRENGTH_PRIOR_SIGMA,
        "dc_sigma_by_window": dc_sigma_table,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pi_backtest.json").write_text(json.dumps(report, indent=2))
    (out_dir / "pi_backtest.md").write_text(render_markdown(report))
    print(render_markdown(report))


def render_markdown(r: dict) -> str:
    L = []
    L.append("# Pi ratings vs Dixon-Coles — walk-forward backtest\n")
    L.append(f"- Test season: `{r['test_source']}`; scored games {r['scoring_window'][0]} → "
             f"{r['scoring_window'][1]}")
    L.append(f"- Prior seasons for Pi warm-up: {', '.join(r['history_sources']) or '**none available**'}")
    bp = r["best_params"]
    L.append(f"- Pi λ/γ selection: {r['tuning']}")
    L.append(f"- Selected: λ = {bp['lam']}, γ = {bp['gamma']}, between-season regression = "
             f"{bp['season_regression']}"
             + ("" if len(r["history_sources"]) >= 2 else " (not tunable without ≥2 prior seasons)"))
    L.append(f"- Dixon-Coles: strength prior σ = {r['dc_strength_prior_sigma']} on log attack/defence; "
             "refit daily on current-season games (as production does).")
    L.append("- Every game predicted from results on earlier dates only. Both models go through the same "
             "Poisson → regulation/OT/PK probability code the bracket Monte Carlo uses.\n")

    L.append("## Headline metrics (lower is better)\n")
    L.append("| Model | games | winner log loss | winner Brier | 3-way RPS | 3-way log loss | GD median abs err |")
    L.append("|---|---|---|---|---|---|---|")
    for n, s in r["summary"].items():
        L.append(f"| {n} | {s['n_games']} | {_fmt(s['winner_log_loss'])} | {_fmt(s['winner_brier'])} | "
                 f"{_fmt(s['rps_3way'])} | {_fmt(s['log_loss_3way'])} | {_fmt(s['gd_median_abs_err'], 3)} |")
    L.append("")
    L.append("*Winner* = P(home team wins the game incl. OT/PK) — what the bracket simulation consumes; "
             "ties excluded. *3-way* = regulation H/D/A probabilities scored against the GHSA-reported "
             "result. GHSA reports shootout wins as 1-goal wins, so regulation draws are almost "
             "never observed; 3-way metrics penalise every model's draw mass and are best read as "
             "relative.\n")

    L.append("## Paired difference vs Dixon-Coles (model − DC; negative = better than DC)\n")
    L.append("| Model | winner LL | 3-way RPS | 3-way LL |")
    L.append("|---|---|---|---|")
    for n, d in r["paired_vs_dixon_coles"].items():
        cells = [f"{d[m]['mean']:+.4f} ± {d[m]['se']:.4f}" for m in ("winner_ll", "rps3", "ll3")]
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    L.append("\n(± one standard error of the per-game mean difference.)\n")

    L.append("## By month (winner log loss / 3-way RPS)\n")
    months = sorted({m for v in r["by_month"].values() for m in v})
    L.append("| Model | " + " | ".join(months) + " |")
    L.append("|---|" + "---|" * len(months))
    for n, bm in r["by_month"].items():
        cells = [f"{_fmt(bm[m]['winner_log_loss'])} / {_fmt(bm[m]['rps_3way'])} (n={bm[m]['n_games']})"
                 if m in bm else "—" for m in months]
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    L.append("")

    L.append("## Dixon-Coles strength prior σ — winner log loss by window\n")
    wins = [k for k in r["dc_sigma_by_window"][0] if k != "sigma"]
    L.append("| σ | " + " | ".join(wins) + " |")
    L.append("|---|" + "---|" * len(wins))
    for row in r["dc_sigma_by_window"]:
        lab = "none (unregularised)" if row["sigma"] is None else row["sigma"]
        L.append(f"| {lab} | " + " | ".join(_fmt(row[w]) for w in wins) + " |")
    L.append("\nσ was chosen on March only (σ≈1.25–1.5 best there) and checked on April, which it never saw. "
             "Strong shrinkage wins in the first weeks; with no prior at all, early fits diverge.\n")

    L.append("## Calibration (P(home wins game), decisive games)\n")
    for n, rows in r["calibration"].items():
        L.append(f"**{n}**: " + "; ".join(
            f"{c['bin']}: pred {c['mean_pred']:.2f} / act {c['mean_actual']:.2f} (n={c['n']})"
            for c in rows))
        L.append("")

    L.append("## Pi λ/γ grid (selection objective)\n")
    L.append("| λ | γ | r | winner LL | n |")
    L.append("|---|---|---|---|---|")
    for g in r["grid"][:12]:
        L.append(f"| {g['lam']} | {g['gamma']} | {g['regression']} | {_fmt(g['winner_log_loss'])} | {g['n']} |")
    L.append(f"\n(top 12 of {len(r['grid'])})\n")

    L.append("## Sensitivity on the scored window (in-sample — NOT used for selection)\n")
    gams = sorted({s["gamma"] for s in r["sensitivity_in_sample"]})
    L.append("| λ \\ γ | " + " | ".join(str(g) for g in gams) + " |")
    L.append("|---|" + "---|" * len(gams))
    lams = sorted({s["lam"] for s in r["sensitivity_in_sample"]})
    look = {(s["lam"], s["gamma"]): s["winner_log_loss"] for s in r["sensitivity_in_sample"]}
    for lam in lams:
        L.append(f"| {lam} | " + " | ".join(_fmt(look[(lam, g)]) for g in gams) + " |")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
