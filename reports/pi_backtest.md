# Pi ratings vs Dixon-Coles — walk-forward backtest

- Test season: `public/ratings.json`; scored games 2026-03-02 → 2026-04-16
- Prior seasons for Pi warm-up: **none available**
- Pi λ/γ selection: NO prior seasons available — tuned on the test season's unscored burn-in window (2026-02-09 → 2026-03-01), cold start
- Selected: λ = 0.2, γ = 0.9, between-season regression = 0.25 (not tunable without ≥2 prior seasons)
- Dixon-Coles: strength prior σ = 1.25 on log attack/defence; refit daily on current-season games (as production does).
- Every game predicted from results on earlier dates only. Both models go through the same Poisson → regulation/OT/PK probability code the bracket Monte Carlo uses.

## Headline metrics (lower is better)

| Model | games | winner log loss | winner Brier | 3-way RPS | 3-way log loss | GD median abs err |
|---|---|---|---|---|---|---|
| Pi (tuned) | 1966 | 0.6038 | 0.1758 | 0.1794 | 0.7380 | 2.136 |
| Pi (paper λ=0.035, γ=0.7) | 1966 | 0.6321 | 0.2200 | 0.2295 | 0.8161 | 2.246 |
| Dixon-Coles | 1966 | 0.4366 | 0.1382 | 0.1406 | 0.5395 | 2.011 |
| Dixon-Coles (unregularised, previous) | 1966 | 0.4500 | 0.1364 | 0.1379 | 0.5485 | 2.200 |
| Naive (50/50; burn-in H/D/A rates) | 1966 | 0.6931 | 0.2500 | 0.2493 | 0.6996 | 2.000 |

*Winner* = P(home team wins the game incl. OT/PK) — what the bracket simulation consumes; ties excluded. *3-way* = regulation H/D/A probabilities scored against the GHSA-reported result. GHSA reports shootout wins as 1-goal wins, so regulation draws are almost never observed; 3-way metrics penalise every model's draw mass and are best read as relative.

## Paired difference vs Dixon-Coles (model − DC; negative = better than DC)

| Model | winner LL | 3-way RPS | 3-way LL |
|---|---|---|---|
| Pi (tuned) | +0.1673 ± 0.0214 | +0.0388 ± 0.0037 | +0.1985 ± 0.0222 |
| Pi (paper λ=0.035, γ=0.7) | +0.1955 ± 0.0159 | +0.0889 ± 0.0043 | +0.2766 ± 0.0171 |
| Dixon-Coles (unregularised, previous) | +0.0134 ± 0.0101 | -0.0027 ± 0.0014 | +0.0090 ± 0.0102 |

(± one standard error of the per-game mean difference.)

## By month (winner log loss / 3-way RPS)

| Model | 2026-03 | 2026-04 |
|---|---|---|
| Pi (tuned) | 0.5785 / 0.1760 (n=1463) | 0.6777 / 0.1892 (n=503) |
| Pi (paper λ=0.035, γ=0.7) | 0.6358 / 0.2313 (n=1463) | 0.6213 / 0.2241 (n=503) |
| Dixon-Coles | 0.4436 / 0.1429 (n=1463) | 0.4161 / 0.1339 (n=503) |
| Dixon-Coles (unregularised, previous) | 0.4651 / 0.1410 (n=1463) | 0.4060 / 0.1291 (n=503) |

## Dixon-Coles strength prior σ — winner log loss by window

| σ | burn-in (Feb) | 2026-03 | 2026-04 |
|---|---|---|---|
| 0.25 | 0.6203 | 0.4922 | 0.5214 |
| 0.5 | 0.6339 | 0.4561 | 0.4714 |
| 0.75 | 0.6775 | 0.4477 | 0.4402 |
| 1.0 | 0.7262 | 0.4445 | 0.4241 |
| 1.5 | 0.8223 | 0.4438 | 0.4119 |
| 2.0 | 0.9079 | 0.4452 | 0.4083 |
| 3.0 | 1.0556 | 0.4478 | 0.4066 |
| none (unregularised) | 2.4308 | 0.4651 | 0.4060 |

σ was chosen on March only (σ≈1.25–1.5 best there) and checked on April, which it never saw. Strong shrinkage wins in the first weeks; with no prior at all, early fits diverge.

## Calibration (P(home wins game), decisive games)

**Pi (tuned)**: 0.0-0.1: pred 0.03 / act 0.11 (n=314); 0.1-0.2: pred 0.15 / act 0.30 (n=130); 0.2-0.3: pred 0.25 / act 0.27 (n=154); 0.3-0.4: pred 0.35 / act 0.35 (n=171); 0.4-0.5: pred 0.45 / act 0.47 (n=171); 0.5-0.6: pred 0.55 / act 0.59 (n=211); 0.6-0.7: pred 0.65 / act 0.67 (n=174); 0.7-0.8: pred 0.75 / act 0.77 (n=166); 0.8-0.9: pred 0.86 / act 0.81 (n=124); 0.9-1.0: pred 0.98 / act 0.89 (n=350)

**Pi (paper λ=0.035, γ=0.7)**: 0.1-0.2: pred 0.16 / act 0.00 (n=1); 0.2-0.3: pred 0.26 / act 0.10 (n=10); 0.3-0.4: pred 0.37 / act 0.11 (n=123); 0.4-0.5: pred 0.46 / act 0.32 (n=801); 0.5-0.6: pred 0.54 / act 0.71 (n=878); 0.6-0.7: pred 0.63 / act 0.91 (n=140); 0.7-0.8: pred 0.73 / act 1.00 (n=12)

**Dixon-Coles**: 0.0-0.1: pred 0.03 / act 0.07 (n=464); 0.1-0.2: pred 0.15 / act 0.20 (n=156); 0.2-0.3: pred 0.25 / act 0.35 (n=130); 0.3-0.4: pred 0.35 / act 0.42 (n=108); 0.4-0.5: pred 0.46 / act 0.53 (n=116); 0.5-0.6: pred 0.55 / act 0.61 (n=117); 0.6-0.7: pred 0.65 / act 0.70 (n=127); 0.7-0.8: pred 0.75 / act 0.78 (n=125); 0.8-0.9: pred 0.85 / act 0.79 (n=166); 0.9-1.0: pred 0.97 / act 0.95 (n=456)

**Dixon-Coles (unregularised, previous)**: 0.0-0.1: pred 0.03 / act 0.09 (n=528); 0.1-0.2: pred 0.14 / act 0.25 (n=136); 0.2-0.3: pred 0.25 / act 0.38 (n=106); 0.3-0.4: pred 0.34 / act 0.35 (n=94); 0.4-0.5: pred 0.45 / act 0.49 (n=109); 0.5-0.6: pred 0.55 / act 0.67 (n=110); 0.6-0.7: pred 0.65 / act 0.61 (n=115); 0.7-0.8: pred 0.75 / act 0.83 (n=109); 0.8-0.9: pred 0.86 / act 0.76 (n=136); 0.9-1.0: pred 0.97 / act 0.94 (n=522)

## Pi λ/γ grid (selection objective)

| λ | γ | r | winner LL | n |
|---|---|---|---|---|
| 0.2 | 0.9 | 0.25 | 0.6366 | 881 |
| 0.2 | 0.7 | 0.25 | 0.6398 | 881 |
| 0.2 | 0.5 | 0.25 | 0.6449 | 881 |
| 0.14 | 0.9 | 0.25 | 0.6455 | 881 |
| 0.28 | 0.7 | 0.25 | 0.6463 | 881 |
| 0.28 | 0.5 | 0.25 | 0.6483 | 881 |
| 0.28 | 0.9 | 0.25 | 0.6489 | 881 |
| 0.14 | 0.7 | 0.25 | 0.6495 | 881 |
| 0.2 | 0.3 | 0.25 | 0.6513 | 881 |
| 0.28 | 0.3 | 0.25 | 0.6521 | 881 |
| 0.14 | 0.5 | 0.25 | 0.6544 | 881 |
| 0.1 | 0.9 | 0.25 | 0.6562 | 881 |

(top 12 of 32)

## Sensitivity on the scored window (in-sample — NOT used for selection)

| λ \ γ | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|
| 0.02 | 0.6670 | 0.6626 | 0.6582 | 0.6537 |
| 0.035 | 0.6473 | 0.6397 | 0.6321 | 0.6247 |
| 0.05 | 0.6283 | 0.6178 | 0.6077 | 0.5982 |
| 0.07 | 0.6054 | 0.5923 | 0.5806 | 0.5705 |
| 0.1 | 0.5801 | 0.5673 | 0.5579 | 0.5513 |
| 0.14 | 0.5717 | 0.5646 | 0.5631 | 0.5621 |
| 0.2 | 0.6033 | 0.5980 | 0.5989 | 0.6038 |
| 0.28 | 0.6556 | 0.6528 | 0.6528 | 0.6627 |
