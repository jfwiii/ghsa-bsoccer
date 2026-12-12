# Pi ratings vs Dixon-Coles — walk-forward backtest

- Test season: `seasons/2025-26`; scored games 2026-03-02 → 2026-05-09
- Prior seasons for Pi warm-up: seasons/2022-23 (199 games), seasons/2023-24 (199 games), seasons/2024-25 (233 games)
- Pi λ/γ selection: test season's unscored burn-in window (2026-02-09 → 2026-03-01), Pi warmed up on 3 prior season(s) (631 games); λ, γ and between-season regression searched jointly
- Selected: λ = 0.2, γ = 0.9, between-season regression = 0.5
- Cold-start Pi for comparison (no warm-up, tuned the same way): λ = 0.2, γ = 0.9
- Dixon-Coles: strength prior σ = 1.25 on log attack/defence; refit daily on current-season games (as production does).
- Every game predicted from results on earlier dates only. Both models go through the same Poisson → regulation/OT/PK probability code the bracket Monte Carlo uses.

## Headline metrics (lower is better)

| Model | games | winner log loss | winner Brier | 3-way RPS | 3-way log loss | GD median abs err |
|---|---|---|---|---|---|---|
| Pi (tuned + warm-up) | 2202 | 0.6081 | 0.1750 | 0.1784 | 0.7408 | 2.128 |
| Pi (paper λ=0.035, γ=0.7 + warm-up) | 2202 | 0.6239 | 0.2161 | 0.2257 | 0.8071 | 2.267 |
| Pi (tuned, cold start) | 2202 | 0.6146 | 0.1783 | 0.1817 | 0.7489 | 2.143 |
| Dixon-Coles | 2202 | 0.4345 | 0.1385 | 0.1409 | 0.5382 | 1.967 |
| Dixon-Coles (unregularised, previous) | 2202 | 0.4462 | 0.1366 | 0.1382 | 0.5453 | 2.175 |
| Naive (50/50; burn-in H/D/A rates) | 2202 | 0.6931 | 0.2500 | 0.2466 | 0.6934 | 2.000 |

*Winner* = P(home team wins the game incl. OT/PK) — what the bracket simulation consumes; ties excluded. *3-way* = regulation H/D/A probabilities scored against the GHSA-reported result. GHSA reports shootout wins as 1-goal wins, so regulation draws are almost never observed; 3-way metrics penalise every model's draw mass and are best read as relative.

## Paired difference vs Dixon-Coles (model − DC; negative = better than DC)

| Model | winner LL | 3-way RPS | 3-way LL |
|---|---|---|---|
| Pi (tuned + warm-up) | +0.1737 ± 0.0212 | +0.0374 ± 0.0036 | +0.2026 ± 0.0219 |
| Pi (paper λ=0.035, γ=0.7 + warm-up) | +0.1894 ± 0.0144 | +0.0848 ± 0.0040 | +0.2689 ± 0.0155 |
| Pi (tuned, cold start) | +0.1801 ± 0.0209 | +0.0408 ± 0.0036 | +0.2107 ± 0.0217 |
| Dixon-Coles (unregularised, previous) | +0.0117 ± 0.0091 | -0.0027 ± 0.0013 | +0.0071 ± 0.0092 |

(± one standard error of the per-game mean difference.)

## Regular season vs state playoffs (winner log loss / 3-way RPS)

| Model | state playoffs | regular season |
|---|---|---|
| Pi (tuned + warm-up) | 0.6832 / 0.1969 (n=236) | 0.5991 / 0.1761 (n=1966) |
| Pi (paper λ=0.035, γ=0.7 + warm-up) | 0.6121 / 0.2196 (n=236) | 0.6253 / 0.2264 (n=1966) |
| Pi (tuned, cold start) | 0.7042 / 0.2013 (n=236) | 0.6038 / 0.1794 (n=1966) |
| Dixon-Coles | 0.4169 / 0.1434 (n=236) | 0.4366 / 0.1406 (n=1966) |
| Dixon-Coles (unregularised, previous) | 0.4140 / 0.1404 (n=236) | 0.4500 / 0.1379 (n=1966) |

Playoff dates are nominal by round (GHSA exports carry none) and playoff games are treated as neutral-site (exports don't name the host).

## By month (winner log loss / 3-way RPS)

| Model | 2026-03 | 2026-04 | 2026-05 |
|---|---|---|---|
| Pi (tuned + warm-up) | 0.5739 / 0.1723 (n=1463) | 0.6795 / 0.1898 (n=715) | 0.5728 / 0.2056 (n=24) |
| Pi (paper λ=0.035, γ=0.7 + warm-up) | 0.6285 / 0.2281 (n=1463) | 0.6137 / 0.2206 (n=715) | 0.6437 / 0.2339 (n=24) |
| Pi (tuned, cold start) | 0.5785 / 0.1760 (n=1463) | 0.6899 / 0.1926 (n=715) | 0.5762 / 0.2062 (n=24) |
| Dixon-Coles | 0.4436 / 0.1429 (n=1463) | 0.4128 / 0.1353 (n=715) | 0.5212 / 0.1836 (n=24) |
| Dixon-Coles (unregularised, previous) | 0.4651 / 0.1410 (n=1463) | 0.4045 / 0.1309 (n=715) | 0.5302 / 0.1884 (n=24) |

## Dixon-Coles strength prior σ — winner log loss by window

| σ | burn-in (Feb) | 2026-03 | 2026-04 | 2026-05 |
|---|---|---|---|---|
| 0.25 | 0.6203 | 0.4922 | 0.5250 | 0.6199 |
| 0.5 | 0.6339 | 0.4561 | 0.4703 | 0.5539 |
| 0.75 | 0.6775 | 0.4477 | 0.4375 | 0.5291 |
| 1.0 | 0.7262 | 0.4445 | 0.4209 | 0.5222 |
| 1.5 | 0.8223 | 0.4438 | 0.4088 | 0.5220 |
| 2.0 | 0.9079 | 0.4452 | 0.4056 | 0.5241 |
| 3.0 | 1.0556 | 0.4478 | 0.4043 | 0.5269 |
| none (unregularised) | 2.4308 | 0.4651 | 0.4045 | 0.5302 |

σ was chosen on March only (σ≈1.25–1.5 best there) and checked on April, which it never saw. Strong shrinkage wins in the first weeks; with no prior at all, early fits diverge.

## Calibration (P(home wins game), decisive games)

**Pi (tuned + warm-up)**: 0.0-0.1: pred 0.03 / act 0.14 (n=332); 0.1-0.2: pred 0.15 / act 0.30 (n=152); 0.2-0.3: pred 0.25 / act 0.31 (n=165); 0.3-0.4: pred 0.35 / act 0.42 (n=179); 0.4-0.5: pred 0.45 / act 0.51 (n=177); 0.5-0.6: pred 0.55 / act 0.63 (n=211); 0.6-0.7: pred 0.65 / act 0.74 (n=194); 0.7-0.8: pred 0.75 / act 0.77 (n=194); 0.8-0.9: pred 0.85 / act 0.84 (n=165); 0.9-1.0: pred 0.98 / act 0.92 (n=432)

**Pi (paper λ=0.035, γ=0.7 + warm-up)**: 0.1-0.2: pred 0.15 / act 0.00 (n=1); 0.2-0.3: pred 0.26 / act 0.20 (n=15); 0.3-0.4: pred 0.37 / act 0.19 (n=173); 0.4-0.5: pred 0.46 / act 0.37 (n=814); 0.5-0.6: pred 0.54 / act 0.74 (n=939); 0.6-0.7: pred 0.64 / act 0.93 (n=234); 0.7-0.8: pred 0.74 / act 0.96 (n=25)

**Pi (tuned, cold start)**: 0.0-0.1: pred 0.03 / act 0.14 (n=327); 0.1-0.2: pred 0.16 / act 0.35 (n=141); 0.2-0.3: pred 0.25 / act 0.32 (n=167); 0.3-0.4: pred 0.35 / act 0.39 (n=184); 0.4-0.5: pred 0.45 / act 0.53 (n=192); 0.5-0.6: pred 0.55 / act 0.62 (n=231); 0.6-0.7: pred 0.65 / act 0.70 (n=193); 0.7-0.8: pred 0.75 / act 0.80 (n=199); 0.8-0.9: pred 0.85 / act 0.85 (n=152); 0.9-1.0: pred 0.98 / act 0.91 (n=415)

**Dixon-Coles**: 0.0-0.1: pred 0.03 / act 0.08 (n=466); 0.1-0.2: pred 0.15 / act 0.22 (n=161); 0.2-0.3: pred 0.25 / act 0.41 (n=144); 0.3-0.4: pred 0.35 / act 0.47 (n=119); 0.4-0.5: pred 0.45 / act 0.59 (n=135); 0.5-0.6: pred 0.55 / act 0.67 (n=140); 0.6-0.7: pred 0.65 / act 0.74 (n=148); 0.7-0.8: pred 0.75 / act 0.81 (n=148); 0.8-0.9: pred 0.85 / act 0.82 (n=199); 0.9-1.0: pred 0.97 / act 0.95 (n=541)

**Dixon-Coles (unregularised, previous)**: 0.0-0.1: pred 0.03 / act 0.09 (n=531); 0.1-0.2: pred 0.14 / act 0.30 (n=146); 0.2-0.3: pred 0.25 / act 0.43 (n=116); 0.3-0.4: pred 0.35 / act 0.41 (n=104); 0.4-0.5: pred 0.45 / act 0.55 (n=125); 0.5-0.6: pred 0.55 / act 0.71 (n=126); 0.6-0.7: pred 0.65 / act 0.67 (n=138); 0.7-0.8: pred 0.75 / act 0.85 (n=131); 0.8-0.9: pred 0.85 / act 0.80 (n=166); 0.9-1.0: pred 0.97 / act 0.95 (n=618)

## Pi λ/γ grid (selection objective)

| λ | γ | r | winner LL | n |
|---|---|---|---|---|
| 0.2 | 0.9 | 0.5 | 0.6297 | 881 |
| 0.2 | 0.7 | 0.5 | 0.6323 | 881 |
| 0.14 | 0.9 | 0.25 | 0.6338 | 881 |
| 0.2 | 0.7 | 0.25 | 0.6340 | 881 |
| 0.2 | 0.9 | 0.25 | 0.6341 | 881 |
| 0.2 | 0.5 | 0.25 | 0.6364 | 881 |
| 0.14 | 0.9 | 0.5 | 0.6370 | 881 |
| 0.2 | 0.5 | 0.5 | 0.6371 | 881 |
| 0.14 | 0.7 | 0.25 | 0.6381 | 881 |
| 0.14 | 0.7 | 0.5 | 0.6417 | 881 |
| 0.2 | 0.3 | 0.25 | 0.6418 | 881 |
| 0.28 | 0.7 | 0.5 | 0.6420 | 881 |

(top 12 of 96)

## Sensitivity on the scored window (in-sample — NOT used for selection)

| λ \ γ | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|
| 0.02 | 0.6649 | 0.6602 | 0.6555 | 0.6509 |
| 0.035 | 0.6437 | 0.6356 | 0.6277 | 0.6199 |
| 0.05 | 0.6234 | 0.6125 | 0.6022 | 0.5927 |
| 0.07 | 0.5995 | 0.5868 | 0.5759 | 0.5674 |
| 0.1 | 0.5761 | 0.5656 | 0.5580 | 0.5538 |
| 0.14 | 0.5723 | 0.5695 | 0.5696 | 0.5688 |
| 0.2 | 0.6053 | 0.6020 | 0.6038 | 0.6081 |
| 0.28 | 0.6533 | 0.6528 | 0.6565 | 0.6719 |
