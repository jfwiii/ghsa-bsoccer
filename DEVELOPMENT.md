# GHSA Boys Soccer — Development Log

## Recently Completed

| Item | Description |
|------|-------------|
| 2026-27 preseason ratings and region odds | `python scripts/build_preseason.py` → `public/preseason.json` (copy in `seasons/2026-27/`), shown in a "2026–27 Preseason" tab that leads the site until `ratings.json` carries `"season": "2026-27"`. Ratings: 2025-26 final strengths (`seasons/2025-26/final_ratings.json`, the re-fit with playoffs) regressed toward the new class mean with carry-over k = 0.6, chosen by predicting the 2024-25 state playoffs from the 2025-26 ratings (log loss 0.504 vs 0.550 with no regression; two seasons back the best k is 0.4 ≈ 0.6²). Classes from GHSA's rankings index (school-wide classification), regions from the 2026-27 alignment page. Region odds: 10,000 simulations per region with OT/PKs and GHSA tiebreakers; meetings per pair assumed (twice in regions of ≤ 6) unless a posted schedule says otherwise. Team panel shows known fixtures with win probabilities (`seasons/2026-27/schedules_manual.csv`, currently Heritage's). Rebuild by hand after adding schedules; `--offline` reuses the saved GHSA pages. |
| Basketball guard | GHSA's boys-soccer rankings URL redirects out of season to the general page (boys basketball in December). The live pipeline now checks for this season's "Boys Soccer" heading and otherwise exits without touching the site. |
| Bracket classes and URLs follow the season | `playoff_history.class_slugs(label)`: through 2025-26 the 6A…AA + A DI/A DII + Private brackets; from 2026-27 GHSA's 7A-era classes (AAAAAAA…AA, a single A, Private). The live run checks this against GHSA's "/<season>-championship-brackets" listing (`discover_class_slugs`) and replaces the bracket scraper's hard-coded `BRACKET_PATHS` at runtime (`run_full_pipeline.ingest_season_brackets`). The export step no longer depends on the scrape succeeding, and empty brackets (before seeding) publish nothing. The 2026-27 boys pages already exist (all 32-team brackets, currently empty). |
| Region tiebreakers follow GHSA's restart rule | `pipeline/tiebreak.py` applies the constitution's steps (region record; h2h result; h2h goals allowed; h2h capped GD; region goals allowed; region capped GD) one at a time. As soon as a step splits a tied group, any smaller group still tied starts over at head-to-head among its own members ("revert back to head-to-head record"). The old code sorted on all steps at once with the whole group's numbers. 2025-26: 6 seeds change in 3 regions (e.g. 8-AAA: Jefferson, Oconee County and East Hall all 4-1; Jefferson now 1st over Oconee, whom it beat). Ties no step breaks (a coin toss at GHSA) fall back to PSR rank, then rating, and are logged. |
| Region alignments fixed (8-AA catch-all, Class A regions) | The alignment scraper didn't recognise the Class A headings ("1-A Division I (7)" …), so all A DI/A DII schools and the page footer came back as 8-AA, and the loose WRatio ≥ 80 match then pinned some of them onto AA teams ("Savannah" → Savannah Arts Academy): 8-AA had 17 teams, 11 of them wrong. `pipeline/regions.py` re-labels entries in page order (`N-A DI` / `N-A DII`), drops headings and footers, and resolves names with the playoff ingest's whole-name resolver. 8-AA is back to its 6 teams; the 95 A DI/A DII teams get regions, seeds and region records for the first time. The scraped page is saved as `seasons/<season>/region_alignments.json`, and `--from-season` re-resolves from it. |
| Brackets tab shows playoff results | Each bracket is now rebuilt from GHSA's own bracket export (`playoff_history.brackets_with_results`): true draw order, byes kept in their slots, scores and shootouts attached, ids resolved by whole-name matching. If an export doesn't fit a clean bracket shape, the scraped bracket is annotated with parsed results instead. Cards show the score (winner bold, loser muted, PKs in parentheses), a champion line, and region·place seeds (e.g. 7·1; places past 4th — teams that got in because private schools above them play in the Private bracket — show none) in place of the meaningless 1–32 numbers. This fixed scrape bugs: names with scores ("Mill Creek: 4") and quoted names ("Heritage,Con") had left 23 playoff teams without ids — including AA champion Savannah Arts and A DII champion GA Military — so the simulator treated them as byes; and A DII's first-round byes had been dropped, shifting every later round (the scraped "Final" was really a semifinal). Bracket odds remain a pre-tournament forecast. The live pipeline re-downloads the exports each run. |
| 2025-26 ratings include state playoffs | `--from-season` now loads the season's playoff games too. Ratings and overall records include them; region records/seeds don't. Schedule rows for playoff games carry `playoff_round` (shown instead of the nominal date; host unknown, so H/A is blank). Bracket odds stay a pre-tournament forecast: they're simulated from a fit without playoff games. |
| Playoff history ingest | `scripts/ingest_playoff_history.py` downloads GHSA's boys state-playoff bracket exports (2022-23 → 2025-26; Private bracket from 2024-25) into `seasons/<label>/playoff_brackets/` and resolves names to team ids (`seasons/<label>/playoff_games.csv`, 868 of 877 games; Tallulah Falls, Fugees Academy and Manchester aren't in the 2025-26 team list). Exports carry no dates or hosts: rounds get nominal dates, games are neutral. 2023-24 and 2024-25 record shootouts as `3(4), 3(3)`; 2022-23 and 2025-26 as 1-goal wins. `archive.load_season_games()` merges a season's playoffs with its regular season, skipping one duplicate already in the schedules. |
| Season archive | Every scraping run copies `public/{ratings,bracket_odds,brackets}.json` to `seasons/<label>/` (e.g. `seasons/2025-26/`); CI commits `seasons/`. `seasons/2025-26/` holds the files exactly as published before the 2026-12 re-model. `--from-season seasons/<label>` re-models an archived season without scraping. The scraper's `SEASON_YEAR` is now set from today's date at pipeline start (it was hard-coded 2026). |
| Published fit uses all games | The pipeline used to publish the Dixon-Coles fit from the 85% evaluation split, so the newest 15% of games never reached the site or bracket odds. Now: evaluation fit on 85%, published fit on 100%. |
| NaN-safe ratings.json | Under pandas 3, missing region/PSR values became NaN, creating a phantom "nan" region with seeds and writing `NaN` (invalid JSON) into ratings.json. Team metadata is normalised to None/int and the write uses `allow_nan=False`. |
| Dixon-Coles divergence fix | Unbeaten / never-scored-on teams had no finite MLE: early-season fits stopped at the optimizer's iteration limit with predicted margins up to ~1e228. Added a Gaussian prior (σ = 1.25) on log attack/defence around league level, and an exact analytic gradient (full-season fit 14 s → 0.2 s; every walk-forward refit converges). σ chosen on March 2026 walk-forward and checked on April: see `reports/pi_backtest.md`. |
| Score discrepancy noise (bad9ce1f) | Root cause: GHSA page lists Glynn vs Effingham 3/27 twice with scores 8–2 and 5–2. Fix: `_parse_schedule_rows` deduplicates by game pair within each section; normalizer suppresses repeat warnings for the same game ID. Stored score (8–2, first-seen) is correct. |
| Netlify build hook | Secret `NETLIFY_BUILD_HOOK` configured in GitHub → pipeline-triggered deploys now auto-redeploy Netlify. |
| Rankings contextual rank | When class/region filter is active, far-left rank column shows rank-within-subset; OVR rank shown as small secondary text. Header updates to "Rank" vs "OVR Rank". |
| Brackets tab actual draw | Fetches `public/brackets.json`; shows R1 matchup cards with team names, region·seed, R1 win probability (= R16 probability from simulation), and championship odds. Falls back to probability table if bracket structure unavailable. |
| R32 hidden from team pop-out | Bracket odds section no longer shows R32 = 100% row (filter in `openTeamPanel`). |
| Region rank fix | `team_class_region` is now built before `region_rank`, so the reconciled region from the alignment scrape is used. Teams previously showing `—` for region rank should now populate. |
| `brackets.json` written to `public/` | `save_brackets` now writes to both `data/brackets.json` and `public/brackets.json` so the UI can fetch it. |
| NW Whitfield name override | Added `"NW Whitfield": 211` to `pipeline/name_overrides.json` — was incorrectly resolving to Southeast Whitfield (243). |
| Methodology tab refresh | Added sections for Non-GHSA games, Region Seeding, updated Bracket Simulation (vectorized MC, analytical win prob, home advantage), and Impact Score formula. |
| Simulation odds fix | `triu`/`tril` were swapped in `_win_prob` — every win probability was returning P(away wins) as P(home wins), fully inverting all bracket odds |
| Simulation pair-ordering fix | `np.unique` on 2D arrays sorts rows lexicographically, reordering `(top_id, bot_id)` pairs; replaced with int64 scalar encoding to preserve slot semantics |
| Vectorized simulation | Replaced 200k-iteration Python loop with per-matchup `rng.random(n_sims) < p_win`; 8 brackets now complete in ~2s vs ~90s |
| Home/away assignment | Simulation now assigns home advantage to the higher-rated team (rounds 1–4); championship is neutral. Was: always gave home to top bracket slot regardless of rating |
| Non-GHSA records | Normalizer was skipping games where opponent couldn't be resolved. Now assigns stable synthetic negative IDs so non-GHSA results count in team records |
| Region standings sort | Seeding and display now sort by region W-L record first, PSR rank second, DC rating third (was: PSR rank only) |
| Impact score redesign | Now shows `(outcome − p_win) × 10` in range [−10, +10]. Positive = exceeded expectation, negative = underperformed. Was: raw opponent quality [0, 10] |
| Team panel UX | Widened to `min(660px, 95vw)` on desktop; added H/A/N column to schedule table |
| Netlify deploy reliability | Added build hook trigger step to CI workflow. |
| Cache-Control headers | `index.html` and JSON data files set to `no-cache, must-revalidate` in `netlify.toml` |
| MaxPreps M3 rewrite (415942e) | MaxPreps migrated to Next.js. Rewrote scraper: slug discovery via `/search/` API → `__NEXT_DATA__.initialSchoolResults`; schedule parsing from `__NEXT_DATA__.wallCards.schedule.data`; game detail from SSR HTML `table.boxscore`. Game detail fetching now opt-in (`fetch_details=False` default) to avoid per-game latency. Option A cache committed to `pipeline/maxpreps_enrichment.json`. |

---

## Pending — Priority Order

### 0. Pi ratings — decide whether to switch the site from Dixon-Coles
**Status:** `model/pi_ratings.py` (Constantinou & Fenton 2013) added alongside Dixon-Coles; not yet used by the pipeline or site.
**Design:** home/away ratings per team; neutral games use the average of the two. Raw goal difference goes into Pi's own `psi(e) = 3·log10(1+|e|)` weighting (no log-MOV on top). Mercy-rule games keep the NFHS duration offset by scaling the margin to 80 minutes. Between seasons, ratings regress toward the pool mean. For the Monte Carlo (`model.simulate` accepts `pi_ratings.to_model(...)`), Poisson rates satisfy `lam − mu =` Pi's predicted GD and `lam + mu =` league/class average total goals.
**Backtest:** `python scripts/backtest_pi.py [--history <older seasons, oldest first>]` → `reports/pi_backtest.md`. Walk-forward on last season vs weekly-refit Dixon-Coles; grid-searches λ/γ (and regression when ≥2 prior seasons are given).
**Status of evidence:** with 3 playoff-only prior seasons (631 games) as warm-up, Pi still trails Dixon-Coles by 0.174 ± 0.021 winner log loss on 2025-26 (playoffs included); warm-up improves Pi only slightly (0.615 → 0.608). Playoff games are all within one class, so the warm-up says little about cross-class strength. ghsa.net keeps no boys-soccer archive: out of season every boys-soccer URL, including team pages, redirects to the hub. MaxPreps returns 403 to automated requests (team schedule pages, robots.txt) and the Wayback Machine is unreachable through the sandbox proxy. Full prior regular seasons will accumulate in `seasons/` from 2026-27 on.

### 1. Playoff qualifiers: private schools in public-class regions
**Detail:** Region places count private schools, but in classes where privates play in the Private bracket the 5th–7th-place public school can qualify (2025-26: Stephens County 5th in 8-AA, Cook 6th in 3-AA, Dade County 6th in 7-A DI). Which classes send privates to the Private bracket differs (AAAA privates such as Blessed Trinity and Marist played in the AAAA bracket), and A DII takes 3 per region but some 4th places got in. Seeds/qualifiers should follow GHSA's rules per class; until then the Brackets tab shows region·place only for places 1–4. **Moot from 2026-27:** only region champions qualify automatically, everyone else by PSR (see below); keep for re-modelling 2025-26 only.
**Files:** region seeding in `scripts/run_full_pipeline.py`; `public/index.html` `seedLabel()`.

### 2. Alignment scraper still mis-parses Class A headings
**Detail:** `pipeline/regions.py` repairs the scraped map after the fact. The proper fix is in the alignment scraper's heading parser (it only knows the AAAAAA…AA heading format). Check again when the 2026-28 alignment (7A) is published, since `repair_region_map` relies on the current heading text.

### 3. Unresolved playoff names
**Detail:** Tallulah Falls, Fugees Academy and Manchester (9 of 877 historical playoff games) aren't in the 2025-26 team list; add them to `pipeline/name_overrides.json` if they turn up under other names.

---

## Known Issues / Bugs

_(No open bugs.)_

---

## 2026–27 Season Plan

Season dates (GHSA 2026-27 calendar): practice Jan 25, first games Feb 8, 18-game limit, PSR minimum 14 games, region/area winners by Apr 15, Rd 1 Apr 20-23, Rd 2 Apr 27-30, QF May 3-4, SF May 6-7, finals May 11-14.

### What GHSA has published (checked Dec 12, 2026)
- **Classes:** 7A (AAAAAAA) through 2A in regions; **Class A is one class (no DI/DII) and an "Area" sport in soccer**; Private. GHSA's team list already reports 2026-27 classes (418 teams). 380 of the 391 teams rated in 2025-26 keep their team id; 38 are new (mostly small Class A schools), 11 are gone. 140 teams moved up a class.
- **Alignments:** `/2026-2027-region-alignments` lists every class and region ("1-AAAAAAA (5)", …, "1-A (15)"), schools marked `**` (no varsity football) or `NR`. These are the football regions; the constitution says Class A soccer plays in Areas, which may be grouped differently — confirm before trusting Class A groupings. Our alignment scraper still reads the 2024-26 page.
- **Playoff format (Constitution, Soccer + Appendix PSR):** each region/area champion qualifies and hosts a first-round game; all other qualifiers come from PSR ranking. Region champions are seeded first in PSR order; the rest fill seeds by PSR. PSR = 0.35·WP + 0.35·OWP + 0.30·OOWP (non-GHSA wins count 0.9, capped at 20% of contests; OWP excludes games against the team; tiebreak h2h → WP → OWP → OOWP → coin toss). All 8 boys brackets (7A … A, Private) are 32 teams and already exist (empty).
- **Region tiebreakers** are unchanged (see `pipeline/tiebreak.py`).
- **Schedules:** none posted yet (a 2026-27 scrape finds 0 games); schools enter them in GHSA's MIS, probably in late January. MaxPreps has schedules but returns 403. In 2025-26 every region was a single round robin, so region matchups (not dates) are known from the alignment alone.

### Build order (1, 2, 4 done; 3 built but off; 5 partly done)
1. **2026-27 alignment parser** — read `/<season>-region-alignments` directly (`pipeline/regions.py`); fall back to the scraper.
2. **Preseason ratings** — 2025-26 final Dixon-Coles strengths (playoffs included) carried over by team id and regressed toward the team's new class mean (start: keep 65% of the gap; can't be calibrated from one season, so check against February results and retune). New programs start in the lower part of their class. Publish as `public/preseason.json`.
3. **Prior-centred in-season fit** — `dixon_coles.fit(prior_center=preseason, prior_center_sigma=…)` exists and is tested, but the pipeline doesn't use it yet: σ needs tuning on the first 2–3 weeks of 2026-27 games (walk-forward, compare σ ∈ {0.3 … 1.25} against the plain fit), then wire it into `model_and_publish` for the live run.
4. **Preseason region title odds** — simulate each region's round robin from the preseason ratings with the GHSA tiebreakers: P(region champion) = P(automatic bid + home playoff game), plus P(each place).
5. **Site** — preseason view done (rankings with 2025-26 finish and class-move badges; region odds; team panel with fixtures). Still to do: seven-class filters on the Rankings/Regions/Brackets tabs, the header's season label, and a season switcher that keeps 2025-26 viewable from `seasons/`.

### Later (once schedules are posted, Feb–Mar)
- **Manual schedules** — `seasons/<season>/schedules_manual.csv` (date, home, away, neutral, kind, source) exists and feeds the preseason build; the live pipeline should also use it for games GHSA hasn't posted. Heritage's comes from the team calendar's `events.json?cats=school-soccer.varsity` feed.
- **Preseason team list** — only 2025-26 boys-soccer teams; re-run `build_preseason.py` once GHSA's 2026-27 boys-soccer page is live to add new programs (they start at the 25th percentile of their class).
- **Own PSR table** — compute PSR from results; projected final PSR and the at-large cut line ("bubble").
- **Playoff odds tab** (`model/playoff_prob.py`, `public/playoff_odds.json`) — simulate the remaining schedule: P(region champ), P(PSR at-large), P(make field), P(each round) with PSR seeding.
- **Team panel** — win probability for each upcoming game, projected record; weekly "games that matter" (largest swing in region-title odds).
