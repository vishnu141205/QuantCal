# Development log

## December 3, 2026

- Read the assignment PDF and continued from the existing GitHub `main` history. The local assignment PDF and workspace Python runtime are ignored by Git.
- Implemented regular fixed-rate bullet pricing, curve interpolation, spread inversion and deterministic liquidity-biased market generation in `9ab424c`.
- Added the validated CSV schema, issuer splits, point and quantile models, classifier density ratios and three conformal methods in `a3fac65`.
- Added the CLI, held-out metrics, plots, Docker and Makefile in `8508c15`. The CLI accepts explicit clean price, dirty price and spread targets.
- Corrected a European 30E/360 test expectation after the initial failure. Fixed intermediate exponential overflow and added a dedicated regression in `b2e627f`. Added the conditional stress benchmark and pinned image digest in `26b6044`.
- Ran all 30 pytest tests and checked pinned dependencies with `pip check`. Generated a 1,200-row CSV, trained through the external CSV entry point and used the saved model to score 25 unlabeled bonds into 225 output rows. Verified the benchmark CSV, JSON and all five PNGs.
- On Windows, ran the default 6,000-row benchmark in 8.82 s inside the application and 12.15 s at process level. Seed 77 completed in 9.28 s application time. The 60,000-row run took 45.52 s, including 33.05 s in synthetic data generation and market preparation.
- At seed 42, 90% nominal coverage reached 91.1% standard, 91.5% weighted and 92.4% Mondrian. The conditional stress intentionally changed held-out outcomes and reduced the same methods to 61.3%, 62.6% and 67.5%.
- Prepared the report and defense notes. The challenge evaluates the GitHub checkout referenced by the annotated submission tag. Submission to the campus coordinator is handled by the candidate.

- Built the pinned Docker image with the base cached in 66.00 s. The dependency installation and check step took 47.4 s. Verified the default container benchmark with network disabled in 15.69 s wall-clock and copied its CSV, JSON, and PNG reports to the local workspace. An isolated empty-cache build completed in 93.03 s and the build plus offline run took 109.24 s after builder bootstrap.

## December 4, 2026

- Phase 1 verified the frozen tag in an isolated checkout. All 30 tests passed, and the seed-42 prediction CSV matched the earlier submission output. Docker bootstrap, cold build and offline execution took 142.27 s in total. Preserved benchmark and verification artifacts under `results/phase1-baseline/`.
- Phase 2 carried forward `0f0ba33` and committed pricing, leakage and coverage diagnostics in `81a9515` on `improvement/final-validation`. All 54 tests passed. The default benchmark keeps its original issuer split, and future model selection has an opt-in validation partition.
- The three interleaved native runs per checkout showed median process times of 16.62 s for the fallback and 17.21 s for the audited implementation. The audited coverage events agreed on all 6,471 seed-42 rows in each run. The audit log records the confirmed fixes, precision differences, and remaining statistical limits.

### Phase 3 multi-seed study

- Phase 2 benchmarked `81a9515` and pushed `0d61a7a`. The intervening diff only touched `AI_AUDIT.md` and this log. The original 30 tests grew by 14 cases in the independent audit (12 functions, two additional parameter cases) and 10 in Phase 2 (seven functions, three additional parameter cases), reaching 54. The Phase 3 aggregation and reporting suite added four cases, and all 58 tests passed.
- Retrained the existing local demo artifact using the audited pipeline and verified prediction on 25 bonds. The fresh seed-42 benchmark reproduced the Phase 2 prediction CSV byte for byte. The archived Phase 1 and Phase 2 outputs remain the regression references.
- The study runner at `7f59cc1` completed all 20 predefined seeds in 252.34 s on Windows 11 with Python 3.12.10, pinned dependencies and one numerical thread per library. It generated 120,000 bonds, evaluated 14,490 target bonds and verified identical within-seed method cohorts and zero coverage-event disagreements across 130,410 interval forecasts. Both the uninformative-interval and insufficient-overlap flag rates were zero in these runs.

| Method | Mean coverage at 80% | Mean coverage at 90% (95% CI) | Mean coverage at 95% | 90% width / score | Low-liquidity 90% coverage / width / score |
|---|---:|---:|---:|---:|---:|
| Standard | 78.56% | 88.45% (87.91–88.98%) | 94.05% | 8.743 / 11.432 | 86.56% / 10.159 / 14.107 |
| Weighted | 79.31% | 89.59% (88.91–90.27%) | 95.04% | 9.049 / 11.429 | 87.66% / 10.496 / 14.020 |
| Mondrian | 79.39% | 89.67% (88.91–90.42%) | 94.88% | 9.133 / 11.425 | 89.42% / 11.084 / 14.045 |

At 90% nominal, weighted minus standard mean coverage was +1.14 percentage points (95% paired interval +0.66 to +1.63), and Mondrian minus standard was +1.22 (+0.73 to +1.71). Mean width increased by 0.306 and 0.390 price units, respectively. Both paired overall interval-score intervals included zero. Low-liquidity coverage increased by 1.10 points (+0.60 to +1.60) and 2.86 (+1.51 to +4.22). Low-liquidity Mondrian coverage varied more across seeds than standard coverage (3.28 versus 2.49 percentage points SD). Its calibration groups ranged from 87 to 103 labeled bonds, so this experiment gives limited information about substantially sparser groups. Weighted ESS averaged 56.51% of the original calibration count, with a range of 48.44–64.05%.

Ridge had lower error in all 20 seeds for spread and clean-price MAE and RMSE. Boosting-minus-Ridge mean errors were +1.267 bp spread MAE, +1.759 bp spread RMSE, +0.0831 clean-price MAE and +0.1117 clean-price RMSE. The respective 95% paired intervals were [1.061, 1.472], [1.479, 2.040], [0.0685, 0.0977] and [0.0874, 0.1360]. These comparisons use the original generator and fixed estimators. Paired intervals are exploratory and unadjusted across outcomes. The complete CSVs, JSON, figures and individual runs are under `results/phase3-multiseed/`.
