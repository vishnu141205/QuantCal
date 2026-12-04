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
