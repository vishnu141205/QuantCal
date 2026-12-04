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

### Phase 4 point-estimator investigation

- The original generator has smooth nonlinear main effects, additive sector offsets and a credit-by-volatility interaction. Its noise is heteroscedastic. One-hot encodings let Ridge represent the discrete main effects, and observable bid-ask and trade variables provide nonlinear liquidity proxies. Ridge's low-variance fit and boosting's interaction capacity are plausible contributors to the results. This design does not isolate the causal effects of shrinkage, tree complexity or the proxy features.
- The Phase 4 runner (`b83b7c3`) used development seeds 200–209 and issuer-disjoint training, validation, calibration and evaluation roles. It locked Ridge before opening the fresh seeds: equal-weight validation spread MAE was 24.749 bp for Ridge and 25.233 bp for boosting. The full-training scenarios averaged 1,157 observed training labels. Halving to roughly 579 labels worsened both models, and Ridge retained a lead in both scenarios. This ablation does not explain the observed advantage by label scarcity alone.
- All 63 tests passed. The original seed-42 benchmark reproduced its Phase 3 prediction CSV byte for byte. The existing serialized demo artifact still scored 25 bonds through the CLI. The nonlinear generator is opt-in, and the production center, quantile fits and conformal rules retain their existing behavior.
- The study completed in 384.96 s. Across evaluation seeds 300–319, the two scenarios used the same 14,659 held-out bonds and a mean of 1,145.55 training labels per population. The original targets ranged from 45.57 to 526.00 bp and the nonlinear targets from 45.31 to 666.44 bp. Mean training and target liquidity medians were 0.604 and 0.413, respectively. About 0.94% of target liquidity scores were below the training minimum. That coordinate shows substantial within-range shift, while the observed error gap cannot be attributed to extrapolation below the minimum alone.

| Scenario | Model | Spread MAE / RMSE (bp) | Clean-price MAE / RMSE |
|---|---|---:|---:|
| Original | Ridge | 28.44 / 36.83 | 1.849 / 2.595 |
| Original | Boosting | 29.68 / 38.65 | 1.930 / 2.725 |
| Nonlinear | Ridge | 29.54 / 38.34 | 1.829 / 2.553 |
| Nonlinear | Boosting | 30.40 / 39.75 | 1.882 / 2.638 |

Boosting minus Ridge spread MAE was +1.240 bp (95% seed-paired CI +0.908 to +1.571) on the original scenario and +0.853 bp (+0.441 to +1.265) on the nonlinear scenario. Ridge won 19 and 18 of the 20 spread-MAE pairs, respectively. The same-seed change in that gap under the nonlinear generator was −0.387 bp (−0.532 to −0.241). Boosting did achieve lower mean spread MAE for high-liquidity nonlinear bonds (20.62 versus 21.46 bp). Ridge remained ahead in the low-liquidity bucket in both cases, at 35.74 versus 38.15 bp original and 36.94 versus 39.36 bp nonlinear. The full aggregate and paired files include the other error metrics, bucket results and win frequencies.

On Windows 11 with Python 3.12.10 and one numerical thread per library, mean point-model fit time was about 1.1–1.2 ms for Ridge and 209–210 ms for boosting, after shared preprocessing. The mean per-seed single-bond median was 0.14 ms and 1.27–1.29 ms respectively, including prediction and pricing on prepared inputs. Ridge fit 24 coefficients with an intercept and alpha 10. Boosting fit 120 iterations with a 15-leaf limit per tree. The measured runtime includes validation, fresh evaluation and independently fitted quantile/conformal intervals.

Ridge is the recommended point estimator for this validation protocol. At 90% nominal coverage, its point fell outside 0.15–0.18% of the original intervals and 0.57–0.75% of the nonlinear intervals across the three methods. The study preserves the independent interval endpoints in those cases. The historical benchmark remains gradient-boosted by default. Results are synthetic, cover two generators and use one fixed configuration per estimator. The research CSVs, paired intervals, equations and figures are under `results/phase4-point-estimation/`.

Verified hashes of 251 archived Phase 1–3 files after the study. A separate replay of all 20 Phase 3 seeds reproduced every prediction CSV and all aggregate, paired and liquidity metric CSVs byte for byte. Seed-level metrics also matched after excluding runtime.

### Phase 5 selection and regime stress

- The runner at `2d5b593` completed seeds 400–419 in 322.85 s. Each seed generated one matched 6,000-bond population. Observable and hidden selection evaluated 14,560 and 14,640 targets, respectively. The regime scenario reused all 14,560 control forecasts. Spread- and price-space decisions agreed on all 393,840 intervals. An average of 585 held-out bonds per seed were unlabeled in both selection arms.
- Fixed the equations before evaluation. Both arms use original spread plus `55U` bp, with independent `U∼Uniform(−1,1)`. Observable selection uses `p₀=0.08+0.84L`. Hidden selection uses `p₁=expit(logit(p₀)−2U)`. The two arms share selection uniforms. The regime adds `80(1−L)` bp to the control truth alone. The mean realized increase was 45.82 bp and the observed range was 0.34–79.82 bp.

| Scenario | Standard coverage at 90% | Weighted coverage at 90% (95% CI) | Mondrian coverage at 90% | Weighted low-liquidity coverage / overall width / overall score |
|---|---:|---:|---:|---:|
| Observable selection | 89.55% | 90.08% (89.17–90.99%) | 90.34% | 88.73% / 11.826 / 14.546 |
| Hidden selection | 82.14% | 82.80% (81.49–84.11%) | 83.29% | 78.37% / 11.192 / 17.148 |
| Regime shift | 73.05% | 73.90% (72.26–75.55%) | 74.52% | 63.10% / 11.826 / 22.864 |

At 90% nominal, the paired weighted coverage change from observable to hidden selection was −7.28 percentage points (95% seed-paired CI −8.29 to −6.27). Restricting both arms to shared unlabeled bonds gave −6.16 points (−7.18 to −5.15), so the measured shortfall was present on the matched target subset too. The fixed-forecast regime contrast was −16.18 points (−17.20 to −15.16). Selection arms share original outcomes but generate different labeled sets and fitted models. The common-target contrast accounts for target composition without undoing those training and calibration changes.

Mean weighted ESS rose from 436.58 of 766.10 calibration labels (56.96%) under observable selection to 520.96 of 765.80 (68.03%) under hidden selection. Across all 20 seeds, neither hidden selection nor regime shift triggered a weighted overlap or uninformative flag at any of the three levels. At 90% nominal, 15 hidden-selection seeds and all 20 regime seeds nonetheless missed by at least five points. Mean latent risk in hidden selection was −0.250 in calibration and +0.262 in the held-out target, versus −0.006 and +0.005 in the observable arm. The change in latent composition explains how conditional outcomes can differ while observed-feature diagnostics appear satisfactory. These rates describe the preset synthetic stresses and are not detection guarantees.

Ridge spread MAE/RMSE were 39.00/48.77 bp under observable selection, 44.89/55.26 bp under hidden selection and 55.64/69.08 bp under regime shift. Clean-price MAE/RMSE were 2.530/3.446, 2.896/3.806 and 3.447/4.523, respectively. The operational CLI records the chosen point model and flags estimates outside the calibrated interval. Switching estimators leaves interval endpoints intact.

- All 68 tests passed. Seed-42 predictions matched Phase 4 byte for byte. Hashes verified 442 archived Phase 1–4 files. Both the existing boosting example and a newly trained Ridge version-3 artifact scored successfully. The full per-seed results, cross-scenario contrasts, latent diagnostics and figures are in `results/phase5-stress-testing/`.

### Phase 6 engineering verification

- Verified Problem 2 against the official assignment and audited CSV ingestion, operational CLI behavior, reliability semantics, dependency installation, archives and Git history. The verified implementation commit, evidence, Phase 7 facts and merge plan are recorded in [PHASE6_VERIFICATION.md](PHASE6_VERIFICATION.md).
- All 77 tests passed locally and in a fresh anonymous GitHub clone. The fresh CLI workflows produced 1,800 prediction rows across clean-price, dirty-price and explicit spread labels, with Ridge and boosting successfully reloaded. Archived artifact checks covered 608 files and bounded reproduction of all three research entry points.
- All three native seed-42 executions reproduced the historical prediction file. Process wall time had a median of 16.95 s. Docker bootstrap, empty-cache build and offline execution took 112.86 s total, and Docker coverage results agreed with Windows. Docker Desktop was stopped after verification.
