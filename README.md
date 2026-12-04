# QuantCal

QuantCal estimates the z-spread and clean price of a regular fixed-rate bond and reports calibrated prediction intervals. It tackles **Yubi Engineering Campus Challenge Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration**.

Illiquid bonds have sparse transaction prices. Because labels disproportionately come from liquid bonds, accuracy and interval coverage measured on observed trades may transfer poorly to the target population. QuantCal compares three conformal methods and tests how their coverage changes under observed selection, hidden selection and a conditional market stress.

## Quick start

Use Python 3.12. The default benchmark generates its own inputs offline, fits the models and writes metrics, CSV/JSON predictions and plots to `results/`.

```bash
python -m pip install --only-binary=:all: -r requirements-dev.lock
python -m src.cli benchmark
```

`make run` invokes the same benchmark. Its historical point forecasts use **boosting** and its error report compares both boosting and Ridge. The larger research studies use separate commands.

Build and run the default sample in Docker with networking disabled during execution.

```bash
docker build -t quantcal:submission . && docker run --rm --network none quantcal:submission
```

To keep the output, run a named container, copy its results, then remove it.

```bash
docker run --name quantcal-report --network none quantcal:submission
docker cp quantcal-report:/results ./docker-results
docker rm quantcal-report
```

## Example CLI workflow

**Ridge is the recommended operational point estimator** for the tested validation protocol. Set it explicitly when training. The artifact records the choice, and prediction uses that choice.

```bash
python -m src.cli generate --seed 42 --size 6000 --output data/market.csv --truth-output data/truth.csv
python -m src.cli train --input data/market.csv --target observed_clean_price --target-type clean_price --point-estimator ridge --coverage 0.80 0.90 0.95 --model artifacts/demo-ridge.joblib
python -m src.cli predict --input data/market.csv --model artifacts/demo-ridge.joblib --output results/demo-ridge.csv
```

This example scores the generated snapshot to demonstrate the output format. Use independent issuers for performance evaluation. Choose `--point-estimator boosting` for a boosting artifact. Where available, pass an independent unlabeled CSV to `train --target-reference` to estimate density ratios. The same fitted quantile models and interval endpoints apply to either point estimator.

## Architecture

```mermaid
flowchart LR
    A[Bond terms, zero curves, market features and labels] --> B[Validate inputs and price cash flows]
    B --> C[Invert observed prices to z-spreads]
    C --> D[Split by issuer]
    D --> E[Fit point models and quantile tails]
    D --> F[Estimate target/source density ratio]
    E --> G[Calibrate standard, weighted and Mondrian CQR]
    F --> G
    G --> H[Map spread bounds to clean prices]
    H --> I[Predictions, diagnostics and evaluation]
```

## Financial mathematics

For decimal spread `s`, dirty price is `D(s) = Σ Cᵢ exp[−(rᵢ+s)tᵢ]` and clean price is `P(s) = D(s) − AI`, where `AI` is accrued interest. The pricer interpolates benchmark zero rates linearly and uses flat endpoint rates beyond the supplied tenors. Discount times use ACT/365F. The engine sums positive cash flows in log space and uses an adaptively bracketed Brent solver on log dirty prices to infer a spread.

With fixed positive future cash flows and curve, the derivative of price with respect to spread is strictly negative. Thus the inclusive spread interval `[a,b]` maps to the inclusive clean-price interval `[P(b),P(a)]` and preserves the coverage event in exact arithmetic. Floating-point rounding can collapse distinct prices at numerical extremes, which the tests and coverage diagnostics explicitly check.

## Statistical calibration

Training fits preprocessing on labeled source issuers and estimates lower and upper conditional quantiles using histogram boosting. Each coverage level has separate quantile fits. The implementation orders crossed quantiles, then uses the nonnegative score `eᵢ = max(qlo − yᵢ, yᵢ − qhi, 0)`. Flooring avoids empty intervals from negative calibration offsets.

| Method | Cutoff | Coverage assumptions |
|---|---|---|
| Standard CQR | `ceil((n + 1)(1 − α))` in the sorted calibration scores, with infinity if the requested rank exceeds the finite sample | Exchangeable calibration and target scores for marginal coverage |
| Weighted CQR | Target-specific weighted quantile of calibration scores and the target bond's mass at infinity | Known likelihood ratio, overlap and stable conditional outcomes under covariate shift |
| Mondrian CQR | Standard rank within fixed observed-liquidity buckets with boundaries at 1/3 and 2/3 | Exchangeability within each bucket, with infinite bounds at infeasible ranks |

The classifier learns target probability `p(x)` from observed liquidity. It converts the estimate to `w(x) = [p(x)/(1 − p(x))] · n_source/n_target` to correct the fitted class prior. Weighted cutoffs compare the calibration masses with the extra target mass at positive infinity. Ratio estimation makes calibration approximate. ESS, `(Σw)²/Σw²`, measures weight concentration. It does not establish stability of the conditional outcome distribution.

Primary references: Romano, Patterson and Candès, [Conformalized Quantile Regression](https://proceedings.neurips.cc/paper_files/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html). Tibshirani, Barber, Candès and Ramdas, [Conformal Prediction Under Covariate Shift](https://proceedings.neurips.cc/paper_files/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html).

## Model-selection evidence

The Phase 4 study used issuer-disjoint training, validation, calibration and evaluation roles. Development seeds 200–209 selected Ridge using validation spread MAE before evaluation seeds 300–319 were opened. Validation MAE was 24.749 bp for Ridge versus 25.233 bp for boosting.

| Fresh evaluation scenario | Ridge spread MAE | Boosting spread MAE | Seed-paired boosting minus Ridge, 95% CI |
|---|---:|---:|---:|
| Original generator | 28.44 bp | 29.68 bp | +0.91 to +1.57 bp |
| Nonlinear variant | 29.54 bp | 30.40 bp | +0.44 to +1.26 bp |

![Phase 4 point-model errors across the original and nonlinear generators](docs/figures/phase4-point-errors.png)

The recommendation concerns the point estimator. Quantile boosting remains useful for estimating varying uncertainty. A point forecast can lie outside its independently calibrated interval. Operational outputs flag those cases without modifying endpoints.

## Main experimental findings

Phase 3 evaluated 14,490 target bonds across 20 populations, with 130,410 interval forecasts and zero spread-to-price coverage-event disagreements.

| Calibration method | Mean coverage at 90% | Low-liquidity coverage | Mean width | Mean interval score |
|---|---:|---:|---:|---:|
| Standard | 88.45% | 86.56% | 8.743 | 11.432 |
| Weighted | 89.59% | 87.66% | 9.049 | 11.429 |
| Mondrian | 89.67% | 89.42% | 9.133 | 11.425 |

Weighted and Mondrian gained 1.14 and 1.22 percentage points in seed-paired coverage over standard and produced wider intervals. Overall interval-score differences were inconclusive. The plot shows across-seed SD. Separate Student t intervals quantify uncertainty in mean seed performance or paired differences. Within-seed coverage tables use Wilson intervals.

![Phase 3 calibration curves with across-seed standard deviation](docs/figures/phase3-calibration.png)

## Stress-test findings

The Phase 5 control and hidden-selection arms hold terms, hidden outcomes, issuer partitions and selection uniforms fixed. Both add `55U` bp to spreads for independent latent risk `U ∼ Uniform(−1, 1)`. At observed liquidity `L`, observable selection has label probability `p₀ = 0.08 + 0.84L`. Hidden selection has probability `expit(logit(p₀) − 2U)`. Only evaluation truth contains `U`. The regime arm keeps the exact control forecasts and adds `80(1−L)` bp to target outcomes. The mean realized shift was 45.82 bp.

| Phase 5 scenario | Weighted coverage at 90% | Weighted low-liquidity coverage | Mean weighted ESS |
|---|---:|---:|---:|
| Observable selection | 90.08% | 88.73% | 436.58 |
| Hidden selection | 82.80% | 78.37% | 520.96 |
| Regime shift | 73.90% | 63.10% | 436.58 |

Hidden selection still reduced weighted coverage by 6.16 percentage points when both arms were scored only on shared unlabeled IDs. All 393,840 interval forecasts agreed between spread and price coverage events. Under hidden selection ESS increased and overlap stayed clear while empirical coverage deteriorated. Under regime stress the model inputs, weights and intervals were identical to control, so the diagnostics could not signal the change in outcomes.

![Phase 5 weighted calibration can deteriorate with healthy observed-feature ESS](docs/figures/phase5-ess-and-coverage.png)

## Reproducibility and performance

The Phase 6 clean clone was tested at `cca2a02bb3723ea0d81db4bf232a8b9ac0baaa99`. The three native seed-42 prediction files matched the verified historical output byte for byte. Native measurements used Windows 11, Ryzen 7 7435HS, Python 3.12.10, pinned packages and one numerical thread per library. The historical workload uses 6,000 generated bonds and 719 held-out target bonds.

| Measurement | Verified result |
|---|---:|
| Native process wall time, median and range | 16.95 s, 16.81–18.31 s |
| Native application time, median | 13.05 s |
| Prepared-batch throughput, median | 1,686 bonds/s |
| Complete single-bond prediction P50 | 26.66 ms |
| Estimator-only P50, Ridge / boosting | 0.176 ms / 1.558 ms |
| Cold Docker workflow, including builder bootstrap and offline execution | 112.86 s |

Full single-bond prediction includes model inference, conformal calibration and pricing on prepared data. Estimator-only measurements exclude those additional stages. The cold container used `--network none` and no host mounts during execution. Initial Docker builds need registry and package-index access. [Phase 6 verification and environment](PHASE6_VERIFICATION.md).

The earlier scale benchmark processed 60,000 rows in 45.52 s. Generation and cash-flow preparation took 33.05 s. Schedule reuse, compiled cash-flow pricing and chunked serialization are reasonable ways to address scaling costs.

## Tests

```bash
python -m pytest -ra
```

The verified suite has 77 cases covering pricing and inversion, interval rank and infinity handling, issuer splits and hidden-label isolation, external CSV validation, CLI estimator metadata and reproducible research reporting. `make test` runs the suite where GNU Make is available. Operational checks also exercised independent target references, unseen categories and schedules, and unbounded intervals in CSV and JSON.

## External input schema

Each CSV uses unique column headers and the same number of fields on every row. Use plain numbers in the documented units. A blank target cell marks an unlabeled observation, and it retains its delimiter. The target column is required for training and optional for prediction. Required observable fields have no defaults. Additional columns do not enter model features.

| Required columns | Format |
|---|---|
| `bond_id, issuer_id` | Nonempty text. Bond IDs are unique within a snapshot. |
| `rating, sector` | Nonempty text categories. Unseen categories use the encoder's unknown-category behavior. |
| `issue_date, settlement_date, maturity_date` | ISO dates, such as `2026-12-01`. |
| `coupon_rate, coupon_frequency, face_value, day_count` | Annual coupon as a decimal in [0, 1], payments/year in {1, 2, 4, 12}, positive face amount, and `ACT/365F` or `30E/360`. |
| `issue_size, trades_30d, days_since_trade, bid_ask_bps` | Positive issue size, nonnegative integer counts and elapsed days, nonnegative bid-ask spread in basis points. |
| `market_volatility, liquidity_score` | Nonnegative decimal volatility and liquidity score in [0, 1], with higher values more liquid. |
| `zero_3m, zero_1y, zero_2y, zero_5y, zero_10y, zero_30y` | Continuously compounded decimal zero rates at 0.25, 1, 2, 5, 10 and 30 years. |

Example labeled clean-price record:

```csv
bond_id,issuer_id,rating,sector,issue_date,settlement_date,maturity_date,coupon_rate,coupon_frequency,face_value,day_count,issue_size,trades_30d,days_since_trade,bid_ask_bps,market_volatility,liquidity_score,zero_3m,zero_1y,zero_2y,zero_5y,zero_10y,zero_30y,observed_clean_price
B001,I001,BBB,industrial,2022-12-31,2026-12-01,2032-12-31,0.07,2,100,30E/360,250000000,2,12,65,0.19,0.32,0.036,0.039,0.041,0.044,0.046,0.048,98.40
```

Declare `--target-type clean_price`, `dirty_price` or `z_spread_bps`. Prices use the same currency and amount scale as the supplied face value. Provide at least 20 labeled training rows and one labeled calibration row after the issuer split. Larger calibration sets are needed for informative intervals at high coverage. An optional `--target-reference` must supply independent unlabeled issuers and bond IDs from the source settlement date or earlier. Otherwise, the training partition's unlabeled rows are used. Reload only trusted joblib artifacts using the pinned versions.

| Diagnostic | Interpretation |
|---|---|
| `ok` | Applicable checks found no issue. Standard and Mondrian do not run the weighted overlap screen. |
| `low_overlap` | Weighted ESS is below 20 or the estimated target/source ratio exceeds 10. |
| `unbounded` / `unbounded_low_overlap` | The conformal spread interval has an infinite endpoint. The second status also has a weighted overlap flag. |
| `no_target_reference` | Weighted calibration lacks a target reference and returns an unbounded interval. |
| `price_overflow` / `price_resolution_limited` | A finite spread interval overflows in price units, collapses, or reaches the representable clean-price floor. |

CSV represents infinities as `-inf` or `inf`, and JSON represents them as `null`. Inspect `uninformative_interval`, `insufficient_overlap` and `point_outside_interval` alongside the status. A clean price can approach negative accrued interest when its dirty price approaches zero.

## Supported instruments

Regular fixed-rate bullet and zero-coupon bonds use unadjusted contractual dates and maturity-anchored schedules. Month-end maturities roll at month end. Accrued interest prorates the regular coupon by elapsed day count over the coupon interval and resets on coupon dates. European 30E/360 caps each day at 30 and leaves February 28 and 29 unchanged. Settlement satisfies issue ≤ settlement < maturity. Irregular stubs, business-day adjustment, ex-coupon periods, floaters, amortization, options and default recovery are outside the current scope.

## Limitations

Predictions target the supplied label process. The controlled generator equates synthetic transaction labels with fair value, while observed market trades can be noisy or execution-dependent. The evidence does not validate real-market fair values. Repeated or correlated bonds within issuers need a separate dependence analysis. Hidden-variable selection and changing market regimes can break calibration assumptions, even inside a Mondrian bucket. These are prediction intervals for bond outcomes rather than confidence intervals for the conditional mean. An `ok` status does not establish valid coverage.

## Research reproduction

```bash
python -m src.multiseed --output results/phase3-multiseed
python -m src.point_study --output results/phase4-point-estimation
python -m src.stress_study --output results/phase5-stress-testing
```

Phase 3 uses seeds 100–119. Phase 4 develops on 200–209 and evaluates on 300–319. Phase 5 uses 400–419. The opt-in nonlinear generator is also available with `python -m src.cli generate --scenario nonlinear --output data/nonlinear.csv`. Each study writes its own configuration or summary, per-seed and paired results, and plots under its output directory. The PNGs shown here are byte-identical copies of verified study figures. [Development results and provenance](DEVELOPMENT_LOG.md).

[Technical defense guide](DEFENSE.md) · [AI assistance audit](AI_AUDIT.md) · [Submission report](SUBMISSION.md) · [Engineering verification](PHASE6_VERIFICATION.md)
