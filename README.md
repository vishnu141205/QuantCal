# QuantCal

QuantCal estimates a fixed-rate bond’s fair-value z-spread, prices its contractual cash flows and produces prediction intervals. The Yubi Engineering Campus Challenge problem is **Illiquid Asset Valuation & Uncertainty Calibration**. Observed trades skew toward liquid bonds. QuantCal measures that shift and compares three calibration methods on the same unseen issuers.

## Run

Use Python 3.12. Install pinned wheels once.

```bash
python -m pip install --only-binary=:all: -r requirements-dev.lock
make run
make test
```

On Windows, or wherever GNU Make is unavailable, use these equivalent commands.

```powershell
python -m src.cli benchmark
python -m pytest -q
```

The historical sample benchmark uses boosting for the point forecasts and reports point error for both boosting and Ridge. It writes `results/metrics.json`, predictions in CSV and JSON, and five PNG reports. Application execution works offline. The Docker build needs registry and package-index access. Build and run the container with Docker:

```bash
docker build -t quantcal:submission . && docker run --rm --network none quantcal:submission
```

To retain Docker artifacts, run a named container and copy its results before removing it.

```bash
docker run --name quantcal-report --network none quantcal:submission
docker cp quantcal-report:/results ./docker-results
docker rm quantcal-report
```

## Architecture

```mermaid
flowchart LR
    A[Market CSV or generator] --> B[Schema validation and cash-flow pricing]
    B --> C[Observed price to spread]
    B --> D[Observable features]
    C --> E[Issuer-disjoint train and calibration splits]
    D --> E
    E --> F[Ridge, boosting and quantile models]
    E --> G[Source vs target density ratio]
    F --> H[Standard, weighted and Mondrian CQR]
    G --> H
    H --> I[Spread and clean-price intervals with reliability status]
    I --> J[Held-out metrics, predictions and plots]
```

## Financial model

For decimal spread `s`, dirty price is `sum(CF × exp(−(zero_rate + s) × years))`. Clean price subtracts accrued interest. The CSV uses decimal coupon and zero rates, spread basis points, and prices in the same currency and scale as the face value. To convert to price per 100, normalize both the face and the labels. For price targets, adaptive bracketing and Brent’s method recover the spread using log dirty-price residuals. Discounting sums positive cash flows in log space before converting the aggregate to price.

Regular fixed-rate bullet and zero-coupon bonds use unadjusted contractual dates, a maturity-anchored schedule, and end-of-month rolls when maturity is at month end. Issue must align with that schedule. Coupons are fixed at annual coupon × face / frequency. The buyer receives cash flows strictly after settlement. Accrued interest prorates the regular coupon by elapsed day count over the coupon period and resets on coupon dates. `30E/360` caps each day at 30 and leaves February 28 and 29 unchanged. Discounting always uses ACT/365F to align cash-flow times with curve tenors. The curve interpolates continuously compounded zero rates linearly and holds endpoint rates flat beyond the supplied tenors.

Supported settlement satisfies issue ≤ settlement < maturity. The scope excludes irregular stubs, adjusted payment calendars, ex-coupon periods, floaters, amortization, options and default recovery. Each row supplies a curve as of settlement. The model treats the curve and cash-flow terms as fixed inputs.

The spread derivative is negative for positive future flows. Therefore, `[s_low, s_high]` maps to the inclusive bounds `[P(s_high), P(s_low)]` with the same coverage event in exact arithmetic. Distinct spreads, including a spread one binary64 step outside a boundary, can round to the same price. The benchmark records individual coverage-event disagreements using the reported endpoints with no tolerance or adjustment. The derivative weights discounted cash flows by their time to payment. Long-duration bonds are typically more price-sensitive for the same spread width.

## External data and CLI

```bash
python -m src.cli generate --seed 42 --size 6000 --output data/market.csv --truth-output data/truth.csv
python -m src.cli train --input data/market.csv --target observed_clean_price --target-type clean_price --point-estimator ridge --coverage 0.80 0.90 0.95 --model artifacts/demo-ridge.joblib
python -m src.cli predict --input data/market.csv --model artifacts/demo-ridge.joblib --output results/demo-ridge.csv
```

This runnable example uses Ridge and scores the supplied snapshot to demonstrate the output format. For operational inference, supply a prediction CSV with the observable fields below. Use a fresh issuer-disjoint snapshot for performance evaluation. Select `--point-estimator boosting` to train the historical boosting center. Prediction uses the estimator stored in the artifact. Model artifacts use joblib and must come from a trusted source with the same dependency versions.

Choose `--target-type z_spread_bps`, `clean_price`, or `dirty_price` to declare the label units. Use a blank target cell for an unlabeled row and keep its delimiter. Submit one unique header per column and the same field count on each row. Use plain numbers without percent or basis-point suffixes. The CLI uses your declared units because a numeric value alone can be valid in more than one unit system. The label column is required for training and optional for prediction. Additional columns, including truth and risk metadata, are ignored as model inputs. All observable columns below are required and have no defaults. The generator can write evaluation-only truth to a separate CSV.

| Required CSV columns | Format |
|---|---|
| `bond_id, issuer_id` | Nonempty identifiers. Bond IDs must be unique within a snapshot. |
| `rating, sector` | Nonempty categories. Unseen categories use the encoder’s unknown-category behavior. |
| `issue_date, settlement_date, maturity_date` | ISO dates, such as `2026-12-01`. |
| `coupon_rate, coupon_frequency, face_value, day_count` | Coupon decimal in [0, 1], payments/year in {1, 2, 4, 12}, positive face, `ACT/365F` or `30E/360`. |
| `issue_size, trades_30d, days_since_trade, bid_ask_bps` | Positive issue size, nonnegative integer trade counts and days, nonnegative basis point bid-ask spread. |
| `market_volatility, liquidity_score` | Nonnegative volatility in decimal units and liquidity in [0, 1], increasing with liquidity. |
| `zero_3m, zero_1y, zero_2y, zero_5y, zero_10y, zero_30y` | Continuously compounded decimal zero rates at 0.25, 1, 2, 5, 10 and 30 years. |

One input row with a labeled clean price:

```csv
bond_id,issuer_id,rating,sector,issue_date,settlement_date,maturity_date,coupon_rate,coupon_frequency,face_value,day_count,issue_size,trades_30d,days_since_trade,bid_ask_bps,market_volatility,liquidity_score,zero_3m,zero_1y,zero_2y,zero_5y,zero_10y,zero_30y,observed_clean_price
B001,I001,BBB,industrial,2022-12-31,2026-12-01,2032-12-31,0.07,2,100,30E/360,250000000,2,12,65,0.19,0.32,0.036,0.039,0.041,0.044,0.046,0.048,98.40
```

Train on at least 20 labeled rows in the training partition and one in calibration, with considerably more rows for usable coverage at high confidence levels. Use `--target-reference` with independent unlabeled target issuers and bond IDs collected on or before the source settlement date. Otherwise, the training partition’s unlabeled rows supply this reference. With no reference, weighted output is unbounded and flagged `no_target_reference`. Prediction does not read target columns. Retrain artifacts from the frozen submission to use the audited calibration arithmetic.

Outputs contain one row per bond, calibration method and coverage level. The standard and Mondrian ESS fields report sample counts. The weighted method reports the effective count after reweighting, flags ESS below 20 or estimated ratios above 10, and keeps the original weights. An unbounded interval has infinite spread endpoints, clean-price lower limit equal to negative accrued interest, and infinite upper price. CSV writes infinities as `-inf` or `inf`, while JSON uses `null`. Inspect `uninformative_interval`, `insufficient_overlap` and `reliability_status`. The weight can be missing when no target reference was fitted.

| `reliability_status` | Meaning |
|---|---|
| `ok` | The applicable checks did not flag the result. Standard and Mondrian do not run the weighted overlap screen. |
| `low_overlap` | The weighted ESS or estimated density ratio triggered its screening threshold. |
| `unbounded` | The conformal spread interval has an infinite endpoint. |
| `unbounded_low_overlap` | The spread interval is unbounded and the weighted overlap screen flagged it. |
| `no_target_reference` | Weighted calibration lacked an unlabeled target reference and returned an unbounded interval. |
| `price_overflow` | A finite spread interval produced a price endpoint or width outside the numeric range. |
| `price_resolution_limited` | A finite spread interval collapsed in price space or an endpoint rounded to the clean-price floor. |

ESS measures weight concentration. An overlap screen with no flags provides no evidence that conditional outcomes are stable. Estimated density ratios give approximate calibration, and hidden selection or regime changes can cause undercoverage. These are prediction intervals for future bond outcomes rather than confidence intervals for the estimated mean. The `point_outside_interval` flag leaves the calibrated endpoints in place.

## Statistical calibration

QuantCal fits Ridge and boosting point models and two quantile regressors per requested level. Fixed preprocessing fits on labeled training rows. It resolves crossing with the pointwise minimum and maximum. Scores are `max(q_low − y, y − q_high, 0)`. Flooring at zero gives conservative expansions and avoids empty intervals. Calibration uses the displayed decimal coverage level and exact comparisons against the finite sample ranks or supplied weight masses.

The benchmark uses fixed model settings with early stopping disabled. For future model selection, `split_issuers(..., benchmark=True, validation=True)` reserves validation issuers from the original training allocation and returns train, validation, calibration and final test partitions. Choose model settings using training and validation only, before opening calibration or final test outcomes.

- **Standard CQR.** Use the order statistic at `ceil((n+1) × coverage)`. If the rank is larger than the calibration sample, the radius is infinite. Marginal finite-sample coverage requires exchangeability between calibration and the future observation. [Romano, Patterson and Candès](https://proceedings.neurips.cc/paper_files/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html).
- **Weighted CQR.** A cubic logistic classifier models domain membership using observed liquidity. Its odds are corrected by the actual source-to-target training count ratio. Sorted calibration scores have masses proportional to their density ratios, with the test bond’s own mass at positive infinity. ESS is `sum(w)^2 / sum(w^2)`. The theoretical result requires the true ratio, common conditional outcomes and overlap. The estimated ratio gives approximate calibration. This implementation assumes liquidity captures the selection mechanism, so selection driven by omitted variables or outcome-dependent missingness can invalidate it. [Tibshirani, Barber, Candès and Ramdas](https://proceedings.neurips.cc/paper_files/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html).
- **Mondrian CQR.** Fixed liquidity cutoffs at 1/3 and 2/3 define low, medium and high buckets. Apply the split quantile within each bucket. Sparse buckets yield infinite intervals at infeasible ranks. Bucket-level validity requires within-bucket exchangeability. Changing the liquidity mix within a bucket can break that assumption.

The controlled benchmark uses independent synthetic issuers and no transaction noise. Selection depends on observed liquidity alone, and the labeled clean prices equal the synthetic fair values. The target is the held-out set of unobserved-price bonds. For external observations, inference targets the supplied label process. No latent fair-value guarantee follows from calibration against noisy transactions.

Issuer-disjoint splits prevent cross-partition issuer reuse. Multiple bonds in a calibration issuer can still have correlated scores, so the row-level conformal guarantees require separate justification for such data. Estimated ratios and overlap flags are diagnostics. They cannot establish support or stable conditional outcomes, and upstream market features must be available as of the prediction date.

## Measured submission evaluation

The default study used 6,000 bonds and seed 42. It fit on 1,541 observed labels and 1,459 unlabeled target reference rows. It calibrated on 776 observed labels and evaluated 719 held-out target bonds. Source calibration mean liquidity was 0.606 versus 0.419 for the test target.

| Method | Coverage at 80% | Coverage at 90% | Coverage at 95% | Mean price width at 90% |
|---|---:|---:|---:|---:|
| Standard | 80.9% | 91.1% | 93.7% | 9.89 |
| Weighted | 82.8% | 91.5% | 94.2% | 10.10 |
| Mondrian | 83.3% | 92.4% | 95.3% | 10.70 |

Spread MAE/RMSE was 28.41/36.40 bp for Ridge and 30.02/38.70 bp for boosting. Clean-price MAE/RMSE was 1.86/2.55 and 1.98/2.76 respectively. Weighted ESS was about 468, and each method returned finite intervals across the default target set. At seed 77, standard and weighted both reached 88.6% at 90% nominal. Higher empirical coverage in a single run can come at the cost of wider intervals. Full outputs include per-bucket coverage, Wilson intervals, width, interval scores and the uninformative rate. Wilson intervals describe evaluation variability for independent synthetic issuers given the fitted procedure. Repeated issuers or correlated market observations would require grouped uncertainty estimates.

On Windows 11 with an AMD Ryzen 7 7435HS, Python 3.12.10 and one numerical thread, the benchmark took 8.82 s in the application and 12.15 s wall-clock after dependencies were installed. Training took 2.38 s and prepared-batch throughput was 2,908 bonds/s. For 50 single-bond calls measured after input preparation, p50/p95/p99 were 19.5/24.6/25.0 ms. At 60,000 rows, the benchmark took 45.52 s, of which generation and preparation took 33.05 s.

An isolated empty-cache Docker build downloaded the base and pinned wheels, built the image in 93.03 s and completed the build plus offline run in 109.24 s. The separate BuildKit bootstrap took 46.8 s. With the base already cached, the image built in 66.00 s with a fresh 47.4 s dependency-install and check step, and the offline container ran in 15.69 s. Download speeds affect first-time setup.

```bash
python -m src.cli benchmark --seed 77 --output results/seed77
python -m src.cli benchmark --size 60000 --output results/scale
python -m src.cli benchmark --regime-shift-bps 80 --output results/regime-stress
```

The regime stress shifts only held-out fair spreads by 80 bp × (1 − liquidity) and reprices them. Models and intervals are held fixed. At 90% nominal, stress coverage fell to 61.3% (standard), 62.6% (weighted) and 67.5% (Mondrian). Use separate output paths when comparing runs. See [technical defense notes](DEFENSE.md).

## Reproduce the Phase 3 study

```bash
python -m src.multiseed --output results/phase3-multiseed
```

The research command runs seeds 100–119 for the original controlled missingness scenario. It generates 6,000 bonds per seed and independently fits the preprocessing, Ridge and boosting models, density ratio, and three calibrators at the preset 80%, 90% and 95% levels. The issuer-split generator uses a separate deterministic seed namespace, so a population seed does not also supply a different population's partition stream. The default benchmark still uses its historical split and workload.

The command writes the aggregate, paired, liquidity and per-seed CSVs, a JSON summary and five PNGs. It also keeps each seed's benchmark reports and predictions under `seeds/`. Means give each population equal weight. Across-seed SD describes population-to-population variation. The two-sided 95% Student t intervals describe uncertainty in the mean or in a seed-paired difference. The individual benchmark reports retain Wilson intervals for the within-seed test populations. Paired intervals are unadjusted exploratory comparisons. Width and score summaries report the number of usable seeds if an unbounded interval makes an outcome nonfinite. Bucket calibration counts describe labeled support within each bucket. Effective counts describe the calibration actually used by the method.

## Reproduce the Phase 4 point-estimator study

```bash
python -m src.point_study --output results/phase4-point-estimation
python -m src.cli generate --scenario nonlinear --output data/nonlinear.csv
```

The original mean spread in bp is a sum of convex credit-rating and illiquidity terms, a log-maturity term, a sector offset, a volatility term and a credit-by-volatility interaction. In the original generator the credit-rating term is `17k^1.6`, the illiquidity term is `90(1−L)^1.7` and the credit-by-volatility interaction is `30vk`. The noise standard deviation varies by rating, liquidity and volatility. One-hot ratings and sectors let Ridge represent their discrete main effects, while histogram boosting can represent interactions through splits. Neither mechanism by itself explains a difference in held-out performance.

The opt-in nonlinear mean adds `80(k/4)^2 d + 75(1−L)^2 (v−0.06)/0.32 + beta_sector d`, where `k` is the rating index from 0 to 4, `L` is liquidity, `v` is observable volatility, and `d = t/(t+5)` for remaining maturity `t` in years. Sector coefficients are −7, 14, −10 and 20 bp for financials, industrial, utility and technology. These bounded additions model a larger term premium for weaker credits and a higher illiquidity premium in volatile markets. Both scenarios use the same observable inputs, noise draws and trade-selection draws within a seed. The label probability remains `0.08 + 0.84L`.

Development seeds 200–209 use issuer-disjoint training, model-selection validation, conformal calibration and final test roles in a 37.5/12.5/25/25 split. The study locks one estimator using observed validation spread MAE averaged equally across development seeds and scenarios. The half-training comparison is a fixed sensitivity check. Evaluation seeds 300–319 open only their training and calibration labels before inference, then join latent values for the unlabeled test cohort. The existing quantile and conformal intervals retain their original semantics. The study reports when the selected point lies outside them. Point-model latency includes prediction and cash-flow pricing on already prepared inputs. The original single-seed benchmark retains its historical point estimator and split.

## Reproduce the Phase 5 stress study

```bash
python -m src.stress_study --output results/phase5-stress-testing
python -m src.cli train --input data/market.csv --target observed_clean_price --target-type clean_price --point-estimator ridge
```

Operational training accepts `--point-estimator ridge` or `--point-estimator boosting` and records the choice in the model artifact. Operational predictions include `point_estimator` and `point_outside_interval`. The flag uses inclusive spread bounds. The quantile fits and interval endpoints are independent of the selected point estimator. Version-3 artifacts from before this option use their historical boosting estimator. The historical benchmark and Phase 3 retain their existing outputs.

The study uses seeds 400–419 and 6,000 bonds per seed. The two selection arms share covariates, issuers, outcomes, the partition and a draw from Uniform(0, 1) used to decide label availability. Independent latent credit risk `U ∼ Uniform(−1, 1)` adds `55U` bp to each original spread. With observed liquidity `L`, the observable arm uses label probability `p₀ = 0.08 + 0.84L`. The hidden arm uses `p₁ = expit(logit(p₀) − 2U)`, making high latent risk reduce trading odds at fixed liquidity. Only evaluation truth contains `U`. The naturally unlabeled populations can differ, so the paired analysis also evaluates on bonds unlabeled in both arms.

The regime scenario scores the exact control target forecasts against spreads increased by `80(1−L)` bp. Benchmark curves, covariates, fitted models, calibration scores and intervals stay fixed. The realized shift varies by bond. Both stress comparisons report seed-paired uncertainty, and the per-seed reports retain the within-population Wilson intervals.

Under covariate shift the feature distribution changes while `P(Y|X)` stays stable. With overlap, the known density ratio and the appropriate weighted exchangeability assumptions, weighted conformal can recover marginal coverage on the new feature distribution. Hidden selection changes the latent-risk mix within observed covariate values because selection depends on outcome-related missing information. Weighting observable features alone cannot generally repair that change in `P(Y|X)`. Concept shift changes `P(Y|X)` even at fixed target features. The observed-feature weight and overlap checks provide no general way to identify either violation. Mondrian still requires exchangeability within each bucket for its group-level coverage claim.
