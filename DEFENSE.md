# QuantCal technical defense

## Two-minute explanation

QuantCal tackles Yubi Problem 2. When bonds trade infrequently, observed prices tend to come from more liquid instruments. A model trained on those labels can give misleading intervals for the less liquid bonds it will score. QuantCal turns observed clean or dirty prices into z-spreads and learns on that common scale. Pricing each forecast using contractual cash flows and its benchmark zero curve preserves the bond's financial structure.

The app fits Ridge and histogram boosting for point estimates and separate histogram quantile models for uncertainty. Issuer-disjoint development validation selected Ridge for operational use. The historical benchmark keeps its boosting forecast so its results remain comparable. Standard conformal calibration uses a held-out score rank. Mondrian calibrates by liquidity bucket. Weighted calibration estimates target-to-source density ratios and includes the test bond's mass at infinity. It can return an unbounded interval when the finite scores carry too little mass.

The evidence distinguishes accuracy from robustness. At 90% nominal, the 20-seed Phase 3 study measured 88.45%, 89.59% and 89.67% coverage for standard, weighted and Mondrian. The paired interval-score comparisons were inconclusive. In Phase 5, weighted coverage deteriorated under hidden selection even as ESS increased. Under a regime shift, coverage deteriorated with the same intervals and overlap diagnostics. QuantCal reports these limits alongside reproducible forecasts and diagnostic flags. The default offline sample workflow took 112.86 s including a cold Docker build and builder bootstrap.

## Derive the pricing and interval transformation

For cash flow `Cᵢ > 0` payable `tᵢ > 0` years after settlement, continuously compounded discounting at zero rate `rᵢ` and common z-spread `s` gives `D(s) = Σ Cᵢ exp[−(rᵢ+s)tᵢ]`. Subtract accrued interest to get clean price `P(s) = D(s) − AI`. `cash_flows` builds the schedule and boundary accruals. `Pricer.from_bond` precomputes curve-adjusted log flows. The input and output spread is in basis points, while discounting uses decimal spread. [Pricing implementation](src/bond_pricing.py)

The derivative is `dP/ds = −Σ tᵢ Cᵢ exp[−(rᵢ+s)tᵢ] < 0`. Hence `a ≤ s ≤ b` is equivalent to `P(b) ≤ P(s) ≤ P(a)` when terms and curve stay fixed. By the same derivative, equal spread bands can produce different price widths across bonds. `Pricer.clean_interval` reverses the endpoints. Floating-point saturation can collapse distinct price values, which motivates individual coverage-event checks and explicit numeric statuses. [Price mapper](src/bond_pricing.py) · [Coverage evaluation](src/evaluation.py)

For inversion, recover dirty price if the observed label is clean, bracket the root and solve `log D(s) − log D_observed = 0` with Brent's method. `Pricer._log_dirty` uses log-sum-exp to avoid intermediate overflow or loss from summing tiny discounted legs. When maturity principal and coupon would overflow if added before discounting, `cash_flows` keeps two separate legs at maturity. [Pricing implementation](src/bond_pricing.py) · [Pricing tests](tests/test_pricing.py)

## Explain the conformal cutoff

1. Fit the lower and upper quantile estimators on training issuers. Order crossed outputs. On separate calibration issuers, compute `eᵢ = max(qlo − yᵢ, yᵢ − qhi, 0)`. Flooring at zero avoids empty intervals caused by negative offsets.
2. For `n` calibration scores, standard split CQR takes the `ceil((n + 1)(1 − α))`-th score, with an extra score at positive infinity. Add and subtract the cutoff from the upper and lower fitted bounds.
3. Mondrian partitions by observed liquidity and repeats the standard calculation inside each bucket. The bucket needs its own exchangeability assumption and sufficient finite calibration mass. Sparse buckets can yield infinity.
4. Weighted CQR assigns weight `wᵢ` to each calibration score. For a test point of weight `w*`, find the first finite score whose cumulative calibration mass reaches `(1 − α)(Σwᵢ + w*)`. If none reaches it, the positive-infinity atom is selected. Equal positive weights, including that of the test point, recover standard split CQR.

`cqr_scores`, `split_radius` and `WeightedScores.radius` implement these steps. The weighted class stores binary-float masses as integer units under a common denominator so a small positive mass is not rounded away at a cutoff. [Calibration implementation](src/conformal.py) · [Rank and weight tests](tests/test_conformal.py)

## Explain the density ratio and diagnostics

If `p(x)` is the domain classifier's fitted probability of a target row, `p(x)/(1 − p(x))` includes the fit sample's target/source prior odds. Multiply by `n_source/n_target` to estimate `f_target(x)/f_source(x)`. QuantCal fits a cubic logistic model of observed liquidity. The extra test weight participates in the cutoff. ESS, `(Σw)²/Σw²`, describes calibration weight concentration. The existing screen flags weighted ESS below 20 or an estimated ratio above 10. It does not verify conditional outcome stability. [Density-ratio implementation](src/covariate_shift.py) · [Interval assembly](src/pipeline.py)

- **Covariate shift** changes the feature distribution while `P(Y | X)` remains stable. In this setting, the known ratio and suitable overlap and weighted exchangeability support marginal target coverage. Estimated ratios yield approximate calibration.
- **Hidden selection** uses unobserved outcome-related risk to help decide whether a price is recorded. Observable features cannot generally rebalance the different latent-risk mixtures at fixed features. In Phase 5, weighted 90% coverage fell from 90.08% to 82.80% while ESS increased from 436.58 to 520.96 and the overlap screen stayed clear.
- **Concept shift** changes `P(Y | X)` at fixed features. Scoring the same control intervals against a spread increase of `80(1 − L)` bp lowered weighted coverage to 73.90%. The realized shock depends on observed liquidity `L`. An observed-feature diagnostic cannot detect this outcome change from identical inputs.
- **Mondrian qualification** applies within each liquidity bucket only under exchangeability there. Bucket membership alone does not eliminate hidden selection or a shift in the within-bucket distribution.

[Matched stress implementation](src/stress_study.py) · [Measured study results](DEVELOPMENT_LOG.md)

## Questions to rehearse

**Why predict z-spread instead of price?** The learned target shares a credit-pricing scale across instruments. Contract terms and the as-of curve enter transparently at pricing time. Direct price fitting would need to learn much of that mechanical variation. The cost is the need for correct schedules, curves and spread inversion. [Pricing implementation](src/bond_pricing.py)

**Why choose Ridge when boosting can capture interactions?** Independent issuer-disjoint development validation selected Ridge before final evaluation. On fresh cohorts, spread MAE was 28.44 versus 29.68 bp on the original process and 29.54 versus 30.40 bp on the nonlinear variant. Those fixed synthetic comparisons support the operational recommendation, while boosting did better by mean spread MAE on the high-liquidity nonlinear slice. The quantile models solve a different tail-estimation problem. [Validation and evaluation](src/point_study.py) · [Estimator configuration](src/models.py)

**What happens if the point estimate falls outside the interval?** The operational output sets `point_outside_interval` and preserves both endpoints. The point predictor and calibrated quantile tails are separate. Forcing inclusion would change the interval score and coverage-width trade-off. [Prediction and diagnostics](src/pipeline.py)

**Could an input CSV accidentally expose the true answer?** `prepare` takes only declared observable fields and the explicitly selected training label. `encoder` lists allowed feature columns. Generated truth is separate, and issuer groups are disjoint across selection, calibration and evaluation. The external target reference contributes covariates, and tests inject forbidden hidden fields to verify exclusion. [CSV and partitions](src/data_loader.py) · [Model preprocessing](src/models.py) · [Leakage tests](tests/test_pipeline.py)

**How would you demonstrate correctness or diagnose an infinite interval?** Start with coupon-boundary and inversion cases, then test event equality per bond under the monotone map. For an infinite bound check infeasible rank, bucket size or weighted test mass. Use price-range status to identify numeric saturation when the spread bounds are finite. The tested suite has 77 passing cases and seed-42 prediction hashes matched across native repetitions. [Edge-case tests](tests/test_conformal.py) · [Engineering verification](PHASE6_VERIFICATION.md)

**What dominates runtime at 10× and where would you optimize?** The 60,000-row study took 45.52 s, with 33.05 s in generation and cash-flow preparation. Reuse regular schedules, compile or vectorize discount calculations, and chunk serialized outputs. Weighted score preprocessing is once per level, followed by a cutoff search for each target. The final default native wall median was 16.95 s, with prepared single-bond P50 of 26.66 ms. Point-model-only timings exclude the cost of the calibrated intervals. [Benchmark](src/evaluation.py) · [Engineering verification](PHASE6_VERIFICATION.md)

**What would you need to ship this on market data?** Audited as-of curves and conventions, historical grouped backtests across issuers and regimes, and a target definition that accounts for trade noise. Monitor overlap, errors, interval scores and label selection. Source–target feature overlap alone gives no guarantee of coverage. Synthetic fair values isolate the experiment; actual trades do not normally identify latent fair value.

[Reviewer quick start](README.md) · [AI assistance and corrections](AI_AUDIT.md)
