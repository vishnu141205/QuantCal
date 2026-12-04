# AI assistance audit

## December 3, 2026

OpenAI Codex (GPT-6 as identified by the development agent) assisted with implementation, tests, benchmark automation and documentation. Work covered cash-flow and pricing conventions, CSV validation, deterministic synthetic data, issuer-separated model fitting, weighted and bucketed calibration, Docker and result write-ups.

### Incorrect February accrual fixture

Codex initially asserted 1.50 accrued on November 30 for a 3.00 semiannual coupon between August 31 and February 28. The pricing test returned 1.5168539325842696. The fixture had assumed an even 180-day period. Under the specified European 30E/360 rule, the start becomes August 30 while February 28 stays day 28. The coupon period is 178 days and the elapsed count is 90 days. The fixture now verifies `3 × 90 / 178` and separately checks that dirty minus clean price equals accrued. The corrected financial suite passed.

### Intermediate overflow in the first pricer

The first implementation multiplied a discounted cash flow by a separate spread exponential. For face `1e-250` and a one-year spread exponent of 800, the exponential overflows even though the final price fits in a float. The revised implementation combines cash-flow magnitude and discount exponents in log space before exponentiation. A regression test verifies the finite price and the spread inversion at that scale.

## Independent code audit, December 3, 2026

OpenAI Codex reviewed the source, tests, CLI and pinned environment at submission commit `7382110234471ec92b3cda6d8c044f5e62be1fc6`. The original suite passed 30 tests. Edge-case regressions exposed the following defects.

| Finding | Observed failure and correction |
|---|---|
| Weighted rank advanced too late | With calibration scores 1 and 2, weights 1 and 2⁻⁵⁴, test weight 1 and nominal level 0.5, the frozen code returned 1 instead of 2. With one calibration weight of 1 and a test weight one float above 1, it returned a finite radius instead of infinity. Calibration masses now use exact integer units and the search compares the nominal cutoff exactly. A rational reference implementation checks ties, zero weights, extreme scales and the infinity atom. |
| Split ranks and CLI miscoverage rounded at boundaries | At level 0.14 with 99 calibration scores, floating-point multiplication advanced the rank from 14 to 15. At level 0.8333333333333334 with five scores, floating-point multiplication concealed the requirement for the sixth, infinite atom. Standard and Mondrian now compute the rank from the decimal level. The CLI complements decimal alpha before conversion. The frozen CLI mapped an alpha of 0.99999999999999999 to zero coverage instead of 1e-17. |
| Price inversion depended on rounded subnormal prices | The frozen pricer inverted a positive price of one minimum subnormal for a one-year zero-coupon bond to roughly 7,495,636 bp. The analytic root is about 7,490,452 bp. It also exponentiated each cash flow separately, allowing every term to underflow even when their sum was representable. Pricing now uses a log-sum-exp aggregate and a log-price residual for Brent inversion. An independent off-coupon fixture also checks cash flows, accrued interest and nonflat curve interpolation. |
| External density fitting admitted overlap and look-ahead | Regression runs against the frozen code admitted a source bond with a changed issuer identifier and admitted a target-reference row dated after the source snapshot. Fitting now checks issuer and bond IDs, requires one shared training/calibration snapshot and rejects target-reference rows dated after it. The synthetic benchmark already kept truth separate and held out its test issuers. |
| CSV round trips and date identity depended on parsing details | The default CSV parser changed the binary value of the decimal liquidity fixture. A compact ISO date and the equivalent dashed date also triggered the multi-snapshot error. CSV numeric values now use round-trip parsing, spread labels still retain precision when the column has blank rows, and dates are canonicalized before snapshot checks. |
| Generic installation and existing model artifacts could bypass audited behavior | `requirements.txt` pinned direct packages only. It now delegates to the transitive runtime lock. Serialized calibration radii and cumulative weights from the frozen build cannot be repaired reliably from the artifact, so the audited reader requests retraining. The original joblib artifact was rejected with that message. |

The reviewer initially chose two log cash flows of −746 for the aggregate underflow regression. Their exact sum also rounds to zero in binary64. The corrected test uses −745.5 and explicitly verifies that each term rounds to zero while their aggregate rounds to one minimum subnormal.

Compared the weighted algorithm with the known-ratio result and reconciled the published guarantees with the implementation. The infinity atom was already present, and prior-odds correction was applied. Fitted density ratios still provide approximate calibration. Issuer-disjoint partitioning prevents reuse across roles, while correlated bonds within a calibration issuer still require a separate cluster-aware coverage argument. The benchmark has one bond per issuer. [Weighted conformal reference](https://proceedings.neurips.cc/paper/2019/file/8fb21ee7a2207526da55a679f0332de2-Paper.pdf), [CQR reference](https://proceedings.neurips.cc/paper_files/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html).

Verification on the audit branch covered 44 pytest tests, the locked dependency check, two byte-identical default prediction CSVs and an offline Docker run. Default empirical coverage matched the submission benchmark at each method and level. The second native run took 12.83 s inside the application and the offline container run took 10.24 s inside the application. The frozen submission branch and tag were preserved.

## Phase 2 verification, December 4, 2026

Phase 2 carried forward the independent audit on `improvement/final-validation` and inspected `bond_pricing.py`, `conformal.py`, `covariate_shift.py`, `data_generator.py`, `data_loader.py`, `models.py`, `pipeline.py`, `evaluation.py` and `cli.py`. The audit traced coupon generation, accrued interest, discounting and inverse pricing, conformal cutoffs and price transformation, preprocessor and density-ratio inputs, and inference serialization.

| Finding | Evidence and correction |
|---|---|
| Extreme maturity payment overflowed before discounting | A one-year bond with principal and coupon each equal to binary64's maximum finite number failed before pricing, even though discounting at a unit rate gives a finite value. Cash-flow construction keeps the principal and coupon separate at maturity when their undiscounted sum exceeds the representable range. A regression checks the analytic discounted value and spread inversion. |
| The internal numeric feature list admitted hidden labels | Appending synthetic fair spread and fair price to prepared features changed point estimates and intervals. The fitted transformer now selects only explicitly named model features. A regression injects both hidden columns into every role, replaces reference and held-out labels, then compares preprocessing, density weights, calibration scores and predictions exactly. |
| Price saturation was confused with conformal unboundedness | Extreme finite negative spreads produced infinite prices and an undefined width. Extreme finite positive spreads could collapse to the price floor and still be marked `ok`. The inference path now reports `price_overflow` and `price_resolution_limited` separately from infinite spread endpoints. Tests exercise both statuses across all three methods and verify JSON `null` and CSV infinity markers for genuinely unbounded intervals. |
| Aggregate coverage did not verify event-by-event equivalence | Two mirrored rows can produce equal coverage rates with both bond-level events disagreeing. Reports now count the raw individual disagreements. Tests compare both events across all methods and levels, then check inclusive boundaries, representable extreme spreads and infinite endpoints. A one-ULP regression shows where two distinct spreads can round to one price. |

HistGradientBoosting uses fixed settings with early stopping disabled. The minimum leaf count depends only on the count of training labels. The benchmark needs no model-selection partition, so the default issuer split and seed-42 cohort are preserved. The opt-in validation split reserves issuers from the former training allocation and leaves calibration and test assignments intact. Future tuning must use training and validation before inspecting either conformal calibration outcomes or final test outcomes.

At 90% nominal coverage, the frozen run had 91.10%, 91.52% and 92.35% coverage and mean interval scores of 12.581, 12.623 and 12.808 for standard, weighted and Mondrian CQR respectively. Standard had the lowest score in this seed. The low-liquidity Mondrian bucket used the 61st of 66 finite calibration scores for 272 target bonds, consistent with the split rank. Its coverage was 93.01% with a 95% Wilson interval of 89.35% to 95.48%. Weighted ESS was 467.99 for 776 scores, equivalent to about 60.3% of the unweighted count as a weight-concentration diagnostic. The rank still uses all positive weights and the target atom. Neither the small single-seed differences nor ESS establishes superiority or validates the estimated density ratio.

All 54 tests passed, including the 14 earlier audit cases and ten additional Phase 2 cases. The Phase 1 artifacts passed their original hash manifest. Three fallback reruns reproduced the Phase 1 CSV byte for byte. The Phase 2 CSVs were also byte-identical to one another. The largest differences from the fallback were 5.44 × 10⁻⁹ bp for point spreads and 5.06 × 10⁻¹⁰ price units for point prices. The carried-forward log-space pricing and inversion change floating-point arithmetic in synthetic price generation and price-label inversion, and exact calibration arithmetic can also affect final digits. Coverage agreed in every method-level and liquidity grouping, and audited coverage events agreed for all 6,471 bond-level rows in each run without tolerance. The published benchmark and frozen results remain the fallback reference.

Three native runs per checkout were interleaved with the same interpreter and pinned packages on Windows 11 build 26200, Ryzen 7 7435HS, Python 3.12.10, one numerical thread per library, Balanced power plan, Docker stopped, and a prewarmed shared Matplotlib font cache. Fallback wall-clock median and range were 16.62 s and 15.87–19.77 s. The improvement branch measured 17.21 s and 16.14–19.39 s. Application medians and ranges were 13.34 s with 12.58–16.31 s and 13.99 s with 12.82–16.02 s, respectively. The 25.18 s Phase 1 measurement was on the same frozen code with identical predictions. These small, overlapping samples do not establish the cause of that slower measurement. No performance tuning was performed. Run-level timings and comparison results were saved locally under `results/phase2-performance/`.

## Phase 3 study setup, December 4, 2026

The first AI-written study runner called the historical benchmark with consecutive generation seeds and its default `seed + 1` issuer split. The resulting split stream for one population reused the initial generator seed for the next population. The pilot was stopped before aggregation. The final study derives the issuer split from a separate NumPy seed namespace for each population, retains the existing issuer split proportions and refits every seed. A test verifies that these streams are distinct and that the first coverage-event mismatch stops collection. The historical single-seed command still uses its original partition.

## Phase 4 point-estimator investigation, December 4, 2026

The initial AI-written comparison plot passed null standard deviations from single-seed reports to Matplotlib. The end-to-end smoke test reached reporting and failed when Matplotlib rejected `None` error-bar values. The plot now passes floating-point NaN for unavailable uncertainty bars while retaining JSON nulls and blank CSV values. The same smoke test verifies that validation opens only the designated development training and validation labels and that the model-selection record exists before any evaluation outcomes are opened.

## Phase 5 stress testing, December 4, 2026

The first AI-written regime regression expected a zero mean-width difference in every cell. A small-sample test produced genuinely unbounded intervals under both control and stress. Because the mean width was nonfinite, those paired differences were undefined even though both scenarios used the original bounds. The regression now checks exact agreement of defined widths and preserves missing differences and their counts. The regime report checks identical full-target counts and widths, and it accepts two matching missing widths without treating them as zero.

## Phase 6 engineering verification, December 4, 2026

The previous CSV reader delegated raw parsing directly to pandas. Regression cases showed that duplicate headers were silently renamed, ragged rows were accepted, compact ISO dates were inferred as integers, and lexical category codes such as `01` and `001` collapsed to the same code. Numeric conversion errors sometimes omitted the relevant column or declared units. The revised reader checks raw headers and record widths, preserves dates and categories as text, and reports actionable conversion errors. Six contract cases failed against the previous reader. The test suite now checks these paths alongside valid unseen monthly schedules, invalid dates, explicit blank observations, and isolation of additional truth fields.

## AI assistance across Phases 1–7

ChatGPT assisted with project planning, mathematical review, experimental design and preparation of prompts for development. OpenAI Codex assisted with executable implementation, tests, benchmark execution, analysis and documentation. The development session identified the Codex model as GPT-6. The entries above record what the tools produced, how the errors were reproduced and which changes addressed them.

| Phase | Codex-assisted work and evidence |
|---|---|
| 1 | Financial engine, synthetic market, conformal inference, CLI and pinned build. The fallback at `7382110` reproduces the initial 30-test baseline. The initial accrual oracle and discount-overflow defect are documented above. |
| 2 | Independent math, pricing and leakage audit in `0f0ba33` and `81a9515`. The tests reproduced rank-boundary errors, nonfinite payment aggregation, external-reference look-ahead, and latent feature injection. The corrected suite had 54 passing cases. |
| 3 | Seed-paired research runner and reporting in `7f59cc1`, with measured evidence in `4674ae2`. The overlapping default split stream was corrected before the completed study. |
| 4 | Validation-locked estimator comparison and opt-in nonlinear scenario in `b83b7c3`, with results in `ce79d16`. The single-seed error-bar regression above verifies the reporting fix. |
| 5 | Matched hidden-selection and regime stress, plus operational estimator metadata, in `2d5b593`. The undefined-width regression distinguishes an unchanged unbounded interval from a defined zero difference. See measured results in `fa14ef7`. |
| 6 | CSV parsing and external workflow verification in `cca2a02`. The nine contract cases include the six regressions that failed on the previous reader. See the 77-test clean clone and cold Docker evidence in `f5e75c3`. |
| 7 | Submission report, reviewer instructions and technical defense were revised from the archived evidence. Existing verified figures were copied byte for byte for repository-relative links. The verified implementation remains `cca2a02`. |

The pricing, calibration, leakage and CSV regressions are in [tests/](tests/). [Engineering verification](PHASE6_VERIFICATION.md) records the tested implementation and evidence boundaries. [Development log](DEVELOPMENT_LOG.md) preserves the measured findings and historical configurations.
