# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

- **Candidate Name** — Vishnu S L
- **Institution & Roll Identifier** — Vellore Institute Of Technology | 23BRS1122
- **GitHub Repository Link** — [QuantCal](https://github.com/vishnu141205/QuantCal)
- **Target Commit Hash** — `26b6044591e48b3b1f75f95c4aebfa12820892e6` (verified implementation). The annotated `v1.0.0-submission` tag identifies the frozen checkout containing this report. The frozen SHA is supplied separately because embedding it would change the commit.

## 1. Problem Definition

Illiquid bonds have few observed trades. Prices and uncertainty fitted to liquid bonds can transfer poorly because observed transactions select a different liquidity distribution. QuantCal estimates z-spreads and clean prices, with prediction intervals and diagnostics for target populations.

## 2. Solution Approach with Use Case

An analyst supplies a snapshot of bond terms, zero curves, liquidity features and optional trade labels. QuantCal inverts observed prices to spreads, splits by issuer, trains boosting models and calibrates on a disjoint source set. It scores new bonds, converts spread intervals to price intervals and flags insufficient overlap. The controlled synthetic benchmark makes observed price equal to fair value and selects labels by liquidity alone. Its target is the held-out unlabeled population.

## 3. User Interface Design

The Python CLI provides `generate`, `train`, `predict` and `benchmark`. It accepts clean prices, dirty prices or spread labels with explicit units. CSV and JSON carry one prediction per bond, method and requested coverage. `make run` or `python -m src.cli benchmark` runs the sample experiment.

## 4. System Architecture and Technical Approach

A continuous zero curve and constant spread discount future contractual cash flows. Brent inversion recovers label spreads. Ridge provides an interpretable benchmark. Histogram boosting predicts points and quantile tails separately for 80%, 90% and 95% coverage. Standard CQR applies a finite-sample order statistic to nonnegative tail errors. A liquidity classifier supplies prior-corrected target/source odds for weighted CQR, whose test-point mass sits at infinity. Mondrian CQR uses fixed liquidity buckets. Known-ratio coverage under covariate shift requires overlap and stable conditional outcomes. Fitted-ratio coverage is approximate.

## 5. Invariants, Concurrency and Edge Conditions

Positive cash flows make price strictly decreasing in spread. Price interval endpoints reverse, preserving the coverage event with fixed inputs. Tests cover coupon boundaries, clean/dirty identity, inversion, extreme scales, test-point mass, sparse buckets, schema validation and reproducibility. Each CLI invocation limits numerical libraries to one thread. Uninformative intervals retain explicit status and serialize safely.

## 6. Empirical Benchmarks and Performance Metrics

Windows 11, Ryzen 7 7435HS, Python 3.12.10, pinned dependencies and one thread. Seed 42 used 6,000 bonds, 776 calibration labels and 719 held-out target bonds. Ridge and boosting spread MAE/RMSE were 28.41/36.40 and 30.02/38.70 bp. At 90% nominal, standard, weighted and Mondrian coverage was 91.1%, 91.5% and 92.4%, with mean price widths 9.89, 10.10 and 10.70. Weighted ESS was about 468. Batch throughput was 2,908 bonds/s. Single-bond p50/p95/p99 latency was 19.5/24.6/25.0 ms. Native process time was 12.15 s after installation. An empty-cache Docker build and offline run took 109.24 s after builder bootstrap. The 80 bp regime stress brought coverage down to 61.3–67.5%.

## 7. Trade-Off Analysis and Scalability Limits

Separate quantiles increase model cost, while spread modeling preserves financial structure. At 60,000 rows, generation and preparation took 33.05 of 45.52 s, compared with 5.11 s for training. Schedule reuse, compiled cash-flow calculations and chunked output are the next scaling options. Synthetic results establish behavior under controlled assumptions. External validation must address noisy trades, correlated issuers and shifting conditional outcomes.

## 8. AI Assistance Audit Log

OpenAI Codex (GPT-6) assisted with code, tests and documentation. An AI-written accrual fixture incorrectly assumed 180 days for an August-to-February coupon period. A failing test exposed the mismatch. European 30E/360 gives 178 days and corrected accrued interest of 3 × 90/178. A separate regression tests the corrected discounting of extreme cash-flow and spread combinations. See [AI_AUDIT.md](AI_AUDIT.md).
