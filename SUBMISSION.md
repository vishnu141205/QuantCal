# Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

- **Project** — QuantCal
- **Candidate Name** — Vishnu S L
- **Institution & Roll Identifier** — Vellore Institute of Technology | 23BRS1122
- **GitHub Repository Link** — [QuantCal](https://github.com/vishnu141205/QuantCal)
- **Target Commit Hash** — `cca2a02bb3723ea0d81db4bf232a8b9ac0baaa99` (verified implementation reference). The annotated `v1.0.1-submission` tag identifies the frozen checkout; its exact SHA is supplied separately.

## 1. Problem Definition

Illiquid bonds trade infrequently, and the observable transactions disproportionately represent liquid instruments. QuantCal predicts the z-spread implied by the supplied label process and converts it to a clean price with prediction intervals. In the controlled simulation, the observed price equals latent fair value wherever a label is available. Market transaction prices can include noise or execution effects, so calibration on trades does not establish coverage of latent fair value.

## 2. Solution Approach with Use Case

A valuation analyst supplies bond terms, zero curves, liquidity features and available labels. QuantCal inverts prices into spreads, fits point and quantile models, estimates the target-to-source density ratio, and calibrates on separate issuer groups. It converts predictions to fair prices and interval endpoints and reports diagnostic flags. Modeling spread rather than price keeps contractual cash flows and the benchmark curve explicit. Issuer-disjoint validation selected Ridge before fresh evaluation. Quantile boosting remains in use, and the historical benchmark retains its boosting point estimator.

## 3. User Interface Design

The Python CLI supports `generate`, `train`, `predict` and `benchmark`. External CSV labels declare clean price, dirty price or spread in basis points. CSV and JSON outputs include a point estimate and intervals by method and coverage level. Run `python -m src.cli benchmark` after installing the locked dependencies.

## 4. System Architecture & Technical Approach

For cash flow `Cᵢ`, zero rate `rᵢ` and payment time `tᵢ`, dirty price is `D(s)=Σ Cᵢ exp[−(rᵢ+s)tᵢ]`. Clean price is `P(s)=D(s)−AI`, where `AI` is accrued interest. Brent's method inverts log dirty prices. Ridge estimates the point spread; histogram boosters estimate conditional quantiles. CQR scores use `eᵢ=max(qlo−yᵢ,yᵢ−qhi,0)`. Standard CQR uses rank `ceil((n+1)(1−α))`, with infinity beyond the finite calibration sample. Mondrian CQR repeats that calculation within fixed liquidity buckets. If `p(x)` is classifier target probability, weighted CQR uses `w(x)=[p(x)/(1−p(x))]·n_source/n_target`. Its weighted score distribution includes the test bond's weight at positive infinity. Standard needs exchangeability, including within buckets for Mondrian. Known-ratio marginal coverage requires overlap and stable conditional outcomes under covariate shift. Fitted-ratio coverage is approximate.

## 5. Invariants, Concurrency & Edge Conditions

For fixed cash flows and curve, price decreases with spread, so `[a,b]` maps to `[P(b),P(a)]` and preserves coverage events in exact arithmetic. The 77 passing tests cover the clean/dirty identity, stable inversion, infinity serialization and leakage prevention. Model selection, calibration and evaluation use disjoint issuers. Fixed seeds and one numerical thread per library support reproducibility. Empirical coverage measures statistical performance across test outcomes.

## 6. Empirical Benchmarks & Performance Metrics

Across 20 Phase 3 seeds and 14,490 targets (130,410 intervals), mean coverage at 90% nominal was 88.45%, 89.59% and 89.67% for standard, weighted and Mondrian. Low-liquidity coverage was 86.56%, 87.66% and 89.42%. Paired coverage gains were 1.14 and 1.22 percentage points. Overall interval-score differences were inconclusive. Fresh Ridge versus boosting spread MAE was 28.44 versus 29.68 bp on the original generator and 29.54 versus 30.40 bp on the nonlinear variant. Weighted 90% coverage fell from 90.08% to 82.80% under hidden selection and 73.90% under regime stress, despite clear overlap screens. ESS rose from 436.58 to 520.96 under hidden selection. Coverage events agreed across 393,840 stress forecasts. On Windows 11, Ryzen 7 7435HS and Python 3.12.10 with pinned dependencies and controlled threads, native median wall time was 16.95 s. Cold Docker build and offline execution took 112.86 s including bootstrap. See [README.md](README.md) for detailed results.

## 7. Trade-Off Analysis & Scalability Limits

Ridge traded interaction capacity for lower observed point error. Wider intervals can raise coverage while worsening interval score. Weight concentration reduces effective sample size, and sparse Mondrian buckets can produce unbounded intervals. At 60,000 rows, generation and cash-flow preparation took 33.05 of 45.52 s. Schedule reuse, compiled pricing and chunked serialization could improve scaling. External validation must address noisy observations, issuer dependence, hidden selection and changing conditional outcomes.

## 8. AI Assistance Audit Log

ChatGPT assisted with planning, mathematical review, experimental design and prompts. OpenAI Codex (GPT-6 session identity) assisted with implementation, tests and documentation. An AI-written February accrual fixture assumed 180 days. An independent European 30E/360 calculation established 178 and corrected the oracle. Regression tests also verify log-space discounting and prevent hidden-label features from entering preprocessing. See [AI_AUDIT.md](AI_AUDIT.md).
