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
