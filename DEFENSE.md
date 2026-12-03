# QuantCal technical defense

## Start with a bond

Quote the same hypothetical bond at 100 bp and 200 bp on the same curve. The second quote is lower because the spread adds a positive discount increment to each cash flow. Fitting spread makes curve and cash-flow mechanics explicit and lets unseen contractual schedules enter through the pricer. Historical clean and dirty prices are first converted to comparable spreads by inverting that same pricing function. A longer-duration bond can produce a much wider price interval for the same spread interval. Fixed inputs and strict monotonicity give exact equivalence of the two coverage events.

## Explain the target population

A more liquid bond is more likely to have a price label. Draw source and target liquidity distributions, then show each band’s realized coverage in the benchmark. The generator’s selection process depends only on observed liquidity. Fair-value noise is heteroscedastic and is generated before the label selection. Observed labels and target ground truth represent the same outcome in the controlled experiment. Model, calibration, and test issuer sets are disjoint. The one-bond-per-issuer experiment supports independent holdout uncertainty calculations.

## Explain the weighted rank

The source/target classifier estimates posterior odds. Dividing those odds by the sample prior odds gives the density ratio. Each calibration score gets a weight and the future bond contributes its own probability mass at infinity. This reserves mass for the unknown future score. If finite calibration mass falls below the requested quantile, the result is infinite. ESS describes how many equally weighted observations would have comparable weight concentration. It is a reliability diagnostic, independent of the radius calculation.

## Use each model’s assumptions

Standard CQR gives finite-sample marginal coverage under exchangeability. Mondrian applies that statement within fixed buckets when exchangeability holds within each bucket. It exposes an infinite interval when a bucket cannot support the requested rank. Weighted CQR’s known-ratio result assumes overlap and stable conditional outcomes. A fitted ratio can be inaccurate even with a high classification score. No method guarantees coverage conditional on every set of features. The regime stress intentionally breaks the stable-conditional-outcome assumption.

## Defend the trade-offs

The pricer caches contractual times and benchmark-adjusted log cash flows for batch inference. Weighted scores are sorted once for each level. Target radii are found by binary search with the test-specific mass. Quantile models fit separate tails for each requested level, so additional levels add fitting and inference work. Repeated small requests spend much of their time in encoding, model dispatch and output assembly. At larger scale, calendar construction and Python row-wise pricing dominate. Grouping identical contractual schedules, compiling or vectorizing date and discount operations, and chunking output serialization are natural next steps.

Production validation would require audited curve provenance, adjusted calendars, historical issuer-grouped backtests, transaction-versus-fair-value analysis and monitoring for changes in both overlap and label generation. The synthetic experiment isolates instrument mechanics and the calibration assumptions so each can be defended with a reproducible example.
