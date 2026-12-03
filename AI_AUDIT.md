# AI assistance audit

## December 3, 2026

OpenAI Codex (GPT-6 as identified by the development agent) assisted with implementation, tests, benchmark automation and documentation. Work covered cash-flow and pricing conventions, CSV validation, deterministic synthetic data, issuer-separated model fitting, weighted and bucketed calibration, Docker and result write-ups.

### Incorrect February accrual fixture

Codex initially asserted 1.50 accrued on November 30 for a 3.00 semiannual coupon between August 31 and February 28. The pricing test returned 1.5168539325842696. The fixture had assumed an even 180-day period. Under the specified European 30E/360 rule, the start becomes August 30 while February 28 stays day 28. The coupon period is 178 days and the elapsed count is 90 days. The fixture now verifies `3 × 90 / 178` and separately checks that dirty minus clean price equals accrued. The corrected financial suite passed.

### Intermediate overflow in the first pricer

The first implementation multiplied a discounted cash flow by a separate spread exponential. For face `1e-250` and a one-year spread exponent of 800, the exponential overflows even though the final price fits in a float. The revised implementation combines cash-flow magnitude and discount exponents in log space before exponentiation. A regression test verifies the finite price and the spread inversion at that scale.
