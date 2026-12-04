# QuantCal Phase 6 engineering verification

Verification date: December 4, 2026. The public clean clone tested implementation commit `cca2a02bb3723ea0d81db4bf232a8b9ac0baaa99` on `improvement/final-validation`. The fallback is `v1.0.0-submission` at `7382110234471ec92b3cda6d8c044f5e62be1fc6`.

## Assignment compliance

The source is the *Yubi Engineering Campus Challenge: Guidelines & Protocol*, pages 1–4. The assignment gives a Sunday 5:00 PM IST hard cutoff and asks the candidate to send their identity, problem identifier and title, reviewer-accessible repository URL, and exact frozen SHA to the campus coordinator. The personal deadline is December 6, 2026, at 9:00 AM IST.

| Requirement | Status | Evidence |
|---|---|---|
| Correct problem statement | Verified | Problem 2, Illiquid Asset Valuation & Uncertainty Calibration. The CLI returns fixed-income point forecasts and prediction intervals. |
| Modular source code | Verified | Pricing, ingestion, models, calibration, density estimation, CLI and research are separate modules in `src/`. Tests are separate under `tests/`. |
| README and commands | Verified | [README.md](README.md) has the architecture, execution commands, input units, output semantics, estimator configuration and research instructions. |
| Submission report, maximum 800 words | Partially verified | [SUBMISSION.md](SUBMISSION.md) has 629 words by PowerShell's whitespace-based count and contains the required header and eight sections. The Phase 7 revision and final submission SHA are pending. |
| Dockerfile and pinned dependencies | Verified | Digest-pinned Python base and separate version-pinned runtime and development locks. The isolated Windows installation and Docker build both passed `pip check`. |
| Automated invariants and edge cases | Verified | 77 passed in both checkouts. Tests exercise pricing, inverse pricing, individual-bond coverage events, conformal ranks, infinite mass, label isolation and external CSV handling. |
| One-command sample execution within three minutes | Verified | The clean Docker workflow took 112.86 s including builder bootstrap, empty-cache build and offline sample run. The clean clone also ran the default native command. |
| Generalization to unseen inputs | Partially verified | The actual CLI scored 120 held-out issuers including an unseen monthly schedule and categories. Research covers independent synthetic populations and stress scenarios. Official evaluator inputs and real-market outcomes are outside this evidence. |
| Quantitative benchmarks and scalability | Verified | The seed-42 benchmark, 60,000-row scale run and Phase 3–5 findings are documented in [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md). |
| AI assistance audit log | Verified | [AI_AUDIT.md](AI_AUDIT.md) records failures, diagnoses, corrections and regression evidence. Phase 7 can consolidate the tool inventory in the final report. |
| Technical defense readiness | Partially verified | [DEFENSE.md](DEFENSE.md) covers pricing, conformal assumptions and scalability. The live defense has yet to occur. |
| Reviewer-accessible GitHub repository | Verified | Anonymous lookup and cloning succeeded with credential prompts and the helper disabled. The default sample generates the required inputs from the clone. |
| Final frozen SHA and handoff | Outstanding | The fallback SHA is verified. The approved final merge, final frozen SHA and campus-coordinator handoff are later steps. |

## Operational evidence

The CLI generated data with seeds 620–622. The source, independent unlabeled reference and prediction input had 1,100, 180 and 120 rows, respectively, with disjoint issuer and bond IDs. The prediction input included an unseen monthly schedule, unseen categories, extra metadata and hidden truth columns. Dirty-price and spread inputs recovered the same finite source spread labels within 10⁻⁷ bp.

| Workflow | Stored estimator | Nominal coverage | Rows | Point-outside flags | Uninformative |
|---|---|---|---:|---:|---:|
| Clean price to Ridge | Ridge | 20%, 80%, 90% | 1,080 | 225 | 0 |
| Dirty price to boosting | Boosting | 90% through `--alpha 0.10` | 360 | 3 | 0 |
| Spread to Ridge | Ridge | 99.9% | 360 | 0 | 360 |

Metadata and coverage levels matched the requests. The spread workflow verified infinite CSV endpoints and JSON null endpoints for unbounded intervals. CLI probes rejected a missing curve node and a spread label with a unit suffix. The parser now rejects duplicate headers and ragged records, preserves compact dates and lexical category codes, and names the field for numeric errors. The suite covers invalid dates, frequencies, duplicate IDs, nonfinite values, and blank observations. Essential observables have no defaults. Point-outside flags leave intervals in place.

The historical command uses boosting for point forecasts and reports error for both models. The operational README example explicitly trains Ridge. Both artifact types retain their estimator on reload.

## Tests, installation and archives

- Local command: `python -m pytest -ra --basetemp .runtime/phase6-local-tests`. 77 collected, 77 passed, zero failed and zero skipped in 29.46 s.
- Fresh-checkout command: `python -m pytest -ra --basetemp ../../phase6-clone-pytest`. 77 collected, 77 passed, zero failed and zero skipped in 66.56 s while other engineering checks were running.
- Python 3.12.10 in the isolated environment installed the cloned `requirements-dev.lock` using `--no-index --find-links <wheelhouse> --only-binary=:all:`, then passed `pip check`. QuantCal imported from the fresh checkout and NumPy from the isolated interpreter.
- All 608 archived Phase 1–5 file hashes matched. The audit reconciled study JSON and aggregate CSVs, recomputed seed-paired means, checked sample counts and Ridge's recorded validation selection, and verified ten archived summary PNGs. Each public study command responded to `--help`. Bounded end-to-end smoke runs used two Phase 3 seeds, one Phase 4 development and evaluation seed, and one Phase 5 seed.
- The tested clean clone contained 38 tracked files and a 97.26 KiB packed object database. The tracked-file scan found no matches for the checked private-key, common GitHub token, AWS access-key or user-home-path patterns. Virtual environments, caches, datasets, serialized models, local results and the supplied assignment PDF are excluded from Git.
- Docker ran as UID/GID 10001 with networking disabled, zero host mounts and exit code zero. The runtime image passed `pip check` and omitted pytest and the test tree.

## Performance and historical regression

The clean clone ran `python -m src.cli benchmark` at the default seed and sample size. Two further runs used only different output paths. Each priced 719 held-out bonds and wrote 6,471 interval forecasts. All three Windows prediction CSVs were byte-identical to the Phase 5 seed-42 archive. Docker and Windows agreed on the nine coverage results and the forecast rows matched within 10⁻⁷ absolute and 10⁻⁸ relative tolerance.

| Measurement | Result |
|---|---:|
| Native process wall time, median and range | 16.95 s, 16.81–18.31 s |
| Native application time, median and range | 13.05 s, 12.98–14.24 s |
| Native prepared-batch throughput, median and range | 1,686 bonds/s, 1,663–1,709 |
| Native complete single-bond prediction p50 / p95 / p99 | 26.66 / 31.35 / 35.09 ms |
| Ridge prediction only p50 / p95 / p99 | 0.176 / 0.262 / 0.409 ms |
| Boosting prediction only p50 / p95 / p99 | 1.558 / 1.816 / 2.173 ms |
| Windows lockfile installation from prepared wheelhouse | 145.17 s |
| Docker builder bootstrap | 9.56 s |
| Empty-cache Docker build | 87.70 s |
| Offline Docker process wall time / application time | 15.59 s / 9.39 s |
| Docker bootstrap, cold build and offline run | 112.86 s |

Complete single-bond prediction percentiles are medians across three runs of 50 sampled bonds each, prepared before timing. They include point prediction, quantile models, calibration, cash-flow pricing and output assembly. The separate estimator-only measurements use 200 pre-encoded single-bond calls per model and exclude encoding, pricing and intervals. They do not measure a full-system speedup.

The native host was Windows 11 build 26200 on AMD Ryzen 7 7435HS with 16 logical CPUs and Balanced power plan. The application used Python 3.12.10, NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1, Matplotlib 3.10.3, joblib 1.5.1 and threadpoolctl 3.6.0, with one thread per numerical library. Tests used pytest 8.3.5. Docker Desktop 29.8.0 used the digest-pinned Linux amd64 Python 3.12.10 image and the runtime lock. Its cold dependency install and check step took 44.6 s. The Windows installation timing is separate from execution and used previously prepared local wheels. Cold download and build times depend on the network and host.

The local verification record is `results/phase6/verification-summary.json`. The clean-install, pytest, CLI, research, native-run and Docker artifacts are kept in its sibling subdirectories.

## Phase 7 facts

- Phase 3 used 20 seeds and 14,490 targets. At 90% nominal, mean coverage was 88.45% standard, 89.59% weighted and 89.67% Mondrian. Coverage events agreed across 130,410 interval forecasts. Ridge won all 20 spread-MAE comparisons.
- Phase 4 selected Ridge from validation at 24.749 bp mean spread MAE versus 25.233 bp. Fresh evaluation used 20 paired seeds and 14,659 target bonds per scenario. Boosting minus Ridge spread MAE was +1.240 bp on the original and +0.853 bp on the nonlinear variant.
- Phase 5 weighted 90% coverage was 90.08% for observable selection, 82.80% for hidden selection and 73.90% under regime shift with fixed forecasts. ESS increased from 436.58 to 520.96 under hidden selection while overlap flags stayed clear. The regime shock was 80 bp multiplied by illiquidity, with a mean realized shift of 45.82 bp.
- Experiments use synthetic regular fixed-rate bonds and fixed hyperparameters. Estimated ratios and overlap diagnostics cannot establish stable conditional outcomes. Correlated bonds within an issuer require separate coverage analysis. The intervals predict future outcomes and the point estimate can lie outside them.

## Merge preparation

| Ref | Verified commit |
|---|---|
| Tested improvement code | `cca2a02bb3723ea0d81db4bf232a8b9ac0baaa99` |
| `origin/main` | `abb715d9feb3a5414e10211b2663fc69a558e3cc` |
| Common ancestor and fallback | `7382110234471ec92b3cda6d8c044f5e62be1fc6` |

Main's independent commit changes two passages in the opening of `AI_AUDIT.md`. A read-only three-way preview found no conflict markers. After approval, fetch both refs and perform a normal merge on a temporary integration branch based on the latest main. Check that the merged audit retains main's wording edits and the improvement branch's evidence. Compare the implementation tree with the tested commit, rerun the final checks, and freeze and verify the approved SHA.
