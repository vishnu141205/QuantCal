"""Matched tests of observed selection, hidden selection, and concept shift."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from numpy.random import SeedSequence
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from .config import DEFAULT_COVERAGES
from .conformal import BUCKETS, liquidity_buckets
from .data_generator import generate_market
from .data_loader import Market, prepare, split_issuers
from .evaluation import error_metrics, interval_metrics, shift_target_truth
from .pipeline import fit
from .point_study import price_points, source_labels

SEEDS = tuple(range(400, 420))
SIZE = 6000
LATENT_SPREAD_BPS = 55.
LATENT_SELECTION_LOG_ODDS = -2.
REGIME_SHIFT_BPS = 80.
OBSERVED = "observable_selection"
HIDDEN = "hidden_selection"
REGIME = "regime_shift"


def scenario_definitions() -> dict:
    return dict(
        seeds=list(SEEDS), size=SIZE, nominal_coverages=DEFAULT_COVERAGES, point_estimator="ridge",
        latent_risk_distribution="U is Uniform(-1, 1), independent of observable covariates and original spread noise.",
        shared_latent_spread_bps=LATENT_SPREAD_BPS,
        shared_spread_equation="S = original latent fair spread + 55 U",
        observed_selection_equation="p0 = 0.08 + 0.84 L",
        hidden_selection_equation="p1 = expit(logit(p0) - 2 U)",
        hidden_selection_log_odds=LATENT_SELECTION_LOG_ODDS,
        label_rule="A shared independent Uniform(0, 1) draw is compared with each selection probability.",
        regime_shift_bps=REGIME_SHIFT_BPS,
        regime_shift_equation="S_stressed = S + 80 (1 - L), on the unchanged observable-selection target cohort.",
        matching="Both selection arms share population, covariates, issuers, outcomes and partition seed. "
                 "Their naturally unlabeled targets may differ. A separate contrast restricts to IDs unlabeled in both.",
    )


def matched_markets(size: int, seed: int) -> tuple[Market, Market, pd.DataFrame]:
    """Hold covariates, spreads and selection uniforms fixed between selection arms."""
    market_frame, base_truth = generate_market(size, seed)
    prepared = prepare(market_frame)
    rng = np.random.default_rng(SeedSequence(seed, spawn_key=(6,)))
    risk = rng.uniform(-1., 1., size=size)
    uniform = rng.random(size)
    liquidity = prepared.features.liquidity_score.to_numpy()
    observable_probability = .08 + .84 * liquidity
    hidden_probability = expit(logit(observable_probability) + LATENT_SELECTION_LOG_ODDS * risk)
    fair_spread = base_truth.fair_spread_bps.to_numpy() + LATENT_SPREAD_BPS * risk
    prices = price_points(prepared, fair_spread)
    control = source_labels(prepared, np.where(uniform < observable_probability, prices, np.nan))
    hidden = source_labels(prepared, np.where(uniform < hidden_probability, prices, np.nan))
    truth = pd.DataFrame(dict(bond_id=prepared.frame.bond_id, fair_spread_bps=fair_spread,
                              fair_clean_price=prices, latent_credit_risk=risk))
    return control, hidden, truth


@dataclass
class Forecast:
    training: Market
    calibration: Market
    target: Market
    predictions: pd.DataFrame
    boosting_spread: np.ndarray


def forecast_market(market: Market, seed: int, split_seed: int) -> Forecast:
    """Fit and predict without access to the isolated truth table."""
    training, calibration, heldout = split_issuers(market, split_seed, benchmark=True)
    target = heldout.take(np.flatnonzero(np.isnan(heldout.labels)))
    valuation = fit(training, calibration, DEFAULT_COVERAGES, seed, point_estimator="ridge")
    predictions = valuation.predict(target, include_point_diagnostics=True)
    boosting_spread = valuation.models.point.predict(valuation.models.transform.transform(target.features))
    return Forecast(training, calibration, target, predictions, boosting_spread)


def label_coverage(market: Market, seed: int, scenario: str) -> list[dict]:
    labels = np.isfinite(market.labels)
    bucket = liquidity_buckets(market.features.liquidity_score.to_numpy())
    return [dict(seed=seed, scenario=scenario, liquidity_group=group, count=int(mask.sum()),
                 observed_count=int(labels[mask].sum()),
                 observed_rate=float(labels[mask].mean()) if mask.any() else None)
            for group in ("overall", *BUCKETS)
            for mask in [np.ones(len(labels), dtype=bool) if group == "overall" else bucket == group]]


def risk_diagnostics(forecast: Forecast, truth: pd.DataFrame, seed: int, scenario: str) -> list[dict]:
    result = []
    for role, part in (
        ("training_source", forecast.training.take(np.flatnonzero(np.isfinite(forecast.training.labels)))),
        ("calibration_source", forecast.calibration.take(np.flatnonzero(np.isfinite(forecast.calibration.labels)))),
        ("heldout_target", forecast.target),
    ):
        risk = truth.set_index("bond_id").loc[part.frame.bond_id, "latent_credit_risk"].to_numpy()
        groups = liquidity_buckets(part.features.liquidity_score.to_numpy())
        for bucket in ("overall", *BUCKETS):
            values = risk if bucket == "overall" else risk[groups == bucket]
            if len(values):
                result.append(dict(seed=seed, scenario=scenario, role=role, liquidity_group=bucket,
                                   count=len(values), risk_mean=float(values.mean()), risk_sd=float(values.std()),
                                   **dict(zip(("p10", "p50", "p90"), np.percentile(values, [10, 50, 90])))))
    return result


def assess(forecast: Forecast, truth: pd.DataFrame, common_ids: set[str],
           seed: int, split_seed: int, shift_bps: float, scenario: str) -> dict:
    target = forecast.target
    aligned = shift_target_truth(target, truth, shift_bps)
    errors = {}
    for name, spreads in (
        ("ridge", forecast.predictions.drop_duplicates("bond_id").estimated_z_spread_bps.to_numpy()),
        ("boosting", forecast.boosting_spread),
    ):
        errors[name] = dict(
            spread_bps=error_metrics(spreads, aligned.fair_spread_bps.to_numpy()),
            clean_price=error_metrics(price_points(target, spreads), aligned.fair_clean_price.to_numpy()),
        )
    joined = forecast.predictions.merge(aligned, on="bond_id", validate="many_to_one")
    interval_rows = []
    for (method, level), group in joined.groupby(["calibration_method", "nominal_coverage"], sort=False):
        overall = interval_metrics(group)
        if overall["coverage_event_disagreements"]:
            raise RuntimeError(f"Spread/price coverage mismatch in {scenario}, seed {seed}, {method}, {level}")
        common = interval_metrics(group[group.bond_id.isin(common_ids)])
        interval_rows.append(dict(
            method=method, nominal_coverage=float(level), overall=overall,
            by_liquidity={key: interval_metrics(group[group.liquidity_bucket == key]) for key in BUCKETS},
            common_target_coverage=common.get("clean_price_coverage"), common_target_count=common["count"],
            point_outside_rate=float(group.point_outside_interval.mean()),
        ))
    shift = shift_bps * (1 - target.features.liquidity_score.to_numpy())
    return dict(
        scenario=scenario, seed=seed, split_seed=split_seed, target_count=len(target.frame),
        source_train_labels=int(np.isfinite(forecast.training.labels).sum()),
        target_reference_count=int(np.isnan(forecast.training.labels).sum()),
        source_calibration_labels=int(np.isfinite(forecast.calibration.labels).sum()),
        mean_realized_shift_bps=float(shift.mean()), min_realized_shift_bps=float(shift.min()),
        max_realized_shift_bps=float(shift.max()),
        coverage_levels=DEFAULT_COVERAGES, errors=errors, intervals=interval_rows,
    )


def run_study(output: Path) -> None:
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    (output / "scenario_definitions.json").write_text(
        json.dumps(scenario_definitions(), indent=2) + "\n", encoding="utf-8")
    reports, labels, risks = [], [], []
    for seed in SEEDS:
        seed_start = perf_counter()
        output_seed = output / "seeds" / f"seed-{seed}"
        output_seed.mkdir(parents=True, exist_ok=True)
        control_market, hidden_market, truth = matched_markets(SIZE, seed)
        split_seed = int(SeedSequence(seed, spawn_key=(7,)).generate_state(1, dtype="uint64")[0])
        control = forecast_market(control_market, seed, split_seed)
        hidden = forecast_market(hidden_market, seed, split_seed)
        common_ids = set(control.target.frame.bond_id).intersection(hidden.target.frame.bond_id)
        rows = [
            assess(control, truth, common_ids, seed, split_seed, 0., OBSERVED),
            assess(hidden, truth, common_ids, seed, split_seed, 0., HIDDEN),
            assess(control, truth, common_ids, seed, split_seed, REGIME_SHIFT_BPS, REGIME),
        ]
        for scenario, frame, forecast in ((OBSERVED, control_market, control), (HIDDEN, hidden_market, hidden)):
            labels.extend(label_coverage(frame, seed, scenario))
            risks.extend(risk_diagnostics(forecast, truth, seed, scenario))
            forecast.predictions.to_csv(output_seed / f"{scenario}_predictions.csv", index=False)
        (output_seed / "evaluation_only").mkdir(exist_ok=True)
        truth.to_csv(output_seed / "evaluation_only" / "latent_truth.csv", index=False)
        for row in rows:
            row["timing"] = {"end_to_end_seconds": perf_counter() - seed_start}
        (output_seed / "metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n",
                                                   encoding="utf-8")
        reports.extend(rows)
        print(f"Seed {seed}: {len(control.target.frame)} control, {len(hidden.target.frame)} hidden, "
              f"{len(common_ids)} shared targets. Coverage events agree.", flush=True)
    from .stress_report import write_report

    summary = write_report(output, reports, pd.DataFrame(labels), pd.DataFrame(risks), started)
    print(f"Phase 5 study completed in {summary['wall_seconds']:.2f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/phase5-stress-testing"))
    args = parser.parse_args()
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
    with threadpool_limits(limits=1):
        run_study(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
