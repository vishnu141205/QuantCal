"""Validation-locked comparison of the existing point estimators."""

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from numpy.random import SeedSequence
from threadpoolctl import threadpool_limits

from .config import DEFAULT_COVERAGES
from .conformal import liquidity_buckets
from .data_generator import MARKET_SCENARIOS, NONLINEAR_PREMIA, generate_market
from .data_loader import Market, prepare, split_issuers
from .evaluation import error_metrics
from .models import encoder, point_estimators
from .pipeline import fit

DEVELOPMENT_SEEDS = tuple(range(200, 210))
EVALUATION_SEEDS = tuple(range(300, 320))
MODELS = ("ridge", "boosting")
SIZE = 6000


def experimental_roles(market: pd.DataFrame, seed: int) -> tuple[Market, ...]:
    # Partition observable inputs first. Each stage opens only its own labels.
    split_seed = int(SeedSequence(seed, spawn_key=(4,)).generate_state(1, dtype="uint64")[0])
    return split_issuers(prepare(market), split_seed, benchmark=True, validation=True)


def observed_prices(part: Market, market: pd.DataFrame) -> np.ndarray:
    return market.set_index("bond_id").loc[part.frame.bond_id, "observed_clean_price"].to_numpy()


def source_labels(part: Market, prices: np.ndarray) -> Market:
    spreads = np.array([pricer.spread(price, clean=True) if np.isfinite(price) else np.nan
                        for pricer, price in zip(part.pricers, prices, strict=True)])
    return replace(part, labels=spreads)


def labeled(part: Market) -> Market:
    return part.take(np.flatnonzero(np.isfinite(part.labels)))


def train_point_models(source: Market, seed: int) -> tuple:
    started = perf_counter()
    preprocessor = encoder(scale=True)
    matrix = preprocessor.fit_transform(source.features)
    preprocess_seconds = perf_counter() - started
    fitted, durations = {}, {}
    for name, estimator in zip(MODELS, point_estimators(len(matrix), seed), strict=True):
        started = perf_counter()
        fitted[name] = estimator.fit(matrix, source.labels)
        durations[name] = perf_counter() - started
    return preprocessor, fitted, durations, preprocess_seconds


def point_errors(spreads: np.ndarray, prices: np.ndarray, truth_spreads: np.ndarray,
                 truth_prices: np.ndarray) -> dict:
    return {f"{name}_{metric}": value
            for name, values in (("spread_bps", error_metrics(spreads, truth_spreads)),
                                 ("clean_price", error_metrics(prices, truth_prices)))
            for metric, value in values.items()}


def price_points(market: Market, spreads: np.ndarray) -> np.ndarray:
    return np.array([pricer.clean(spread) for pricer, spread in zip(market.pricers, spreads, strict=True)])


def validate_estimators(training: Market, validation: Market, seed: int) -> list[dict]:
    """Use only observed labels in the designated training and validation partitions."""
    source, target = labeled(training), labeled(validation)
    rng = np.random.default_rng(SeedSequence(seed, spawn_key=(5,)))
    half = source.take(np.sort(rng.choice(len(source.labels), len(source.labels) // 2, replace=False)))
    truth_prices = price_points(target, target.labels)
    rows = []
    for fraction, sample in ((1., source), (.5, half)):
        transform, models, _, _ = train_point_models(sample, seed)
        matrix = transform.transform(target.features)
        for name, model in models.items():
            spreads = model.predict(matrix)
            rows.append(dict(model=name, train_fraction=fraction, training_count=len(sample.labels),
                             validation_count=len(target.labels),
                             **point_errors(spreads, price_points(target, spreads), target.labels, truth_prices)))
    return rows


def select_point_model(validation: pd.DataFrame) -> dict:
    """Freeze one recommendation across scenarios using full-training validation MAE."""
    full = validation.loc[validation.train_fraction == 1.]
    scores = full.groupby("model").spread_bps_mae.mean().to_dict()
    return dict(chosen_model=min(MODELS, key=lambda model: scores[model]),
                primary_metric="mean_validation_spread_bps_mae",
                weighting="Equal weights for development seeds and scenarios",
                validation_scores=scores, development_seeds=list(DEVELOPMENT_SEEDS),
                evaluation_seeds=list(EVALUATION_SEEDS))


def evaluate_population(market: pd.DataFrame, truth: pd.DataFrame, seed: int,
                        chosen_model: str) -> tuple[list[dict], list[dict], dict]:
    training, _, calibration, held_out = experimental_roles(market, seed)
    training = source_labels(training, observed_prices(training, market))
    source = labeled(training)
    target = held_out.take(np.flatnonzero(np.isnan(observed_prices(held_out, market))))
    transform, models, durations, prep_time = train_point_models(source, seed)
    valuation = fit(training, source_labels(calibration, observed_prices(calibration, market)),
                    DEFAULT_COVERAGES, seed)
    intervals = valuation.predict(target)
    matrix = transform.transform(target.features)
    outcomes = target.frame[["bond_id"]].merge(truth, on="bond_id", validate="one_to_one")
    actual_spreads = outcomes.fair_spread_bps.to_numpy()
    actual_prices = outcomes.fair_clean_price.to_numpy()
    bucket = liquidity_buckets(target.features.liquidity_score.to_numpy())
    outside_low = target.features.liquidity_score.to_numpy() < source.features.liquidity_score.min()
    rows, estimates = [], {}
    for name, model in models.items():
        started = perf_counter()
        spreads = model.predict(matrix)
        prices = price_points(target, spreads)
        batch_seconds = perf_counter() - started
        estimates[name] = pd.Series(spreads, index=target.frame.bond_id)
        latencies = []
        for index in np.linspace(0, len(target.frame) - 1, min(24, len(target.frame)), dtype=int):
            started = perf_counter()
            estimate = model.predict(matrix[index:index + 1])[0]
            target.pricers[index].clean(estimate)
            latencies.append((perf_counter() - started) * 1000)
        overall_index = len(rows)
        for group in ("overall", "low", "medium", "high"):
            mask = np.ones(len(bucket), dtype=bool) if group == "overall" else bucket == group
            if mask.any():
                rows.append(dict(model=name, liquidity_group=group, target_count=int(mask.sum()),
                                 training_count=len(source.labels),
                                 **point_errors(spreads[mask], prices[mask], actual_spreads[mask],
                                                actual_prices[mask])))
        rows[overall_index].update(
            preprocess_seconds=prep_time, training_seconds=durations[name], batch_seconds=batch_seconds,
            single_bond_p50_ms=float(np.median(latencies)), single_bond_p95_ms=float(np.percentile(latencies, 95)),
            feature_columns=matrix.shape[1], ridge_coefficients=len(model.coef_) if name == "ridge" else None,
            ridge_alpha=model.alpha if name == "ridge" else None,
            boosting_iterations=model.n_iter_ if name == "boosting" else None,
            boosting_leaf_limit=model.max_leaf_nodes if name == "boosting" else None,
            boosting_min_samples_leaf=model.min_samples_leaf if name == "boosting" else None,
        )
    selected_spread = intervals.bond_id.map(estimates[chosen_model])
    intervals["point_outside"] = ((selected_spread < intervals.lower_spread_bps)
                                  | (selected_spread > intervals.upper_spread_bps))
    true_spread = intervals.bond_id.map(outcomes.set_index("bond_id").fair_spread_bps)
    intervals["truth_covered"] = true_spread.between(intervals.lower_spread_bps, intervals.upper_spread_bps)
    outside_rows = [dict(method=method, nominal_coverage=level, count=len(group),
                         points_outside=int(group.point_outside.sum()), outside_rate=group.point_outside.mean(),
                         spread_coverage=group.truth_covered.mean())
                    for (method, level), group in intervals.groupby(["calibration_method", "nominal_coverage"])]
    metadata = dict(target_count=len(target.frame), train_issuers=training.frame.issuer_id.nunique(),
                    cohort_sha256=hashlib.sha256("|".join(target.frame.bond_id).encode()).hexdigest(),
                    liquidity_below_training_min_share=float(outside_low.mean()),
                    training_liquidity_median=float(source.features.liquidity_score.median()),
                    target_liquidity_median=float(target.features.liquidity_score.median()),
                    min_true_spread_bps=float(actual_spreads.min()), max_true_spread_bps=float(actual_spreads.max()))
    return rows, outside_rows, metadata


def run_study(output: Path) -> None:
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    validation_rows = []
    for scenario in MARKET_SCENARIOS:
        for seed in DEVELOPMENT_SEEDS:
            market, _ = generate_market(SIZE, seed, scenario=scenario)
            training, validation, _, _ = experimental_roles(market, seed)
            training = source_labels(training, observed_prices(training, market))
            validation = source_labels(validation, observed_prices(validation, market))
            validation_rows.extend(dict(scenario=scenario, seed=seed, **row)
                                   for row in validate_estimators(training, validation, seed))
    validation_frame = pd.DataFrame(validation_rows)
    selection = select_point_model(validation_frame)
    validation_frame.to_csv(output / "validation_selection_results.csv", index=False)
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(f"Locked selection before final evaluation: {selection['chosen_model']} {selection['validation_scores']}",
          flush=True)

    points, outside, populations = [], [], []
    for seed in EVALUATION_SEEDS:
        cohort = None
        for scenario in MARKET_SCENARIOS:
            market, truth = generate_market(SIZE, seed, scenario=scenario)
            rows, checks, metadata = evaluate_population(market, truth, seed, selection["chosen_model"])
            if cohort is not None and cohort != metadata["cohort_sha256"]:
                raise RuntimeError(f"Scenario comparison does not share the same held-out cohort at seed {seed}")
            cohort = metadata["cohort_sha256"]
            points.extend(dict(scenario=scenario, seed=seed, **row) for row in rows)
            outside.extend(dict(scenario=scenario, seed=seed, **row) for row in checks)
            populations.append(dict(scenario=scenario, seed=seed, **metadata))
        print(f"Evaluated both scenarios at seed {seed}: {metadata['target_count']} matched targets", flush=True)

    from .point_report import write_report

    summary = write_report(output, pd.DataFrame(points), pd.DataFrame(outside), pd.DataFrame(populations),
                           validation_frame, selection, NONLINEAR_PREMIA, started)
    print(f"Phase 4 study completed in {summary['wall_seconds']:.2f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/phase4-point-estimation"))
    args = parser.parse_args()
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
    with threadpool_limits(limits=1):
        run_study(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
