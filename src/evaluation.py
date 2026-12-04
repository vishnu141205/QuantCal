"""Controlled holdout evaluation, latency measurement and analytical plots."""

from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import json
import os
import platform

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from threadpoolctl import threadpool_info

from .conformal import BUCKETS, METHODS
from .data_generator import generate_market
from .data_loader import Market, prepare, split_issuers
from .pipeline import fit


def error_metrics(estimated: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    errors = estimated - actual
    return {"mae": float(np.mean(np.abs(errors))), "rmse": float(np.sqrt(np.mean(errors ** 2)))}


def interval_metrics(frame: pd.DataFrame) -> dict:
    n = len(frame)
    if not n:
        return {"count": 0}
    actual = frame.fair_clean_price.to_numpy()
    spread = frame.fair_spread_bps.to_numpy()
    lower, upper = frame.lower_clean_price.to_numpy(), frame.upper_clean_price.to_numpy()
    widths = upper - lower
    finite = np.isfinite(widths)
    hit = (actual >= lower) & (actual <= upper)
    spread_hit = (spread >= frame.lower_spread_bps.to_numpy()) & (spread <= frame.upper_spread_bps.to_numpy())
    level = float(frame.nominal_coverage.iloc[0])
    score = widths + 2 / (1 - level) * (np.maximum(lower - actual, 0) + np.maximum(actual - upper, 0))
    confidence = binomtest(int(hit.sum()), n).proportion_ci(method="wilson")
    return dict(
        count=n, nominal_coverage=level, clean_price_coverage=float(hit.mean()),
        spread_coverage=float(spread_hit.mean()),
        coverage_event_disagreements=int(np.count_nonzero(hit != spread_hit)),
        coverage_wilson_95=[confidence.low, confidence.high],
        mean_width=float(np.mean(widths)) if finite.all() else None,
        median_width=float(np.median(widths)) if np.isfinite(np.median(widths)) else None,
        mean_finite_width=float(np.mean(widths[finite])) if finite.any() else None,
        median_finite_width=float(np.median(widths[finite])) if finite.any() else None,
        mean_interval_score=float(np.mean(score)) if finite.all() else None,
        mean_finite_interval_score=float(np.mean(score[finite])) if finite.any() else None,
        uninformative_rate=float(frame.uninformative_interval.mean()),
        insufficient_overlap_rate=float(frame.insufficient_overlap.mean()),
        effective_calibration_sample_size=float(frame.effective_calibration_sample_size.iloc[0])
        if frame.effective_calibration_sample_size.nunique() == 1 else None,
        minimum_effective_calibration_sample_size=float(frame.effective_calibration_sample_size.min()),
    )


def write_predictions(predictions: pd.DataFrame, output: Path) -> None:
    if output.suffix.lower() not in (".csv", ".json"):
        raise ValueError("Prediction output must use .csv or .json")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".json":
        predictions.to_json(output, orient="records", indent=2, double_precision=15)
    else:
        predictions.to_csv(output, index=False)


def shift_target_truth(target: Market, truth: pd.DataFrame, shift_bps: float) -> pd.DataFrame:
    """Change target outcomes at fixed covariates and price each updated spread."""
    aligned = target.frame[["bond_id"]].merge(truth, on="bond_id", validate="one_to_one")
    if shift_bps:
        aligned["fair_spread_bps"] += shift_bps * (1 - target.features.liquidity_score.to_numpy())
        aligned["fair_clean_price"] = [pricer.clean(spread)
                                       for pricer, spread in zip(target.pricers, aligned.fair_spread_bps, strict=True)]
    return aligned


def benchmark(size: int, seed: int, coverages: tuple[float, ...], output: Path,
              regime_shift_bps: float = 0., *, split_seed: int | None = None) -> dict:
    if not np.isfinite(regime_shift_bps) or not 0 <= regime_shift_bps <= 10_000:
        raise ValueError("Regime stress must be between 0 and 10,000 bp")
    started = perf_counter()
    market_frame, truth = generate_market(size, seed)
    generated = perf_counter()
    market = prepare(market_frame, "observed_clean_price", "clean_price")
    split_seed = seed + 1 if split_seed is None else split_seed
    training, calibration, held_out = split_issuers(market, split_seed, benchmark=True)
    target = held_out.take(np.flatnonzero(np.isnan(held_out.labels)))
    if target.frame.empty:
        raise ValueError("No unlabeled test bonds. Increase benchmark size.")
    prepared = perf_counter()
    valuation = fit(training, calibration, coverages, seed)
    trained = perf_counter()
    predictions = valuation.predict(target)
    batch_time = perf_counter() - trained

    rng = np.random.default_rng(seed)
    latencies = []
    for row in rng.choice(len(target.frame), min(len(target.frame), 50), replace=False):
        example = target.take(np.array([row]))
        start = perf_counter()
        valuation.predict(example)
        latencies.append((perf_counter() - start) * 1000)

    truth = shift_target_truth(target, truth, regime_shift_bps)
    matrix = valuation.models.transform.transform(target.features)
    errors = {}
    for name, model in [("ridge", valuation.models.baseline), ("boosting", valuation.models.point)]:
        spread = model.predict(matrix)
        prices = np.array([pricer.clean(value) for pricer, value in zip(target.pricers, spread)])
        errors[name] = {
            "spread_bps": error_metrics(spread, truth.fair_spread_bps.to_numpy()),
            "clean_price": error_metrics(prices, truth.fair_clean_price.to_numpy()),
        }

    joined = predictions.merge(truth, on="bond_id", validate="many_to_one")
    intervals = []
    for (method, level), group in joined.groupby(["calibration_method", "nominal_coverage"], sort=False):
        intervals.append(dict(method=method, nominal_coverage=float(level), overall=interval_metrics(group),
                              by_liquidity={key: interval_metrics(group[group.liquidity_bucket == key])
                                            for key in BUCKETS}))

    output.mkdir(parents=True, exist_ok=True)
    write_predictions(predictions, output / "predictions.csv")
    write_predictions(predictions, output / "predictions.json")
    plot_results(intervals, errors, training, target, predictions, output)
    reporting_finished = perf_counter()
    report = dict(
        experiment=("Conditional regime stress on target truth" if regime_shift_bps
                    else "Controlled liquidity-dependent missingness"),
        regime_shift_bps=regime_shift_bps,
        seed=seed, split_seed=split_seed, population_size=size, target_count=len(target.frame),
        coverage_levels=list(coverages),
        source_train_labels=int(np.isfinite(training.labels).sum()),
        target_reference_count=int(np.isnan(training.labels).sum()),
        source_calibration_labels=valuation.calibration_count,
        liquidity_source_calibration_mean=float(calibration.features.loc[
            np.isfinite(calibration.labels), "liquidity_score"].mean()),
        liquidity_test_target_mean=float(target.features.liquidity_score.mean()),
        errors=errors, intervals=intervals,
        timing=dict(
            generation_seconds=generated - started, preparation_seconds=prepared - generated,
            training_seconds=trained - prepared, batch_inference_seconds=batch_time,
            batch_bonds_per_second=len(target.frame) / batch_time,
            single_bond_latency_ms=dict(zip(("p50", "p95", "p99"),
                                            np.percentile(latencies, [50, 95, 99]).tolist())),
            latency_sample_count=len(latencies), reporting_finished_seconds=reporting_finished - started,
        ),
        environment=dict(
            platform=platform.platform(), python=platform.python_version(), machine=platform.machine(),
            cpu=os.getenv("PROCESSOR_IDENTIFIER") or platform.processor(),
            logical_cpus=os.cpu_count(),
            threadpools=[{key: pool[key] for key in ("internal_api", "num_threads")}
                         for pool in threadpool_info()],
            dependencies={package: version(package) for package in
                          ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib", "threadpoolctl")},
        ),
    )
    report["timing"]["end_to_end_seconds"] = perf_counter() - started
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def plot_results(intervals: list, errors: dict, training, target,
                 predictions: pd.DataFrame, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(standard="#386cb0", weighted="#d6670a", mondrian="#14856a")

    def save(figure, name: str) -> None:
        figure.tight_layout()
        figure.savefig(output / f"{name}.png", dpi=150)
        plt.close(figure)

    fig, ax = plt.subplots()
    ax.plot([.7, 1.], [.7, 1.], "--", color="gray", label="Nominal")
    for method in METHODS:
        selected = sorted((row for row in intervals if row["method"] == method),
                          key=lambda row: row["nominal_coverage"])
        ax.plot([row["nominal_coverage"] for row in selected],
                [row["overall"]["clean_price_coverage"] for row in selected],
                "o-", color=colors[method], label=method)
    ax.set(xlabel="Nominal coverage", ylabel="Empirical clean-price coverage", title="Target calibration")
    ax.legend()
    save(fig, "calibration")

    level = min((row["nominal_coverage"] for row in intervals), key=lambda value: abs(value - .90))
    for field, filename, label in [
        ("clean_price_coverage", "liquidity_coverage", "Empirical coverage"),
        ("mean_finite_width", "liquidity_width", "Mean finite clean-price width"),
    ]:
        fig, ax = plt.subplots()
        for offset, method in enumerate(METHODS):
            result = next(row for row in intervals
                          if row["method"] == method and row["nominal_coverage"] == level)
            values = [result["by_liquidity"][bucket].get(field) for bucket in BUCKETS]
            ax.bar(np.arange(len(BUCKETS)) + (offset - 1) * .23,
                   [np.nan if value is None else value for value in values],
                   width=.23, color=colors[method], label=method)
        if field == "clean_price_coverage":
            ax.axhline(level, color="gray", linestyle="--", label="Nominal")
        ax.set(xticks=range(len(BUCKETS)), xticklabels=BUCKETS, xlabel="Liquidity bucket",
               ylabel=label, title=f"{level:.1%} intervals by liquidity")
        ax.legend()
        save(fig, filename)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    for ax, (field, label) in zip(axes, [("spread_bps", "Spread error (bp)"), ("clean_price", "Price error")]):
        for index, (name, values) in enumerate(errors.items()):
            ax.bar(np.arange(2) + (index - .5) * .35,
                   [values[field]["mae"], values[field]["rmse"]], width=.35, label=name)
        ax.set(xticks=range(2), xticklabels=["MAE", "RMSE"], ylabel=label)
    axes[0].legend()
    save(fig, "point_errors")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].hist(training.features.loc[np.isfinite(training.labels), "liquidity_score"],
                 bins=np.linspace(0, 1, 16), density=True, alpha=.6, label="Training source")
    axes[0].hist(target.features.liquidity_score, bins=np.linspace(0, 1, 16),
                 density=True, alpha=.6, label="Held-out target")
    axes[0].set(xlabel="Liquidity score", ylabel="Density")
    axes[0].legend()
    weights = predictions.drop_duplicates("bond_id").density_ratio.dropna()
    axes[1].hist(weights, bins=20, color=colors["weighted"])
    axes[1].axvline(1, color="gray", linestyle="--")
    axes[1].set(xlabel="Estimated target/source ratio", ylabel="Target bonds")
    save(fig, "distribution_shift")
