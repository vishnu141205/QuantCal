"""Summarize the point-estimator experiment at the seed level."""

from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import pandas as pd
from threadpoolctl import threadpool_info

from .study_report import POINT_METRICS, add_stats, seed_statistics

PERFORMANCE_FIELDS = ("preprocess_seconds", "training_seconds", "batch_seconds",
                      "single_bond_p50_ms", "single_bond_p95_ms", "feature_columns",
                      "ridge_coefficients", "ridge_alpha", "boosting_iterations",
                      "boosting_leaf_limit", "boosting_min_samples_leaf")


def aggregate_points(points: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario, liquidity, model), group in points.groupby(["scenario", "liquidity_group", "model"]):
        row = dict(scenario=scenario, liquidity_group=liquidity, model=model,
                   seeds=group.seed.nunique(), target_bonds=int(group.target_count.sum()))
        for field in (*POINT_METRICS, "training_count"):
            add_stats(row, field, group[field])
        if liquidity == "overall":
            for field in PERFORMANCE_FIELDS:
                add_stats(row, field, group[field])
        rows.append(row)
    return pd.DataFrame(rows)


def paired_points(points: pd.DataFrame) -> pd.DataFrame:
    rows, gaps = [], {}
    for (scenario, liquidity), group in points.groupby(["scenario", "liquidity_group"]):
        for metric in POINT_METRICS:
            paired = group.pivot(index="seed", columns="model", values=metric)
            diff = paired.boosting - paired.ridge
            gaps[scenario, liquidity, metric] = diff
            rows.append(dict(comparison="boosting_minus_ridge", scenario=scenario, liquidity_group=liquidity,
                             metric=metric, **seed_statistics(diff), ridge_wins=int((diff > 0).sum()),
                             boosting_wins=int((diff < 0).sum()), ties=int((diff == 0).sum())))
    for (_, liquidity, metric), nonlinear in ((key, value) for key, value in gaps.items() if key[0] == "nonlinear"):
        delta = nonlinear - gaps["original", liquidity, metric]
        rows.append(dict(comparison="nonlinear_minus_original_gap", scenario="paired_scenarios",
                         liquidity_group=liquidity, metric=metric, **seed_statistics(delta)))
    return pd.DataFrame(rows)


def plot_comparison(aggregate: pd.DataFrame, outside: pd.DataFrame, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax, metric in zip(axes.flat, POINT_METRICS, strict=True):
        for index, model in enumerate(("ridge", "boosting")):
            table = aggregate.query("liquidity_group == 'overall' and model == @model").set_index("scenario")
            table = table.loc[["original", "nonlinear"]]
            ax.bar(np.arange(2) + (index - .5) * .35, table[f"{metric}_mean"], width=.35,
                   yerr=table[f"{metric}_sd"].to_numpy(dtype=float, na_value=np.nan), capsize=4, label=model)
        ax.set(xticks=[0, 1], xticklabels=["Original", "Nonlinear"], title=metric.replace("_", " "))
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output / "point_error_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True)
    for ax, (scenario, group) in zip(axes, outside.groupby("scenario"), strict=True):
        for method, values in group.groupby("method"):
            ax.plot(values.nominal_coverage, 100 * values.mean_outside_rate, "o-", label=method)
        ax.set(title=scenario.capitalize(), xlabel="Nominal coverage", ylabel="Selected points outside (%)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output / "point_outside_intervals.png", dpi=150)
    plt.close(fig)


def records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records", double_precision=15))


def write_report(output: Path, points: pd.DataFrame, outside: pd.DataFrame, populations: pd.DataFrame,
                 validation: pd.DataFrame, selection: dict, premia: dict, started: float) -> dict:
    aggregate = aggregate_points(points)
    paired = paired_points(points)
    outside_summary = outside.groupby(["scenario", "method", "nominal_coverage"], as_index=False).agg(
        points_outside=("points_outside", "sum"), count=("count", "sum"),
        mean_outside_rate=("outside_rate", "mean"), mean_spread_coverage=("spread_coverage", "mean"),
    )
    validation_summary = validation.groupby(["scenario", "train_fraction", "model"], as_index=False)[
        [*POINT_METRICS, "training_count", "validation_count"]].mean()
    for name, table in (
        ("per_seed_model_comparison", points), ("aggregate_model_comparison", aggregate),
        ("paired_comparisons", paired), ("per_seed_interval_checks", outside),
        ("interval_checks", outside_summary), ("population_diagnostics", populations),
        ("validation_aggregate", validation_summary),
    ):
        table.to_csv(output / f"{name}.csv", index=False)
    config = dict(
        seed_protocol="Development 200–209, evaluation 300–319; four issuer-disjoint roles.",
        bonds_per_population=6000,
        original_mean_bps="32 + 17*k^1.6 + 22*log(1+t) + sector + 90*(1-L)^1.7 + 115*v + 30*v*k",
        original_sector_offsets_bps=[0, 16, -9, 25],
        nonlinear_addition_bps="80*(k/4)^2*d + 75*(1-L)^2*((v-.06)/.32) + beta_sector*d; d=t/(t+5)",
        nonlinear_coefficients=premia,
        sector_order=["financials", "industrial", "utility", "technology"],
        noise_sd_bps="8 + 36*(1-L)^2 + 4*k + 25*v",
        label_probability="0.08 + 0.84*L for both scenarios",
        variables=dict(k="rating index AAA=0 through BB=4", t="remaining years",
                       L="observed liquidity", v="observable volatility"),
    )
    (output / "generator_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    plot_comparison(aggregate, outside_summary, output)
    summary = dict(
        selection=selection, evaluation_seed_count=int(populations.seed.nunique()),
        targets_by_scenario=populations.groupby("scenario").target_count.sum().to_dict(),
        overall=records(aggregate.loc[aggregate.liquidity_group == "overall"]),
        paired_overall=records(paired.loc[paired.liquidity_group == "overall"]),
        validation=records(validation_summary),
        interval_checks=records(outside_summary),
        diagnostics=records(populations.groupby("scenario", as_index=False).agg(
            liquidity_below_training_min_share=("liquidity_below_training_min_share", "mean"),
            train_liquidity_median=("training_liquidity_median", "mean"),
            target_liquidity_median=("target_liquidity_median", "mean"),
            min_spread_bps=("min_true_spread_bps", "min"), max_spread_bps=("max_true_spread_bps", "max"))),
        uncertainty="Unadjusted 95% Student t intervals on seed-level paired differences.",
        inference_timing="Model prediction and cash-flow pricing on prepared inputs; excludes encoding.",
        environment=dict(platform=platform.platform(), python=platform.python_version(),
                         threads=[{key: pool[key] for key in ("internal_api", "num_threads")}
                                  for pool in threadpool_info()],
                         dependencies={name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")}),
        wall_seconds=perf_counter() - started,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary
