"""Seed-level summaries, paired comparisons and plots for the multi-seed study."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t

from .conformal import BUCKETS, METHODS

POINT_METRICS = tuple(f"{target}_{metric}" for target in ("spread_bps", "clean_price")
                      for metric in ("mae", "rmse"))
INTERVAL_FIELDS = (
    "count", "clean_price_coverage", "spread_coverage", "coverage_event_disagreements",
    "mean_width", "median_width", "mean_interval_score", "effective_calibration_sample_size",
    "uninformative_rate", "insufficient_overlap_rate",
)


def seed_statistics(values) -> dict:
    """Use independent seeds as the sampling units for a two-sided 95% t interval."""
    array = np.asarray(values, dtype=float)
    observed = array[np.isfinite(array)]
    n = len(observed)
    stats = dict(n=n, missing=len(array) - n, mean=None, sd=None, min=None, max=None,
                 ci95_low=None, ci95_high=None)
    if n:
        stats.update(mean=float(observed.mean()), min=float(observed.min()), max=float(observed.max()))
    if n > 1:
        sd = float(observed.std(ddof=1))
        half = float(t.ppf(.975, n - 1)) * sd / np.sqrt(n)
        stats.update(sd=sd, ci95_low=stats["mean"] - half, ci95_high=stats["mean"] + half)
    return stats


def per_seed_rows(reports: list[dict]) -> pd.DataFrame:
    if not reports or len({report["seed"] for report in reports}) != len(reports):
        raise ValueError("Study reports must contain distinct seeds")
    rows = []
    for report in reports:
        expected = {(method, level) for method in METHODS for level in report["coverage_levels"]}
        keys = {(row["method"], row["nominal_coverage"]) for row in report["intervals"]}
        if keys != expected or len(report["intervals"]) != len(expected):
            raise ValueError(f"Seed {report['seed']} is missing method-level results or has duplicates")
        mondrian = {row["nominal_coverage"]: row["by_liquidity"] for row in report["intervals"]
                    if row["method"] == "mondrian"}
        for result in report["intervals"]:
            overall = result["overall"]
            level = result["nominal_coverage"]
            row = dict(seed=report["seed"], split_seed=report["split_seed"],
                       method=result["method"], nominal_coverage=level,
                       target_count=report["target_count"], calibration_count=report["source_calibration_labels"],
                       end_to_end_seconds=report["timing"]["end_to_end_seconds"],
                       absolute_coverage_error=abs(overall["clean_price_coverage"] - level),
                       wilson95_low=overall["coverage_wilson_95"][0],
                       wilson95_high=overall["coverage_wilson_95"][1])
            row.update({field: overall.get(field) for field in INTERVAL_FIELDS})
            for bucket in BUCKETS:
                group = result["by_liquidity"][bucket]
                row.update({f"{bucket}_{field}": group.get(field) for field in INTERVAL_FIELDS})
                row[f"{bucket}_calibration_count"] = mondrian[level][bucket].get(
                    "effective_calibration_sample_size")
                bounds = group.get("coverage_wilson_95", (None, None))
                row[f"{bucket}_wilson95_low"], row[f"{bucket}_wilson95_high"] = bounds
            for model, scores in report["errors"].items():
                row.update({f"{model}_{target}_{metric}": value for target, metrics in scores.items()
                            for metric, value in metrics.items()})
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["seed", "nominal_coverage", "method"]).reset_index(drop=True)


def add_stats(row: dict, label: str, values) -> None:
    row.update({f"{label}_{field}": value for field, value in seed_statistics(values).items()})


def aggregate_intervals(per_seed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall, liquidity = [], []
    for (method, level), scores in per_seed.groupby(["method", "nominal_coverage"]):
        metadata = dict(method=method, nominal_coverage=level)
        row = metadata.copy()
        for field in ("clean_price_coverage", "absolute_coverage_error", "mean_width", "median_width",
                      "mean_interval_score", "effective_calibration_sample_size", "uninformative_rate",
                      "insufficient_overlap_rate"):
            add_stats(row, field, scores[field])
        overall.append(row)
        for bucket in BUCKETS:
            row = dict(**metadata, liquidity_group=bucket)
            for field in ("count", "clean_price_coverage", "mean_width", "median_width", "mean_interval_score",
                          "effective_calibration_sample_size", "uninformative_rate", "insufficient_overlap_rate",
                          "calibration_count"):
                add_stats(row, field, scores[f"{bucket}_{field}"])
            liquidity.append(row)
    return pd.DataFrame(overall), pd.DataFrame(liquidity)


def paired_comparisons(per_seed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs, point = [], []
    for level, group in per_seed.groupby("nominal_coverage"):
        baseline = group.loc[group.method == "standard"].set_index("seed", verify_integrity=True)
        for method in ("weighted", "mondrian"):
            challenger = group.loc[group.method == method].set_index("seed", verify_integrity=True)
            if set(challenger.index) != set(baseline.index):
                raise ValueError("Paired method comparisons require the same seeds")
            for outcome in ("clean_price_coverage", "mean_width", "mean_interval_score",
                            "low_clean_price_coverage", "low_mean_width", "low_mean_interval_score"):
                diff = challenger[outcome] - baseline[outcome]
                pairs.append(dict(comparison=f"{method}_minus_standard", nominal_coverage=level,
                                  outcome=outcome, **seed_statistics(diff)))
    distinct = per_seed.drop_duplicates("seed")
    for metric in POINT_METRICS:
        for model in ("ridge", "boosting"):
            point.append(dict(model=model, metric=metric, **seed_statistics(distinct[f"{model}_{metric}"])))
        diff = distinct[f"boosting_{metric}"] - distinct[f"ridge_{metric}"]
        pairs.append(dict(comparison="boosting_minus_ridge", nominal_coverage=None, outcome=metric,
                          **seed_statistics(diff), ridge_lower=int((diff > 0).sum()),
                          boosting_lower=int((diff < 0).sum()), ties=int((diff == 0).sum())))
    return pd.DataFrame(pairs), pd.DataFrame(point)


def liquidity_diagnostics(per_seed: pd.DataFrame) -> dict:
    standard_level = per_seed.loc[per_seed.nominal_coverage == .9]
    weighted = standard_level.loc[standard_level.method == "weighted"]
    weighted_retention = weighted.effective_calibration_sample_size / weighted.calibration_count
    mondrian = standard_level.loc[standard_level.method == "mondrian"]
    diagnostics = dict(weighted_ess_retention=seed_statistics(weighted_retention),
                       low_calibration_counts=seed_statistics(mondrian.low_calibration_count),
                       low_target_counts=seed_statistics(mondrian.low_count))
    for name, outcome in {
        "low_calibration_n_vs_absolute_coverage_error_spearman": (mondrian.low_clean_price_coverage - .9).abs(),
        "low_calibration_n_vs_interval_width_spearman": mondrian.low_mean_width,
    }.items():
        paired = pd.concat([mondrian.low_calibration_count, outcome], axis=1).dropna()
        diagnostics[name] = (float(spearmanr(paired.iloc[:, 0], paired.iloc[:, 1]).statistic)
                             if len(paired) > 2 and paired.nunique().min() > 1 else None)
    return diagnostics


def plot_study(overall: pd.DataFrame, liquidity: pd.DataFrame, point: pd.DataFrame, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(standard="#386cb0", weighted="#b45713", mondrian="#14856a")

    def save(fig, name: str) -> None:
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=150)
        plt.close(fig)

    for field, name, label in (
        ("clean_price_coverage", "mean_calibration", "Empirical coverage"),
        ("mean_width", "interval_width", "Mean clean-price interval width"),
        ("mean_interval_score", "interval_score", "Mean clean-price interval score"),
    ):
        fig, ax = plt.subplots()
        for method in METHODS:
            values = overall.loc[overall.method == method].sort_values("nominal_coverage")
            ax.errorbar(values.nominal_coverage, values[f"{field}_mean"],
                        yerr=values[f"{field}_sd"].astype(float), fmt="o-", capsize=3,
                        color=colors[method], label=method)
        if field == "clean_price_coverage":
            ax.plot([.79, .96], [.79, .96], "--", color="gray", label="Nominal")
        ax.set(xlabel="Nominal coverage", ylabel=label, title="Across-seed mean and standard deviation")
        ax.legend()
        save(fig, name)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, level in zip(axes, sorted(liquidity.nominal_coverage.unique()), strict=True):
        subset = liquidity.loc[liquidity.nominal_coverage == level]
        for index, method in enumerate(METHODS):
            values = subset.loc[subset.method == method].set_index("liquidity_group").loc[list(BUCKETS)]
            ax.bar(np.arange(3) + (index - 1) * .24, values.clean_price_coverage_mean,
                   yerr=values.clean_price_coverage_sd.astype(float), capsize=2,
                   width=.24, color=colors[method], label=method)
        ax.axhline(level, color="gray", linestyle="--")
        ax.set(xticks=np.arange(3), xticklabels=BUCKETS, title=f"{level:.0%} nominal")
    axes[0].set_ylabel("Empirical coverage")
    axes[0].legend()
    save(fig, "liquidity_coverage")

    fig, axes = plt.subplots(2, 2, figsize=(8, 6))
    for ax, metric in zip(axes.flat, POINT_METRICS, strict=True):
        values = point.loc[point.metric == metric]
        ax.bar(values.model, values["mean"], yerr=values.sd.astype(float), capsize=3, color=["#386cb0", "#b45713"])
        ax.set_title(metric.replace("spread_bps", "Spread (bp)").replace("clean_price", "Clean price")
                     .replace("_mae", " MAE").replace("_rmse", " RMSE"))
    save(fig, "point_errors")


def write_study(reports: list[dict], output: Path, started: float) -> dict:
    per_seed = per_seed_rows(reports)
    overall, liquidity = aggregate_intervals(per_seed)
    paired, point = paired_comparisons(per_seed)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (("per_seed_metrics", per_seed), ("aggregate_metrics", overall),
                        ("paired_comparisons", paired), ("liquidity_metrics", liquidity)):
        table.to_csv(output / f"{name}.csv", index=False)
    plot_study(overall, liquidity, point, output)
    summary = dict(
        experiment=reports[0]["experiment"], seeds=sorted(per_seed.seed.unique().tolist()),
        bonds_per_seed=reports[0]["population_size"],
        total_target_bonds=sum(row["target_count"] for row in reports),
        coverage_event_disagreements=int(per_seed.coverage_event_disagreements.sum()),
        interval_uncertainty="Two-sided 95% Student t intervals using seed-level means or paired differences.",
        within_seed_uncertainty="Wilson 95% intervals conditional on the fitted procedure for that seed.",
        interval_score_missing="A nonfinite overall width or score is omitted from that outcome only. See n and missing.",
        environment=reports[0]["environment"],
        seed_runtime_seconds=seed_statistics(per_seed.drop_duplicates("seed").end_to_end_seconds),
        diagnostics=liquidity_diagnostics(per_seed),
        aggregate=json.loads(overall.to_json(orient="records")),
        low_liquidity=json.loads(liquidity.loc[liquidity.liquidity_group == "low"].to_json(orient="records")),
        paired=json.loads(paired.to_json(orient="records")),
        point=json.loads(point.to_json(orient="records")),
        wall_seconds=perf_counter() - started,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary
