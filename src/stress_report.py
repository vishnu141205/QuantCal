"""Seed-paired reports and reliability diagnostics for the stress study."""

import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info

from .conformal import BUCKETS, METHODS
from .covariate_shift import MIN_ESS
from .stress_study import HIDDEN, OBSERVED, REGIME
from .study_report import add_stats, aggregate_intervals, paired_comparisons, per_seed_rows, seed_statistics

SCENARIOS = (OBSERVED, HIDDEN, REGIME)
COVERAGE_SHORTFALL = .05


def analyze_reports(reports: list[dict]) -> tuple[pd.DataFrame, ...]:
    raw, aggregate, liquidity, paired, points = [], [], [], [], []
    for scenario in SCENARIOS:
        selected = [report for report in reports if report["scenario"] == scenario]
        per_seed = per_seed_rows(selected)
        extra = pd.DataFrame([
            dict(seed=report["seed"], method=row["method"], nominal_coverage=row["nominal_coverage"],
                 target_reference_count=report["target_reference_count"],
                 source_train_labels=report["source_train_labels"],
                 mean_realized_shift_bps=report["mean_realized_shift_bps"],
                 min_realized_shift_bps=report["min_realized_shift_bps"],
                 max_realized_shift_bps=report["max_realized_shift_bps"],
                 common_target_coverage=row["common_target_coverage"],
                 common_target_count=row["common_target_count"], point_outside_rate=row["point_outside_rate"])
            for report in selected for row in report["intervals"]
        ])
        per_seed = per_seed.merge(extra, on=["seed", "method", "nominal_coverage"], validate="one_to_one")
        summary, groups = aggregate_intervals(per_seed)
        counts = []
        for (method, level), rows in per_seed.groupby(["method", "nominal_coverage"]):
            count_row = dict(method=method, nominal_coverage=level)
            for field in ("source_train_labels", "target_count", "calibration_count", "target_reference_count",
                          "common_target_count", "point_outside_rate"):
                add_stats(count_row, field, rows[field])
            counts.append(count_row)
        summary = summary.merge(pd.DataFrame(counts), on=["method", "nominal_coverage"], validate="one_to_one")
        contrasts, errors = paired_comparisons(per_seed)
        for destination, frame in (
            (raw, per_seed), (aggregate, summary), (liquidity, groups), (paired, contrasts), (points, errors),
        ):
            destination.append(frame.assign(scenario=scenario))
    all_rows = pd.concat(raw, ignore_index=True)
    return (all_rows, pd.concat(aggregate, ignore_index=True), pd.concat(liquidity, ignore_index=True),
            pd.concat(paired, ignore_index=True), pd.concat(points, ignore_index=True))


def cross_scenario_pairs(raw: pd.DataFrame) -> pd.DataFrame:
    result = []
    for (method, level), group in raw.groupby(["method", "nominal_coverage"]):
        control = group.loc[group.scenario == OBSERVED].set_index("seed", verify_integrity=True)
        for scenario in (HIDDEN, REGIME):
            stress = group.loc[group.scenario == scenario].set_index("seed", verify_integrity=True)
            if set(stress.index) != set(control.index):
                raise ValueError("Cross-scenario contrasts require matched seeds")
            stress = stress.reindex(control.index)
            if scenario == REGIME:
                if (not np.array_equal(stress.target_count, control.target_count)
                        or not np.array_equal(stress.mean_width.to_numpy(dtype=float, na_value=np.nan),
                                              control.mean_width.to_numpy(dtype=float, na_value=np.nan),
                                              equal_nan=True)):
                    raise ValueError("Regime outcomes must be scored against the original intervals")
            fields = ("clean_price_coverage", "low_clean_price_coverage", "mean_width", "mean_interval_score")
            if scenario == HIDDEN:
                if not np.array_equal(stress.common_target_count, control.common_target_count):
                    raise ValueError("Shared target comparisons require the same cohort size")
                fields = (*fields, "common_target_coverage")
            for field in fields:
                result.append(dict(scenario=scenario, comparison=f"{scenario}_minus_{OBSERVED}",
                                   method=method, nominal_coverage=level, outcome=field,
                                   cohort=("shared_unlabeled_ids" if field == "common_target_coverage"
                                           else "fixed_control_target" if scenario == REGIME
                                           else "scenario_specific_unlabeled"),
                                   **seed_statistics(stress[field] - control[field])))
    return pd.DataFrame(result)


def reliability_tables(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    observed = raw.loc[raw.method == "weighted", [
        "seed", "scenario", "nominal_coverage", "clean_price_coverage", "low_clean_price_coverage",
        "insufficient_overlap_rate", "uninformative_rate", "effective_calibration_sample_size", "calibration_count",
    ]].copy()
    observed["ess_retention"] = observed.effective_calibration_sample_size / observed.calibration_count
    observed["diagnostics_clear"] = ((observed.effective_calibration_sample_size >= MIN_ESS)
                                    & observed.insufficient_overlap_rate.eq(0)
                                    & observed.uninformative_rate.eq(0))
    observed["coverage_shortfall_at_least_five_pp"] = (
        observed.nominal_coverage - observed.clean_price_coverage >= COVERAGE_SHORTFALL)
    observed["clear_diagnostics_with_shortfall"] = observed.diagnostics_clear & observed.coverage_shortfall_at_least_five_pp
    aggregate = []
    for (scenario, level), rows in observed.groupby(["scenario", "nominal_coverage"]):
        row = dict(scenario=scenario, nominal_coverage=level, seeds=len(rows),
                   clear_diagnostics_seeds=int(rows.diagnostics_clear.sum()),
                   shortfall_seeds=int(rows.coverage_shortfall_at_least_five_pp.sum()),
                   clear_diagnostics_with_shortfall_seeds=int(rows.clear_diagnostics_with_shortfall.sum()))
        for field in ("ess_retention", "effective_calibration_sample_size", "insufficient_overlap_rate",
                      "uninformative_rate"):
            add_stats(row, field, rows[field])
        aggregate.append(row)
    return observed, pd.DataFrame(aggregate)


def plot_stress(overall: pd.DataFrame, liquidity: pd.DataFrame, reliability: pd.DataFrame, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {OBSERVED: "Observable selection", HIDDEN: "Hidden selection", REGIME: "Regime shift"}
    colors = dict(standard="#386cb0", weighted="#b45713", mondrian="#14856a")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, scenario in zip(axes, SCENARIOS, strict=True):
        values = overall.loc[overall.scenario == scenario]
        for method in METHODS:
            table = values.loc[values.method == method].sort_values("nominal_coverage")
            ax.errorbar(table.nominal_coverage, table.clean_price_coverage_mean,
                        yerr=table.clean_price_coverage_sd.to_numpy(dtype=float, na_value=np.nan),
                        fmt="o-", color=colors[method], label=method, capsize=3)
        ax.plot([.79, .96], [.79, .96], "--", color="gray")
        ax.set(title=names[scenario], xlabel="Nominal coverage")
    axes[0].set_ylabel("Mean coverage and across-seed SD")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output / "stress_calibration.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, scenario in zip(axes, SCENARIOS, strict=True):
        values = liquidity.loc[(liquidity.scenario == scenario) & liquidity.nominal_coverage.eq(.9)]
        for index, method in enumerate(METHODS):
            row = values.loc[values.method == method].set_index("liquidity_group").loc[list(BUCKETS)]
            ax.bar(np.arange(3) + (index - 1) * .24, row.clean_price_coverage_mean,
                   color=colors[method], label=method, width=.24)
        ax.axhline(.9, color="gray", linestyle="--")
        ax.set(title=names[scenario], xticks=np.arange(3), xticklabels=BUCKETS)
    axes[0].set_ylabel("Empirical coverage at 90% nominal")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output / "stress_liquidity_coverage.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for scenario in SCENARIOS:
        table = reliability.loc[(reliability.scenario == scenario) & reliability.nominal_coverage.eq(.9)]
        ax.scatter(table.ess_retention, table.clean_price_coverage, label=names[scenario], alpha=.7)
    ax.axhline(.9, color="gray", linestyle="--")
    ax.set(xlabel="Weighted ESS / calibration count", ylabel="Empirical coverage at 90% nominal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "ess_and_coverage.png", dpi=150)
    plt.close(fig)


def records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records", double_precision=15))


def write_report(output: Path, reports: list[dict], labels: pd.DataFrame,
                 risks: pd.DataFrame, started: float) -> dict:
    raw, aggregate, liquidity, paired, points = analyze_reports(reports)
    cross = cross_scenario_pairs(raw)
    reliability, reliability_summary = reliability_tables(raw)
    labels = pd.concat([labels, labels.loc[labels.scenario == OBSERVED].assign(scenario=REGIME)], ignore_index=True)
    risks = pd.concat([risks, risks.loc[risks.scenario == OBSERVED].assign(scenario=REGIME)], ignore_index=True)
    label_summary = labels.groupby(["scenario", "liquidity_group"], as_index=False)[
        ["count", "observed_count", "observed_rate"]].mean()
    risk_summary = risks.groupby(["scenario", "role", "liquidity_group"], as_index=False)[
        ["count", "risk_mean", "risk_sd", "p10", "p50", "p90"]].mean()
    for name, df in (
        ("per_seed_metrics", raw), ("aggregate_metrics", aggregate), ("liquidity_metrics", liquidity),
        ("paired_comparisons", paired), ("cross_scenario_comparisons", cross), ("point_errors", points),
        ("reliability_per_seed", reliability), ("reliability_summary", reliability_summary),
        ("label_availability_per_seed", labels), ("label_availability", label_summary),
        ("latent_risk_per_seed", risks), ("latent_risk_summary", risk_summary),
    ):
        df.to_csv(output / f"{name}.csv", index=False)
    plot_stress(aggregate, liquidity, reliability, output)
    counts = raw.drop_duplicates(["scenario", "seed"]).groupby("scenario").target_count.sum().to_dict()
    summary = dict(
        scenarios=list(SCENARIOS), seeds=sorted(raw.seed.unique().tolist()),
        targets_by_scenario=counts, total_interval_forecasts=int(raw.target_count.sum()),
        coverage_event_disagreements=int(raw.coverage_event_disagreements.sum()),
        uncertainty="Unadjusted two-sided 95% Student t intervals across seeds or seed-paired differences.",
        reliability_screen="Clear means weighted ESS at least 20 with no overlap or uninformative flags. "
                           "A shortfall is empirical coverage at least five percentage points below nominal.",
        aggregate=records(aggregate), liquidity=records(liquidity), cross_scenario=records(cross),
        within_scenario_pairs=records(paired), reliability=records(reliability_summary),
        label_availability=records(label_summary), latent_risk=records(risk_summary), point_errors=records(points),
        environment=dict(platform=platform.platform(), python=platform.python_version(),
                         threadpools=[dict(internal_api=pool["internal_api"], num_threads=pool["num_threads"])
                                      for pool in threadpool_info()]),
        wall_seconds=perf_counter() - started,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary
