import json
from time import perf_counter

import numpy as np
import pytest

from src import multiseed
from src.conformal import BUCKETS, METHODS
from src.study_report import aggregate_intervals, paired_comparisons, per_seed_rows, seed_statistics, write_study


def fake_report(seed):
    group = dict(count=2, clean_price_coverage=.5, spread_coverage=.5, coverage_event_disagreements=0,
                 coverage_wilson_95=[.1, .9], mean_width=4., median_width=3., mean_interval_score=5.,
                 effective_calibration_sample_size=2., uninformative_rate=0., insufficient_overlap_rate=0.)
    rows = []
    for level in (.8, .9, .95):
        for index, method in enumerate(METHODS):
            adjustment = .01 * (seed - 100) * (index + 1)
            overall = dict(group, count=6, clean_price_coverage=level - .03 + adjustment,
                           effective_calibration_sample_size=5., mean_width=4. + index)
            rows.append(dict(method=method, nominal_coverage=level, overall=overall,
                             by_liquidity={bucket: dict(group, clean_price_coverage=.5 + adjustment)
                                           for bucket in BUCKETS}))
    return dict(seed=seed, split_seed=seed + 100_000, population_size=100, target_count=6,
                source_calibration_labels=6, coverage_levels=[.8, .9, .95], intervals=rows,
                timing={"end_to_end_seconds": 1.}, experiment="synthetic fixture", environment={},
                errors={model: {target: dict(mae=score, rmse=score + 1)
                                for target in ("spread_bps", "clean_price")}
                        for model, score in (("ridge", 2.), ("boosting", 3.))})


def test_seed_intervals_keep_missingness_and_use_sample_standard_deviation():
    values = seed_statistics([1., None, 2., np.inf, 3.])
    assert values["n"] == 3 and values["missing"] == 2
    assert values["mean"] == values["sd"] + 1 == 2
    assert values["ci95_low"] == pytest.approx(-.4841377)
    assert values["ci95_high"] == pytest.approx(4.4841377)
    assert seed_statistics([1.])["ci95_high"] is None


def test_aggregation_preserves_seed_grain_and_pairs_by_seed():
    reports = [fake_report(seed) for seed in (102, 100, 101)]
    frame = per_seed_rows(reports)
    overall, liquidity = aggregate_intervals(frame)
    assert len(frame) == 27 and len(overall) == 9 and len(liquidity) == 27
    standard = overall.query("method == 'standard' and nominal_coverage == .9").iloc[0]
    assert standard.clean_price_coverage_mean == pytest.approx(.88)
    assert standard.absolute_coverage_error_mean == pytest.approx(.02)
    pairs, points = paired_comparisons(frame)
    pair = pairs.query("comparison == 'weighted_minus_standard' and nominal_coverage == .9 "
                       "and outcome == 'clean_price_coverage'").iloc[0]
    assert pair["mean"] == pytest.approx(.01)
    assert pair["sd"] == pytest.approx(.01)
    assert len(points) == 8
    ridge = pairs.query("comparison == 'boosting_minus_ridge'")
    assert (ridge.ridge_lower == 3).all()


def test_reporting_writes_all_artifacts(tmp_path):
    reports = [fake_report(seed) for seed in (100, 101, 102)]
    summary = write_study(reports, tmp_path, perf_counter())
    assert summary["total_target_bonds"] == 18
    assert json.loads((tmp_path / "summary.json").read_text())["coverage_event_disagreements"] == 0
    assert {file.stem for file in tmp_path.glob("*.csv")} == {
        "per_seed_metrics", "aggregate_metrics", "paired_comparisons", "liquidity_metrics",
    }
    assert {file.stem for file in tmp_path.glob("*.png")} == {
        "mean_calibration", "liquidity_coverage", "interval_width", "interval_score", "point_errors",
    }


def test_study_uses_distinct_split_streams_and_stops_on_first_mismatch(tmp_path, monkeypatch):
    calls = []

    def fake_benchmark(size, seed, coverages, output, *, split_seed):
        calls.append((seed, split_seed))
        report = fake_report(seed)
        if seed == 102:
            report["intervals"][0]["overall"]["coverage_event_disagreements"] = 1
        return report

    monkeypatch.setattr(multiseed, "benchmark", fake_benchmark)
    with pytest.raises(RuntimeError, match="Seed 102.*coverage mismatches"):
        multiseed.collect(tmp_path, seeds=(100, 101, 102, 103), size=100)
    assert [seed for seed, _ in calls] == [100, 101, 102]
    splits = {split for _, split in calls}
    assert len(splits) == 3 and splits.isdisjoint(range(100, 104))
