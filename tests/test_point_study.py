import json

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from threadpoolctl import threadpool_limits

from src import point_report, point_study
from src.data_generator import generate_market


def test_generator_preserves_default_and_matches_opt_in_interactions():
    original, truth = generate_market(200, 300)
    explicitly_original, same_truth = generate_market(200, 300, scenario="original")
    nonlinear, nonlinear_truth = generate_market(200, 300, scenario="nonlinear")
    assert_frame_equal(original, explicitly_original, check_exact=True)
    assert_frame_equal(truth, same_truth, check_exact=True)
    assert_frame_equal(original.drop(columns="observed_clean_price"),
                       nonlinear.drop(columns="observed_clean_price"), check_exact=True)
    assert original.observed_clean_price.isna().equals(nonlinear.observed_clean_price.isna())
    rating = original.rating.map({"AAA": 0, "AA": 1, "A": 2, "BBB": 3, "BB": 4})
    years = (pd.to_datetime(original.maturity_date) - pd.to_datetime(original.settlement_date)).dt.days / 365
    duration = years / (years + 5)
    sector = original.sector.map({"financials": -7., "industrial": 14., "utility": -10., "technology": 20.})
    expected = (80 * (rating / 4) ** 2 * duration
                + 75 * (1 - original.liquidity_score) ** 2 * (original.market_volatility - .06) / .32
                + sector * duration)
    np.testing.assert_allclose(nonlinear_truth.fair_spread_bps - truth.fair_spread_bps, expected, atol=1e-10)
    with pytest.raises(ValueError, match="Unsupported market scenario"):
        generate_market(4, 1, scenario="undefined")


def test_experiment_partitions_before_opening_labels():
    market, truth = generate_market(480, 200)
    challenged = market.merge(truth, on="bond_id", validate="one_to_one").assign(observed_clean_price=1.)
    roles = point_study.experimental_roles(market, 200)
    challenged_roles = point_study.experimental_roles(challenged, 200)
    issuers = [set(role.frame.issuer_id) for role in roles]
    assert all(issuers) and sum(map(len, issuers)) == len(set.union(*issuers)) == 480
    for first, second in zip(roles, challenged_roles, strict=True):
        assert np.isnan(first.labels).all()
        assert_frame_equal(first.features, second.features, check_exact=True)


def test_freeze_uses_full_training_validation_spread_mae_only():
    validation = pd.DataFrame([
        {"train_fraction": 1., "model": "ridge", "spread_bps_mae": 4., "clean_price_mae": 9.},
        {"train_fraction": 1., "model": "boosting", "spread_bps_mae": 5., "clean_price_mae": 2.},
        {"train_fraction": .5, "model": "boosting", "spread_bps_mae": 0., "clean_price_mae": 0.},
    ])
    assert point_study.select_point_model(validation)["chosen_model"] == "ridge"
    assert set(point_study.DEVELOPMENT_SEEDS).isdisjoint(point_study.EVALUATION_SEEDS)


def test_research_runner_locks_selection_before_held_out_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(point_study, "SIZE", 480)
    monkeypatch.setattr(point_study, "DEVELOPMENT_SEEDS", (200,))
    monkeypatch.setattr(point_study, "EVALUATION_SEEDS", (300,))
    observed_prices = point_study.observed_prices
    evaluate_population = point_study.evaluate_population
    opened_before_lock = []

    def record_prices(part, market):
        if not (tmp_path / "selection.json").exists():
            opened_before_lock.append(len(part.frame))
        return observed_prices(part, market)

    def check_lock(market, truth, seed, chosen):
        lock = json.loads((tmp_path / "selection.json").read_text())
        assert lock["development_seeds"] == [200] and lock["evaluation_seeds"] == [300]
        assert lock["chosen_model"] == chosen
        return evaluate_population(market, truth, seed, chosen)

    monkeypatch.setattr(point_study, "observed_prices", record_prices)
    monkeypatch.setattr(point_study, "evaluate_population", check_lock)
    with threadpool_limits(limits=1):
        point_study.run_study(tmp_path)
    assert opened_before_lock == [180, 60, 180, 60]
    populations = pd.read_csv(tmp_path / "population_diagnostics.csv")
    assert populations.cohort_sha256.nunique() == 1
    assert (tmp_path / "point_error_comparison.png").exists()
    assert (tmp_path / "interval_checks.csv").exists()
    scores = pd.read_csv(tmp_path / "per_seed_model_comparison.csv")
    overall = scores.loc[scores.liquidity_group == "overall"]
    assert len(overall) == 4 and overall.target_count.nunique() == 1


def test_cross_scenario_gap_is_paired_by_seed():
    rows = []
    for scenario, gaps in (("original", [1., 2.]), ("nonlinear", [-1., 1.])):
        for seed, gap in zip((301, 300), gaps, strict=True):
            for model, score in (("ridge", 10.), ("boosting", 10. + gap)):
                rows.append(dict(scenario=scenario, seed=seed, liquidity_group="overall", model=model,
                                 **{metric: score for metric in point_report.POINT_METRICS}))
    paired = point_report.paired_points(pd.DataFrame(rows))
    delta = paired.query("comparison == 'nonlinear_minus_original_gap'")
    assert (delta["mean"] == -1.5).all()
    assert (delta.n == 2).all()
