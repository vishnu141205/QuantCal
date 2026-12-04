import json
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from src import stress_study
from src.cli import main
from src.data_generator import generate_market
from src.evaluation import shift_target_truth
from src.stress_report import reliability_tables


def test_matched_hidden_selection_keeps_truth_and_features_separate():
    control, hidden, truth = stress_study.matched_markets(400, 400)
    same_control, same_hidden, same_truth = stress_study.matched_markets(400, 400)
    assert_frame_equal(control.features, hidden.features, check_exact=True)
    assert_frame_equal(control.frame, hidden.frame, check_exact=True)
    assert_frame_equal(truth, same_truth, check_exact=True)
    np.testing.assert_array_equal(control.labels, same_control.labels)
    np.testing.assert_array_equal(hidden.labels, same_hidden.labels)
    assert set(truth.columns) - {"bond_id"} == {"latent_credit_risk", "fair_spread_bps", "fair_clean_price"}
    assert set(truth.columns).isdisjoint(control.features.columns)
    rng = np.random.default_rng(np.random.SeedSequence(400, spawn_key=(6,)))
    risk, uniforms = rng.uniform(-1., 1., size=400), rng.random(400)
    probability = .08 + .84 * control.features.liquidity_score.to_numpy()
    np.testing.assert_array_equal(np.isfinite(control.labels), uniforms < probability)
    np.testing.assert_array_equal(np.isfinite(hidden.labels), uniforms < expit(logit(probability) - 2 * risk))
    shared = np.isfinite(control.labels) & np.isfinite(hidden.labels)
    assert shared.any() and np.any(np.isfinite(control.labels) != np.isfinite(hidden.labels))
    np.testing.assert_allclose(control.labels[shared], truth.fair_spread_bps.to_numpy()[shared], atol=1e-7)
    np.testing.assert_array_equal(control.labels[shared], hidden.labels[shared])


def test_hidden_truth_and_proxies_do_not_participate_in_fitting():
    _, market, truth = stress_study.matched_markets(600, 401)
    features = market.features.assign(latent_credit_risk=truth.latent_credit_risk,
                                      latent_risk_proxy=truth.fair_spread_bps,
                                      fair_clean_price=truth.fair_clean_price)
    challenged = replace(market, features=features)
    with threadpool_limits(limits=1):
        baseline = stress_study.forecast_market(market, 401, 13)
        challenged_forecast = stress_study.forecast_market(challenged, 401, 13)
    assert_frame_equal(baseline.predictions, challenged_forecast.predictions, check_exact=True)
    issuers = [set(part.frame.issuer_id) for part in (baseline.training, baseline.calibration, baseline.target)]
    assert sum(map(len, issuers)) == len(set.union(*issuers))
    assert np.isnan(baseline.target.labels).all()
    changed = shift_target_truth(baseline.target, truth, 80.)
    original = shift_target_truth(baseline.target, truth, 0.)
    np.testing.assert_allclose(changed.fair_spread_bps - original.fair_spread_bps,
                               80. * (1 - baseline.target.features.liquidity_score))
    pd.testing.assert_series_equal(original.latent_credit_risk, changed.latent_credit_risk)


def test_operational_estimator_metadata_preserves_calibration(tmp_path):
    market, _ = generate_market(640, 402)
    source, probe = tmp_path / "input.csv", tmp_path / "probe.csv"
    market.to_csv(source, index=False)
    market.head(10).to_csv(probe, index=False)
    preds = []
    for name in ("boosting", "ridge"):
        artifact, output = tmp_path / f"{name}.joblib", tmp_path / f"{name}.csv"
        assert main(["train", "--input", str(source), "--target", "observed_clean_price",
                     "--target-type", "clean_price", "--coverage", ".9", "--point-estimator", name,
                     "--model", str(artifact)]) == 0
        assert joblib.load(artifact).point_estimator == name
        assert main(["predict", "--input", str(probe), "--model", str(artifact), "--output", str(output)]) == 0
        frame = pd.read_csv(output)
        assert frame.point_estimator.eq(name).all()
        assert frame.point_outside_interval.equals(~frame.estimated_z_spread_bps.between(
            frame.lower_spread_bps, frame.upper_spread_bps))
        preds.append(frame)
    interval_columns = ["bond_id", "lower_spread_bps", "upper_spread_bps", "lower_clean_price",
                        "upper_clean_price", "calibration_method"]
    assert_frame_equal(preds[0][interval_columns], preds[1][interval_columns], check_exact=True)
    assert not preds[0].estimated_z_spread_bps.equals(preds[1].estimated_z_spread_bps)


def test_reliability_screen_can_be_clear_when_coverage_fails():
    frame = pd.DataFrame(dict(method=["weighted", "weighted"], seed=[400, 401],
                              scenario=["hidden_selection"] * 2, nominal_coverage=[.9, .9],
                              clean_price_coverage=[.8, .85], low_clean_price_coverage=[.7, .8],
                              insufficient_overlap_rate=[0., .01], uninformative_rate=[0., 0.],
                              effective_calibration_sample_size=[420., 450.], calibration_count=[700, 700]))
    rows, summary = reliability_tables(frame)
    np.testing.assert_array_equal(rows.clear_diagnostics_with_shortfall, [True, False])
    assert summary.clear_diagnostics_with_shortfall_seeds.iloc[0] == 1


def test_stress_report_scores_fixed_intervals_and_keeps_truth_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(stress_study, "SEEDS", (400,))
    monkeypatch.setattr(stress_study, "SIZE", 600)
    with threadpool_limits(limits=1):
        stress_study.run_study(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["coverage_event_disagreements"] == 0
    assert len(summary["aggregate"]) == 27
    assert summary["targets_by_scenario"]["observable_selection"] == summary["targets_by_scenario"]["regime_shift"]
    seed_dir = tmp_path / "seeds" / "seed-400"
    assert (seed_dir / "evaluation_only" / "latent_truth.csv").exists()
    for scenario in ("observable_selection", "hidden_selection"):
        forecasts = pd.read_csv(seed_dir / f"{scenario}_predictions.csv")
        assert "latent_credit_risk" not in forecasts
        assert forecasts.point_estimator.eq("ridge").all()
    pairs = pd.read_csv(tmp_path / "cross_scenario_comparisons.csv")
    widths = pairs.query("scenario == 'regime_shift' and outcome == 'mean_width'")
    assert (widths.n + widths.missing).eq(1).all()
    assert widths.loc[widths.n == 1, "mean"].eq(0.).all()
    assert widths.loc[widths.n == 0, "mean"].isna().all()
    assert not (seed_dir / "regime_shift_predictions.csv").exists()
