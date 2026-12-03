import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from threadpoolctl import threadpool_limits

from src.cli import main
from src.data_generator import generate_market
from src.data_loader import prepare, read_csv, split_issuers
from src.models import Models
from src.pipeline import fit


@pytest.fixture(scope="module")
def snapshot():
    return generate_market(720, 247)


def test_explicit_price_and_spread_targets(snapshot):
    market, truth = snapshot
    clean = prepare(market, "observed_clean_price", "clean_price")
    source = np.flatnonzero(np.isfinite(clean.labels))
    np.testing.assert_allclose(clean.labels[source], truth.fair_spread_bps.iloc[source], atol=1e-7)
    with_dirty = market.assign(label=[p.dirty(s) for p, s in zip(clean.pricers, truth.fair_spread_bps)])
    dirty = prepare(with_dirty, "label", "dirty_price")
    np.testing.assert_allclose(dirty.labels, truth.fair_spread_bps, atol=1e-7)
    with_spread = market.assign(label=truth.fair_spread_bps)
    np.testing.assert_array_equal(prepare(with_spread, "label", "z_spread_bps").labels,
                                  truth.fair_spread_bps)
    with pytest.raises(ValueError, match="Target type"):
        prepare(market, "observed_clean_price", "price")


def test_invalid_and_leakage_inputs(snapshot):
    market, truth = snapshot
    joined = market.merge(truth, on="bond_id")
    assert_frame_equal(prepare(market).features, prepare(joined).features)
    with pytest.raises(ValueError, match="Missing required columns"):
        prepare(market.drop(columns="coupon_rate"))
    with pytest.raises(ValueError, match="bond_id must be unique"):
        prepare(pd.concat([market.iloc[:1]] * 2, ignore_index=True))
    with pytest.raises(ValueError, match="distinct"):
        prepare(market, "liquidity_score", "z_spread_bps")
    with pytest.raises(ValueError, match="integral"):
        prepare(market.assign(coupon_frequency=2.5))
    with pytest.raises(ValueError, match="one settlement snapshot"):
        mixed = market.copy()
        mixed.loc[1, "settlement_date"] = "2026-11-30"
        split_issuers(prepare(mixed), 42, benchmark=True)


def test_groups_disjoint_and_predictions_reproducible(snapshot):
    market, _ = snapshot
    # Multiple different bonds per issuer must still stay in the same partition.
    market = market.assign(issuer_id=market.index // 2)
    parsed = prepare(market, "observed_clean_price", "clean_price")
    train, calibration, evaluation = split_issuers(parsed, 42, benchmark=True)
    groups = [set(part.frame.issuer_id) for part in (train, calibration, evaluation)]
    assert sum(map(len, groups)) == len(set.union(*groups))
    evaluation = evaluation.take(np.flatnonzero(np.isnan(evaluation.labels)))
    with threadpool_limits(limits=1):
        first = fit(train, calibration, (.8, .9, .95), 42)
        second = fit(train, calibration, (.8, .9, .95), 42)
        first_output = first.predict(evaluation)
        assert_frame_equal(first_output, second.predict(evaluation))
    assert len(first.models.quantiles) == 6
    assert len(first_output) == 9 * len(evaluation.frame)
    assert (first_output.lower_clean_price <= first_output.upper_clean_price).all()


def test_crossing_quantiles_are_ordered():
    class Constant:
        def __init__(self, value):
            self.value = value

        def predict(self, matrix):
            return np.full(len(matrix), self.value)

    from src.models import tails

    low, high = tails(.9)
    models = Models(None, None, None, {low: Constant(8.), high: Constant(2.)})
    lower, upper = models.bounds(np.array([[1.]]), .9)
    np.testing.assert_array_equal(lower, [2])
    np.testing.assert_array_equal(upper, [8])


def test_cli_csv_training_json_unbounded(tmp_path, snapshot):
    market, _ = snapshot
    source_csv, target_csv = tmp_path / "source.csv", tmp_path / "target.csv"
    model, output = tmp_path / "model.joblib", tmp_path / "predictions.json"
    source = market.loc[market.observed_clean_price.notna()]
    target = market.loc[market.observed_clean_price.isna()].head(4)
    source.to_csv(source_csv, index=False)
    target.drop(columns="observed_clean_price").to_csv(target_csv, index=False)
    assert read_csv(target_csv).bond_id.tolist() == target.bond_id.tolist()
    assert main(["train", "--input", str(source_csv), "--target", "observed_clean_price",
                 "--target-type", "clean_price", "--coverage", ".999", "--model", str(model)]) == 0
    assert main(["predict", "--input", str(target_csv), "--model", str(model),
                 "--output", str(output)]) == 0
    import json

    predictions = json.loads(output.read_text())
    assert len(predictions) == 12
    assert all(row["uninformative_interval"] for row in predictions)
    assert all(row["lower_spread_bps"] is None and row["upper_clean_price"] is None
               for row in predictions)
    assert {row["reliability_status"] for row in predictions} == {"unbounded", "no_target_reference"}


def test_low_overlap_and_empty_mondrian_group(snapshot):
    market, _ = snapshot
    parsed = prepare(market, "observed_clean_price", "clean_price")
    train, calibration, evaluation = split_issuers(parsed, 42, benchmark=True)
    only_high = calibration.take(np.flatnonzero(calibration.features.liquidity_score >= 2 / 3)[:6])
    only_low = evaluation.take(np.flatnonzero(evaluation.features.liquidity_score < 1 / 3)[:4])
    with threadpool_limits(limits=1):
        predictions = fit(train, only_high, (.9,), 42).predict(only_low)
    mondrian = predictions.loc[predictions.calibration_method == "mondrian"]
    assert mondrian.uninformative_interval.all()
    assert (mondrian.effective_calibration_sample_size == 0).all()
    weighted = predictions.loc[predictions.calibration_method == "weighted"]
    assert weighted.insufficient_overlap.all()
