from pandas.testing import assert_frame_equal

from src.data_generator import generate_market


def test_controlled_market_is_deterministic_and_truth_is_separate():
    market, truth = generate_market(700, 42)
    repeat, repeat_truth = generate_market(700, 42)
    assert_frame_equal(market, repeat)
    assert_frame_equal(truth, repeat_truth)
    assert market.issuer_id.is_unique
    assert "fair_clean_price" not in market
    observed = market.observed_clean_price.notna()
    assert market.loc[observed, "liquidity_score"].mean() > market.loc[~observed, "liquidity_score"].mean()
    joined = market.loc[observed].merge(truth, on="bond_id")
    assert (joined.observed_clean_price == joined.fair_clean_price).all()
