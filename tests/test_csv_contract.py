from datetime import date

import numpy as np
import pytest
from pandas.testing import assert_frame_equal

from src.data_generator import generate_market
from src.data_loader import prepare, read_csv


def test_csv_preserves_compact_iso_dates_and_text_categories(tmp_path):
    market, _ = generate_market(3, 600)
    for column in ("issue_date", "settlement_date", "maturity_date"):
        market[column] = market[column].str.replace("-", "", regex=False)
    market["rating"] = ["01", "1", "001"]
    path = tmp_path / "market.csv"
    market.to_csv(path, index=False)
    loaded = prepare(read_csv(path))
    assert loaded.features.rating.tolist() == ["01", "1", "001"]
    assert loaded.frame.settlement_date.unique().tolist() == ["2026-12-01"]


@pytest.mark.parametrize(("contents", "diagnostic"), [
    ("bond_id,zero_1y,zero_1y\nB,0.04,0.05\n", "Duplicate CSV column"),
    ("bond_id,zero_1y\nB,0.04,0.05\n", "expected 2 fields"),
    ("bond_id,zero_1y\nB\n", "expected 2 fields"),
])
def test_csv_rejects_ambiguous_headers_and_record_widths(tmp_path, contents, diagnostic):
    path = tmp_path / "ambiguous.csv"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=diagnostic):
        read_csv(path)


def test_unrecognized_optional_columns_and_unseen_monthly_schedule(tmp_path):
    market, _ = generate_market(1, 601)
    market = market.drop(columns="observed_clean_price").assign(
        issue_date="2024-02-29", settlement_date="2026-12-01", maturity_date="2030-02-28",
        coupon_frequency=12, rating="unseen-risk", sector="new-external-sector",
    )
    labeled = market.assign(latent_credit_risk=1e15, fair_spread_bps=1e6, external_note="quoted, comma")
    path = tmp_path / "extra.csv"
    labeled.to_csv(path, index=False)
    external = prepare(read_csv(path))
    assert_frame_equal(external.features, prepare(market).features)
    assert len(external.pricers[0].times) == 39
    assert np.isfinite(external.pricers[0].clean(100.))
    assert date.fromisoformat(external.frame.maturity_date.iloc[0]) == date(2030, 2, 28)


@pytest.mark.parametrize(("field", "value", "diagnostic"), [
    ("settlement_date", "2026-02-30", "Bond QC0000000"),
    ("zero_1y", "5%", "zero_1y.*number"),
    ("market_volatility", np.inf, "market_volatility must be finite"),
    ("observed_clean_price", "99%", "observed_clean_price.*clean_price.*blank"),
])
def test_bad_financial_inputs_name_the_problem(tmp_path, field, value, diagnostic):
    market, _ = generate_market(1, 602)
    market[field] = value
    path = tmp_path / "invalid.csv"
    market.to_csv(path, index=False)
    with pytest.raises(ValueError, match=diagnostic):
        prepare(read_csv(path), "observed_clean_price", "clean_price")
