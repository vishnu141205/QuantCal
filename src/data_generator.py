"""Controlled covariate shift with fair-value truth isolated from market inputs."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .bond_pricing import Bond, Pricer, ZeroCurve, shift_months
from .config import CURVE_COLUMNS, CURVE_TENORS

MARKET_SCENARIOS = ("original", "nonlinear")
NONLINEAR_PREMIA = {
    "credit_maturity_bps": 80.,
    "liquidity_volatility_bps": 75.,
    "sector_maturity_bps": (-7., 14., -10., 20.),
    "maturity_scale_years": 5.,
}


def generate_market(size: int, seed: int, *, scenario: str = "original") -> tuple[pd.DataFrame, pd.DataFrame]:
    if size < 1:
        raise ValueError("Market size must be positive")
    if scenario not in MARKET_SCENARIOS:
        raise ValueError(f"Unsupported market scenario {scenario!r}")
    rng = np.random.default_rng(seed)
    market, truth = [], []
    settlement = date(2026, 12, 1)
    for index in range(size):
        # One bond per independent issuer in this experiment.
        rating_index = int(rng.choice(5, p=[.12, .24, .31, .23, .10]))
        rating = ("AAA", "AA", "A", "BBB", "BB")[rating_index]
        sector_index = int(rng.integers(0, 4))
        sector = ("financials", "industrial", "utility", "technology")[sector_index]
        liquidity = float(rng.beta(2.1, 2.0))
        maturity = settlement + timedelta(days=int(rng.integers(100, 365 * 24)))
        frequency = int(rng.choice([1, 2, 4]))
        issue = shift_months(maturity, -12 * (1 + (maturity - settlement).days // 365))
        if issue > settlement:
            issue = shift_months(maturity, -12 * (2 + (maturity - settlement).days // 365))
        coupon = float(np.clip(.034 + .008 * rating_index + rng.normal(0, .008), 0, .15))
        day_count = str(rng.choice(["ACT/365F", "30E/360"]))
        volatility = float(rng.uniform(0.06, 0.38))
        slope = float(rng.uniform(-.006, .018))
        level = float(rng.uniform(.025, .061))
        rates = tuple(level + slope * (1 - np.exp(-tenor / 5)) for tenor in CURVE_TENORS)
        years = (maturity - settlement).days / 365
        mean_spread = (32 + 17 * rating_index ** 1.6 + 22 * np.log1p(years)
                       + (0, 16, -9, 25)[sector_index] + 90 * (1 - liquidity) ** 1.7
                       + 115 * volatility + 30 * volatility * rating_index)
        if scenario == "nonlinear":
            maturity_factor = years / (years + NONLINEAR_PREMIA["maturity_scale_years"])
            mean_spread += (
                NONLINEAR_PREMIA["credit_maturity_bps"] * (rating_index / 4) ** 2 * maturity_factor
                + NONLINEAR_PREMIA["liquidity_volatility_bps"] * (1 - liquidity) ** 2 * (volatility - .06) / .32
                + NONLINEAR_PREMIA["sector_maturity_bps"][sector_index] * maturity_factor
            )
        sigma = 8 + 36 * (1 - liquidity) ** 2 + 4 * rating_index + 25 * volatility
        fair_spread = float(mean_spread + rng.normal(0, sigma))
        bond = Bond(issue, settlement, maturity, coupon, frequency, 100., day_count)
        fair_price = Pricer.from_bond(bond, ZeroCurve(CURVE_TENORS, rates)).clean(fair_spread)
        observed = rng.random() < .08 + .84 * liquidity
        bond_id = f"QC{index:07d}"
        market.append(dict(
            bond_id=bond_id, issuer_id=f"ISS{index:07d}", rating=rating, sector=sector,
            coupon_rate=coupon, issue_date=issue.isoformat(), settlement_date=settlement.isoformat(),
            maturity_date=maturity.isoformat(), coupon_frequency=frequency, face_value=100.,
            day_count=day_count, issue_size=float(np.exp(18 + liquidity + rng.normal())),
            trades_30d=int(rng.poisson(1 + 25 * liquidity ** 2)),
            days_since_trade=int(rng.geometric(.04 + .55 * liquidity) - 1),
            bid_ask_bps=float(8 + 140 * (1 - liquidity) ** 2 + rng.uniform(0, 15)),
            market_volatility=volatility, liquidity_score=liquidity,
            observed_clean_price=fair_price if observed else np.nan,
            **dict(zip(CURVE_COLUMNS, rates)),
        ))
        truth.append(dict(bond_id=bond_id, fair_spread_bps=fair_spread, fair_clean_price=fair_price))
    return pd.DataFrame(market), pd.DataFrame(truth)
