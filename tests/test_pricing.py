from datetime import date
from math import exp, inf, log, nextafter, ulp
from sys import float_info

import pytest

from src.bond_pricing import Bond, Pricer, ZeroCurve, cash_flows, year_fraction

CURVE = ZeroCurve((0., 30.), (.04, .04))


def bond(settlement: date, day_count: str = "ACT/365F", coupon: float = .06) -> Bond:
    return Bond(date(2024, 8, 31), settlement, date(2026, 8, 31), coupon, 2, 100, day_count)


def test_schedule_from_original_month_end_and_principal():
    instrument = bond(date(2025, 2, 28))
    assert instrument.schedule() == (
        date(2024, 8, 31), date(2025, 2, 28), date(2025, 8, 31),
        date(2026, 2, 28), date(2026, 8, 31),
    )
    flows = cash_flows(instrument)
    assert flows.amounts == (3, 3, 103)
    assert flows.accrued == 0


def test_day_counts_and_accrual():
    start, end = date(2025, 8, 31), date(2025, 11, 30)
    assert year_fraction(start, end, "30E/360") == .25
    assert year_fraction(start, end, "ACT/365F") == 91 / 365
    pricer = Pricer.from_bond(bond(end, "30E/360"), CURVE)
    # European 30E/360 leaves February 28 as day 28, so this period is 178 days.
    assert pricer.accrued == pytest.approx(3 * 90 / 178)
    assert pricer.dirty(125) - pricer.clean(125) == pytest.approx(pricer.accrued)


@pytest.mark.parametrize("when", [date(2025, 2, 27), date(2026, 8, 30)])
@pytest.mark.parametrize("spread", [-1200, 0, 130, 2500])
def test_roundtrip_including_near_maturity(when, spread):
    pricer = Pricer.from_bond(bond(when), CURVE)
    assert pricer.spread(pricer.clean(spread), clean=True) == pytest.approx(spread, abs=1e-7)
    assert pricer.spread(pricer.dirty(spread), clean=False) == pytest.approx(spread, abs=1e-7)
    assert pricer.dirty(spread + 1) < pricer.dirty(spread)


def test_interval_transform_and_zero_coupon():
    pricer = Pricer.from_bond(bond(date(2025, 8, 31), coupon=0), CURVE)
    assert len(pricer.times) == 1
    assert pricer.clean_interval(100, 200) == (pricer.clean(200), pricer.clean(100))
    assert pricer.clean_interval(-inf, inf) == (0., inf)
    with pytest.raises(ValueError, match="ordered"):
        pricer.clean_interval(200, 100)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="settlement"):
        bond(date(2026, 8, 31))
    with pytest.raises(ValueError, match="align"):
        Bond(date(2024, 9, 1), date(2025, 2, 28), date(2026, 8, 31), .06, 2, 100).schedule()
    with pytest.raises(ValueError, match="increasing"):
        ZeroCurve((1., 1.), (.02, .03))
    with pytest.raises(ValueError, match="positive"):
        Pricer.from_bond(bond(date(2025, 8, 31)), CURVE).spread(0, clean=False)


def test_discounting_stays_finite_with_extreme_but_offsetting_scales():
    issue, maturity = date(2025, 1, 1), date(2026, 1, 1)
    instrument = Bond(issue, issue, maturity, 0, 1, 1e-250)
    pricer = Pricer.from_bond(instrument, CURVE)
    value = exp(log(instrument.face) - .04 + 800)
    assert pricer.dirty(-8_000_000.) == pytest.approx(value)
    assert pricer.spread(value, clean=False) == pytest.approx(-8_000_000.)


def test_subnormal_inversion_solves_the_unrounded_price_equation():
    issue, maturity = date(2025, 1, 1), date(2026, 1, 1)
    instrument = Bond(issue, issue, maturity, 0, 1, 100.)
    pricer = Pricer.from_bond(instrument, ZeroCurve((0., 1.), (0., 0.)))
    expected = (log(100.) - log(ulp(0.))) * 10_000
    assert pricer.spread(ulp(0.), clean=False) == pytest.approx(expected, abs=1e-6)


def test_log_sum_retains_cash_flows_that_underflow_individually():
    pricer = Pricer((1., 2.), (-745.5, -745.5), 0.)
    assert exp(-745.5) == 0.
    assert exp(-745.5 + log(2.)) == ulp(0.)
    assert pricer.dirty(0.) == ulp(0.)


def test_nonflat_curve_and_off_coupon_price_against_analytical_fixture():
    instrument = Bond(date(2024, 1, 1), date(2025, 4, 1), date(2026, 1, 1), .08, 2, 100.)
    pricer = Pricer.from_bond(instrument, ZeroCurve((.20, .75), (.03, .05)))
    first, final = 91 / 365, 275 / 365
    interpolated = .03 + (.05 - .03) * (first - .20) / (.75 - .20)
    expected_dirty = 4 * exp(-(interpolated + .0125) * first) + 104 * exp(-(.05 + .0125) * final)
    assert pricer.dirty(125.) == pytest.approx(expected_dirty)
    assert pricer.clean(125.) == pytest.approx(expected_dirty - 4 * 90 / 181)


def test_large_maturity_payment_can_be_discounted_to_a_finite_price():
    issue, maturity = date(2025, 1, 1), date(2026, 1, 1)
    instrument = Bond(issue, issue, maturity, 1., 1, float_info.max)
    pricer = Pricer.from_bond(instrument, ZeroCurve((0., 1.), (1., 1.)))
    expected_price = float_info.max * (2 * exp(-1.))
    assert pricer.dirty(0.) == pytest.approx(expected_price, rel=1e-12)
    assert pricer.spread(expected_price, clean=False) == pytest.approx(0., abs=1e-8)


@pytest.mark.parametrize("lower,upper", [(-1e6, -9e5), (9e5, 1e6), (-inf, inf)])
def test_extreme_representable_and_unbounded_price_coverage(lower, upper):
    issue, maturity = date(2025, 1, 1), date(2026, 1, 1)
    instrument = Bond(issue, issue, maturity, 0., 1, 100.)
    pricer = Pricer.from_bond(instrument, CURVE)
    price_low, price_high = pricer.clean_interval(lower, upper)
    assert price_low < price_high
    spread_samples = (lower - 1, lower, 0., upper, upper + 1)
    for spread in spread_samples:
        assert (lower <= spread <= upper) == (price_low <= pricer.clean(spread) <= price_high)


def test_one_ulp_outside_a_spread_boundary_can_round_to_the_boundary_price():
    issue, maturity = date(2025, 1, 1), date(2026, 1, 1)
    pricer = Pricer.from_bond(Bond(issue, issue, maturity, 0., 1, 100.), CURVE)
    lower_price, _ = pricer.clean_interval(0., 100.)
    assert nextafter(100., inf) > 100.
    assert pricer.clean(nextafter(100., inf)) == lower_price
    assert pricer.clean(101.) < lower_price
