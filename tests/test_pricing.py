from datetime import date
from math import exp, inf, log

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
