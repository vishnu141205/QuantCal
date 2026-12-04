"""Cash flows and continuously compounded discounting for regular bullet bonds."""

from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from math import exp, fsum, inf, isfinite, log
from sys import float_info

import numpy as np
from scipy.optimize import brentq

BPS = 10_000
DAY_COUNTS = ("ACT/365F", "30E/360")


def year_fraction(start: date, end: date, convention: str) -> float:
    if convention == "ACT/365F":
        return (end - start).days / 365
    if convention == "30E/360":
        return ((end.year - start.year) * 360 + (end.month - start.month) * 30
                + min(end.day, 30) - min(start.day, 30)) / 360
    raise ValueError(f"Unsupported day-count convention {convention!r}")


def shift_months(anchor: date, months: int) -> date:
    """Roll from the original anchor, preserving end-of-month schedules."""
    year, month_index = divmod(anchor.year * 12 + anchor.month - 1 + months, 12)
    month = month_index + 1
    last_day = monthrange(year, month)[1]
    is_month_end = anchor.day == monthrange(anchor.year, anchor.month)[1]
    return date(year, month, last_day if is_month_end else min(anchor.day, last_day))


@dataclass(frozen=True)
class Bond:
    issue: date
    settlement: date
    maturity: date
    coupon_rate: float
    frequency: int
    face: float
    day_count: str = "ACT/365F"

    def __post_init__(self) -> None:
        if not self.issue <= self.settlement < self.maturity:
            raise ValueError("Expected issue <= settlement < maturity")
        if self.frequency not in (1, 2, 4, 12):
            raise ValueError("Coupon frequency must be 1, 2, 4 or 12")
        if not isfinite(self.face) or self.face <= 0:
            raise ValueError("Face value must be positive and finite")
        if not isfinite(self.coupon_rate) or not 0 <= self.coupon_rate <= 1:
            raise ValueError("Coupon rate must be a decimal between 0 and 1")
        if self.day_count not in DAY_COUNTS:
            raise ValueError(f"Unsupported day-count convention {self.day_count!r}")

    def schedule(self) -> tuple[date, ...]:
        months = (self.maturity.year - self.issue.year) * 12 + self.maturity.month - self.issue.month
        step = 12 // self.frequency
        if months < step or months % step or shift_months(self.maturity, -months) != self.issue:
            raise ValueError("Issue date must align with the regular maturity-anchored schedule")
        return tuple(shift_months(self.maturity, -offset) for offset in range(months, -1, -step))


@dataclass(frozen=True)
class CashFlows:
    dates: tuple[date, ...]
    amounts: tuple[float, ...]
    accrued: float


def cash_flows(bond: Bond) -> CashFlows:
    schedule = bond.schedule()
    future = tuple(payment for payment in schedule if payment > bond.settlement)
    previous = schedule[-len(future) - 1]
    coupon = bond.face * bond.coupon_rate / bond.frequency
    accrual = year_fraction(previous, bond.settlement, bond.day_count)
    period = year_fraction(previous, future[0], bond.day_count)
    accrued = coupon * accrual / period
    if coupon == 0:
        return CashFlows((bond.maturity,), (bond.face,), accrued)
    if coupon > float_info.max - bond.face:
        # Principal and coupon can each be finite when their undiscounted sum is not.
        return CashFlows((*future, bond.maturity), (coupon,) * len(future) + (bond.face,), accrued)
    return CashFlows(future, (coupon,) * (len(future) - 1) + (coupon + bond.face,), accrued)


@dataclass(frozen=True)
class ZeroCurve:
    tenors: tuple[float, ...]
    rates: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.tenors) < 2 or len(self.tenors) != len(self.rates):
            raise ValueError("A zero curve needs at least two matched nodes")
        if not all(isfinite(value) for value in (*self.tenors, *self.rates)):
            raise ValueError("Zero curve nodes must be finite")
        if self.tenors[0] < 0 or any(b <= a for a, b in zip(self.tenors, self.tenors[1:])):
            raise ValueError("Curve tenors must be nonnegative and strictly increasing")
        if any(abs(rate) > 1 for rate in self.rates):
            raise ValueError("Zero rates must be in decimal units between -1 and 1")


@dataclass(frozen=True)
class Pricer:
    times: tuple[float, ...]
    log_discounted: tuple[float, ...]
    accrued: float

    @classmethod
    def from_bond(cls, bond: Bond, curve: ZeroCurve) -> "Pricer":
        flows = cash_flows(bond)
        # Curve tenors and discounting share the same ACT/365F time axis.
        times = tuple(year_fraction(bond.settlement, day, "ACT/365F") for day in flows.dates)
        rates = np.interp(times, curve.tenors, curve.rates)
        if not all(isfinite(amount) for amount in flows.amounts):
            raise ValueError("Cash flow exceeds floating-point range")
        log_discounted = tuple(log(amount) - rate * time
                               for amount, rate, time in zip(flows.amounts, rates, times))
        return cls(times, log_discounted, flows.accrued)

    def dirty(self, spread_bps: float) -> float:
        if spread_bps == inf:
            return 0.0
        if spread_bps == -inf:
            return inf
        if not isfinite(spread_bps):
            raise ValueError("Spread must be finite or an interval limit")
        try:
            return exp(self._log_dirty(spread_bps))
        except OverflowError:
            return inf

    def _log_dirty(self, spread_bps: float) -> float:
        spread = spread_bps / BPS
        terms = tuple(value - spread * time for value, time in zip(self.log_discounted, self.times))
        peak = max(terms)
        if not isfinite(peak):
            return peak
        return peak + log(fsum(exp(term - peak) for term in terms))

    def clean(self, spread_bps: float) -> float:
        return self.dirty(spread_bps) - self.accrued

    def spread(self, price: float, *, clean: bool) -> float:
        dirty = price + self.accrued if clean else price
        if not isfinite(dirty) or dirty <= 0:
            raise ValueError("Price must imply a strictly positive finite dirty price")

        log_price = log(dirty)

        def error(spread_bps: float) -> float:
            return self._log_dirty(spread_bps) - log_price

        low, high = -100.0, 100.0
        while error(low) < 0:
            low *= 2
        while error(high) > 0:
            high *= 2
        return brentq(error, low, high, xtol=1e-9)

    def clean_interval(self, lower_bps: float, upper_bps: float) -> tuple[float, float]:
        if not lower_bps <= upper_bps:
            raise ValueError("Spread interval endpoints must be ordered")
        return self.clean(upper_bps), self.clean(lower_bps)
