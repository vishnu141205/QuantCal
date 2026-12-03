"""Shared market CSV conventions and reproducible defaults."""

CURVE_TENORS = (0.25, 1., 2., 5., 10., 30.)
CURVE_COLUMNS = ("zero_3m", "zero_1y", "zero_2y", "zero_5y", "zero_10y", "zero_30y")
DEFAULT_COVERAGES = (0.80, 0.90, 0.95)
TYPES = ("clean_price", "dirty_price", "z_spread_bps")
