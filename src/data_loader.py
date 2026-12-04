"""Strict CSV parsing, observable feature selection and issuer-disjoint splits."""

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .bond_pricing import Bond, Pricer, ZeroCurve
from .config import CURVE_COLUMNS, CURVE_TENORS, TYPES

CATEGORIES = ("rating", "sector")
DATES = ("issue_date", "settlement_date", "maturity_date")
TEXT_COLUMNS = ("bond_id", "issuer_id", *DATES, "day_count", *CATEGORIES)
NUMERICS = ("coupon_rate", "coupon_frequency", "liquidity_score", "issue_size",
            "trades_30d", "days_since_trade", "bid_ask_bps", "market_volatility", *CURVE_COLUMNS)
MODEL_NUMERICS = (*NUMERICS, "remaining_years")
REQUIRED = ("bond_id", "issuer_id", "issue_date", "settlement_date", "maturity_date",
            "day_count", "face_value", *CATEGORIES, *NUMERICS)


@dataclass
class Market:
    frame: pd.DataFrame
    features: pd.DataFrame
    pricers: list[Pricer]
    labels: np.ndarray

    def take(self, rows: np.ndarray) -> "Market":
        return Market(self.frame.iloc[rows].reset_index(drop=True),
                      self.features.iloc[rows].reset_index(drop=True),
                      [self.pricers[index] for index in rows], self.labels[rows])


def read_csv(path: Path) -> pd.DataFrame:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        # An empty physical record is allowed anywhere in the CSV.
        records = (row for row in reader if row and (len(row) > 1 or row[0].strip()))
        try:
            header = next(records, [])
            if not header:
                raise ValueError("CSV must contain a header")
            seen = set()
            for column in header:
                if column in seen:
                    raise ValueError(f"Duplicate CSV column: {column!r}")
                seen.add(column)
            for row in records:
                if len(row) != len(header):
                    raise ValueError(f"CSV line {reader.line_num}: expected {len(header)} fields, found "
                                     f"{len(row)}. Use an empty cell for a missing observation.")
        except csv.Error as error:
            raise ValueError(f"Malformed CSV near line {reader.line_num}: {error}") from error
        stream.seek(0)
        return pd.read_csv(stream, dtype={key: str for key in TEXT_COLUMNS},
                           keep_default_na=False, float_precision="round_trip")


def prepare(frame: pd.DataFrame, target: str | None = None,
            target_type: str | None = None) -> Market:
    if not frame.columns.is_unique:
        raise ValueError("Market data must have unique column names")
    if target is not None and target_type not in TYPES:
        raise ValueError(f"Target type must be one of {TYPES}")
    if target in REQUIRED:
        raise ValueError("Target column must be distinct from observable market features")
    required = set(REQUIRED) | ({target} if target is not None else set())
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Market data is empty")
    parsed = frame.loc[:, list(REQUIRED)].copy().reset_index(drop=True)
    for name in ("bond_id", "issuer_id", *CATEGORIES, "day_count"):
        if parsed[name].isna().any():
            raise ValueError(f"{name} must be present")
        parsed[name] = parsed[name].astype(str).str.strip()
        if parsed[name].eq("").any():
            raise ValueError(f"{name} must be nonempty")
    if parsed.bond_id.duplicated().any():
        raise ValueError("bond_id must be unique within the input snapshot")
    for name in (*NUMERICS, "face_value"):
        try:
            parsed[name] = pd.to_numeric(parsed[name], errors="raise")
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} must be a plain number in the documented units") from error
        if not np.isfinite(parsed[name]).all():
            raise ValueError(f"{name} must be finite")
    for name in ("trades_30d", "days_since_trade", "bid_ask_bps", "market_volatility"):
        if (parsed[name] < 0).any():
            raise ValueError(f"{name} must be nonnegative")
    for name in ("trades_30d", "days_since_trade", "coupon_frequency"):
        if (parsed[name] % 1 != 0).any():
            raise ValueError(f"{name} must be integral")
    if (parsed.issue_size <= 0).any() or not parsed.liquidity_score.between(0, 1).all():
        raise ValueError("Issue size must be positive and liquidity score must be in [0, 1]")

    labels = np.full(len(parsed), np.nan)
    if target is not None:
        values = frame[target]
        values = values.mask(values.map(lambda value: isinstance(value, str) and not value.strip()))
        # CSV targets with blanks arrive as strings even with the round-trip parser.
        try:
            labels = values.to_numpy(dtype=float, copy=True, na_value=np.nan)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{target} must contain plain numbers in {target_type} units or blank cells") from error
        if np.isinf(labels).any() or (values.notna().to_numpy() & np.isnan(labels)).any():
            raise ValueError("Target labels must be finite or blank")
    pricers, maturities, settlements = [], [], []
    for index, row in enumerate(parsed.itertuples(index=False)):
        try:
            issue, settlement, maturity = (
                date.fromisoformat(value) for value in (row.issue_date, row.settlement_date, row.maturity_date)
            )
            bond = Bond(issue, settlement, maturity, row.coupon_rate, int(row.coupon_frequency),
                        row.face_value, row.day_count)
            rates = tuple(getattr(row, column) for column in CURVE_COLUMNS)
            pricer = Pricer.from_bond(bond, ZeroCurve(CURVE_TENORS, rates))
            if np.isfinite(labels[index]) and target_type in ("clean_price", "dirty_price"):
                labels[index] = pricer.spread(labels[index], clean=target_type == "clean_price")
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Bond {row.bond_id}: {error}") from error
        pricers.append(pricer)
        maturities.append((maturity - settlement).days / 365)
        settlements.append(settlement.isoformat())
    parsed["settlement_date"] = settlements
    features = parsed.loc[:, [*CATEGORIES, *NUMERICS]].assign(remaining_years=maturities)
    features["issue_size"] = np.log(features.issue_size)
    return Market(parsed, features, pricers, labels)


def split_issuers(market: Market, seed: int, *, benchmark: bool,
                  validation: bool = False) -> tuple[Market, ...]:
    """Reserve validation issuers from the benchmark training allocation on request."""
    if validation and not benchmark:
        raise ValueError("Model-selection validation requires the benchmark partition")
    if market.frame.settlement_date.nunique() != 1:
        raise ValueError("Training expects one settlement snapshot; supply an earlier snapshot to fit")
    issuers = np.random.default_rng(seed).permutation(sorted(market.frame.issuer_id.unique()))
    if len(issuers) < (4 if benchmark else 2):
        raise ValueError("Too few unique issuers for disjoint splits")
    cuts = [len(issuers) // 2, 3 * len(issuers) // 4] if benchmark else [3 * len(issuers) // 4]
    if validation:
        cuts.insert(0, cuts[0] - max(1, cuts[0] // 4))
    return tuple(market.take(np.flatnonzero(market.frame.issuer_id.isin(group)))
                 for group in np.split(issuers, cuts))
