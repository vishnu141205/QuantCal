"""Fit and apply bond valuation models with three split calibration methods."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .conformal import BUCKETS, METHODS, WeightedScores, cqr_scores, liquidity_buckets, split_radius
from .covariate_shift import MAX_RELIABLE_RATIO, MIN_ESS, DensityRatio
from .data_loader import Market
from .models import Models

ARTIFACT_VERSION = 3
POINT_ESTIMATORS = ("boosting", "ridge")


@dataclass
class Calibration:
    standard: float
    mondrian: dict[str, tuple[float, int]]
    weighted: WeightedScores | None


@dataclass
class Valuation:
    models: Models
    density: DensityRatio | None
    calibration: dict[float, Calibration]
    calibration_count: int
    point_estimator: str = "boosting"
    artifact_version: int = field(init=False, default_factory=lambda: ARTIFACT_VERSION)

    def predict(self, market: Market, *, include_point_diagnostics: bool = False) -> pd.DataFrame:
        if getattr(self, "artifact_version", None) != ARTIFACT_VERSION:
            raise ValueError("Model artifact predates the current pricing and feature rules; retrain with this version")
        matrix = self.models.transform.transform(market.features)
        estimator = self.models.baseline if self.point_estimator == "ridge" else self.models.point
        points = estimator.predict(matrix)
        dirty = np.array([pricer.dirty(spread) for pricer, spread in zip(market.pricers, points)])
        if not np.isfinite(dirty).all():
            raise ValueError("Point prediction overflows pricing range; check target units")
        accrued = np.array([pricer.accrued for pricer in market.pricers])
        clean = dirty - accrued
        bucket = liquidity_buckets(market.features.liquidity_score.to_numpy())
        weights = (self.density.weights(market.features) if self.density
                   else np.full(len(points), np.nan))
        frames = []
        for coverage, calibration in self.calibration.items():
            raw_low, raw_high = self.models.bounds(matrix, coverage)
            for method in METHODS:
                overlap = np.zeros(len(points), dtype=bool)
                if method == "standard":
                    radii = np.full(len(points), calibration.standard)
                    ess = np.full(len(points), self.calibration_count)
                elif method == "mondrian":
                    radii, ess = np.array([calibration.mondrian[name] for name in bucket]).T
                else:
                    weighted = calibration.weighted
                    radii = weighted.radius(weights, coverage) if weighted else np.full(len(points), np.inf)
                    ess = np.full(len(points), weighted.ess if weighted else 0.)
                    overlap = (ess < MIN_ESS) | (weights > MAX_RELIABLE_RATIO) | np.isnan(weights)
                lower, upper = raw_low - radii, raw_high + radii
                cost = np.array([pricer.clean_interval(low, high)
                                 for pricer, low, high in zip(market.pricers, lower, upper)])
                unbounded = ~np.isfinite(lower) | ~np.isfinite(upper)
                with np.errstate(over="ignore", invalid="ignore"):
                    widths = cost[:, 1] - cost[:, 0]
                price_overflow = ~unbounded & ~np.isfinite(widths)
                widths[price_overflow] = np.inf
                resolution_limited = ~unbounded & ~price_overflow & (
                    (cost[:, 0] == -accrued) | ((lower < upper) & (cost[:, 0] == cost[:, 1]))
                )
                uninformative = unbounded | price_overflow | resolution_limited
                status = np.select(
                    [np.full(len(points), method == "weighted" and self.density is None),
                     unbounded & overlap, unbounded, price_overflow, resolution_limited, overlap],
                    ["no_target_reference", "unbounded_low_overlap", "unbounded",
                     "price_overflow", "price_resolution_limited", "low_overlap"],
                    default="ok",
                )
                frames.append(pd.DataFrame(dict(
                    bond_id=market.frame.bond_id, estimated_z_spread_bps=points,
                    estimated_clean_price=clean, estimated_dirty_price=dirty, lower_spread_bps=lower,
                    upper_spread_bps=upper, lower_clean_price=cost[:, 0], upper_clean_price=cost[:, 1],
                    nominal_coverage=coverage, interval_width=widths, liquidity_bucket=bucket,
                    calibration_method=method, density_ratio=weights,
                    effective_calibration_sample_size=ess, insufficient_overlap=overlap,
                    uninformative_interval=uninformative, reliability_status=status,
                )))
        predictions = pd.concat(frames, ignore_index=True)
        if include_point_diagnostics:
            predictions["point_estimator"] = self.point_estimator
            predictions["point_outside_interval"] = ~predictions.estimated_z_spread_bps.between(
                predictions.lower_spread_bps, predictions.upper_spread_bps)
        return predictions


def fit(training: Market, calibration: Market, coverages: tuple[float, ...],
        seed: int, target_reference: Market | None = None, *, point_estimator: str = "boosting") -> Valuation:
    if point_estimator not in POINT_ESTIMATORS:
        raise ValueError(f"Point estimator must be one of {POINT_ESTIMATORS}")
    if not coverages or len(set(coverages)) != len(coverages) or any(
        not 0 < coverage < 1 for coverage in coverages
    ):
        raise ValueError("Coverage levels must be distinct and strictly between zero and one")
    train_issuers = set(training.frame.issuer_id)
    cal_issuers = set(calibration.frame.issuer_id)
    if train_issuers & cal_issuers:
        raise ValueError("Training and calibration issuers must be disjoint")
    source_bonds = set(training.frame.bond_id) | set(calibration.frame.bond_id)
    if len(source_bonds) != len(training.frame) + len(calibration.frame):
        raise ValueError("Training and calibration bond IDs must be disjoint")
    labeled_train = training.take(np.flatnonzero(np.isfinite(training.labels)))
    labeled_cal = calibration.take(np.flatnonzero(np.isfinite(calibration.labels)))
    if len(labeled_train.frame) < 20 or len(labeled_cal.frame) < 1:
        raise ValueError("At least 20 training labels and one separate calibration label are required")
    snapshots = set(training.frame.settlement_date) | set(calibration.frame.settlement_date)
    if len(snapshots) != 1:
        raise ValueError("Training and calibration must share one settlement snapshot")
    if target_reference is None:
        target_reference = training.take(np.flatnonzero(np.isnan(training.labels)))
    else:
        if set(target_reference.frame.issuer_id) & (train_issuers | cal_issuers):
            raise ValueError("External target reference issuers must be separate from source issuers")
        if source_bonds.intersection(target_reference.frame.bond_id):
            raise ValueError("External target reference bond IDs must be separate from source bond IDs")
        if (target_reference.frame.settlement_date > next(iter(snapshots))).any():
            raise ValueError("External target reference cannot postdate the source settlement snapshot")
    models = Models.fit(labeled_train.features, labeled_train.labels, coverages, seed)
    density = (DensityRatio.fit(labeled_train.features, target_reference.features)
               if len(target_reference.frame) else None)
    matrix = models.transform.transform(labeled_cal.features)
    weights = density.weights(labeled_cal.features) if density else None
    buckets = liquidity_buckets(labeled_cal.features.liquidity_score.to_numpy())
    calibrators = {}
    for coverage in coverages:
        lower, upper = models.bounds(matrix, coverage)
        scores = cqr_scores(lower, upper, labeled_cal.labels)
        by_bucket = {key: scores[buckets == key] for key in BUCKETS}
        calibrators[coverage] = Calibration(
            split_radius(scores, coverage),
            {key: (split_radius(group, coverage), len(group)) for key, group in by_bucket.items()},
            WeightedScores.fit(scores, weights) if weights is not None else None,
        )
    return Valuation(models, density, calibrators, len(labeled_cal.frame), point_estimator)
