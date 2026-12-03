"""Conservative split CQR, weighted CQR, and liquidity-stratified CQR."""

from dataclasses import dataclass
from math import ceil

import numpy as np

BUCKETS = ("low", "medium", "high")
METHODS = ("standard", "weighted", "mondrian")


def liquidity_buckets(liquidity: np.ndarray) -> np.ndarray:
    return np.asarray(BUCKETS)[np.searchsorted([1 / 3, 2 / 3], liquidity, side="right")]


def cqr_scores(lower: np.ndarray, upper: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.maximum(0., np.maximum(lower - labels, labels - upper))


def split_radius(scores: np.ndarray, coverage: float) -> float:
    if not 0 < coverage < 1 or not np.isfinite(scores).all():
        raise ValueError("Coverage must lie in (0, 1) and scores must be finite")
    rank = ceil((len(scores) + 1) * coverage)
    return float(np.partition(scores, rank - 1)[rank - 1]) if rank <= len(scores) else np.inf


@dataclass
class WeightedScores:
    scores: np.ndarray
    cumulative: np.ndarray
    scale: float
    ess: float

    @classmethod
    def fit(cls, scores: np.ndarray, weights: np.ndarray) -> "WeightedScores":
        if (len(scores) != len(weights) or not np.isfinite(scores).all()
                or not np.isfinite(weights).all() or (weights < 0).any()):
            raise ValueError("Invalid calibration scores or weights")
        keep = weights > 0
        if not keep.any():
            return cls(np.array([]), np.array([]), 1., 0.)
        scores, weights = scores[keep], weights[keep]
        scale = float(weights.max())
        normalized = weights / scale
        order = np.argsort(scores, kind="stable")
        cumulative = np.cumsum(normalized[order])
        ess = cumulative[-1] ** 2 / np.sum(normalized ** 2)
        return cls(scores[order], cumulative, scale, float(ess))

    def radius(self, weights: np.ndarray, coverage: float) -> np.ndarray:
        if not 0 < coverage < 1 or np.isnan(weights).any() or (weights < 0).any():
            raise ValueError("Invalid coverage or target weights")
        if len(self.scores) == 0:
            return np.full(len(weights), np.inf)
        with np.errstate(over="ignore"):
            threshold = coverage * (self.cumulative[-1] + weights / self.scale)
        indices = np.searchsorted(self.cumulative, threshold, side="left")
        return np.r_[self.scores, np.inf][indices]
