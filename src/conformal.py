"""Conservative split CQR, weighted CQR, and liquidity-stratified CQR."""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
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
    rank = ceil((len(scores) + 1) * Fraction(str(coverage)))
    return float(np.partition(scores, rank - 1)[rank - 1]) if rank <= len(scores) else np.inf


@dataclass
class WeightedScores:
    scores: np.ndarray
    cumulative: tuple[int, ...]
    denominator: int
    ess: float

    @classmethod
    def fit(cls, scores: np.ndarray, weights: np.ndarray) -> "WeightedScores":
        if (len(scores) != len(weights) or not np.isfinite(scores).all()
                or not np.isfinite(weights).all() or (weights < 0).any()):
            raise ValueError("Invalid calibration scores or weights")
        keep = weights > 0
        if not keep.any():
            return cls(np.array([]), (), 1, 0.)
        scores, weights = scores[keep], weights[keep]
        order = np.argsort(scores, kind="stable")
        # Float weights are exact dyadic rationals. A common power-of-two
        # denominator turns their sorted cumulative masses into exact integers.
        ratios = [float(weight).as_integer_ratio() for weight in weights[order]]
        denominator = max(divisor for _, divisor in ratios)
        mass = [numerator * (denominator // divisor) for numerator, divisor in ratios]
        cumulative = tuple(accumulate(mass))
        ess = cumulative[-1] ** 2 / sum(value ** 2 for value in mass)
        return cls(scores[order], cumulative, denominator, ess)

    def radius(self, weights: np.ndarray, coverage: float) -> np.ndarray:
        if not 0 < coverage < 1 or np.isnan(weights).any() or (weights < 0).any():
            raise ValueError("Invalid coverage or target weights")
        if len(self.scores) == 0:
            return np.full(len(weights), np.inf)
        level = Fraction(str(coverage))
        total = self.cumulative[-1]
        outcomes = np.r_[self.scores, np.inf]
        result = np.full(len(weights), np.inf)
        for row in np.flatnonzero(np.isfinite(weights)):
            test_mass = Fraction(float(weights[row])) * self.denominator
            cutoff = ceil(level * (total + test_mass))
            result[row] = outcomes[bisect_left(self.cumulative, cutoff)]
        return result
