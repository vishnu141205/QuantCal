"""Regularized linear and histogram boosting estimators with shared feature encoding."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_loader import CATEGORIES


def encoder(features: pd.DataFrame, *, scale: bool) -> ColumnTransformer:
    numeric = [name for name in features.columns if name not in CATEGORIES]
    return ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORIES)),
        ("numeric", StandardScaler() if scale else "passthrough", numeric),
    ])


@dataclass
class Models:
    transform: ColumnTransformer
    baseline: Ridge
    point: HistGradientBoostingRegressor
    quantiles: dict[float, HistGradientBoostingRegressor]

    @classmethod
    def fit(cls, features: pd.DataFrame, labels: np.ndarray,
            coverages: tuple[float, ...], seed: int) -> "Models":
        transform = encoder(features, scale=True)
        matrix = transform.fit_transform(features)
        settings = dict(max_iter=120, learning_rate=.07, max_leaf_nodes=15,
                        min_samples_leaf=max(3, min(18, len(labels) // 20)),
                        early_stopping=False, random_state=seed)
        baseline = Ridge(alpha=10).fit(matrix, labels)
        point = HistGradientBoostingRegressor(**settings).fit(matrix, labels)
        probabilities = {p for level in coverages for p in tails(level)}
        quantiles = {p: HistGradientBoostingRegressor(loss="quantile", quantile=p, **settings)
                     .fit(matrix, labels) for p in sorted(probabilities)}
        return cls(transform, baseline, point, quantiles)

    def bounds(self, matrix: np.ndarray, coverage: float) -> tuple[np.ndarray, np.ndarray]:
        low, high = (self.quantiles[p].predict(matrix) for p in tails(coverage))
        return np.minimum(low, high), np.maximum(low, high)


def tails(coverage: float) -> tuple[float, float]:
    half_alpha = (1 - coverage) / 2
    return half_alpha, 1 - half_alpha
