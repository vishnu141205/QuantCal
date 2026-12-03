"""Classifier odds corrected for source and target sampling proportions."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures

# This is a warning threshold. It never enters the conformal quantile.
MIN_ESS = 20
MAX_RELIABLE_RATIO = 10.


@dataclass
class DensityRatio:
    classifier: Pipeline
    log_prior_correction: float

    @classmethod
    def fit(cls, source: pd.DataFrame, target: pd.DataFrame) -> "DensityRatio":
        if source.empty or target.empty:
            raise ValueError("Density fitting requires both source and target features")
        # The prespecified liquidity score captures the simulated selection mechanism.
        # This low-variance model assumes that selection is captured by that score.
        inputs = pd.concat([source, target], ignore_index=True)[["liquidity_score"]]
        domain = np.r_[np.zeros(len(source)), np.ones(len(target))]
        classifier = make_pipeline(PolynomialFeatures(3, include_bias=False),
                                   LogisticRegression(C=30, max_iter=500, tol=1e-8))
        classifier.fit(inputs, domain)
        return cls(classifier, float(np.log(len(source) / len(target))))

    def weights(self, features: pd.DataFrame) -> np.ndarray:
        log_odds = self.classifier.decision_function(features[["liquidity_score"]])
        with np.errstate(over="raise", under="ignore"):
            return np.exp(log_odds + self.log_prior_correction)
