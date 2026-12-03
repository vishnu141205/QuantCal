import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.covariate_shift import DensityRatio


def test_classifier_corrects_sampling_prior():
    values = pd.DataFrame({"liquidity_score": np.linspace(0, 1, 200)})
    with threadpool_limits(limits=1):
        ratio = DensityRatio.fit(values, pd.concat([values] * 3, ignore_index=True))
        np.testing.assert_allclose(ratio.weights(values), 1., rtol=.001)


def test_classifier_detects_shift_toward_low_liquidity():
    source = pd.DataFrame({"liquidity_score": np.linspace(.3, 1, 150)})
    target = pd.DataFrame({"liquidity_score": np.linspace(0, .7, 150)})
    with threadpool_limits(limits=1):
        ratio = DensityRatio.fit(source, target)
        low, high = ratio.weights(pd.DataFrame({"liquidity_score": [.35, .65]}))
    assert low > 1 > high > 0
