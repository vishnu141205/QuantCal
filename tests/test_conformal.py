from fractions import Fraction

import numpy as np
import pytest

from src.conformal import WeightedScores, cqr_scores, liquidity_buckets, split_radius


def test_order_statistic_and_small_sample():
    scores = np.array([8., 2., 3., 1.])
    assert split_radius(scores, .6) == 3
    assert split_radius(scores, .8) == 8
    assert np.isinf(split_radius(scores, .9))
    assert np.isinf(split_radius(np.array([]), .8))


def test_score_floor_prevents_inversion_and_retains_uncalibrated_band():
    scores = cqr_scores(np.array([1., 1., 1.]), np.array([3., 3., 3.]), np.array([2., 5., 0.]))
    np.testing.assert_array_equal(scores, [0, 2, 1])


def test_weighted_quantile_test_point_infinity_and_extremes():
    scores = np.array([3., 1., 2.])
    calibration = WeightedScores.fit(scores, np.array([1., 4., 1.]))
    np.testing.assert_array_equal(calibration.radius(np.array([0., 2., 20., np.inf]), .75),
                                  [2., 3., np.inf, np.inf])
    assert calibration.ess == pytest.approx(36 / 18)
    scaled = WeightedScores.fit(scores, np.array([1e300, 4e300, 1e300]))
    np.testing.assert_array_equal(scaled.radius(np.array([2e300, 20e300]), .75), [3., np.inf])
    no_overlap = WeightedScores.fit(scores, np.zeros(3))
    assert np.isinf(no_overlap.radius(np.ones(1), .9)[0])


@pytest.mark.parametrize("level", [.6, .8, .9, .95])
def test_equal_weights_reproduce_split_conformal(level):
    scores = np.arange(9.)
    weighted = WeightedScores.fit(scores, np.full(9, 2.))
    assert weighted.radius(np.array([2.]), level)[0] == split_radius(scores, level)


def test_fixed_buckets():
    values = np.array([0, .3, 1 / 3, .6, 2 / 3, 1.])
    np.testing.assert_array_equal(liquidity_buckets(values),
                                  ["low", "low", "medium", "medium", "high", "high"])


def test_decimal_rank_boundaries():
    assert split_radius(np.arange(99.), .14) == 13.
    assert np.isinf(split_radius(np.arange(5.), .8333333333333334))


@pytest.mark.parametrize("small", [2.**-54, np.nextafter(0., 1.)])
def test_small_positive_mass_changes_the_finite_cutoff(small):
    finite = WeightedScores.fit(np.array([1., 2.]), np.array([1., small]))
    assert finite.radius(np.array([1.]), .5)[0] == 2.


def test_inf_atom_is_selected_just_above_the_last_finite_cutoff():
    unbounded = WeightedScores.fit(np.array([1.]), np.array([1.]))
    assert unbounded.radius(np.array([1.]), .5)[0] == 1.
    assert np.isinf(unbounded.radius(np.array([np.nextafter(1., 2.)]), .5)[0])


def test_weighted_ranks_against_an_independent_rational_oracle():
    scores = np.array([3., 1., 4., 2., 2.])
    weights = np.array([1e200, 0., 1e-200, 1e200, 3e199])
    test_weights = np.array([0., 5e199, 1e200, 1e300])
    fitted = WeightedScores.fit(scores, weights)
    atoms = sorted((score, Fraction(float(weight))) for score, weight in zip(scores, weights) if weight)
    total = sum(weight for _, weight in atoms)
    for coverage in (.14, .5, .9, .999):
        expected = []
        for test_weight in test_weights:
            cutoff = Fraction(str(coverage)) * (total + Fraction(float(test_weight)))
            cumulative = Fraction(0)
            for score, mass in [*atoms, (np.inf, Fraction(float(test_weight)))]:
                cumulative += mass
                if cumulative >= cutoff:
                    expected.append(score)
                    break
        np.testing.assert_array_equal(fitted.radius(test_weights, coverage), expected)
