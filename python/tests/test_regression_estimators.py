import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeRegressor
from miniboosts import (AdaBoostR2Regressor, GradientBoostingRegressor, NGBoostRegressor,
                        RegressionTreeRegressor)

LINE = np.arange(6, dtype=float).reshape(-1, 1)
STEP = np.array([1., 1., 1., 4., 4., 4.])


class RecordingRegressor(RegressorMixin, BaseEstimator):
    """Records the targets and weights; predicts a constant."""
    def __init__(self, value=0.0):
        self.value = value

    def fit(self, X, y, sample_weight=None):
        self.y_ = np.array(y, copy=True)
        self.weights_ = np.array(sample_weight, copy=True)
        return self

    def predict(self, X):
        return np.full(len(X), self.value)


def test_gbm_squared_intercept_and_residuals():
    reg = GradientBoostingRegressor(estimator=RecordingRegressor(1.0), max_iterations=1).fit(LINE, STEP)
    assert reg.intercept_ == pytest.approx(2.5, abs=1e-15)
    np.testing.assert_allclose(reg.estimators_[0].y_, STEP - 2.5, atol=1e-15)
    np.testing.assert_allclose(reg.estimators_[0].weights_, [1 / 6] * 6, atol=1e-15)


@pytest.mark.parametrize('loss,intercept', [('absolute', 1.0), ('huber', 1.0)])
def test_gbm_robust_losses_start_at_the_median(loss, intercept):
    # Lower median of (1, 1, 1, 4, 4, 4) is 1.
    reg = GradientBoostingRegressor(estimator=RecordingRegressor(1.0), loss=loss,
                                    max_iterations=1).fit(LINE, STEP)
    assert reg.intercept_ == intercept


def test_gbm_stump_fits_a_step_in_one_round():
    reg = GradientBoostingRegressor(estimator=RegressionTreeRegressor(max_depth=1),
                                    max_iterations=1).fit(LINE, STEP)
    np.testing.assert_allclose(reg.predict(LINE), STEP, atol=1e-12)


def test_gbm_constant_targets_stop_with_zero_hypothesis():
    reg = GradientBoostingRegressor(max_iterations=5).fit(LINE, np.full(6, 2.0))
    assert reg.stop_reason_ == 'zero_hypothesis'
    assert len(reg.coefficients_) == 0
    np.testing.assert_array_equal(reg.predict(LINE), np.full(6, 2.0))


def test_gbm_subsample_gives_zero_weights_and_is_seeded():
    X = np.arange(20, dtype=float).reshape(-1, 1)
    y = np.sin(X[:, 0] / 3)
    reg = GradientBoostingRegressor(estimator=RecordingRegressor(0.1), subsample=0.5, seed=3,
                                    max_iterations=1).fit(X, y)
    weights = reg.estimators_[0].weights_
    assert np.count_nonzero(weights) == 10
    fit = lambda seed: GradientBoostingRegressor(subsample=0.5, seed=seed, shrinkage=0.3,
                                                 max_iterations=10).fit(X, y).predict(X)
    np.testing.assert_array_equal(fit(1), fit(1))
    assert not np.array_equal(fit(1), fit(2))


def test_gbm_with_sklearn_tree_reduces_training_error():
    X = np.linspace(0, 6, 60).reshape(-1, 1)
    y = np.sin(X[:, 0])
    one = GradientBoostingRegressor(estimator=DecisionTreeRegressor(max_depth=2),
                                    max_iterations=1).fit(X, y)
    many = GradientBoostingRegressor(estimator=DecisionTreeRegressor(max_depth=2), shrinkage=0.5,
                                     max_iterations=30).fit(X, y)
    error = lambda reg: np.mean((reg.predict(X) - y) ** 2)
    assert error(many) < 0.2 * error(one)


def test_r2_one_round_weight_and_bootstrap_counts():
    # h = 1 on y = (0, 1, 1, 1): average loss 1/4, beta = 1/3, weight ln 3.
    X = np.arange(4, dtype=float).reshape(-1, 1)
    reg = AdaBoostR2Regressor(estimator=RecordingRegressor(1.0), max_iterations=1).fit(X, [0., 1., 1., 1.])
    np.testing.assert_allclose(reg.weights_, [np.log(3)], atol=1e-12)
    assert reg.stop_reason_ == 'max_iterations'
    counts = reg.estimators_[0].weights_ * 4
    np.testing.assert_allclose(counts, np.round(counts), atol=1e-12)
    assert counts.sum() == pytest.approx(4)


def test_r2_perfect_fit_is_the_whole_model():
    reg = AdaBoostR2Regressor(max_iterations=5).fit(LINE, np.full(6, 2.0))
    assert reg.stop_reason_ == 'zero_loss'
    np.testing.assert_array_equal(reg.weights_, [1.0])
    np.testing.assert_array_equal(reg.predict(LINE), np.full(6, 2.0))


def test_r2_first_weak_learner_is_kept():
    X = np.arange(3, dtype=float).reshape(-1, 1)
    reg = AdaBoostR2Regressor(estimator=RecordingRegressor(1.0), max_iterations=5).fit(X, [0., 1., 2.])
    assert reg.stop_reason_ == 'first_round_weak'
    np.testing.assert_array_equal(reg.predict(X), [1., 1., 1.])


def test_r2_reduces_training_error():
    X = np.linspace(0, 6, 40).reshape(-1, 1)
    y = np.sin(X[:, 0])
    error = lambda n: np.mean((AdaBoostR2Regressor(estimator=RegressionTreeRegressor(max_depth=2),
                                                   max_iterations=n).fit(X, y).predict(X) - y) ** 2)
    assert error(30) < 0.75 * error(1)


def test_ngboost_starts_from_the_marginal_and_passes_natural_gradients():
    # STEP: mean 2.5, MLE sigma 1.5, so every |y - mu| / sigma = 1: the natural
    # gradient is (mu - y, (1 - 1) / 2) and the ordinary one ((mu - y) / 2.25, 0).
    # Constant-zero learners lower nothing, so the round stops and adds nothing.
    for natural, scale in [(True, 1.0), (False, 1 / 2.25)]:
        reg = NGBoostRegressor(estimator=RecordingRegressor(0.0), natural_gradient=natural,
                               max_iterations=3).fit(LINE, STEP)
        assert len(reg.estimators_) == 2 and reg.n_iter_ == 1
        assert reg.stop_reason_ == 'no_descent'
        np.testing.assert_allclose(reg.estimators_[0].y_, (2.5 - STEP) * scale, atol=1e-15)
        np.testing.assert_allclose(reg.estimators_[1].y_, [0.0] * 6, atol=1e-15)
        np.testing.assert_allclose(reg.estimators_[0].weights_, [1 / 6] * 6, atol=1e-15)
        np.testing.assert_allclose(reg.predict(LINE), [2.5] * 6, atol=1e-15)
        np.testing.assert_allclose(reg.predict_std(LINE), [1.5] * 6, atol=1e-14)


def test_ngboost_sigma_follows_heteroscedastic_noise():
    # Noise sd 0.05 on the left half, 0.5 on the right; 200 points, stumps.
    rng = np.random.default_rng(0)
    X = np.linspace(0, 1, 200).reshape(-1, 1)
    sd = np.where(X[:, 0] < 0.5, 0.05, 0.5)
    y = rng.normal(0.0, sd)
    reg = NGBoostRegressor(estimator=RegressionTreeRegressor(max_depth=1),
                           max_iterations=100).fit(X, y)
    assert reg.n_iter_ == 100 and len(reg.estimators_) == 200
    sigma = reg.predict_std(X)
    assert sigma.shape == (200,) and np.all(sigma > 0)
    # Loose bounds: 100 rounds of shrinkage 0.1 move log sigma far from the
    # marginal (about 0.36) towards each half's noise level.
    assert np.median(sigma[:100]) < 0.15 and 0.3 < np.median(sigma[100:]) < 0.7
    assert reg.predict(X).shape == (200,)


def test_ngboost_constant_targets_raise():
    with pytest.raises(ValueError, match='non-constant'):
        NGBoostRegressor().fit(LINE, [2.0] * 6)


def test_predict_std_is_only_for_ngboost_and_needs_a_fit():
    with pytest.raises(NotFittedError):
        NGBoostRegressor().predict_std(LINE)
    assert not hasattr(GradientBoostingRegressor(), 'predict_std')


@pytest.mark.parametrize('estimator', [
    GradientBoostingRegressor(loss='hinge'),
    GradientBoostingRegressor(loss='huber', alpha=0.0),
    GradientBoostingRegressor(shrinkage=0.0),
    GradientBoostingRegressor(subsample=1.5),
    GradientBoostingRegressor(seed=-1),
    GradientBoostingRegressor(max_iterations=0),
    AdaBoostR2Regressor(loss='absolute'),
    AdaBoostR2Regressor(seed=1.5),
    NGBoostRegressor(shrinkage=0.0),
    NGBoostRegressor(shrinkage=1.5),
    NGBoostRegressor(natural_gradient='yes'),
    NGBoostRegressor(max_iterations=0),
])
def test_invalid_parameters_raise(estimator):
    with pytest.raises(ValueError):
        clone(estimator).fit(LINE, STEP)


@pytest.mark.parametrize('cls', [GradientBoostingRegressor, AdaBoostR2Regressor, NGBoostRegressor])
def test_non_finite_targets_are_rejected(cls):
    with pytest.raises(ValueError):
        cls().fit(LINE, [0., 1., np.nan, 1., 2., 3.])


@pytest.mark.parametrize('cls', [GradientBoostingRegressor, AdaBoostR2Regressor, NGBoostRegressor])
def test_predict_before_fit_raises(cls):
    with pytest.raises(NotFittedError):
        cls().predict(LINE)


@pytest.mark.parametrize('cls', [GradientBoostingRegressor, AdaBoostR2Regressor, NGBoostRegressor])
def test_failed_refit_clears_state(cls):
    reg = cls(max_iterations=2).fit(LINE, STEP)
    reg.set_params(max_iterations=0)
    with pytest.raises(ValueError):
        reg.fit(LINE, STEP)
    with pytest.raises(NotFittedError):
        reg.predict(LINE)
