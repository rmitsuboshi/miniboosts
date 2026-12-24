import numpy as np
import pytest
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier as SklearnTree
from miniboosts import (
    AdaBoostClassifier, AdaBoostM1Classifier, AdaBoostM2Classifier, MulticlassTreeClassifier,
    PredictionAdapter, SAMMEClassifier,
)

BOOSTERS = [AdaBoostM1Classifier, SAMMEClassifier, AdaBoostM2Classifier]


def blobs(n=150, k=3, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % k
    angle = 2 * np.pi * y / k
    return np.c_[np.cos(angle), np.sin(angle)] + rng.normal(scale=.5, size=(n, 2)), y


class Scripted(ClassifierMixin, BaseEstimator):
    """Predicts given class indices, whatever the data."""
    def __init__(self, values):
        self.values = values

    def fit(self, X, y, sample_weight=None):
        self.weights_, self.y_ = np.array(sample_weight), np.array(y)
        return self

    def predict(self, X):
        return np.array(self.values)


@pytest.mark.parametrize('booster', BOOSTERS)
def test_learns_and_restores_labels(booster):
    X, y = blobs()
    names = np.array(['wolf', 'ant', 'bee'])[y]
    clf = booster(max_iterations=50).fit(X, names)
    assert clf.classes_.tolist() == ['ant', 'bee', 'wolf']
    votes = clf.decision_function(X)
    assert votes.shape == (150, 3)
    # Every weak classifier votes for one class, and the weights sum to 1.
    np.testing.assert_allclose(votes.sum(axis=1), 1, atol=1e-12)
    np.testing.assert_array_equal(clf.predict(X), clf.classes_[votes.argmax(axis=1)])
    assert clf.score(X, names) > .9
    np.testing.assert_allclose(clf.weights_.sum(), 1, atol=1e-12)


def test_first_votes_and_weights_by_hand():
    X, y = np.arange(5.).reshape(-1, 1), np.array([0, 0, 1, 1, 2])
    h = Scripted([0, 0, 1, 1, 1])
    # Error 1/5: the last weight grows by 4 (M1) or 4 * (K - 1) = 8 (SAMME).
    for booster, factor in ((AdaBoostM1Classifier, 4), (SAMMEClassifier, 8)):
        clf = booster(estimator=h, max_iterations=2).fit(X, y)
        np.testing.assert_allclose(clf.estimators_[0].weights_, .2)
        np.testing.assert_allclose(clf.estimators_[1].weights_,
                                   np.array([1, 1, 1, 1, factor]) / (4 + factor), atol=1e-12)
        # The same hypothesis now has exactly the threshold error.
        assert (len(clf.weights_), clf.n_iter_, clf.stop_reason_) == (1, 2, 'no_advantage')


@pytest.mark.parametrize('values,reason', [([0, 0, 1, 1, 2], 'zero_error'),
                                           ([1, 1, 2, 2, 0], 'first_round_weak')])
def test_other_stop_reasons(values, reason):
    X, y = np.arange(5.).reshape(-1, 1), [0, 0, 1, 1, 2]
    for booster in (AdaBoostM1Classifier, SAMMEClassifier):
        clf = booster(estimator=Scripted(values)).fit(X, y)
        assert clf.stop_reason_ == reason
        np.testing.assert_array_equal(clf.weights_, [1.])
        np.testing.assert_array_equal(clf.predict(X), values)


def test_two_classes_match_binary_adaboost():
    X, y = blobs(k=2, seed=3)
    y = 2 * y - 1
    # Later rounds of this sample have tied stumps, which rounding resolves; the
    # Rust tests compare more rounds on a sample without ties.
    stump = MulticlassTreeClassifier(max_depth=1, split_by='edge')
    binary = AdaBoostClassifier(estimator=PredictionAdapter(stump), max_iterations=2).fit(X, y)
    models = [AdaBoostM1Classifier(estimator=stump, max_iterations=2),
              SAMMEClassifier(estimator=stump, max_iterations=2),
              AdaBoostM2Classifier(max_depth=1, max_iterations=2)]
    for clf in models:
        votes = clf.fit(X, y).decision_function(X)
        assert votes.shape == (150, 2)
        np.testing.assert_allclose(votes[:, 1] - votes[:, 0], binary.decision_function(X), atol=1e-9)


def test_stump_on_four_balanced_classes():
    X, y = np.arange(8.).reshape(-1, 1), np.repeat(np.arange(4), 2)
    stump = MulticlassTreeClassifier(max_depth=1, split_by='edge')
    assert AdaBoostM1Classifier(estimator=stump).fit(X, y).stop_reason_ == 'first_round_weak'
    assert len(SAMMEClassifier(estimator=stump, max_iterations=10).fit(X, y).weights_) > 1
    assert AdaBoostM2Classifier(max_depth=1).fit(X, y).score(X, y) == 1


@pytest.mark.parametrize('weak', [SklearnTree(max_depth=2), GaussianNB()])
def test_sklearn_weak_learners(weak):
    X, y = blobs()
    clf = SAMMEClassifier(estimator=weak, max_iterations=10).fit(X, y + 5)
    assert clf.score(X, y + 5) > .85


@pytest.mark.parametrize('booster', BOOSTERS + [MulticlassTreeClassifier])
def test_sparse_input_matches_dense(booster):
    X, y = blobs()
    X = np.where(np.abs(X) < .5, 0, X)
    a, b = booster().fit(X, y), booster().fit(sparse.csr_matrix(X), y)
    np.testing.assert_array_equal(a.predict(X), b.predict(sparse.csc_matrix(X)))


@pytest.mark.parametrize('booster', BOOSTERS + [MulticlassTreeClassifier])
def test_invalid_data_and_failed_refit(booster):
    X, y = blobs()
    clf = clone(booster()).fit(X, y)
    with pytest.raises(ValueError, match='incorrect|features'):
        clf.predict(X[:, :1])
    with pytest.raises(ValueError, match='at least two classes'):
        clf.fit(X, np.zeros(len(y)))
    with pytest.raises(NotFittedError):
        clf.predict(X)
    with pytest.raises(ValueError, match='missing values'):
        clf.fit(X, np.where(y == 0, np.nan, y))


@pytest.mark.parametrize('clf,match', [
    (AdaBoostM1Classifier(max_iterations=0), 'max_iterations'),
    (AdaBoostM2Classifier(max_iterations=0), 'max_iterations'),
    (AdaBoostM2Classifier(max_depth=0), 'max_depth'),
    (AdaBoostM2Classifier(exact_splits=1), 'exact_splits'),
    (MulticlassTreeClassifier(max_depth=0), 'max_depth'),
    (MulticlassTreeClassifier(split_by='x'), 'split_by'),
])
def test_invalid_parameters(clf, match):
    with pytest.raises(ValueError, match=match):
        clf.fit(*blobs())


@pytest.mark.parametrize('values,match', [([0, 0, 3], 'expected a class index'),
                                          ([0, 0], 'prediction shape'),
                                          ([0, .5, 1], 'expected a class index')])
def test_invalid_weak_predictions(values, match):
    with pytest.raises(ValueError, match=match):
        SAMMEClassifier(estimator=Scripted(values)).fit(np.eye(3), [0, 1, 2])
