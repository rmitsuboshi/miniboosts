# MiniBoosts for Python

Python bindings for the Rust [MiniBoosts](https://github.com/rmitsuboshi/miniboosts)
library, with scikit-learn-style binary classifiers, multi-class classifiers,
and regressors.
Boosting and aggregation use the Rust implementations; weak learners can be
native Rust learners or Python/sklearn estimators.

Try the algorithms in the browser with the
[interactive demo](https://rmitsuboshi.github.io/miniboosts/).

## Install

Requires Python 3.10+, NumPy 1.24+, and scikit-learn 1.6+ (below 2):

```sh
python -m pip install miniboosts
```

Prebuilt wheels cover Linux (glibc and musl; x86_64 and aarch64), macOS
(x86_64 and arm64), and Windows (x64 and arm64), for every CPython from 3.10
(one abi3 wheel per platform). On other platforms pip builds the source
distribution, which needs Rust 1.85+.

To install from a checkout instead, run this from the repository root:

```sh
python -m pip install ./python
```

The Rust crate remains usable without Python or PyO3; `python/` is a separate
Cargo package that is published to PyPI only.

For development:

```sh
python -m pip install 'maturin>=1.9,<2' 'pytest>=8' 'numpy>=1.24' 'scikit-learn>=1.6,<2'
maturin develop --manifest-path python/Cargo.toml --release
python -m pytest python/tests
```

## Train and predict

```python
import numpy as np
from miniboosts import AdaBoostClassifier, DecisionTreeClassifier

X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
y = np.array(["cat", "cat", "dog", "dog"])
model = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1),
    tolerance=0.01,
    max_iterations=100,
)
model.fit(X, y)  # warns: 'cat' -> -1, 'dog' -> +1
labels = model.predict(X)  # original labels
scores = model.decision_function(X)
```

`fit(X, y)` returns the same estimator and always starts a fresh fit. Predictions
before a successful fit raise `sklearn.exceptions.NotFittedError`. A failed
refit discards the previous model. Constructors only store configuration.

Inputs must be dense, finite real numeric matrices and one-dimensional binary
labels (finite numbers, booleans, or strings; do not mix text and numbers). `classes_` gives the sorted classes:
`classes_[0]` maps to -1 and `classes_[1]` to +1. Conversion emits one
`UserWarning` per fit showing the mapping; labels already equal to -1/+1 need
no warning. Missing labels, one class, and more than two classes are errors.
A zero ensemble score predicts `classes_[1]`.

`decision_function` preserves the Rust algorithm's aggregation and scale. It
is not a probability, and the ensemble has no imposed [-1, +1] bound.
`get_params`, `set_params`, `sklearn.base.clone`, `Pipeline`, and sequential
`GridSearchCV` are supported. Full sklearn estimator-check compliance is not
claimed.

## Choose a weak learner

The default `estimator=None` uses `DecisionTreeClassifier(max_depth=1)`
(`RegressionTreeRegressor()` for the regression boosters and
`MulticlassTreeClassifier()` for the multi-class ones below).
A custom learner should implement sklearn's estimator cloning convention
(e.g. inherit `BaseEstimator` and expose constructor parameters), and:

- `fit(X, y, sample_weight=weights)` trains on encoded -1/+1 labels and the
  boosting distribution. It must actually use those sample weights.
- `decision_function(X)` returns a numeric vector of shape `(len(X),)`.
  Every value must be finite and within **[-1, +1]**. Positive confidence means
  the +1 class. If the learner exposes `classes_`, it must be `[-1, +1]`.

`GradientBoostingClassifier` and `LogitBoostClassifier` instead need a
**regression** weak learner, such as sklearn's `DecisionTreeRegressor` or the
native `RegressionTreeRegressor`:

- `fit(X, z, sample_weight=weights)` fits the real-valued working response `z`
  (pseudo-residuals for gradient boosting, the clipped Newton response for
  LogitBoost) under the given weights (uniform for gradient boosting).
- `predict(X)` returns a finite numeric vector of shape `(len(X),)`; the values
  are unbounded.

Each boosting round fits an independent clone. The original estimator is not
modified. Predictions must be deterministic for a fitted learner and fixed
inputs: Rust caches training scores. Set random seeds on stochastic learners
for reproducible training.

Invalid confidence raises an error during training or prediction, with the
learner class, round, row (zero-based), and value for range/nonfinite failures.
There is no clipping or automatic score/probability transformation. Exceptions
raised by custom learners propagate to the caller. Rust algorithm failures and
numerical solver stops of SoftBoost, TotalBoost, BrownBoost, RobustBoost,
gradient boosting, and LogitBoost raise `RuntimeError`.

Many sklearn estimators have unbounded `decision_function` outputs or only
provide `predict`. To explicitly use **hard predictions** as -1/+1 weak scores:

```python
from sklearn.tree import DecisionTreeClassifier as SklearnTree
from miniboosts import AdaBoostClassifier, PredictionAdapter

model = AdaBoostClassifier(
    estimator=PredictionAdapter(SklearnTree(max_depth=2, random_state=0)),
    max_iterations=100,
)
model.fit(X, y)
```

`PredictionAdapter` discards confidence magnitude. Its wrapped estimator must
accept `sample_weight`. It does not silently rescue invalid confidence from a
learner passed directly to a booster.

### Native weak learners

These wrap the Rust weak learners. Each can also be used on its own: its `fit`
accepts `sample_weight` (normalized to a distribution), and labels are encoded
as for the boosters. Rust failures (e.g. non-convergence) raise `RuntimeError`.

| Python class | Parameters (defaults) | Hypothesis |
| --- | --- | --- |
| `DecisionTreeClassifier` | `max_depth=1`, `split_by="entropy"`, `exact_splits=False`, `leaf_confidence="purity"` | Weighted tree with bounded leaf confidence |
| `BoundedLinearClassifier` | none | Edge-maximizing `(w·x + b) / S`, `‖(w, b)‖₂ ≤ 1`, `S = √(R² + 1)` |
| `LogisticRegressionClassifier` | `regularization=1e-4`, `output="sign"` | Weighted L2-regularized logistic regression |
| `NaiveBayesClassifier` | `var_smoothing=1e-9` | Weighted Gaussian naive Bayes, `P(+1∣x) − P(−1∣x)` |
| `TwoLayerNetworkClassifier` | `hidden_units=8`, `activation="tanh"`, `loss="logistic"`, `output="tanh"`, `optimizer="adopt"`, `learning_rate=0.1`, `iterations=300`, `batch_size=None`, `regularization=1e-4`, `seed=0`, `min_edge=0.01`, `max_retries=3` | Network with one hidden layer, `tanh(s(x))` or its sign |
| `RBFClassifier` | `bandwidth` (required), `centers=None`, `selection="largest"`, `gamma=None` | Edge-maximizing Gaussian bump `±exp(−‖x − c‖² / (2σ²))` |
| `FiniteClassClassifier` | `hypotheses` (required), `with_negations=False`, `selection="largest"`, `gamma=None` | Edge-maximizing (or adversarial) member of a fixed list |
| `MulticlassTreeClassifier` | `max_depth=2`, `split_by="entropy"`, `exact_splits=False` | Weighted tree for two or more classes (for multi-class boosters) |
| `MulticlassNaiveBayesClassifier` | `var_smoothing=1e-9` | Weighted Gaussian naive Bayes for two or more classes (for multi-class boosters) |
| `RegressionTreeRegressor` | `max_depth=3`, `n_bins=None` | Weighted least-squares regression tree (for regression boosters) |

`RegressionTreeRegressor` considers every split between consecutive distinct
values of a feature (threshold at the midpoint) when the feature has at most
`n_bins` distinct values (default cap 255); above the cap it uses `n_bins`
bins holding about the same number of examples each, and the best split may
be missed. `DecisionTreeClassifier` cuts its bins the same way, with a cap of
255.

- `DecisionTreeClassifier` splits by `"entropy"`, `"edge"`, `"gini"`, or
  `"twoing"`. `exact_splits=True` tries every midpoint between distinct values
  even for a feature with more than 255 of them, and `leaf_confidence="sign"` makes leaves
  predict `±1`. With `max_depth=1`, `split_by="edge"`, `exact_splits=True`,
  and `leaf_confidence="sign"`, it is an exact edge-maximizing decision stump.
- `BoundedLinearClassifier` exactly maximizes the edge over its class; `R` is
  the largest training-row norm, and confidences outside that radius are
  clamped to [-1, +1]. Boosting it yields a single linear function. The class
  depends on feature scale.
- `LogisticRegressionClassifier` minimizes a surrogate loss and need not
  maximize the edge (it can return a zero-edge hypothesis on symmetric data).
  `output="sign"` gives a halfspace; `"tanh"` gives `tanh((w·x + b)/2)`.
  The bias is regularized too.
- `NaiveBayesClassifier` uses weighted means, variances, and priors; it has no
  edge guarantee. With uniform weights it matches sklearn's `GaussianNB`.
- `TwoLayerNetworkClassifier` standardizes the features by their weighted
  mean and standard deviation, then minimizes the weighted `loss`
  (`"logistic"`: `ln(1 + e^{−2ys})`; `"squared"`: `(y − tanh s)² / 2`) plus
  `regularization / 2` times the squared weights, with `iterations` updates
  of ADOPT or Adam. Each update uses all rows, or `batch_size` rows drawn
  with replacement (an unbiased gradient, as ADOPT's analysis assumes). A
  network with a negative edge is negated; one with an edge below `min_edge`
  is retrained from a new initialization up to `max_retries` times, and
  `edge_shortfall_` is `True` if none reached it. The random stream depends
  only on `seed` and `sample_weight`, so every boosting round gets a
  different stream and a fit can be reproduced. It has no edge guarantee,
  and each fit costs `O(iterations · batch · hidden_units · features)`. The
  default learning rate was chosen on a small two-dimensional example and is
  not tuned for other data.
- `RBFClassifier` chooses among bumps centered at the training rows indexed by
  `centers` (all rows by default). After fitting, `center_index_`, `center_`,
  and `sign_` describe the chosen bump. The class has no bias term, and each
  fit evaluates every bump on every row (`O(n k d)` for `k` centers).
- `FiniteClassClassifier` takes already fitted objects with
  `decision_function` values in [-1, +1] and selects the one with the largest
  weighted edge (`-h` too with `with_negations=True`; ties go to the smaller
  index, then to `+h`). `index_`, `sign_`, and `hypothesis_` describe the
  choice. `clone` keeps the same hypothesis objects instead of refitting
  copies; do not mutate them.
- `selection` makes `FiniteClassClassifier` and `RBFClassifier` an adversarial
  weak learner for testing boosters under the weak-learning assumption with
  edge `gamma`: `"weakest"` returns the member with the smallest edge that is
  at least `gamma`, and `"exactly"` scales it so that its edge is exactly
  `gamma` (`sign_` holds the signed scale). If no member reaches `gamma`, the
  largest edge is used and `assumption_violated_` is `True`.

## Sparse input

`fit`, `decision_function`, and `predict` accept `scipy.sparse` matrices and
arrays of any format; they are converted to CSC, like the output of
`sklearn.datasets.load_svmlight_file`:

```python
from sklearn.datasets import load_svmlight_file
from miniboosts import AdaBoostClassifier, DecisionTreeClassifier

X, y = load_svmlight_file("train.svm")  # a scipy.sparse CSR matrix
clf = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=3)).fit(X, y)
```

The native weak learners and `RegressionTreeRegressor` then store every
feature sparsely in Rust, and the trees and linear learners work on the stored
entries. On 20000 examples with 300 features and 1% nonzero entries, fitting
and evaluating one `DecisionTreeClassifier(max_depth=3)` took 27 ms instead of
547 ms for the same data as a dense array, and one `BoundedLinearClassifier`
21 ms instead of 398 ms, one `NaiveBayesClassifier` 32 ms instead of 496 ms,
and one `RBFClassifier` with 50 centers 29 ms instead of 1046 ms (Apple
M-series, release build, conversion included).

A sparse matrix and the equal dense array give results that agree up to
rounding in the last bits, because sums over a sparse feature leave out its
zeros. A decision tree can therefore choose a different split when two
candidates have exactly the same score, which happens on small samples.
Entries stored as `0.0` are treated as zeros, duplicate entries are summed, and
your matrix is not modified. Boosters and the sub-sample majorities pass the
sparse matrix on to the weak learner, so a custom weak learner must accept it.
`center_` of `RBFClassifier` is a dense vector.

## Algorithms and parameters

The binary boosters accept `estimator=None` and `max_iterations=100` (SparsiBoost and
boost-by-majority: `None`, see below). The latter is a hard cap on calls to the Rust boosting
step; the algorithm may stop earlier.

| Python class | Additional parameters (defaults) |
| --- | --- |
| `AdaBoostClassifier` | `tolerance=0.01` |
| `AdaBoostVClassifier` | `tolerance=0.01` |
| `ArcGvClassifier` | none |
| `BoostByMajorityClassifier` | `gamma` (required), `tolerance=0.01`, `max_iterations=None` |
| `BrownBoostClassifier` | `tolerance=0.1`, `edge_threshold=1e-3` |
| `GradientBoostingClassifier` | `loss="logistic"`, `shrinkage=1.0` (regression weak learner) |
| `LogitBoostClassifier` | `max_response=4.0` (regression weak learner) |
| `MadaBoostClassifier` | `tolerance=0.01` |
| `LPBoostClassifier` | `nu=1.0`, `tolerance=0.01` (at least `1e-6`) |
| `ERLPBoostClassifier` | `nu=1.0`, `tolerance=0.01` |
| `CorrectiveERLPBoostClassifier` | `nu=1.0`, `tolerance=0.01`, `update_rule="short_step"` |
| `MLPBoostClassifier` | `nu=1.0`, `tolerance=0.01`, `update_rule="line_search"` |
| `RobustBoostClassifier` | `tolerance=0.1`, `theta=0.0`, `sigma_f=0.1` |
| `SmoothBoostClassifier` | `gamma=0.25`, `kappa=0.1` |
| `SoftBoostClassifier` | `nu=1.0`, `tolerance=0.01` |
| `SparsiBoostClassifier` | `n_hypotheses=None`, `tolerance=None`, `seed=0`, `max_iterations=None`, `first_stage="adaboostv"`, `first_stage_tolerance=0.01` |
| `TotalBoostClassifier` | `tolerance=0.01` |
| `GraphSeparationBoostingClassifier` | none |

### Majorities of boosters on sub-samples

`MajorityOfFiveClassifier(estimator=None, n_parts=5, seed=0)` (Høgsgaard,
Larsen, and Mathiasen, NeurIPS 2024) splits the shuffled rows into `n_parts`
disjoint parts, and `LarsenRitzertClassifier(estimator=None, seed=0,
max_subsamples=None)` (Larsen and Ritzert, NeurIPS 2022) uses Hanneke's about
`m^0.79` overlapping sub-samples. Both fit a clone of `estimator` (a booster,
by default `AdaBoostClassifier()`) on each and predict by unweighted majority;
`estimators_` holds the fitted voters. Their sample-optimality guarantees need
voters that reach large margins (`Ω(γ)` for Majority-of-5, `γ/2` for
Larsen–Ritzert); `max_subsamples` is an approximation without the guarantee.
A part with a single label makes the voter's fit fail.

### Boosters as weak learners

`BoostedLearnerClassifier(estimator=None, sample_size=None, seed=0, sign=False)`
makes a booster a weak learner, so boosters can be nested:

```python
inner = BoostedLearnerClassifier(estimator=AdaBoostClassifier(max_iterations=10))
model = LPBoostClassifier(estimator=inner).fit(X, y)
```

Its `fit(X, y, sample_weight)` draws `sample_size` rows (default: as many as
`X` has) from the weights, with replacement, and fits a clone of `estimator`
(default `AdaBoostClassifier()`) on them; the rows (`rows_`) depend only on
`seed` and the weights. The confidence is the booster's `decision_function`,
or its -1/+1 prediction with `sign=True`. If every drawn row has the same label, no booster is fitted and
that label is predicted everywhere (`estimator_` is `None`). This is boosting
by resampling: the inner booster's guarantees hold on the drawn rows, and its
edge under the weights is only approximated.

`tolerance` has the original algorithm-specific meaning: an iteration-budget
parameter for AdaBoost/MadaBoost, a margin-update and budget parameter for
AdaBoostV, or an optimization stopping tolerance for the LP-based methods.
Equal values do not imply equal accuracy. `nu` lies in [1, number of examples]
and caps example weights at `1/nu`. SmoothBoost requires `0 < gamma < 0.5` and
`0 < kappa < 1`; its weak-learning assumption must hold on each distribution.
`update_rule` accepts `classic`, `short_step`, or `line_search`.

BrownBoost's `tolerance` is the target training error `ε` in (0, 1), which
sets the total time `c = (erfc⁻¹(ε))²`; `edge_threshold` is `ν` in [0, 1).
BrownBoost has no iteration bound, so `max_iterations` matters. After fitting,
`total_time_` is `c` and `remaining_time_` is the time left: `≤ 0` means the
loop exited, which is when Theorem 2 of Freund (2001) bounds the training error
by `ε`. A positive value means training stopped early and the bound does not
apply.

RobustBoost (Freund, 2009) is a BrownBoost variant for label noise.
`tolerance` is the error goal `ε` in (0, 1), `theta ≥ 0` the goal margin (on the
scale of the unnormalized scores; choose it by cross-validation), and
`sigma_f > 0` the final width. `remaining_time_` is `1 - t`: `0` means the
clock reached 1, so at most a fraction `2ε` of the training scores `y H(x)` are
at most `theta` (and so at most `2ε` of the training examples are
misclassified). A positive value means training stopped early.

Arc-gv (Breiman, 1999) converges to the best minimal margin only
asymptotically, so `max_iterations` is the round limit. `"algorithm_stop"`
means a step of size 0: the weak hypothesis does not beat the current minimal
margin, which certifies the optimum only if the weak learner minimizes the
weighted loss over its class.

Boost-by-majority (Freund, 1995) is not adaptive: `gamma` in (0, 1/2) is the
assumed advantage (weighted error at most `1/2 - gamma`) and `tolerance` the
target training error. It combines `k = ⌈ln(1/tolerance) / (2 gamma²)⌉`
hypotheses (`n_rounds_`) by an unweighted vote of their predicted signs, so
`decision_function` is the mean vote. With `max_iterations=None` all `k` rounds
can run; `decided_early_` is `True` if training stopped because every
example's final vote was already decided. If the advantage assumption fails,
the bound `exp(-2 gamma² k) ≤ tolerance` on the training error does not apply.

Gradient boosting (Friedman, 2001) fits each regression weak learner to the
pseudo-residuals with uniform weights, line-searches the step, and multiplies
it by `shrinkage` in (0, 1]. `loss` is `"logistic"` (binomial deviance),
`"exponential"`, or `"squared"`. LogitBoost (Friedman, Hastie, and Tibshirani,
2000) takes Newton steps on the binomial log-likelihood, fitting the working
response clipped to `[-max_response, max_response]` (`max_response ≥ 1`) by
weighted least squares. Both run exactly `max_iterations` rounds unless they
stop early, and give no training-error bound. After fitting, `intercept_` and
`coefficients_` give the additive score `F = intercept_ + Σ coefficients_[t]
h_t(x)` over the kept hypotheses; `decision_function` is `tanh(F)` (`F`
clamped to [-1, +1] for the squared loss), the class-probability difference
when `F` is half the log-odds.

### Multi-class classification

`AdaBoostM1Classifier`, `SAMMEClassifier` and `AdaBoostM2Classifier` take two or
more classes with any labels the binary boosters accept. No warning is given,
since `classes_` keeps the labels and `predict` returns them.

| Python class | Parameters (defaults) | Demand on each weak learner |
| --- | --- | --- |
| `AdaBoostM1Classifier` | `estimator=None`, `max_iterations=100` | weighted error below 1/2 |
| `SAMMEClassifier` | `estimator=None`, `max_iterations=100` | weighted error below 1 - 1/K |
| `AdaBoostM2Classifier` | `estimator=None`, `max_depth=2`, `exact_splits=False`, `max_iterations=100` | pseudo-loss below 1/2 |

```python
import numpy as np
from miniboosts import MulticlassTreeClassifier, SAMMEClassifier

rng = np.random.default_rng(0)
y = np.repeat(["a", "b", "c"], 50)
X = rng.normal(size=(150, 2)) + 2 * np.repeat([[0, 0], [1, 0], [0, 1]], 50, axis=0)
clf = SAMMEClassifier(estimator=MulticlassTreeClassifier(max_depth=2), max_iterations=50).fit(X, y)
print(clf.score(X, y), clf.decision_function(X).shape)
```

`decision_function(X)` returns the normalized votes with one column per entry of
`classes_`, also for two classes (scikit-learn returns one column there).

AdaBoost.M1 (Freund and Schapire, 1997) and SAMME (Zhu et al., 2009) differ only
in the term `log(K - 1)` of the votes and are equal for two classes. Their weak
learner (default `MulticlassTreeClassifier()`) needs
`fit(X, y, sample_weight=...)` and `predict(X)`; scikit-learn classifiers work.
`MulticlassNaiveBayesClassifier()` gives curved boundaries instead of
axis-parallel ones, but may stop after a few rounds.
It is trained on the class indices `0..K-1`. A stump predicts only two classes,
so on four or more balanced classes it never meets AdaBoost.M1's demand. SAMME's
demand is easier to meet, but gives no bound on the training error.

AdaBoost.M2 (Freund and Schapire, 1997) keeps a weight for every wrong label of
every row. Its weak learner must take a cost per row and class, which
`sample_weight` cannot express, so by default it uses the native cost-sensitive
tree. With `estimator`, a weak learner of the binary boosters such as
`RBFClassifier(bandwidth=1.0)`, every round fits it once per class and keeps the
fit of least cost, which scores that class only; `max_depth` and `exact_splits`
are then unused. `estimators_` and `estimator_classes_` hold the kept fits and
their classes.

`weights_` holds the votes, which sum to 1. `stop_reason_` is
`"max_iterations"`, `"no_advantage"` (a weak learner missed the demand and was
discarded), `"first_round_weak"` (the same in round 1; it is kept alone), or
`"zero_error"` (a weak learner makes no error and is the whole model).

### Regression

`GradientBoostingRegressor`, `AdaBoostR2Regressor` and `NGBoostRegressor` fit
real-valued targets (any finite `y`) and return real predictions from
`predict(X)`. All take a regression weak learner (default
`RegressionTreeRegressor()`):

| Python class | Additional parameters (defaults) |
| --- | --- |
| `GradientBoostingRegressor` | `loss="squared"`, `alpha=0.9`, `shrinkage=1.0`, `subsample=1.0`, `seed=0`, `max_iterations=100` |
| `AdaBoostR2Regressor` | `loss="linear"`, `seed=0`, `max_iterations=100` |
| `NGBoostRegressor` | `natural_gradient=True`, `shrinkage=0.1`, `max_iterations=100` |

```python
import numpy as np
from miniboosts import GradientBoostingRegressor, RegressionTreeRegressor

X = np.linspace(0, 6, 60).reshape(-1, 1)
y = np.sin(X[:, 0])
reg = GradientBoostingRegressor(estimator=RegressionTreeRegressor(max_depth=2),
                                loss="huber", shrinkage=0.5, max_iterations=50).fit(X, y)
print(np.mean((reg.predict(X) - y) ** 2))
```

Gradient boosting for regression (Friedman, 2001) starts from the mean
(`"squared"`) or the median (`"absolute"`, `"huber"`) of `y`, fits each weak
learner to the pseudo-residuals, and line-searches the step exactly (squared,
absolute) or by bisection (Huber, whose `delta` is the `alpha`-quantile of the
absolute residuals each round). With `subsample < 1` (Friedman, 2002) each round
uses `max(1, round(subsample * n))` rows drawn with `seed`; the weak learner
gets weight 0 on the others, so it must respect zero sample weights.
`intercept_` and `coefficients_` give `F = intercept_ + Σ coefficients_[t]
h_t(x)`. `stop_reason_ == "zero_hypothesis"` means a weak learner returned 0
on the rows used (for example the targets are already fitted); it is discarded.

AdaBoost.R2 (Drucker, 1997) draws a bootstrap sample from its distribution each
round (passed as count weights `c_i / n`), scales each round's absolute errors
by their maximum into losses in [0, 1] (`"linear"`, `"square"`,
`"exponential"`), and stops when the weighted average loss reaches 1/2. It
predicts the weighted median of the weak predictions with weights
`weights_[t] = ln(1/beta_t)`. `stop_reason_` is `"average_loss_half"`,
`"zero_loss"` (a learner fits exactly and is the whole model),
`"first_round_weak"` (the first learner already has average loss ≥ 1/2 and is
kept alone), or `"max_iterations"`.

NGBoost (Duan et al., 2020) predicts a Normal distribution `N(μ(x), σ(x)²)`:
`predict(X)` gives `μ` and `predict_std(X)` gives `σ`. It starts from the mean
and the maximum-likelihood standard deviation of `y` (which must not be
constant) and minimizes the negative log-likelihood. Each round fits the weak
learner twice with uniform weights, to the natural gradient for `μ` and for
`log σ` (the ordinary gradient with `natural_gradient=False`), so
`estimators_` holds two learners per round (`μ` first) and `n_iter_` counts
rounds. The step is halved from 1 until the total negative log-likelihood
falls (the paper's line search), then scaled by `shrinkage`. `stop_reason_` is
`"max_iterations"` or `"no_descent"` (no step lowered the score; that round's
learners are not used).

SparsiBoost needs `n_hypotheses` (at most `T` output hypotheses), `tolerance`
(target gap `v`), or both; the size cap takes precedence. It runs AdaBoostV
for a round count derived from the target, then sparsifies the ensemble with a
seeded randomized discrepancy step (equal seeds give equal results). With
`max_iterations=None` all of these rounds run; a smaller cap truncates
AdaBoostV and voids the guarantee. After fitting, `adaboostv_rounds_` and
`adaboostv_tolerance_` give the AdaBoostV stage, `n_selected_` the number of
hypotheses with nonzero weight (possibly fewer than `T`),
`sparsification_error_` the largest change of a training margin, and
`sparsification_within_tolerance_` whether it is at most `v/2` (`None` without
a `tolerance`). `estimators_` holds all AdaBoostV-round learners, including
those the sparsification dropped.

See the [repository README](https://github.com/rmitsuboshi/miniboosts#readme)
and the [Rust documentation](https://docs.rs/miniboosts) for references and
guarantees.

After fitting, `n_iter_` records the number of successfully produced weak
learners, excluding terminal calls that do not train a learner. `stop_reason_` is `"max_iterations"`,
`"algorithm_stop"`, or one of the algorithm-specific values below. `"algorithm_stop"` is an algorithm stop, not a generic
convergence certificate. `"round_budget"` means SmoothBoost reached its
theoretical round bound without its stopping test firing, so its margin
guarantee does not apply. `"edge_threshold"` means a BrownBoost weak hypothesis
had weighted correlation at most `edge_threshold`; it was discarded, training
stopped before the time ran out, and Theorem 2 does not apply.
`"nonpositive_edge"` is the same for a RobustBoost weak hypothesis with
nonpositive weighted correlation. `"zero_hypothesis"` means a gradient
boosting weak learner predicted 0 on every training row, so the step is
undefined. `"no_minimizer"` means that, for the logistic or exponential loss,
the weak hypothesis ordered every training example correctly
(`y h(x) ≥ 0`), so the loss decreases for every step size and the line search
has no minimizer; on small or separable data a deep tree can cause this in
round 1, leaving only the intercept (use a shallower tree or the squared loss). `"weights_underflow"` means every LogitBoost weight `p(1 - p)`
underflowed to 0 (the training scores have saturated); it is detected before
the weak learner is called. In the other cases the candidate of the last
round is discarded.

`estimators_` and `estimator_rounds_` expose all successfully
produced candidates, including candidates discarded by the Rust algorithm.
Do not mutate these fitted learners or lists.

## Current limits

The bindings support binary and multi-class classification and regression. They
do not yet provide model persistence/pickling, `predict_proba`,
or an interactive UI. Do not share a fitted model across concurrent prediction
calls. Process-based workflows that serialize fitted native models are not
supported. Native weak-learner fitting releases the Python GIL; the entire boosting
loop does not. Feature matrices cross into Rust as the bytes of their arrays
(one copy), and Rust copies them once more into its column store; boosters
also copy `X` for every weak-learner call. Include this overhead when
reporting Python-facing timings. Training caches use O(nT) memory
for n examples and T candidate learners, in addition to algorithm-specific
storage. Free-threaded CPython builds are not supported.
