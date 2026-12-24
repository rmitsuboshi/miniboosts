# Regression boosting: design

Phase "Regression" of the task-typed design
([2026-12-05](2026-12-05-task-typed-boosting-design.md)); candidates and
references in [`docs/algorithms/survey.md`](../../algorithms/survey.md).

## Intent

MiniBoosts can pose a regression problem to its weak learners
(`Weighted<Real>`) but has no booster that *solves* regression: today's
`GradientBoosting` trains on ±1 labels. Add regression boosters on
`Sample<Real>` that return a `Regressor`, from the classical method to the
practical standard, so that the demo's Regression tab can show how the
methods evolved.

## Goals

- Boosters on `Sample<Real>` with `type Problem = Weighted<Real>`, in
  `src/boosters/regression/`:
  1. **AdaBoost.R2** (Drucker 1997).
  2. **Gradient boosting, squared loss** (Friedman 2001 LS_Boost; L2Boost).
  3. **Gradient boosting, LAD and Huber losses** (Friedman 2001 LAD, M).
  4. **Stochastic gradient boosting** (Friedman 2002): row subsampling as an
     option of 2–3.
- Full add-algorithm checklist: library exports, `MIGRATION.md`, Python
  bindings and estimators, README tables, the web demo's Regression tab.
- The binary `GradientBoosting` and `GbmLoss` keep their API and their golden
  outputs bit for bit.

## Non-goals

- Second-order (XGBoost-style) steps: equal to first-order steps for the
  squared loss, so they show nothing in a regression demo; they come with
  multi-class.
- NGBoost, LP regression boosting, ε-insensitive boosting: later.
- Friedman's TreeBoost per-leaf updates: boosters stay independent of the
  weak learner (as today).

## Approaches

- **A (chosen by the user):** separate regression boosters; the bisection
  line search is moved to a private shared module used by both the binary
  and the regression GBM.
- B: make `GradientBoosting` generic over the label type with a loss trait
  per label type. Rejected: breaks the binary API and adds a layer of
  abstraction.

## Design

### `GradientBoostingRegression<'a, H>` (`boosters::regression`)

Builder (same parameter names as the binary GBM where the role is the same):
`init(&Sample<Real>)`, `loss(RegressionLoss)`, `shrinkage(ν)` (`(0, 1]`,
default `1.0`), `force_quit_at(T)` (required), `subsample(f)` (`(0, 1]`,
default `1.0`), `seed(u64)` (default `0`), `numerical_stop_reason()`.
Output: `AdditiveModel<H>` (already a `Regressor`).

`RegressionLoss` (Friedman 2001, Table 1 / Algorithms 2–4):

| Variant | `L(y, F)` | `F_0` | pseudo-residual | line search |
|---|---|---|---|---|
| `Squared` (default) | `(y − F)² / 2` | mean | `y − F` | closed form `Σ r h / Σ h²` |
| `Absolute` | `|y − F|` | median | `sign(y − F)` | weighted median of `r_i / h_i`, weights `|h_i|` (exact) |
| `Huber { alpha }` | Huber with `δ` = `alpha`-quantile of `|y − F|` this round | median | `r` if `|r| ≤ δ`, else `δ sign(r)` | bisection on the derivative |

Round `t` (Friedman 2001 Algorithm 1; 2002 for subsampling): draw
`n = max(1, round(f m))` rows without replacement (all rows when `f = 1`,
no RNG draw); compute pseudo-residuals on them; call the weak learner with
uniform weights on the drawn rows and zero elsewhere (the regression tree
ignores zero-weight rows, and the sample keeps its features, so the tree's
cache still applies); line search on the drawn rows; `F += ν ρ h`.
Stops without adding `h` when `h` is zero on the drawn rows or the line
search has no finite minimizer (`numerical_stop_reason`), as the binary GBM
does.

### `AdaBoostR2<'a, H>` (`boosters::regression`)

Drucker 1997, including its bootstrap: each round draws `m` examples from
`p` with replacement and passes the draw counts `c_i / m` to the weak learner
as weights (equal to training on the drawn copies for a weighted
least-squares learner). *Ruling during implementation:* the first version
passed `p` itself, wrongly assuming scikit-learn does so; with a regression
tree the rounds then barely differ and boosting does not improve the fit.
scikit-learn's `AdaBoostRegressor` also resamples.

Round `t`: `h_t` from the bootstrap sample; `D = max_i |h_t(x_i) − y_i|`; losses
`L_i ∈ [0, 1]` by `R2Loss::{Linear, Square, Exponential}` = `|e|/D`,
`(e/D)²`, `1 − exp(−|e|/D)`; `L̄ = Σ p_i L_i`; if `L̄ ≥ 1/2` stop;
`β = L̄ / (1 − L̄)`; `p_i ∝ p_i β^{1 − L_i}`. Output: weighted median of the
`h_t(x)` with weights `ln(1/β_t)`, i.e. the smallest `h_t(x)` whose
cumulative weight reaches half the total.

Builder: `init`, `loss(R2Loss)` (default `Linear`), `force_quit_at(T)`
(default `100`), `seed(u64)` (default `0`).

Boundary cases (implementation choices, documented):
- `D = 0` (perfect fit on the sample): `β = 0`, infinite weight; the output
  is that hypothesis alone and training stops.
- `L̄ ≥ 1/2` in the first round: no hypothesis could be weighted; the
  hypothesis is kept with weight 1 and training stops, reported by
  `stop_reason()`.

New hypothesis `WeightedMedian<H>` in `src/hypotheses/` (`Regressor`).

### Shared code

`src/boosters/line_search.rs` (private): the bracket-and-bisect loop of
today's binary GBM, unchanged arithmetic, so the golden fixtures still
match. Weighted median helper used by both AdaBoost.R2 and the LAD line
search.

### Python

Native functions and scikit-learn estimators `GradientBoostingRegressor`
and `AdaBoostR2Regressor` (`RegressorMixin`), default weak learner the
native `RegressionTreeRegressor`; tests on Python 3.10; `python/README.md`.

### Web demo: Regression tab

Built on the Binary page (one tab bar; shared slider, play, chart, GIF save).
- Points: 1-D, a click places `(x, y)`; train/test as today.
- Board: data points, the predicted curve at the selected round, residual
  bars; AdaBoost.R2's weights as point size (the existing weight toggle).
- Chart: training and test MSE by round.
- Presets: e.g. sine, step, linear + noise, outliers, heteroscedastic.
- Algorithms: AdaBoost.R2, GBM (squared / absolute / Huber, shrinkage,
  subsample); weak learner: regression tree (depth).
- *Rulings during implementation:* frames start at round 1 as in the
  Binary tab (no frame for GBM's constant `F_0`), thinned to the same caps.
  Point size shows AdaBoost.R2's distribution `p` at the start of the round
  (the weak learner sees a bootstrap draw from it, which is noisy) and, for
  gradient boosting, the weights passed to the weak learner (the subsample).
  Snapshots are rebuilt on cached tree predictions and evaluated by the
  model's own `predict_all`, so the curves equal the model's predictions bit
  for bit (tested). The wasm entry is `train_regression` in
  `web/src/regression.rs`.
- *Ruling after review (user: "everything looks over- or underfit"):* the
  first presets had 40 training points, so depth-2 trees over 100 rounds
  fit the noise (training MSE a tenth of the noise level). MiniBoosts
  matched scikit-learn to four decimals on the same data, so the cause was
  the demo setup, not the boosters. The presets now have 150 training
  points (200 test points); a loaded example draws its true function as a
  dashed line, and the MSE chart, on a log scale, marks the noise level
  (test MSE of the true function). Hand-placed points have neither.

## Verification

- Unit tests on small deterministic data with hand-computed values: one
  AdaBoost.R2 round (β, weights, median), each loss's `F_0`, pseudo-residual
  and line search (LAD against brute force), `subsample(1.0)` ≡ no
  subsampling bit for bit, seed determinism, boundary cases above.
- Behavioral tests: squared-loss training error non-increasing with
  `ν = 1`; LAD/Huber less affected by an outlier than squared.
- Binary golden fixtures unchanged; full workspace tests, Python 3.10, web
  crate, browser check of the Regression tab.

## Left to the builder

- Internal names of helpers; the exact preset shapes; chart styling.
