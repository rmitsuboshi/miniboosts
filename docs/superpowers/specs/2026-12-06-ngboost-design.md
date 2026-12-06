# NGBoost (Normal): design

Follow-up of the [regression boosting design](2026-12-06-regression-boosting-design.md),
approved by the user ("その方針で進めて"): add NGBoost with a Normal
distribution, and show its predictive band in the demo's Regression tab.

## Source

Duan, Avati, Ding, Thai, Basu, Ng, Schuler. NGBoost: Natural Gradient
Boosting for Probabilistic Prediction. ICML 2020 (PMLR 119),
arXiv:1910.03225. Reference implementation: `stanfordmlgroup/ngboost`.

## Algorithm (paper, Algorithm 1, log score)

Parameters `θ = (μ, log σ)` (paper, Sec. 3.4–3.5); score
`S(θ, y) = −log N(y; μ, σ²)`.

- `θ^(0) = argmin_θ Σ S(θ, y_i)`: `μ_0` = mean, `σ_0` = MLE standard
  deviation (divisor `m`), the same for every example.
- Round `m`: per example the natural gradient
  `g_i = I(θ_i)^{-1} ∇S(θ_i, y_i)` with Fisher information
  `I = diag(1/σ², 2)` (Eq. 8–9), i.e.
  `g_i = (μ_i − y_i, (1 − (y_i − μ_i)²/σ_i²) / 2)`;
  with `natural_gradient(false)` the ordinary gradient
  `((μ_i − y_i)/σ_i², 1 − (y_i − μ_i)²/σ_i²)`.
- One weak-learner call per parameter (uniform weights, target `g_{·,k}`),
  giving `f^(m) = (f_μ, f_logσ)`.
- `ρ`: the paper's line search, "successive halving of ρ (starting with
  ρ = 1) until the scaled gradient update results in a lower overall loss"
  (Sec. 3.4) — an approximation of `argmin_ρ Σ S(θ_i − ρ f(x_i), y_i)`.
  The reference code first doubles ρ (up to 256), then halves; MiniBoosts
  follows the paper. If 60 halvings give no lower loss, the round adds
  nothing and training stops (`numerical_stop_reason`).
- `θ_i ← θ_i − η ρ f^(m)(x_i)`, with `η` = `shrinkage`.
- Output: `NormalModel<H>` with two `AdditiveModel<H>` (location and log
  scale) whose coefficients are `−η ρ_m`; a `Regressor` predicting `μ`, plus
  `σ`.

## API

`NgBoost::init(&Sample<Real>)`, `shrinkage(η)` (`(0, 1]`, default `0.1`,
the paper's "typically 0.1 or 0.01"), `force_quit_at(T)` (required, as for
gradient boosting), `natural_gradient(bool)` (default `true`),
`numerical_stop_reason()`. Panics on constant targets (the marginal σ is 0).
Not included: CRPS, other distributions, minibatches, column sampling,
early stopping on a validation set.

## Python and demo

- `NGBoostRegressor(estimator=None, natural_gradient=True, shrinkage=0.1,
  max_iterations=100)` with `predict` (μ) and `predict_std` (σ).
- Demo (Regression tab): NGBoost option; the band `μ ± 2σ` shaded around
  the curve; the chart shows the mean negative log-likelihood (linear
  axis, since it can be negative) with, for an example, the NLL of the true
  distribution as the reference line. Point size = weight stays hidden (the
  weights are uniform).

## Verification

Gradients, natural gradients and the marginal initialization against hand
values; one round by hand with a constant weak learner (ρ by halving);
NLL non-increasing over rounds; σ follows heteroscedastic noise; snapshot
curves equal the model bit for bit in the web crate; Python 3.10 tests.
