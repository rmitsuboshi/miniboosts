# Regression boosting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add AdaBoost.R2 and gradient boosting for regression (squared, LAD, Huber, stochastic) on `Sample<Real>`, through the library, Python bindings, README and the demo's Regression tab.

**Architecture:** Two boosters in `src/boosters/regression/` posing `Weighted<Real>`; a private line-search module shared with the binary GBM; a `WeightedMedian<H>` hypothesis. Python gets two `RegressorMixin` estimators; the demo gets a tab bar with a 1-D Regression tab reusing the Binary page's timeline, chart and GIF export.

**Tech Stack:** Rust (MSRV 1.85), PyO3 + scikit-learn, wasm-bindgen demo.

**Spec:** `docs/superpowers/specs/2026-12-06-regression-boosting-design.md`

## Global Constraints

- Binary `GradientBoosting` / `GbmLoss`: API unchanged; `tests/golden` bit-identical.
- Builder names reuse existing ones: `init`, `loss`, `shrinkage`, `force_quit_at`, `seed`, `numerical_stop_reason`.
- Every public item has rustdoc; each booster documents overview, guarantee, limitations, paper (authors, title, link), and marks implementation choices as such.
- Non-finite values and failed line searches are never reported as success.
- Python tests pass on 3.10; `cargo test --workspace`, clippy `-D warnings`, fmt, `RUSTDOCFLAGS=-D warnings cargo doc` clean.
- Commit per task on `claude/regression`; no push without the user's OK.

## Review Focus

1. Constant targets (all `y_i` equal): GBM stops cleanly (`h = 0`), AdaBoost.R2 hits `D = 0`; neither panics nor returns NaN.
2. `subsample(f)` with `f m < 1`: at least one row is drawn.
3. LAD line search when every `h_i = 0` on the drawn rows: stop reason, not a division by zero.
4. Weighted median with ties and with a single hypothesis.
5. Demo: switching tabs keeps each tab's points and settings; a Binary-tab GIF is unchanged.

---

### Task 1: Shared line search, no behavior change

**Files:** Create `src/boosters/line_search.rs`; modify `src/boosters/mod.rs`, `src/boosters/binary/gradient_boosting/algorithm.rs`.

**Interfaces — Produces:**
- `pub(crate) fn bisect(derivative: impl Fn(f64) -> f64, direction: f64) -> Result<f64, &'static str>` — the bracket loop and 200-step bisection of today's `line_search` (lines after the minimizer check), same arithmetic, `Err(NO_MINIMIZER)` on overflow.
- `pub(crate) fn weighted_median(values: &[f64], weights: &[f64]) -> f64` — smallest value whose cumulative weight (values sorted ascending, ties kept in order) reaches half the total; panics on empty input or nonpositive total.

- [ ] Write tests in `line_search.rs`: `weighted_median(&[3.,1.,2.], &[1.,1.,1.]) == 2.`; `weighted_median(&[1.,2.], &[1.,1.]) == 1.` (half reached at 1); `weighted_median(&[1.,5.], &[1.,3.]) == 5.`; `bisect(|r| r - 2.5, 1.0)` within `1e-12` of `2.5`.
- [ ] Run `cargo test --lib line_search` → fail (missing module).
- [ ] Implement; make the binary GBM call `bisect`.
- [ ] `cargo test --test golden` → 30 passed; `cargo test --lib` passes.
- [ ] Commit "Move the GBM bisection into a shared line-search module".

### Task 2: `GradientBoostingRegression` with squared, absolute and Huber losses

**Files:** Create `src/boosters/regression/{mod.rs, gradient_boosting.rs}`; modify `src/boosters/mod.rs`, `src/lib.rs`, `src/prelude.rs`.

**Interfaces — Produces:** `pub enum RegressionLoss { Squared, Absolute, Huber { alpha: f64 } }`; `pub struct GradientBoostingRegression<'a, H>` with `init(&'a Sample<Real>)`, `loss`, `shrinkage`, `force_quit_at`, `numerical_stop_reason`; `impl Booster<H>` with `Problem = Weighted<Real>`, `Output = AdditiveModel<H>` (`ScoreLink::Clamp` is irrelevant for `Regressor::predict`; use the identity score), `CurrentHypothesis`.

- [ ] Tests (1-D data built with `Features::from_dense` + `with_labels::<Real>`):
  - `squared_stump_fits_a_step_in_one_round`: x = 0..6, y = [1,1,1,4,4,4], depth-1 tree, `ν = 1`, 1 round → predictions equal y exactly.
  - `initial_scores`: mean for Squared, median for Absolute and Huber (y = [0,1,10] → 11/3, 1, 1).
  - `squared_training_loss_never_increases` over 20 rounds, `ν = 1`.
  - `absolute_line_search_matches_brute_force`: ρ minimizes Σ|r_i − ρ h_i| against a 10⁴-point grid ± one grid step.
  - `huber_alpha_one_uses_the_largest_residual_as_delta`.
  - `robust_losses_resist_an_outlier`: y = x on 0..10 plus one y = 1000; Absolute/Huber prediction at the outlier's neighbour within 1 of the clean value, Squared not.
  - `constant_targets_stop_without_nan` (Review 1).
  - panics: no `force_quit_at`; `shrinkage(0.0)`; `Huber { alpha: 0.0 }` / `> 1`.
- [ ] Run → fail; implement per the spec table; run → pass.
- [ ] Rustdoc: Friedman 2001 algorithms (LS_Boost, LAD_TreeBoost, M_TreeBoost), note TreeBoost leaf updates not implemented, guarantee "none beyond greedy descent", limitations, reference with DOI, example.
- [ ] Commit "Add gradient boosting for regression".

### Task 3: Stochastic subsampling

**Files:** modify `src/boosters/regression/gradient_boosting.rs`.

**Interfaces — Produces:** `subsample(f: f64)` (panics unless `0 < f ≤ 1`), `seed(u64)`; rows drawn by `SplitMix64` (from `crate::optimization::sparsification`) partial Fisher–Yates, `n = max(1, round(f m))`.

- [ ] Tests: `subsample_one_is_bitwise_identical` (f = 1 vs default, 10 rounds, Huber); `same_seed_same_model`, `different_seed_different_model`; `tiny_fraction_draws_one_row` (Review 2); `undrawn_rows_get_zero_weight` via a recording weak learner.
- [ ] Implement; rustdoc cites Friedman 2002 (DOI). Commit "Add stochastic subsampling to regression GBM".

### Task 4: `AdaBoostR2` and `WeightedMedian`

**Files:** Create `src/boosters/regression/adaboost_r2.rs`, `src/hypotheses/weighted_median.rs`; modify mods, `lib.rs`, `prelude.rs`.

**Interfaces — Produces:** `pub enum R2Loss { Linear, Square, Exponential }`; `pub struct AdaBoostR2<'a, H>` with `init`, `loss`, `force_quit_at` (default 100), `stop_reason() -> Option<&str>`; `pub struct WeightedMedian<H> { pub weights: Vec<f64>, pub hypotheses: Vec<H> }` implementing `Regressor` via `weighted_median`.

- [ ] Tests: `one_round_by_hand` (3 points, a fixed-output weak learner: check D, L̄, β, new distribution to `1e-12`); `loss_variants_by_hand` (one value each); `stops_when_average_loss_reaches_half`; `first_round_bad_learner_keeps_it_with_weight_one`; `perfect_fit_returns_that_hypothesis` (Review 1); `weighted_median_ties_and_single` (Review 4); a tree-based run reduces training MSE vs the first hypothesis on a sine sample.
- [ ] Implement; rustdoc: Drucker 1997 (ICML, no DOI; link to the survey's reference), weights-instead-of-resampling as an implementation choice, boundary cases. Commit "Add AdaBoost.R2".

### Task 5: Library docs and exports

**Files:** `src/boosters/regression/mod.rs` (overview table), `src/boosters/mod.rs`, `src/core/problem.rs` table ("Posed by"), `README.md` (Algorithms table: regression rows with paper links), `MIGRATION.md` (0.7.0: new items), `docs/algorithms/survey.md` (mark implemented).

- [ ] `cargo doc` with `-D warnings`, full `cargo test --workspace`, clippy, fmt. Commit "Document the regression boosters".

### Task 6: Python bindings

**Files:** `python/src/lib.rs`, `python/miniboosts/_estimators.py`, `python/miniboosts/__init__.py`, `python/tests/`, `python/README.md`.

**Interfaces — Produces:** `GradientBoostingRegressor(*, estimator=None, loss='squared_error'|'absolute_error'|'huber', alpha=0.9, learning_rate→ named shrinkage=1.0, subsample=1.0, random_state=0, max_iterations=100)` and `AdaBoostR2Regressor(*, estimator=None, loss='linear'|'square'|'exponential', max_iterations=100)`; `fit(X, y)`, `predict(X)`; native path with the Rust regression tree, callback path for sklearn regressors (as the classifiers do). Follow the existing classifier pattern for validation and naming; read it first.

- [ ] Tests: sklearn `check_estimator`-style smoke (fit/predict shapes), equality with the Rust booster on a fixed sample, invalid parameters raise `ValueError`, non-finite `y` rejected.
- [ ] Rebuild and run on Python 3.10 (uv venv). Commit "Add Python estimators for regression boosting".

### Task 7: Demo — tab bar and Regression tab

**Files:** `web/src/lib.rs` (+ tests); homepage `miniboosts/index.html`, `main.js`, `demo.css` (local only, not committed until the user decides).

**Interfaces — Produces (wasm):** a `run_regression(xs, ys, train_mask, algorithm, params) → frames` entry mirroring the binary run (per-round curve on a grid of x, training/test MSE, AdaBoost.R2 weights).

- [ ] Web crate tests: frames length = rounds + 1; MSE finite; curve length = grid size.
- [ ] Tabs: Binary (unchanged) | Regression; per-tab state; URL hash.
- [ ] Regression board: 1-D points, curve, residual bars, weights as size; presets (sine, step, linear+noise, outliers, heteroscedastic); GIF save; MSE chart.
- [ ] Build with `web/build.sh`, check in the browser pane: each preset with each algorithm; Binary tab GIF and runs unchanged; no console errors.
- [ ] Commit the `web/` changes; leave the homepage changes uncommitted for the user.

### Task 8: Final verification

- [ ] Full checks (workspace tests, MSRV 1.85, clippy, fmt, doc, Python 3.10, web), golden unchanged, self-review of the branch diff, report.
