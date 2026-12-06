# LPBoost for regression: design

**Status: shelved** ("今は LPBoost regression はやめましょう"); see
"Finding" at the end. Nothing of it is in the library.

Follow-up of the [regression boosting design](2026-12-06-regression-boosting-design.md).
The user asked for LPBoost's regression version and chose Demiriz et al.
over their own IEICE paper ("Demiriz らの版").

## Source

Demiriz, Bennett, Shawe-Taylor. Linear Programming Boosting via Column
Generation. Machine Learning 46, 2002. Section 6, LP (12)–(15), Eq. (17),
Algorithm 6.1 (LPBoost-Regression). The paper has no regression experiments
and names no base learner for regression.

## Algorithm (paper)

Primal LP (12), over the hypotheses `h_1, …, h_n` collected so far, with
`H_ij = h_j(x_i)`:

```txt
min_{a, ξ, ξ*, ε}  ε + C Σ_i (ξ_i + ξ*_i)
s.t.  H_i a − y_i − ξ_i ≤ ε,    ξ_i ≥ 0
      H_i a − y_i + ξ*_i ≥ −ε,  ξ*_i ≥ 0
      Σ_j a_j = 1,  a ≥ 0
```

`ε` (the tube width) is a free variable, so the model is an ε-insensitive
fit whose tube width is optimized. Dual LP (14):

```txt
min_{u, u*, β}  β + Σ_i y_i (u_i − u*_i)
s.t.  Σ_i (−u_i + u*_i) H_ij ≤ β,   j = 1, …, n
      Σ_i (u_i + u*_i) = 1,  0 ≤ u_i, u*_i ≤ C
```

Algorithm 6.1: start with `n = 0`, `β = 0`, `u_i = (−y_i)_+ / ‖y‖_1`,
`u*_i = (y_i)_+ / ‖y‖_1`. Each round the base learner returns `h_n`
approximately maximizing `Σ_i v_i h(x_i)` with `v = −u + u*` (Eq. 15; Eq. 17
recasts it as fitting `v` by least squares). If `Σ_i v_i h_n(x_i) ≤ β` the
run stops without `h_n`. Otherwise `h_n` becomes a column, the restricted
LP is solved, and `(u, u*, β)` are its optimal duals. Output
`f = Σ_j a_j h_j` with `a` from the last LP. No bias term.

## MiniBoosts version

- **Name and API:** `LpBoostRegression::init(&Sample<Real>)`, builder
  methods `nu`, `tolerance`, `force_quit_at`; output `AdditiveModel<H>`
  (intercept 0).
- **`nu`:** `C = 1/ν`, the same role as `LpBoost::nu` (caps every dual
  variable at `1/ν`), `ν ∈ [1, m]`. With an exact LP solution, the
  complementarity conditions give: at most `ν` training points lie strictly
  outside the tube `|f(x_i) − y_i| ≤ ε`, and at least `ν` lie on or outside
  it (the ν-SVR property). Default: `m / 2` (my call; `ν = 1`, the binary
  default, would be a minimax fit that one outlier dominates).
- **`tolerance`:** stop when `Σ_i v_i h_n(x_i) ≤ β + tolerance` (the paper
  has `≤ β`); floor `LPBOOST_MIN_TOLERANCE` as for `LpBoost`.
- **`force_quit_at`:** optional round cap. With a heuristic weak learner the
  stopping rule may never hold, so the Python and demo front ends always
  set it.
- **Weak learner call:** pseudo-targets `v` with uniform weights (as in
  gradient boosting), since `v` takes both signs.
- **Scaling (not in the paper):** the LP needs a bounded hypothesis class:
  with `Σ a = 1`, `f` is a convex combination, and a regression tree fitted
  to `v` (of size about `1/m`) has outputs about `1/m`. MiniBoosts rescales
  each returned hypothesis so that `max_i |h(x_i)| = B` with
  `B = max_i |y_i|`, so the convex hull covers every target value. The LP
  columns and the stopping check use the rescaled `h`; the output
  coefficients are `a_j · s_j`.
- **First round:** `v = y / ‖y‖_1` as in Algorithm 6.1 (feasible for (14)
  only if `C ≥ max|y_i| / ‖y‖_1`; it is used only to query the first
  hypothesis). If `y = 0`, or the first check fails, the output is the zero
  function with no hypotheses.
- **Solver:** Clarabel on LP (12), as `LpBoost` does; `a` from the primal,
  `(u, u*, β)` from the constraint multipliers; non-`Solved`/`AlmostSolved`
  statuses or non-finite values panic, as in `LpBoost`. A zero hypothesis
  (rescaling impossible) stops the run.

## Python and demo

- `LPBoostRegressor(estimator=None, nu=None (= m/2), tolerance=1e-3,
  max_iterations=100)`; `stop_reason_` `"optimal"` (the column-generation
  check held), `"max_iterations"`, or `"zero_hypothesis"`; `epsilon_` (the
  tube width) and `coefficients_`.
- Demo Regression tab: option "LPBoost", parameters `ν` (as a fraction of
  the training points, converted to `ν · m`) and tolerance; the tube
  `f ± ε` shaded like NGBoost's band; MSE chart as for the others.

## Verification

Hand-solvable LPs (two or three fixed hypotheses) for `a`, `ε`, `u`, `u*`,
`β`; the ν bound on the number of points outside the tube; the stopping
check; scaling; zero targets; Python 3.10 tests; demo curve equals the
model bit for bit.

## Finding (why it was shelved)

The design above was implemented and its hand-checked tests passed, but on
200 points of a noisy sine (noise variance 0.0033, target variance 0.52)
with depth-2 regression trees it hardly learned: it stopped after 3–5
hypotheses with training MSE 0.045 / 0.031 / 0.024 for `ν` = 10 / 40 / 100,
and 60 forced rounds left the LP solution unchanged. A least-squares tree
fitted to `v` and rescaled keeps leaf values proportional to the leaf means
of `v`, far from a maximizer of Eq. (15), so the new columns do not help.

Setting each leaf to `±B` by the sign of its sum of `v` (the exact
maximizer of Eq. (15) over that partition; with uniform weights,
`B · sign(h(x))`) reached the noise level: MSE 0.0027 / 0.0033 / 0.0055,
stopping by the column-generation check after 53 / 23 / 14 hypotheses.
That needs a public wrapper hypothesis (`Signed<H>`) and an output type
`AdditiveModel<Signed<H>>`; the user stopped the work before choosing.
