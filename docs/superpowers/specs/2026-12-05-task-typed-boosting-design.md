# Task-typed boosting: design

Status: draft for review (2026-12-05). Branch: `claude/task-typed-design`.

## Intent

MiniBoosts today covers binary classification only. Gradient boosting and
LogitBoost are binary classifiers too (labels in {−1, +1}); they pose
regression problems to their weak learners, and the regression tree is the
only regression component. The goal is to extend it to multi-class
classification and ranking (and later multi-label and structured output)
inside the same Booster + WeakLearner architecture, so that:

- a mismatched booster and weak learner (e.g. a regression learner handed to a
  binary booster, a binary tree handed a multi-class sample) is a **compile
  error**, not a runtime panic or a silently wrong model;
- adding a booster or a weak learner means implementing **only the trait
  methods that define the algorithm**, with no per-pair glue code;
- existing behavior is preserved exactly, bugs aside.

Breaking API changes are acceptable (next release 0.7.0, with `MIGRATION.md`).

## Goals

1. Labels are typed: a sample knows whether it is binary, multi-class,
   real-valued, or ranking data, and the type system enforces it.
2. What a booster asks of a weak learner (the *problem*) is a type. A weak
   learner declares which problems it solves; a booster declares which problem
   it poses. Compatibility is checked at compile time.
3. Implementation effort is linear: one impl per (weak learner, problem) and
   one per booster. Never per (booster, weak learner) pair.
4. Reductions between problems (e.g. multi-class via binary learners) are
   written once as adapter types and work for every weak learner.
5. All existing boosters, weak learners, hypotheses, logging, Python bindings
   and the web demo are migrated with identical numeric results.
6. The design covers binary, regression, multi-class (M1, SAMME, MH, M2,
   Mukherjee–Schapire cost-sensitive) and ranking (RankBoost family) on paper.

## Non-goals (this round)

- Implementing ranking boosters; only their types are fixed.
- Implementing AdaBoost.MH, AdaBoost.M2, or cost-sensitive boosters; only their
  problem types are fixed.
- Multi-label and structured output. They must remain addable by new label and
  problem types without changing existing traits (see "Extensibility check").
- Changing the Python-facing API beyond what new algorithms add.

## Anti-goals

- Any change in numerical output of an existing booster/weak-learner pair.
- A trait so generic that writing a simple booster requires understanding
  associated-type plumbing beyond `Problem`, `Hypothesis`, and `Output`.
- Merging binary into multi-class with K = 2. Binary boosters (LPBoost family,
  margin theory) depend on labels in {−1, +1} and confidences in [−1, 1];
  rewriting them as K = 2 multi-class would change both math and results.

## Constraints

- Rust 2024, MSRV 1.85 (no features beyond that; GATs are available but
  avoided where a plain associated type suffices).
- Boosters stay independent of concrete weak learners (AGENTS.md).
- Parameter names and `init(&sample)` + builder style stay as they are.
- Python 3.10 must keep passing in CI.

## Approaches considered

1. **Typed `Sample<L>` + problem types (chosen).** Weak learners implement
   `WeakLearner<P>` for each problem `P` they solve; boosters name their
   `Problem`. Linear implementation cost, compile-time matching, reductions as
   adapters, and new tasks are new types.
2. **A single `Task` trait bundling label, output and feedback.** Looks simpler,
   but one task has several feedback forms (multi-class: example distribution,
   label-pair distribution, cost matrix), so `Task` would have to be split per
   feedback anyway, which is approach 1 with an extra layer.
3. **Separate trait families per task** (`BinaryWeakLearner`,
   `MulticlassWeakLearner`, ...). Simple, but reductions, logging and
   aggregation are rewritten per task: the ad-hoc code this design avoids.

The user picked approach 1.

## Design

### Labels and samples

```rust
pub trait Label: Clone + Debug {
    /// Per-sample label storage, e.g. Vec<f64> or Vec<usize>.
    type Target: Clone + Debug;
    /// Validates raw targets at construction; the only place labels are checked.
    fn validate(target: &Self::Target, n_sample: usize) -> Result<(), String>;
}

pub struct Binary;      // Target = Vec<f64>, every value is -1.0 or +1.0
pub struct Real;        // Target = Vec<f64>, finite
pub struct Multiclass;  // Target = MulticlassTarget { labels: Vec<usize>, n_class: usize }
pub struct Ranking;     // Target = RankingTarget { relevance: Vec<f64>, query: Vec<usize> }

pub struct Sample<L: Label> {
    // features, names, shapes: shared through Arc as today
    target: L::Target,
}
```

- `Binary` keeps `f64` storage so every booster's arithmetic is unchanged
  (anti-goal 1). The invariant "every label is −1 or +1" is established once
  by `Sample<Binary>` construction. Today `is_valid_binary_instance` only
  warns for two integer labels other than ±1 (e.g. {0, 1}) although boosters
  and trees assume ±1; rejecting them is a bug fix, reported to the user.
  "Both classes present" is a training precondition, not a property of every
  binary sample (a test split may hold one class), so boosters keep checking
  it in `preprocess` via `Sample<Binary>::assert_both_classes()`, which keeps
  today's panic messages.
- Encoding other binary labels (user request): `BinaryEncoding { negative,
  positive }` maps two original values to −1/+1 and back.
  `BinaryEncoding::from_values(&y)` requires exactly two distinct values and
  maps the smaller to −1 and the larger to +1, the same rule as the Python
  estimators (`python/miniboosts/_estimators.py`, `np.unique` order);
  `BinaryEncoding::new(negative, positive)` fixes them explicitly. `encode`
  errors on any third value; `decode` maps predictions back.
  `Features::set_binary_target(column, &encoding)` reads and encodes a column
  in one step. The `Sample<Binary>` error for other labels points to
  `BinaryEncoding`.
- Feature-only operations (`shape`, indexing, `split`, readers) are implemented
  once on `Sample<L>`.
- Conversions:
  - `Sample<L>::with_target::<M>(M::Target) -> Result<Sample<M>, String>`
    shares features, as `with_target` does today (GBM, LogitBoost use it to
    build `Sample<Real>` from their own sample).
  - Prediction-only data is `Features` (the feature part of a sample, no
    labels), replacing today's empty target. `Sample<L>` holds a `Features`
    and derefs to it, so feature-only methods (`shape`, column indexing,
    names) are written once, and `&Sample<L>` coerces to `&Features` at
    prediction call sites. Readers and dense/sparse constructors build
    `Features`; `Features::set_target::<L>(column)` and
    `Features::with_labels::<L>(values)` make a `Sample<L>`.
  - Default type parameters keep binary code short: `Sample<L = Binary>` and
    `WeakLearner<P = Weighted<Binary>>`.
- Multi-class label encoding (how CSV values map to class indices, and whether
  the original class values are kept for output) is settled in the phase 2
  plan; phase 1 only defines the type.
- Readers: `SampleReader` gets the label type as a type parameter
  (`.target_feature::<Binary>("class")`), failing with an error on invalid
  labels.

**Ranking target (my call).** Query groups plus graded relevance; preference
pairs are derived within a query. This covers RankBoost on graded relevance and
bipartite RankBoost.B. Arbitrary preference graphs (RankBoost's general
feedback function Φ) are a later `Label` if needed.

### Problems

A problem is what a booster hands a weak learner each round: a typed sample
plus feedback. It is a marker type with two associated types, so weak learners
receive plain references (no lifetimes in the trait).

```rust
pub trait Problem {
    type Label: Label;
    type Feedback: ?Sized;
}
```

| Problem | Label | Feedback | Used by |
|---|---|---|---|
| `Weighted<Binary>` | Binary | `[f64]`: distribution over examples | all current binary boosters |
| `Weighted<Real>` | Real | `[f64]`: weights over examples | GBM, LogitBoost (binary boosters posing regression problems) |
| `Weighted<Multiclass>` | Multiclass | `[f64]`: distribution over examples | AdaBoost.M1, SAMME |
| `LabelWeighted` | Multiclass | `LabelMatrix` (m × K weights) | AdaBoost.MH, AdaBoost.M2 |
| `CostSensitive` | Multiclass | `CostMatrix` (m × K costs) | Mukherjee–Schapire |
| `Pairwise` | Ranking | `[(usize, usize, f64)]`: distribution over pairs | RankBoost |
| `Weighted<Ranking>` | Ranking | `[f64]`: per-example weights | RankBoost.B (bipartite) |

`LabelWeighted` is superseded by `CostSensitive`, which carries the same data.

Only the first three are implemented this round; the others are defined (or
reserved in documentation) to verify the trait shapes fit them.

### Weak learners

```rust
pub trait WeakLearner<P: Problem> {
    type Hypothesis;
    /// Required: the algorithm.
    fn produce(&self, sample: &Sample<P::Label>, feedback: &P::Feedback)
        -> Self::Hypothesis;
    /// Provided: defaults to the type name.
    fn name(&self) -> &str { ... }
    /// Provided: defaults to None.
    fn info(&self) -> Option<Vec<(&str, String)>> { None }
}
```

A weak-learner author writes one `impl` per problem their algorithm solves and
only `produce` is required. A decision tree, for example:

- `impl WeakLearner<Weighted<Binary>> for DecisionTree` → `DecisionTreeClassifier` (today's code);
- `impl WeakLearner<Weighted<Multiclass>> for DecisionTree` → a multi-class tree (phase 2);
  superseded: two impls break type inference of `tree.produce(..)`, so the
  multi-class tree is a type of its own;
- the regression tree keeps `impl WeakLearner<Weighted<Real>>`.

Shared code between those impls (splitting, binning) stays inside the tree
module; the trait does not force it.

**No `init`/`preprocess` in the trait (my call).** A weak learner is
immutable during boosting (`produce(&self, ..)`), so one learner can be shared
by several boosters, used from several threads (subsample majority), and
type-erased. Sample-dependent precomputation (bins) stays in each learner's
builder, whose parameters differ per learner and do not fit one trait
signature. Today the decision tree checks `std::ptr::eq(sample, self.sample)`
to decide whether its cached bins apply; that misses samples that share
features but not targets (`with_target`, used every round by GBM and
LogitBoost). Instead, `Sample<L>` gets `same_features(&self, other)`
(`Arc::ptr_eq` on the features), and caches are keyed on features only; label-
dependent data is computed in `produce`. The cached and uncached paths must
give identical trees, which the golden tests check. If a future learner needs
mutable per-run state (warm starts), it gets a separate optional trait, not a
new required method on `WeakLearner`.

`DynWeakLearner<'a, H, P = Weighted<Binary>>` keeps its role (type-erased
learner for subsample majority and boosted learners), gaining the problem
parameter after `H`, so that the default applies and `DynWeakLearner<'a, H>`
still means the binary case.

### Hypotheses

Hypothesis traits describe what a prediction *is*, independent of the problem
that produced it:

| Trait | Prediction | Today |
|---|---|---|
| `Classifier` | confidence in [−1, 1], sign | unchanged |
| `Regressor` | real value | unchanged |
| `MulticlassClassifier` | class index | new |
| `LabelScorer` | score per (x, label) | new, for MH/M2 (defined, not yet used) |

Ranking uses `Regressor` scores: weak rankers are real-valued functions, and
regression trees are legitimate weak rankers. Type safety for ranking comes
from the `Pairwise` problem, not from a separate hypothesis trait.

Prediction methods take `&Features` (`fn confidence(&self, sample: &Features,
row: usize)`), since prediction reads only features. Generic methods over
`Sample<L>` would make the traits unusable as `dyn Classifier`
(`DynClassifier` in `union.rs`); `&Sample<L>` still works at call sites
through deref coercion.

No blanket impls between hypothesis traits. Conversions are explicit adapter
types. The existing `impl<H: Regressor> Classifier for AdditiveModel<H>` stays:
it is a deliberate link (GBM/LogitBoost output used as a classifier).

### Boosters

```rust
pub trait Booster<H> {
    /// What this booster asks of the weak learner each round.
    type Problem: Problem;
    /// The combined hypothesis.
    type Output;

    // Required: the algorithm.
    fn preprocess(&mut self);
    fn boost<W>(&mut self, weak_learner: &W, iteration: usize) -> ControlFlow<usize>
    where W: WeakLearner<Self::Problem, Hypothesis = H>;
    fn postprocess(&mut self) -> Self::Output;

    // Provided.
    fn name(&self) -> &str { ... }   // defaults to the type name
    fn info(&self) -> Option<Vec<(&str, String)>> { None }
    fn run<W>(&mut self, weak_learner: &W) -> Self::Output
    where W: WeakLearner<Self::Problem, Hypothesis = H> { ... }
}
```

A booster author writes the constructor (`init(&Sample<L>)`), builder methods,
and the three required methods. Everything else (`run`, logging integration,
label validation) is provided. `name` becomes provided (today it is required);
existing boosters keep their explicit names.

`CurrentHypothesis` stays a separate, optional trait for logging.

Booster-shaped combinators (`MajorityOfFive`, `LarsenRitzert`,
`BoostedLearner`) become generic over the problem where the math allows, and
stay `Weighted<Binary>` where it does not; each is documented with which.

### Reductions

Adapters in `src/reductions/`, each a weak learner wrapping a weak learner:

- *Binary to multi-class label-weighted* (for AdaBoost.MH): turns a
  `WeakLearner<Weighted<Binary>>` into a `WeakLearner<LabelWeighted>` by
  expanding to m × K binary examples. Defined when MH is implemented.
- *Bipartite ranking to binary*: `Weighted<Ranking>` with two relevance levels
  to `Weighted<Binary>`.

None are required in phase 1. The directory is created when the first one is.

### Logging

`Logger` and `LoggingObjective` lose their `Classifier` bound. The objective
becomes `trait LoggingObjective<L: Label, H> { fn objective_value(&self,
sample: &Sample<L>, f: &H) -> f64; }`; the existing soft-margin objective is
`impl<H: Classifier> LoggingObjective<Binary, H>`. Loss closures become
`Fn(&Sample<L>, &O) -> f64`. Output (CSV columns, timing) is unchanged.
`Logger` and `LoggerBuilder` take `L` as a last type parameter (default
`Binary`). The trait bounds sit on `Logger::run` rather than on an impl block:
on an impl, the weak learner's hypothesis type would be constrained only
through `B::Problem`, which itself depends on it.

### Layout

```
src/core/        label.rs (Label, Binary, Real, Multiclass, Ranking),
                 problem.rs, sample/, booster.rs, weak_learner.rs, hypothesis.rs
src/boosters/    binary/       (every current booster, GBM and LogitBoost included)
                 multiclass/   (phase 2)
                 regression/   (when a regression booster is added)
                 ranking/      (later)
src/weak_learners/  by model, unchanged (tree/, linear.rs, ...)
src/hypotheses/     by aggregation, unchanged
src/reductions/     when the first adapter lands
```

GBM and LogitBoost are binary classifiers that pose `Weighted<Real>`
problems; they live in `boosters/binary/`. Directories group boosters by the *task they
solve*, not by the problem they pose.

Root paths (`miniboosts::AdaBoost`) and the prelude stay as they are. Module
paths such as `miniboosts::boosters::adaboost` change to
`miniboosts::boosters::binary::adaboost`; `MIGRATION.md` lists them.

### Extensibility check (C: multi-label, structured output)

- Multi-label: `Label` = `MultiLabel` (m × K binary matrix); problems reuse
  `LabelWeighted`-style feedback; hypotheses reuse `LabelScorer`. No existing
  trait changes.
- Structured output: a new `Label` and problem; if inference needs an oracle,
  it is a field of the weak learner, not of the traits. No existing trait
  changes are foreseen; this is a sanity check, not a commitment.

## Behavior preservation

1. As the first commit, before any refactoring (so they run against today's
   code, identical to `main` at 23dc349), add golden tests: for every
   booster with the weak learners used in its existing tests, on
   `tests/data` and `Sample::dummy`, record predictions, confidences, and the
   final weights (`f64` bit patterns) into fixtures.
2. After migration, the same tests must match **bit for bit**. The refactor
   changes types, not arithmetic; any difference is investigated, and a
   difference judged to be a bug fix is reported to the user separately.
3. Existing unit, doc, integration, and Python tests keep passing
   (`cargo test --workspace`, Python 3.10).

## Phases

1. **Core refactor (this plan).** `Label`, `Sample<L>`, `Problem`, new
   `WeakLearner<P>`/`Booster<H>`, migrate every booster, weak learner,
   hypothesis, logger, the Python native layer, the web demo, examples, docs,
   `MIGRATION.md`. Directory move of boosters. No new algorithms. Golden tests
   bit-identical.
2. **Multi-class validation.** `MulticlassClassifier`, multi-class decision
   tree (`Weighted<Multiclass>`), SAMME and AdaBoost.M1, through the full
   add-algorithm checklist. Separate plan.
3. **Ranking.** `Sample<Ranking>`, `Pairwise`, RankBoost. Separate design
   review before implementation.

## Web demo

The demo is for understanding one algorithm at a time, not for comparing
algorithms. It runs entirely in the visitor's browser (single-threaded wasm)
and stays light; a comparison mode was considered and dropped for that reason.

- **Tabs by task.** Binary, Multi-class, Regression, Ranking. A tab is added
  together with the library phase that brings its task (e.g. the Multi-class
  tab with SAMME / AdaBoost.M1 in phase 2); a task with no algorithm yet has
  no tab.
- **Built on today's Binary page.** The round slider, play button, loss
  chart, weight display and the existing controls are shared by every tab. A
  tab supplies only its board drawing, its point input, its presets, and its
  chart metric:

  | Tab | Points | Board | Chart |
  |---|---|---|---|
  | Binary | 2-D, ±1 (today) | confidence-shaded regions (today) | error |
  | Multi-class | 2-D, K = 3–5 colors | argmax-colored regions, shade by margin | error |
  | Regression | 1-D, click places (x, y) | predicted curve, residual bars | MSE |
  | Ranking | 2-D, graded relevance | score contours, misordered pairs | AUC / pairwise loss |

- **Every tab can save** what the Binary tab saves today (the animated GIF of
  board and chart).
- **Every tab has presets**, like the Binary example data.
- **Priorities:** readable, light, correct. Algorithm menus stay wired by
  hand in `index.html` / `main.js`; generating them from Rust metadata is
  deferred until hand wiring becomes a burden.
- The Regression tab needs a regression booster on `Sample<Real>`; today's
  `GradientBoosting` trains on ±1 labels, so it is not one. That booster is
  not yet scheduled in a phase.

## Decided by the user

- Approach 1 (typed samples + problem types).
- Coverage B: binary, regression, multi-class, ranking at the type level; C
  (multi-label, structured) kept in mind but not designed in detail.
- Breaking API changes are acceptable; current behavior must be preserved.
- Minimal implementation burden for new boosters and weak learners.
- Work on a branch.
- `{0, 1}` labels are rejected by `Sample<Binary>`, and a mapping to ±1 is provided.
- Web demo: understanding only (no comparison mode), light, built on the
  Binary page, one tab per task, save and presets on every tab.
- Decide on pushing only after checking locally.

## My calls (correct if wrong)

- Binary is a separate label type, not K = 2 multi-class; explicit adapters
  convert.
- `Binary` keeps `f64` ±1 storage.
- Ranking target is query groups + graded relevance.
- Prediction-only data is `Features`; `Sample<L>` derefs to it.
- Default type parameters `Sample<L = Binary>`, `WeakLearner<P = Weighted<Binary>>`.
- `Sample<Binary>` rejects labels other than ±1 (today only a warning).
- `BinaryEncoding` orders two values like the Python estimators (smaller → −1).
- `name` becomes a provided method.
- `WeakLearner` has no `init`/`preprocess`; caches are keyed on shared
  features via `Sample::same_features`.
- Boosters grouped by task in directories; weak learners stay by model.
- Python-facing API unchanged in phase 1.
- Bit-identical golden tests as the preservation criterion.

## Left to the builder

- Exact names of the label storage structs and adapter types.
- Internal sharing of code between a weak learner's per-problem impls.
- Order of migrating individual boosters within phase 1.
