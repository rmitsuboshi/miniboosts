# Task-typed boosting, phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move every existing booster, weak learner, hypothesis, logger and binding onto typed labels (`Sample<L>`) and typed weak-learner problems (`WeakLearner<P>`, `Booster::Problem`) with bit-identical results and no new algorithms.

**Architecture:** Split today's `Sample` into `Features` (columns, names) and `Sample<L: Label = Binary>` (features + typed target, derefs to `Features`). A `Problem` marker type pairs a label type with a feedback type; weak learners implement `WeakLearner<P>` per problem, boosters name their `type Problem`. Golden fixtures recorded before the refactor pin every output.

**Tech Stack:** Rust 2024, MSRV 1.85, serde/serde_json (dev, `float_roundtrip`), PyO3 bindings in `python/`, wasm-bindgen demo in `web/`.

**Spec:** `docs/superpowers/specs/2026-12-05-task-typed-boosting-design.md`

## Global Constraints

- Branch `claude/task-typed-design`; commit per task; never push unless the user asks.
- MSRV 1.85: `cargo +1.85.0 test --workspace --locked` must pass.
- No dependency additions or version changes (`Cargo.lock` unchanged except as cargo rewrites it for the same versions).
- Root re-exports (`miniboosts::AdaBoost`, …) and `miniboosts::prelude` keep every name they export today, plus the new public types.
- Existing parameter names and the `init(&sample)` + builder style stay.
- Python-facing API (`python/miniboosts`) unchanged; Python tests pass on 3.10.
- Golden outputs bit-identical (Task 1). A difference is a stop-and-report, never a fixture update, unless the user approves it as a bug fix.
- Every public item has rustdoc (AGENTS.md "Documentation").
- `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets --locked -- -D warnings` clean at the end of every task.

## Review Focus

1. Labels `{0, 1}` (or any value other than ±1) given to a binary sample: today a warning and a silently wrong model; now `set_target::<Binary>` / `with_labels::<Binary>` return an `Err` naming up to five offending values. (Task 2 test `binary_rejects_zero_one`.)
2. A one-class training sample: boosters must still panic in `preprocess` with today's message, while a one-class *test* split must be constructible. (Task 2 tests `one_class_sample_is_constructible`, `booster_panics_on_one_class`.)
3. Prediction on `Features` whose columns are in another order than the training sample: hypotheses look features up by name today and must keep doing so through `&Features`. (Existing `tests/shared_names.rs`, migrated in Task 2, must pass unchanged in its assertions.)
4. GBM/LogitBoost rounds build a new `Sample<Real>` every round with `with_target`; the decision/regression tree cache must apply to it and give the same tree as without cache. (Task 4 test `cache_applies_to_with_target_sample`.)
5. A weak learner built from one sample and used on a different sample with other features (e.g. a `split` test part): must fall back to the uncached path, never index stale bins. (Task 4 test `cache_skipped_for_other_features`.)

---

### Task 1: Golden outputs of the current code

Recorded **before any refactor**, against code identical to `main` at 23dc349.

**Files:**
- Create: `tests/golden.rs`
- Create: `tests/golden/outputs.json` (generated, committed)
- Modify: `tests/support/mod.rs` (data loading helpers, if shared)

**Interfaces:**
- Produces: `tests/golden/outputs.json`, an object mapping case name → `{ "predict": [i64…], "values": ["<16 hex digits of f64::to_bits>"…] }`. Later tasks change only the Rust API calls inside `tests/golden.rs`, never the JSON.

- [ ] **Step 1: Write `tests/golden.rs`**

Data: `tests/data/german.csv`, target `class`; train = rows 0..300, eval = rows 300..400 (use `Sample::split` with the identity index). For each case, train on `train`, then record on `eval`: `predict_all` and `confidence_all` for classifiers (`Regressor::predict_all` for the regression-tree case). Bounded rounds: `force_quit_at(20)` wherever the booster has it; otherwise the parameters from that booster's existing integration test or doc example. Every random source seeded with the value its existing tests use.

Cases (one `#[test]` each, name = case key):
- Each booster with `DecisionTreeBuilder::new(&train).max_depth(2).build()`: `adaboost`, `adaboostv`, `arcgv`, `bbm`, `brownboost`, `corrective_erlpboost`, `erlpboost`, `graph_separation_boosting`, `lpboost`, `madaboost`, `mlpboost`, `robustboost`, `smoothboost`, `softboost`, `sparsiboost`, `totalboost`, `majority_of_five`, `larsen_ritzert`.
- With `RegressionTreeBuilder::new(&train).max_depth(2).build()`: `logitboost`, `gbm_logistic`, `gbm_exponential`, `gbm_squared`.
- AdaBoost (`force_quit_at(20)`) with each other weak learner: `ada_naive_bayes`, `ada_bounded_linear`, `ada_logistic_regression`, `ada_rbf`, `ada_finite_class`, `ada_two_layer_network`, `ada_union`, `ada_boosted_learner`.
- Regression tree alone on `train.with_target(<train labels as f64>)` with uniform weights: `regression_tree`.

Comparison helper:
```rust
fn check(case: &str, predict: Vec<i64>, values: Vec<f64>)
// MINIBOOSTS_BLESS=1 → write/replace the entry; otherwise assert_eq! on both
// vectors (values compared as bit patterns) with the case name in the message.
```

- [ ] **Step 2: Bless and verify reproducibility**

Run: `MINIBOOSTS_BLESS=1 cargo test --release --test golden` then `cargo test --test golden` (debug) twice.
Expected: both unblessed runs PASS. If debug and release differ, stop and report (it would mean the outputs are not deterministic enough to pin).

- [ ] **Step 3: Commit**

```bash
git add tests/golden.rs tests/golden/outputs.json tests/support/mod.rs
git commit -m "Record golden outputs of every booster and weak learner"
```

---

### Task 2: Typed labels, `Features`, and `Sample<L>`

**Files:**
- Create: `src/core/label.rs`
- Create: `src/core/sample/features.rs` (feature part split out of `sample_struct.rs`)
- Modify: `src/core/sample/sample_struct.rs`, `src/core/sample/reader.rs`, `src/core/sample.rs`, `src/core/mod.rs`, `src/core/hypothesis.rs`, `src/lib.rs`, `src/prelude.rs`
- Modify: every hypothesis impl (`src/hypotheses/*`, weak-learner hypothesis types) to take `&Features`
- Modify: every booster `preprocess` (replace `is_valid_binary_instance()` with `assert_both_classes()`), all call sites in `src/`, `tests/`, `img/example/`, doc examples
- Test: `tests/labels.rs`

**Interfaces:**
- Produces:
```rust
// src/core/label.rs
pub trait Label: Clone + std::fmt::Debug + Send + Sync + 'static {
    type Target: Clone + std::fmt::Debug + Send + Sync;
    fn from_values(values: Vec<f64>) -> Result<Self::Target, String>;
    fn len(target: &Self::Target) -> usize;
    fn select(target: &Self::Target, rows: &[usize]) -> Self::Target;
}
#[derive(Clone, Copy, Debug)] pub struct Binary; // Target = Vec<f64>, each −1.0 or 1.0
#[derive(Clone, Copy, Debug)] pub struct Real;   // Target = Vec<f64>, each finite

// src/core/sample/features.rs — today's Sample fields minus `target`
pub struct Features { /* name_to_index, features, names, n_sample, n_feature */ }
impl Features {
    pub fn from_dense(rows: &[Vec<f64>]) -> Result<Self, String>;
    pub fn from_columns(columns: Vec<Vec<f64>>) -> Result<Self, String>;
    pub fn from_csc(/* today's args minus target */) -> Result<Self, String>;
    pub fn from_csr(/* today's args minus target */) -> Result<Self, String>;
    pub fn from_reader<R: std::io::BufRead>(reader: R, has_header: bool) -> Result<Self, String>; // today's signature/error type kept
    pub fn dummy(n_sample: usize) -> Self;                     // no features, n_sample rows
    pub fn set_target<L: Label>(self, column: &str) -> Result<Sample<L>, String>;
    pub fn with_labels<L: Label>(self, values: Vec<f64>) -> Result<Sample<L>, String>;
    pub fn same_features(&self, other: &Features) -> bool;    // Arc::ptr_eq on the columns
    // shape, features, Index<&str>, names, replace_names, select_rows: moved here unchanged
}

// src/core/sample/sample_struct.rs
pub struct Sample<L: Label = Binary> { features: Features, target: L::Target }
impl<L: Label> std::ops::Deref for Sample<L> { type Target = Features; }
impl<L: Label> Sample<L> {
    pub fn target(&self) -> &L::Target;
    pub fn features_only(&self) -> &Features;                  // explicit form of the deref
    pub fn with_target<M: Label>(&self, values: Vec<f64>) -> Sample<M>; // shares columns; panics on length mismatch (as today) or if M::from_values rejects the values
    pub fn split<T: AsRef<[usize]>>(&self, ix: T, start: usize, end: usize) -> (Self, Self);
    pub fn select_rows(&self, rows: &[usize]) -> Self;
}
impl Sample<Binary> {
    pub fn dummy(n_sample: usize) -> Self;                     // today's labels
    pub fn assert_both_classes(&self);                         // today's panic messages
    pub fn at(&self, row: usize) -> (Vec<f64>, f64);
    // weighted_mean*, unique_target: kept where today's callers need them
}
// SampleReader: `.target_feature(col)` stays; `.read::<L>()` returns Result<Sample<L>, String>.

// src/core/label.rs — mapping other binary labels to ±1
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BinaryEncoding { pub negative: f64, pub positive: f64 }
impl BinaryEncoding {
    pub fn new(negative: f64, positive: f64) -> Result<Self, String>;   // finite and distinct
    pub fn from_values(values: &[f64]) -> Result<Self, String>;         // exactly two distinct values; smaller → −1
    pub fn encode(&self, values: &[f64]) -> Result<Vec<f64>, String>;  // error names the first value that is neither
    pub fn decode(&self, prediction: i64) -> f64;                       // −1 → negative, +1 → positive
}
impl Features {
    pub fn set_binary_target(self, column: &str, encoding: &BinaryEncoding) -> Result<Sample<Binary>, String>;
}

// src/core/hypothesis.rs — `&Sample` → `&Features` in every method; bodies unchanged.
pub trait Classifier { fn confidence(&self, sample: &Features, row: usize) -> f64; /* … */ }
pub trait Regressor  { fn predict(&self, sample: &Features, row: usize) -> f64; /* … */ }
```
- `Sample::is_valid_binary_instance` is removed. `Binary::from_values` error text: `labels must be -1 or +1; found [<up to 5 values>, ...]`.
- `Real::from_values` rejects non-finite values (today's construction check).
- Export `Label, Binary, Real, BinaryEncoding, Features` from `miniboosts::` and `prelude`.

- [ ] **Step 1: Write `tests/labels.rs`**

```rust
#[test] fn binary_rejects_zero_one() {
    let r = Features::from_dense(&vec![vec![0.0]; 3]).unwrap()
        .with_labels::<Binary>(vec![0.0, 1.0, 1.0]);
    assert!(r.unwrap_err().contains("-1 or +1"));
}
#[test] fn one_class_sample_is_constructible() {
    let s = Features::from_dense(&vec![vec![0.0]; 2]).unwrap()
        .with_labels::<Binary>(vec![1.0, 1.0]).unwrap();
    assert_eq!(s.target(), &vec![1.0, 1.0]);
}
#[test] #[should_panic(expected = "Expected 2 kinds")] fn booster_panics_on_one_class() {
    // AdaBoost::init(&one_class).run(&stump) with the sample above
}
#[test] fn binary_error_points_to_encoding() { /* the {0,1} error message contains "BinaryEncoding" */ }
#[test] fn encoding_from_values_orders_like_python() {
    let e = BinaryEncoding::from_values(&[1.0, 0.0, 1.0]).unwrap();
    assert_eq!((e.negative, e.positive), (0.0, 1.0));
    assert_eq!(e.encode(&[0.0, 1.0]).unwrap(), vec![-1.0, 1.0]);
    assert_eq!((e.decode(-1), e.decode(1)), (0.0, 1.0));
}
#[test] fn encoding_rejects_third_value() { assert!(BinaryEncoding::new(0.0, 1.0).unwrap().encode(&[0.0, 2.0]).is_err()); }
#[test] fn encoding_from_values_needs_two_classes() { assert!(BinaryEncoding::from_values(&[3.0, 3.0]).is_err()); assert!(BinaryEncoding::from_values(&[0.0, 1.0, 2.0]).is_err()); }
#[test] fn set_binary_target_encodes_column() { /* CSV with class column {2, 7} → target [-1, +1, …] */ }
#[test] fn real_accepts_any_finite() { /* with_labels::<Real>(vec![0.5, -3.0]) is Ok */ }
#[test] fn with_target_shares_features() {
    // s.with_target::<Real>(vec![..]).same_features(&s) == true
    // Features::from_dense(same rows) .same_features(&s) == false
}
#[test] fn sample_derefs_to_features() { /* s.shape() == (n, d); h.predict_all(&s) compiles via deref */ }
```

- [ ] **Step 2: Run** `cargo test --test labels` — Expected: FAIL to compile (`Features`, `Binary` undefined).

- [ ] **Step 3: Implement `label.rs`, `features.rs`, `Sample<L>`, reader, and hypothesis signature change.** Move code, do not rewrite it: each moved method keeps its body and doc, only the receiver type changes. The `panic!` messages in `assert_both_classes` are today's from `is_valid_binary_instance` (the non-±1 branches are gone since `Binary` guarantees ±1).

- [ ] **Step 4: Migrate every call site.** Mechanical rules: `Sample::from_reader(..)?.set_target("c")` → `Features::from_reader(..)?.set_target::<Binary>("c")?` (type often inferred; add the turbofish where it is not); `Sample::from_dense(rows, Some(y))` → `Features::from_dense(rows)?.with_labels(y.to_vec())?`; `Sample::from_dense(rows, None)` → `Features::from_dense(rows)?`; `is_valid_binary_instance()` → `assert_both_classes()`. GBM/LogitBoost keep `with_target(..)` (now `with_target::<Real>`), still on `Sample<Binary>` input. Doc examples are call sites too.

- [ ] **Step 5: Verify**

Run: `cargo test --workspace` and `cargo test --test golden` and `cargo test --test labels`.
Expected: all PASS; golden unchanged.

- [ ] **Step 6: Commit** — `git commit -m "Split Sample into Features and Sample<L> with typed labels"`

---

### Task 3: `Problem`, `WeakLearner<P>`, `Booster::Problem`

**Files:**
- Create: `src/core/problem.rs`
- Modify: `src/core/weak_learner.rs`, `src/core/booster.rs`, `src/core/mod.rs`, `src/lib.rs`, `src/prelude.rs`
- Modify: every `impl WeakLearner` (list: `grep -rn "impl.* WeakLearner for" src`) and every `impl Booster` (20 boosters), test doubles inside booster modules and `src/logging/logger.rs`
- Test: `tests/problems.rs`

**Interfaces:**
- Consumes: `Label`, `Binary`, `Real`, `Sample<L>` from Task 2.
- Produces:
```rust
// src/core/problem.rs
pub trait Problem { type Label: Label; type Feedback: ?Sized; }
pub struct Weighted<L>(std::marker::PhantomData<L>);
impl<L: Label> Problem for Weighted<L> { type Label = L; type Feedback = [f64]; }

// src/core/weak_learner.rs
pub trait WeakLearner<P: Problem = Weighted<Binary>> {
    type Hypothesis;
    fn name(&self) -> &str { std::any::type_name::<Self>() }
    fn info(&self) -> Option<Vec<(&str, String)>> { None }
    fn produce(&self, sample: &Sample<P::Label>, feedback: &P::Feedback) -> Self::Hypothesis;
}
pub struct DynWeakLearner<'a, P: Problem, H>(&'a dyn WeakLearner<P, Hypothesis = H>);

// src/core/booster.rs
pub trait Booster<H> {
    type Problem: Problem;
    type Output;
    fn name(&self) -> &str { std::any::type_name::<Self>() }
    fn info(&self) -> Option<Vec<(&str, String)>> { None }
    fn run<W: WeakLearner<Self::Problem, Hypothesis = H>>(&mut self, weak_learner: &W) -> Self::Output;
    fn preprocess(&mut self);
    fn boost<W: WeakLearner<Self::Problem, Hypothesis = H>>(&mut self, weak_learner: &W, iteration: usize) -> ControlFlow<usize>;
    fn postprocess(&mut self) -> Self::Output;
}
```
- Problems per type: every booster except GBM and LogitBoost → `Weighted<Binary>`; GBM, LogitBoost → `Weighted<Real>`. `RegressionTree` → `impl WeakLearner<Weighted<Real>>`. Every other weak learner → default `Weighted<Binary>`. `MajorityOfFive`, `LarsenRitzert`, `BoostedLearner`, `WeakLearnerUnion`, `FiniteClass`: `Weighted<Binary>` (their math is binary); document that in each type's rustdoc.
- Existing explicit `name()` impls stay (log output unchanged).

- [ ] **Step 1: Write `tests/problems.rs`**

```rust
// A minimal booster and weak learner written only with required items:
struct Const; impl WeakLearner for Const { type Hypothesis = Ones; fn produce(..) -> Ones { Ones } }
struct OneRound<'a> { sample: &'a Sample, h: Option<Ones> }
impl Booster<Ones> for OneRound<'_> {
    type Problem = Weighted<Binary>; type Output = Ones;
    fn preprocess(&mut self) {}
    fn boost<W: WeakLearner<Weighted<Binary>, Hypothesis = Ones>>(..) -> ControlFlow<usize> { /* produce once, Break(1) */ }
    fn postprocess(&mut self) -> Ones { self.h.take().unwrap() }
}
#[test] fn minimal_impls_run() { assert_eq!(OneRound{..}.run(&Const).predict_all(&sample), vec![1; n]); }
#[test] fn default_name_is_type_name() { assert!(Const.name().ends_with("Const")); }
```
plus a `compile_fail` doctest on `Booster::run` showing `AdaBoost::init(&s).run(&RegressionTreeBuilder::new(&r).build())` is rejected.

- [ ] **Step 2: Run** `cargo test --test problems` — Expected: FAIL to compile (`Weighted` undefined).

- [ ] **Step 3: Implement `problem.rs` and the trait changes; migrate impls.** In boosters: add `type Problem = …;`, change `W: WeakLearner<Hypothesis = H>` bounds to `W: WeakLearner<Self::Problem, Hypothesis = H>`. In GBM/LogitBoost the inner `with_target` produces `Sample<Real>`.

- [ ] **Step 4: Verify** — `cargo test --workspace`, golden and problems tests PASS.

- [ ] **Step 5: Commit** — `git commit -m "Add Problem types and make weak learners and boosters problem-typed"`

---

### Task 4: Tree caches keyed on shared features

**Files:**
- Modify: `src/weak_learners/tree/decision_tree/dtree.rs:330-370` (replace `std::ptr::eq(sample, self.sample)` with `sample.same_features(self.sample)`; build `labels`/`label_index` from the sample passed to `produce`)
- Modify: `src/weak_learners/tree/regression_tree.rs` (same rule if it caches)
- Modify: `src/weak_learners/finite_class.rs:132` (keep its same-sample check semantics: it checks training *labels*; leave as is unless it compares pointers)
- Test: `tests/tree_cache.rs`

**Interfaces:**
- Consumes: `Features::same_features` (Task 2).

- [ ] **Step 1: Write tests**

```rust
#[test] fn cache_applies_to_with_target_sample() {
    // tree built on `s`; t = s.with_target::<Binary>(flipped labels) (Binary via with_target)
    // produce(&t, d) == produce(&rebuilt_sample_with_same_values, d) — compare predict_all and confidence_all bitwise
}
#[test] fn cache_skipped_for_other_features() {
    // tree built on train; produce(&test_split, uniform) does not panic and equals
    // DecisionTreeBuilder::new(&test_split).build().produce(&test_split, uniform)
}
```

Both tests also assert which path ran, through a new `pub(crate) fn uses_cache(&self, sample: &Features) -> bool` on `DecisionTree` (unit tests inside `dtree.rs`, since it is crate-private): `true` for `t`, `false` for the test split.

- [ ] **Step 2: Run** `cargo test -p miniboosts dtree` — Expected: FAIL (`uses_cache(&t)` is `false` with the pointer check).

- [ ] **Step 3: Implement** the `same_features` check.

- [ ] **Step 4: Verify** — `cargo test --workspace`; golden bit-identical (this is the check that cached and uncached paths agree for GBM/LogitBoost rounds).

- [ ] **Step 5: Commit** — `git commit -m "Key decision-tree caches on shared features"`

---

### Task 5: Task-generic logging

**Files:**
- Modify: `src/logging/logger.rs`, `src/logging/builder.rs`, `src/logging/objective.rs`, `docs/logging.md`
- Test: existing logger tests + `tests/current_hypothesis.rs`

**Interfaces:**
- Produces:
```rust
pub trait LoggingObjective<L: Label, H> {
    fn name(&self) -> String;
    fn objective_value(&self, sample: &Sample<L>, f: &H) -> f64;
}
// The existing soft-margin objective type (name kept): impl<H: Classifier> LoggingObjective<Binary, H>
// Logger / LoggerBuilder gain a type parameter `L: Label` (the label type of the training and
// test samples they hold, default Binary); drop `O: Classifier, S: Classifier`; loss closures
// become `Fn(&Sample<L>, &S) -> f64`.
```
CSV columns, header text, and timing semantics unchanged.

- [ ] **Step 1:** Add a test that logs GBM (`Weighted<Real>` problem, binary output) and a test double whose output implements only `Regressor`, asserting the CSV header and row count — Expected FAIL (bound `O: Classifier`).
- [ ] **Step 2:** Implement; migrate `docs/logging.md` examples.
- [ ] **Step 3: Verify** — `cargo test --workspace`; existing logger output tests unchanged.
- [ ] **Step 4: Commit** — `git commit -m "Remove the Classifier bound from logging"`

---

### Task 6: Boosters under `boosters/binary/`

**Files:**
- Move: `src/boosters/<name>/` → `src/boosters/binary/<name>/` for all 20 booster directories
- Create: `src/boosters/binary/mod.rs`
- Modify: `src/boosters/mod.rs`, `src/lib.rs`, `src/prelude.rs`, intra-doc links

- [ ] **Step 1:** `git mv` each directory; fix `mod` declarations and `crate::boosters::…` paths.
- [ ] **Step 2: Verify** — `cargo test --workspace`, `cargo doc --no-deps` with no broken-link warnings (`RUSTDOCFLAGS="-D warnings"`).
- [ ] **Step 3: Commit** — `git commit -m "Group boosters by task under boosters/binary"`

---

### Task 7: Python bindings and web demo

**Files:**
- Modify: `python/src/lib.rs`, `web/src/lib.rs`
- Test: `python/tests` (unchanged), `web` unit tests

- [ ] **Step 1:** Migrate constructors (`Features::from_*`, `with_labels::<Binary>`/`<Real>`), prediction on `Features`, `WeakLearner` bounds. Python regression-tree estimator uses `Sample<Real>`. Map label errors to `PyValueError`/`JsError` as today.
- [ ] **Step 2: Verify Python** — `python3.10 -m venv /tmp/mb310 && /tmp/mb310/bin/pip install './python[test]' && /tmp/mb310/bin/python -m pytest python/tests` — Expected: all PASS.
- [ ] **Step 3: Verify web** — `cd web && cargo test`, then `web/build.sh` into the homepage repo's `pkg/`, serve `../rmitsuboshi.github.io/miniboosts/` locally, run AdaBoost and GBM in the browser, confirm decision regions render and no console errors. Afterwards restore the homepage repo (`git status` there clean except what was already there).
- [ ] **Step 4: Commit** — `git commit -m "Migrate Python bindings and web demo to typed samples"`

---

### Task 8: Documentation and migration guide

**Files:**
- Modify: `MIGRATION.md` (new "0.7.0 (unreleased)" section), `README.md` (examples, layout), rustdoc of `Label`, `Binary`, `Real`, `Features`, `Problem`, `Weighted`, `WeakLearner`, `Booster`, `src/boosters/mod.rs` list, `src/core/mod.rs` overview, `python/README.md` only if Rust snippets appear there
- Modify: the spec, if any decision changed during Tasks 2–7

- [ ] **Step 1:** `MIGRATION.md`: each rename with before/after snippets — `Sample::from_*` → `Features::from_*`; `set_target` returns `Result<Sample<L>>`; `is_valid_binary_instance` removed (labels checked at construction, `{0,1}` now an error, with `BinaryEncoding` / `set_binary_target` as the replacement); `WeakLearner` problem parameter; `Booster::Problem`; `name` provided; logging bounds; module paths `boosters::<x>` → `boosters::binary::<x>`.
- [ ] **Step 2:** In `src/core/problem.rs` rustdoc, list the reserved problems from the spec's table (`Weighted<Multiclass>`, `LabelWeighted`, `CostSensitive`, `Pairwise`, `Weighted<Ranking>`) as planned, not implemented. Rustdoc for every new public item, with a runnable example on `Features`, `Sample`, `Weighted`, and a "writing a booster / weak learner" section in `src/core/booster.rs` and `src/core/weak_learner.rs` listing exactly the required items.
- [ ] **Step 3: Verify** — `cargo test --doc`, `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps`.
- [ ] **Step 4: Commit** — `git commit -m "Document typed samples and problems, and the migration to them"`

---

### Task 9: Whole-branch verification

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets --locked -- -D warnings`
- [ ] `cargo test --workspace --locked` and `cargo +1.85.0 test --workspace --locked`
- [ ] `cargo test --workspace -- --ignored` (dataset tests)
- [ ] `cargo test --test golden` — bit-identical; `git diff main -- tests/golden/outputs.json` empty
- [ ] Python 3.10 tests (Task 7 command)
- [ ] Leftovers: `git status` clean in both repositories, no `pkg/` or `?v=` left in the homepage repo, `du -sh tmp` reported
- [ ] Report to the user: commands run, results, the `{0,1}` behavior change, anything not completed
