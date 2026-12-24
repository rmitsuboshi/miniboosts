//! Thin Python boundary: Rust owns boosting and aggregation; Python supplies
//! independently fitted weak hypotheses as batches of confidence values (or,
//! for boosters with regression weak learners, of real-valued predictions).
use miniboosts::{
    Adam, AdaptiveOptimizer, Adopt, Binary, Classifier, Features, FwUpdateRule, Label, LabelScorer,
    MulticlassClassifier, MulticlassTarget, MulticlassTreeClassifier, OneClassScorer, Real,
    RegressionTreeRegressor, Regressor, Sample, Weighted, WeightedMajority, WeightedPlurality,
    WeightedScores,
    prelude::*,
    weak_learners::boosted::resample,
    weak_learners::neural_network::{Activation, NetworkLoss, NetworkOutput},
};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    pybacked::PyBackedBytes,
};
use std::{
    cell::{Cell, RefCell},
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{Arc, RwLock},
};

type Scores = Arc<RwLock<Vec<Vec<f64>>>>;
type BoxedClassifier = Box<dyn Classifier + Send + Sync>;
type BoxedRegressor = Box<dyn Regressor + Send + Sync>;

// `BrownBoost::numerical_stop_reason` when a weak hypothesis has correlation
// at most `ν` (Freund 2001, Eq. 5 has only the solution α = t = 0). This is a
// weak-learning failure, not a solver failure; a test pins the text.
const BROWNBOOST_EDGE_STOP: &str =
    "the weak hypothesis has weighted correlation at most the edge threshold";
// Likewise for RobustBoost (Freund 2009): a nonpositive correlation admits no
// step with Δm > 0.
const ROBUSTBOOST_EDGE_STOP: &str = "the weak hypothesis has nonpositive weighted correlation";
// Gradient boosting: the line search step ρ is undefined for h = 0.
const GBM_ZERO_STOP: &str = "the weak hypothesis is zero on the training sample";
// Gradient boosting: the logistic/exponential loss decreases for every step
// along h (no example's margin gets worse), so argmin_ρ does not exist.
const GBM_NO_MINIMIZER_STOP: &str =
    "the line search has no minimizer: the loss decreases for every step size along h";
// LogitBoost: every working weight p(1 - p) underflowed, so no example is
// left to fit (the scores of all examples have saturated).
const LOGITBOOST_UNDERFLOW_STOP: &str = "every LogitBoost weight underflowed to 0";

/// A feature matrix from Python. The estimators pass the raw bytes of numpy
/// arrays (native byte order), which avoids one Python object per value:
/// - `(n_rows, n_features, values)`: a dense matrix, `values` being its
///   `float64` entries in row-major order (numpy's default), which are
///   copied once, straight into the columns of the sample;
/// - `(n_rows, indptr, indices, data)`: a `scipy.sparse` CSC matrix, with
///   `int64` `indptr` and `indices` and `float64` `data`; its features are
///   stored sparsely.
///
/// A list of dense rows and a CSC tuple of lists are accepted as well.
#[derive(FromPyObject)]
enum Matrix {
    DenseBytes(usize, usize, PyBackedBytes),
    CscBytes(usize, PyBackedBytes, PyBackedBytes, PyBackedBytes),
    Csc(usize, Vec<usize>, Vec<usize>, Vec<f64>),
    Dense(Vec<Vec<f64>>),
}
impl Matrix {
    /// Validates the matrix (shape, finite values, sorted CSC rows).
    fn features(&self) -> PyResult<Features> {
        match self {
            Self::DenseBytes(n_rows, n_features, values) => {
                if values.len() % 8 != 0 {
                    return Err(PyValueError::new_err(
                        "an array buffer must hold 8-byte values",
                    ));
                }
                if n_rows.checked_mul(*n_features) != Some(values.len() / 8) {
                    return Err(PyValueError::new_err(
                        "the dense buffer does not match the matrix shape",
                    ));
                }
                Features::from_columns(transpose(values, *n_rows, *n_features))
            }
            Self::CscBytes(n_rows, indptr, indices, data) => Features::from_csc(
                *n_rows,
                &offsets(indptr)?,
                &offsets(indices)?,
                &floats(whole_words(data)?),
            ),
            Self::Csc(n_rows, indptr, indices, data) => {
                Features::from_csc(*n_rows, indptr, indices, data)
            }
            Self::Dense(rows) => Features::from_dense(rows),
        }
        .map_err(PyValueError::new_err)
    }

    /// Validates the matrix and the target, which must be valid labels of
    /// type `L` (one per row).
    fn sample<L: Label>(&self, target: &[f64]) -> PyResult<Sample<L>> {
        self.features()?
            .with_labels(target.to_vec())
            .map_err(PyValueError::new_err)
    }
}

/// The columns of an `n_rows × n_features` matrix of `float64` values given
/// in row-major order. The rows are taken a block at a time so that a block
/// stays in the cache while each of its columns is copied.
fn transpose(values: &[u8], n_rows: usize, n_features: usize) -> Vec<Vec<f64>> {
    const BLOCK_BYTES: usize = 1 << 18;
    let row_bytes = 8 * n_features;
    let block_rows = (BLOCK_BYTES / row_bytes.max(1)).max(1);
    let mut columns = vec![vec![0.0; n_rows]; n_features];
    for (block, rows) in values.chunks(block_rows * row_bytes.max(1)).enumerate() {
        let first = block * block_rows;
        for (k, column) in columns.iter_mut().enumerate() {
            let cells = &mut column[first..first + rows.len() / row_bytes];
            for (cell, row) in cells.iter_mut().zip(rows.chunks_exact(row_bytes)) {
                let word = row[8 * k..8 * k + 8].try_into().expect("8 bytes");
                *cell = f64::from_ne_bytes(word);
            }
        }
    }
    columns
}

/// The 8-byte words of a numpy buffer whose length is a multiple of 8.
fn words(bytes: &[u8]) -> impl Iterator<Item = [u8; 8]> + '_ {
    bytes
        .chunks_exact(8)
        .map(|word| word.try_into().expect("chunks of 8 bytes"))
}

/// Rejects a buffer that does not hold 8-byte values.
fn whole_words(bytes: &[u8]) -> PyResult<&[u8]> {
    if bytes.len() % 8 == 0 {
        Ok(bytes)
    } else {
        Err(PyValueError::new_err(
            "an array buffer must hold 8-byte values",
        ))
    }
}

/// The values of a `float64` numpy buffer whose length is a multiple of 8.
fn floats(bytes: &[u8]) -> Vec<f64> {
    words(bytes).map(f64::from_ne_bytes).collect()
}

/// The values of an `int64` numpy buffer of indices.
fn offsets(bytes: &[u8]) -> PyResult<Vec<usize>> {
    words(whole_words(bytes)?)
        .map(|word| {
            usize::try_from(i64::from_ne_bytes(word))
                .map_err(|_| PyValueError::new_err("sparse indices must be nonnegative"))
        })
        .collect()
}

#[derive(Clone, Debug)]
struct Hypothesis {
    index: usize,
    scores: Scores,
}
impl PartialEq for Hypothesis {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && Arc::ptr_eq(&self.scores, &other.scores)
    }
}
impl Classifier for Hypothesis {
    fn confidence(&self, _: &Features, row: usize) -> f64 {
        self.scores.read().expect("confidence cache poisoned")[self.index][row]
    }
}
// The same cache serves regression weak learners; only validation differs.
impl Regressor for Hypothesis {
    fn predict(&self, _: &Features, row: usize) -> f64 {
        self.scores.read().expect("confidence cache poisoned")[self.index][row]
    }
}

struct CallbackLearner {
    callback: Py<PyAny>,
    scores: Scores,
    error: RefCell<Option<PyErr>>,
    round: Cell<usize>,
    // Classification confidences lie in [-1, 1]; regression predictions only
    // need to be finite.
    bounded: bool,
}
// One callback serves binary boosters (labels) and gradient boosting and
// LogitBoost (working responses): Python receives the target either way.
impl<L: Label<Target = Vec<f64>>> WeakLearner<Weighted<L>> for CallbackLearner {
    type Hypothesis = Hypothesis;
    fn produce(&self, sample: &Sample<L>, dist: &[f64]) -> Hypothesis {
        let result = Python::attach(|py| {
            py.check_signals()?;
            let values: Vec<f64> = self
                .callback
                .call1(
                    py,
                    (dist.to_vec(), self.round.get(), sample.target().to_vec()),
                )?
                .extract(py)?;
            validate_values(&values, sample.shape().0, self.bounded)?;
            Ok::<_, PyErr>(values)
        });
        let values = match result {
            Ok(values) => values,
            Err(error) => {
                *self.error.borrow_mut() = Some(error);
                // Trait has no Result channel. Unwind only to the local catch
                // boundary, preserving the original Python exception/traceback.
                resume_unwind(Box::new(()));
            }
        };
        let mut scores = self.scores.write().expect("confidence cache poisoned");
        let index = scores.len();
        scores.push(values);
        Hypothesis {
            index,
            scores: self.scores.clone(),
        }
    }
}

// `PerClass` owns its binary learner; the callback's state is read afterwards.
impl<L: Label<Target = Vec<f64>>> WeakLearner<Weighted<L>> for &CallbackLearner {
    type Hypothesis = Hypothesis;
    fn produce(&self, sample: &Sample<L>, dist: &[f64]) -> Hypothesis {
        (*self).produce(sample, dist)
    }
}

fn validate_scores(values: &[f64], n: usize) -> PyResult<()> {
    if values.len() != n {
        return Err(PyValueError::new_err(
            "weak confidence must have one value per row",
        ));
    }
    for (row, &v) in values.iter().enumerate() {
        if !v.is_finite() || !(-1.0..=1.0).contains(&v) {
            return Err(PyValueError::new_err(format!(
                "invalid weak confidence at row {row}: {v}; expected finite [-1, 1]"
            )));
        }
    }
    Ok(())
}

fn validate_values(values: &[f64], n: usize, bounded: bool) -> PyResult<()> {
    if bounded {
        return validate_scores(values, n);
    }
    if values.len() != n {
        return Err(PyValueError::new_err(
            "weak prediction must have one value per row",
        ));
    }
    if let Some(row) = values.iter().position(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "invalid weak prediction at row {row}: {}; expected a finite value",
            values[row]
        )));
    }
    Ok(())
}

fn panic_error(payload: Box<dyn std::any::Any + Send>) -> PyErr {
    let message = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("unknown Rust panic");
    PyRuntimeError::new_err(format!("MiniBoosts failed: {message}"))
}

/// Algorithm-specific values read from the booster after training; `None`
/// for algorithms that do not define them.
#[derive(Default)]
struct Diagnostics {
    remaining_time: Option<f64>,
    total_time: Option<f64>,
    sparsification_error: Option<f64>,
    sparsification_within_tolerance: Option<bool>,
    adaboostv_rounds: Option<usize>,
    adaboostv_tolerance: Option<f64>,
    n_selected: Option<usize>,
    n_rounds: Option<usize>,
    decided_early: Option<bool>,
    intercept: Option<f64>,
    coefficients: Option<Vec<f64>>,
}

#[pyclass]
struct Model {
    model: BoxedClassifier,
    scores: Scores,
    count: usize,
    bounded: bool,
    #[pyo3(get)]
    n_iterations: usize,
    #[pyo3(get)]
    stop_reason: String,
    #[pyo3(get)]
    remaining_time: Option<f64>,
    #[pyo3(get)]
    total_time: Option<f64>,
    #[pyo3(get)]
    sparsification_error: Option<f64>,
    #[pyo3(get)]
    sparsification_within_tolerance: Option<bool>,
    #[pyo3(get)]
    adaboostv_rounds: Option<usize>,
    #[pyo3(get)]
    adaboostv_tolerance: Option<f64>,
    #[pyo3(get)]
    n_selected: Option<usize>,
    #[pyo3(get)]
    n_rounds: Option<usize>,
    #[pyo3(get)]
    decided_early: Option<bool>,
    #[pyo3(get)]
    intercept: Option<f64>,
    #[pyo3(get)]
    coefficients: Option<Vec<f64>>,
}
#[pymethods]
impl Model {
    fn decision_function(
        &mut self,
        predictions: Vec<Vec<f64>>,
        n_rows: usize,
    ) -> PyResult<Vec<f64>> {
        if n_rows == 0 || predictions.len() != self.count {
            return Err(PyValueError::new_err(
                "prediction matrix has incorrect dimensions",
            ));
        }
        for values in &predictions {
            validate_values(values, n_rows, self.bounded)?;
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            *self.scores.write().expect("confidence cache poisoned") = predictions;
            self.model.confidence_all(&Sample::dummy(n_rows))
        }))
        .map_err(panic_error)?;
        if result.iter().any(|v| !v.is_finite()) {
            return Err(PyRuntimeError::new_err(
                "ensemble produced non-finite confidence",
            ));
        }
        Ok(result)
    }
}

type Fitted = (BoxedClassifier, &'static str, Diagnostics);

/// Runs at most `limit` boosting steps; returns whether the algorithm stopped
/// by itself (`ControlFlow::Break`) rather than at the limit.
fn boost_loop<B>(booster: &mut B, learner: &CallbackLearner, limit: usize) -> bool
where
    B: Booster<Hypothesis>,
    CallbackLearner: WeakLearner<B::Problem, Hypothesis = Hypothesis>,
{
    booster.preprocess();
    for round in 1..=limit {
        learner.round.set(round);
        if booster.boost(learner, round).is_break() {
            return true;
        }
    }
    false
}

fn stop_name(algorithm_stop: bool) -> &'static str {
    if algorithm_stop {
        "algorithm_stop"
    } else {
        "max_iterations"
    }
}

fn plain<B>(mut booster: B, learner: &CallbackLearner, limit: usize) -> PyResult<Fitted>
where
    B: Booster<Hypothesis>,
    B::Output: Classifier + Send + Sync + 'static,
    CallbackLearner: WeakLearner<B::Problem, Hypothesis = Hypothesis>,
{
    let stop = stop_name(boost_loop(&mut booster, learner, limit));
    Ok((
        Box::new(booster.postprocess()),
        stop,
        Diagnostics::default(),
    ))
}

/// Runs SparsiBoost with a first stage other than AdaBoostV for at most
/// `limit` rounds.
fn sparsify_first_stage<B>(
    mut booster: SparsiBoost<'_, Hypothesis, B>,
    learner: &CallbackLearner,
    limit: usize,
) -> PyResult<Fitted>
where
    B: Booster<Hypothesis, Problem = Weighted<Binary>, Output = WeightedMajority<Hypothesis>>,
{
    let stop = stop_name(boost_loop(&mut booster, learner, limit));
    let f = booster.postprocess();
    let diagnostics = Diagnostics {
        sparsification_error: booster.sparsification_error(),
        sparsification_within_tolerance: booster.sparsification_within_tolerance(),
        n_selected: Some(f.hypotheses.len()),
        ..Diagnostics::default()
    };
    Ok((Box::new(f), stop, diagnostics))
}

#[pyfunction]
#[pyo3(signature = (
    algorithm, y, callback, max_iterations, tolerance=None, nu=1.0, gamma=0.25,
    kappa=0.1, update_rule="default", edge_threshold=1e-3, n_hypotheses=None, seed=0,
    theta=0.0, sigma_f=0.1, loss="logistic", shrinkage=1.0, max_response=4.0,
    first_stage="adaboostv", first_stage_tolerance=0.01,
))]
#[allow(clippy::too_many_arguments)]
fn train(
    algorithm: &str,
    y: Vec<f64>,
    callback: Py<PyAny>,
    max_iterations: Option<usize>,
    tolerance: Option<f64>,
    nu: f64,
    gamma: f64,
    kappa: f64,
    update_rule: &str,
    edge_threshold: f64,
    n_hypotheses: Option<usize>,
    seed: u64,
    theta: f64,
    sigma_f: f64,
    loss: &str,
    shrinkage: f64,
    max_response: f64,
    first_stage: &str,
    first_stage_tolerance: f64,
) -> PyResult<Model> {
    // The weak hypotheses are tables of values filled by `callback`, so the
    // boosters read the labels and the number of examples only: the feature
    // matrix stays in Python.
    if y.is_empty() || y.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(
            "target must be finite and have at least one value",
        ));
    }
    if max_iterations == Some(0) {
        return Err(PyValueError::new_err("max_iterations must be positive"));
    }
    // Only SparsiBoost and BBM derive their own round counts.
    if max_iterations.is_none() && !matches!(algorithm, "sparsiboost" | "bbm") {
        return Err(PyValueError::new_err("max_iterations is required"));
    }
    check_labels(&y)?;
    let sample = Features::dummy(y.len())
        .with_labels::<Binary>(y.clone())
        .map_err(PyValueError::new_err)?;
    if algorithm == "sparsiboost" && first_stage != "adaboostv" {
        if !matches!(
            first_stage,
            "totalboost" | "lpboost" | "erlpboost" | "softboost"
        ) {
            return Err(PyValueError::new_err(
                "first_stage must be adaboostv, totalboost, lpboost, erlpboost, or softboost",
            ));
        }
        if max_iterations.is_none() {
            return Err(PyValueError::new_err(
                "max_iterations is required unless first_stage is adaboostv",
            ));
        }
        if !(first_stage_tolerance.is_finite() && first_stage_tolerance > 0.0) {
            return Err(PyValueError::new_err(
                "first_stage_tolerance must be finite and positive",
            ));
        }
    }
    let rule = match update_rule {
        "default" => None,
        "classic" => Some(FwUpdateRule::Classic),
        "short_step" => Some(FwUpdateRule::ShortStep),
        "line_search" => Some(FwUpdateRule::LineSearch),
        _ => return Err(PyValueError::new_err("unknown update_rule")),
    };
    let loss = match loss {
        "logistic" => GbmLoss::Logistic,
        "exponential" => GbmLoss::Exponential,
        "squared" => GbmLoss::Squared,
        _ => return Err(PyValueError::new_err("unknown loss")),
    };
    let bounded = !matches!(algorithm, "gradient_boosting" | "logitboost");
    let learner = CallbackLearner {
        callback,
        scores: Arc::new(RwLock::new(Vec::new())),
        error: RefCell::new(None),
        round: Cell::new(0),
        bounded,
    };
    let result = catch_unwind(AssertUnwindSafe(|| -> PyResult<Fitted> {
        let s = &sample;
        let l = &learner;
        let tol = tolerance.unwrap_or(0.01);
        let n = max_iterations.unwrap_or(0);
        match algorithm {
            "adaboost" => plain(AdaBoost::init(s).tolerance(tol), l, n),
            "adaboostv" => plain(AdaBoostV::init(s).tolerance(tol), l, n),
            "madaboost" => plain(MadaBoost::init(s).tolerance(tol), l, n),
            "lpboost" => plain(LpBoost::init(s).nu(nu).tolerance(tol), l, n),
            "erlpboost" => plain(ErlpBoost::init(s).nu(nu).tolerance(tol), l, n),
            "corrective_erlpboost" => {
                let b = CorrectiveErlpBoost::init(s).nu(nu).tolerance(tol);
                plain(
                    if let Some(rule) = rule {
                        b.update_rule(rule)
                    } else {
                        b
                    },
                    l,
                    n,
                )
            }
            "mlpboost" => {
                let b = MlpBoost::init(s).nu(nu).tolerance(tol);
                plain(
                    if let Some(rule) = rule {
                        b.update_rule(rule)
                    } else {
                        b
                    },
                    l,
                    n,
                )
            }
            "smoothboost" => {
                let mut b = SmoothBoost::init(s).gamma(gamma).kappa(kappa);
                // The paper's round bound without the stopping test firing
                // is not an algorithm stop with a guarantee.
                let stop = match boost_loop(&mut b, l, n) {
                    true if b.reached_round_budget() => "round_budget",
                    stopped => stop_name(stopped),
                };
                Ok((Box::new(b.postprocess()), stop, Diagnostics::default()))
            }
            "softboost" => {
                let mut b = SoftBoost::init(s).nu(nu).tolerance(tol);
                let stop = stop_name(boost_loop(&mut b, l, n));
                if let Some(reason) = b.numerical_stop_reason() {
                    return Err(PyRuntimeError::new_err(reason.to_owned()));
                }
                Ok((Box::new(b.postprocess()), stop, Diagnostics::default()))
            }
            "totalboost" => {
                let mut b = TotalBoost::init(s).tolerance(tol);
                let stop = stop_name(boost_loop(&mut b, l, n));
                if let Some(reason) = b.numerical_stop_reason() {
                    return Err(PyRuntimeError::new_err(reason.to_owned()));
                }
                Ok((Box::new(b.postprocess()), stop, Diagnostics::default()))
            }
            "brownboost" => {
                let mut b = BrownBoost::init(s)
                    .tolerance(tol)
                    .edge_threshold(edge_threshold);
                let mut stop = stop_name(boost_loop(&mut b, l, n));
                match b.numerical_stop_reason() {
                    None => {}
                    Some(BROWNBOOST_EDGE_STOP) => stop = "edge_threshold",
                    Some(reason) => {
                        return Err(PyRuntimeError::new_err(format!("BrownBoost: {reason}")));
                    }
                }
                let diagnostics = Diagnostics {
                    remaining_time: b.remaining_time(),
                    total_time: Some(b.total_time()),
                    ..Diagnostics::default()
                };
                Ok((Box::new(b.postprocess()), stop, diagnostics))
            }
            "sparsiboost" => {
                if n_hypotheses.is_none() && tolerance.is_none() {
                    return Err(PyValueError::new_err(
                        "SparsiBoost needs n_hypotheses, tolerance, or both",
                    ));
                }
                let mut b = SparsiBoost::init(s).seed(seed);
                if let Some(t) = n_hypotheses {
                    b = b.n_hypotheses(t);
                }
                if let Some(v) = tolerance {
                    b = b.tolerance(v);
                }
                // Hard-margin first stages (ν = 1), checked above.
                let ft = first_stage_tolerance;
                match first_stage {
                    "totalboost" => {
                        return sparsify_first_stage(
                            b.first_stage(TotalBoost::init(s).tolerance(ft)),
                            l,
                            n,
                        );
                    }
                    "lpboost" => {
                        return sparsify_first_stage(
                            b.first_stage(LpBoost::init(s).nu(1.0).tolerance(ft)),
                            l,
                            n,
                        );
                    }
                    "erlpboost" => {
                        return sparsify_first_stage(
                            b.first_stage(ErlpBoost::init(s).nu(1.0).tolerance(ft)),
                            l,
                            n,
                        );
                    }
                    "softboost" => {
                        return sparsify_first_stage(
                            b.first_stage(SoftBoost::init(s).nu(1.0).tolerance(ft)),
                            l,
                            n,
                        );
                    }
                    _ => {}
                }
                let rounds = b.max_loop();
                let nu = b.adaboostv_tolerance();
                // By default, allow the terminal call in which AdaBoostV
                // reports that its `rounds` iterations are done.
                let limit = max_iterations.unwrap_or(rounds.saturating_add(1));
                let stop = stop_name(boost_loop(&mut b, l, limit));
                let f = b.postprocess();
                let diagnostics = Diagnostics {
                    sparsification_error: b.sparsification_error(),
                    sparsification_within_tolerance: b.sparsification_within_tolerance(),
                    adaboostv_rounds: Some(rounds),
                    adaboostv_tolerance: Some(nu),
                    // `from_slices` drops the hypotheses with zero weight.
                    n_selected: Some(f.hypotheses.len()),
                    ..Diagnostics::default()
                };
                Ok((Box::new(f), stop, diagnostics))
            }
            "arcgv" => {
                // The round limit is required (the guarantee is asymptotic);
                // the loop below enforces it, so Δ_k = 0 is the only Break.
                plain(ArcGv::init(s).force_quit_at(n), l, n)
            }
            "bbm" => {
                let mut b = BoostByMajority::init(s).gamma(gamma).tolerance(tol);
                let rounds = b.max_loop();
                // By default, allow the terminal call after the k rounds.
                let limit = max_iterations.unwrap_or(rounds.saturating_add(1));
                let stop = stop_name(boost_loop(&mut b, l, limit));
                let diagnostics = Diagnostics {
                    n_rounds: Some(rounds),
                    decided_early: Some(b.decided_early()),
                    ..Diagnostics::default()
                };
                Ok((Box::new(b.postprocess()), stop, diagnostics))
            }
            "robustboost" => {
                let mut b = RobustBoost::init(s)
                    .tolerance(tol)
                    .theta(theta)
                    .sigma_f(sigma_f);
                let mut stop = stop_name(boost_loop(&mut b, l, n));
                match b.numerical_stop_reason() {
                    None => {}
                    Some(ROBUSTBOOST_EDGE_STOP) => stop = "nonpositive_edge",
                    Some(reason) => {
                        return Err(PyRuntimeError::new_err(format!("RobustBoost: {reason}")));
                    }
                }
                let diagnostics = Diagnostics {
                    remaining_time: b.remaining_time(),
                    ..Diagnostics::default()
                };
                Ok((Box::new(b.postprocess()), stop, diagnostics))
            }
            "gradient_boosting" => {
                let mut b = GradientBoosting::init(s)
                    .loss(loss)
                    .shrinkage(shrinkage)
                    .force_quit_at(n);
                let mut stop = stop_name(boost_loop(&mut b, l, n));
                match b.numerical_stop_reason() {
                    None => {}
                    Some(GBM_ZERO_STOP) => stop = "zero_hypothesis",
                    Some(GBM_NO_MINIMIZER_STOP) => stop = "no_minimizer",
                    Some(reason) => {
                        return Err(PyRuntimeError::new_err(format!(
                            "gradient boosting: {reason}"
                        )));
                    }
                }
                let f = b.postprocess();
                let diagnostics = Diagnostics {
                    intercept: Some(f.intercept),
                    coefficients: Some(f.coefficients.clone()),
                    ..Diagnostics::default()
                };
                Ok((Box::new(f), stop, diagnostics))
            }
            "logitboost" => {
                let mut b = LogitBoost::init(s)
                    .max_response(max_response)
                    .force_quit_at(n);
                let mut stop = stop_name(boost_loop(&mut b, l, n));
                match b.numerical_stop_reason() {
                    None => {}
                    Some(LOGITBOOST_UNDERFLOW_STOP) => stop = "weights_underflow",
                    Some(reason) => {
                        return Err(PyRuntimeError::new_err(format!("LogitBoost: {reason}")));
                    }
                }
                let f = b.postprocess();
                let diagnostics = Diagnostics {
                    intercept: Some(f.intercept),
                    coefficients: Some(f.coefficients.clone()),
                    ..Diagnostics::default()
                };
                Ok((Box::new(f), stop, diagnostics))
            }
            "graph_separation" => plain(GraphSeparationBoosting::init(s), l, n),
            _ => Err(PyValueError::new_err("unknown boosting algorithm")),
        }
    }));
    if let Some(error) = learner.error.into_inner() {
        return Err(error);
    }
    let (model, stop_reason, diagnostics) = result.map_err(panic_error)??;
    let count = learner
        .scores
        .read()
        .expect("confidence cache poisoned")
        .len();
    Ok(Model {
        model,
        scores: learner.scores,
        count,
        bounded,
        n_iterations: count,
        stop_reason: stop_reason.to_string(),
        remaining_time: diagnostics.remaining_time,
        total_time: diagnostics.total_time,
        sparsification_error: diagnostics.sparsification_error,
        sparsification_within_tolerance: diagnostics.sparsification_within_tolerance,
        adaboostv_rounds: diagnostics.adaboostv_rounds,
        adaboostv_tolerance: diagnostics.adaboostv_tolerance,
        n_selected: diagnostics.n_selected,
        n_rounds: diagnostics.n_rounds,
        decided_early: diagnostics.decided_early,
        intercept: diagnostics.intercept,
        coefficients: diagnostics.coefficients,
    })
}

fn check_labels(y: &[f64]) -> PyResult<()> {
    if y.iter().any(|v| *v != -1.0 && *v != 1.0) || !y.contains(&-1.0) || !y.contains(&1.0) {
        return Err(PyValueError::new_err(
            "training requires both -1 and +1 labels",
        ));
    }
    Ok(())
}

fn check_distribution(weights: &[f64], n: usize) -> PyResult<()> {
    if weights.len() != n
        || weights.iter().any(|v| !v.is_finite() || *v < 0.0)
        || (weights.iter().sum::<f64>() - 1.0).abs() > 1e-8
    {
        return Err(PyValueError::new_err(
            "weights must be a finite probability distribution",
        ));
    }
    Ok(())
}

/// A fitted native weak hypothesis. `index` and `sign` identify the chosen
/// member `sign · h_index` for learners over a finite class, and
/// `assumption_violated` says whether no member reached the requested edge
/// under an adversarial selection rule.
#[pyclass]
struct NativeClassifier {
    model: BoxedClassifier,
    n_features: usize,
    #[pyo3(get)]
    index: Option<usize>,
    #[pyo3(get)]
    sign: Option<f64>,
    #[pyo3(get)]
    assumption_violated: Option<bool>,
}
#[pymethods]
impl NativeClassifier {
    fn decision_function(&self, x: Matrix) -> PyResult<Vec<f64>> {
        let features = x.features()?;
        if features.shape().1 != self.n_features {
            return Err(PyValueError::new_err("incorrect feature count"));
        }
        catch_unwind(AssertUnwindSafe(|| self.model.confidence_all(&features))).map_err(panic_error)
    }
}

/// Validates the training data, then fits without the GIL. Rust panics
/// (invalid parameters, non-convergence) become `RuntimeError`.
fn fit_native<H: Send>(
    py: Python<'_>,
    x: Matrix,
    y: Vec<f64>,
    weights: Vec<f64>,
    fit: impl FnOnce(&Sample, &[f64]) -> H + Send,
) -> PyResult<(H, usize)> {
    // Validate as real values first, so a malformed target is reported
    // before the label check, as before typed labels.
    let sample = x.sample::<Real>(&y)?;
    check_labels(&y)?;
    let sample = sample.with_target::<Binary>(y.clone());
    check_distribution(&weights, y.len())?;
    let n_features = sample.shape().1;
    let h = py
        .detach(|| catch_unwind(AssertUnwindSafe(|| fit(&sample, &weights))))
        .map_err(panic_error)?;
    Ok((h, n_features))
}

fn native(model: impl Classifier + Send + Sync + 'static, n_features: usize) -> NativeClassifier {
    NativeClassifier {
        model: Box::new(model),
        n_features,
        index: None,
        sign: None,
        assumption_violated: None,
    }
}

/// A finite class's selection rule: `"largest"` (the default rule),
/// `"weakest"` (`FiniteClass::weakest_with_edge`), or `"exactly"`
/// (`FiniteClass::edge_exactly`), the last two with edge `gamma`.
#[derive(Clone, Copy)]
enum Selection {
    Largest,
    Weakest(f64),
    Exactly(f64),
}

impl Selection {
    fn parse(selection: &str, gamma: Option<f64>) -> PyResult<Self> {
        let gamma = || match gamma {
            Some(g) if g > 0.0 && g <= 1.0 => Ok(g),
            _ => Err(PyValueError::new_err(
                "gamma must satisfy 0 < gamma <= 1 for this selection",
            )),
        };
        match selection {
            "largest" => Ok(Self::Largest),
            "weakest" => Ok(Self::Weakest(gamma()?)),
            "exactly" => Ok(Self::Exactly(gamma()?)),
            _ => Err(PyValueError::new_err(
                "selection must be largest, weakest, or exactly",
            )),
        }
    }

    fn apply<H>(self, class: FiniteClass<H>) -> FiniteClass<H> {
        match self {
            Self::Largest => class,
            Self::Weakest(gamma) => class.weakest_with_edge(gamma),
            Self::Exactly(gamma) => class.edge_exactly(gamma),
        }
    }
}

fn parse_split_by(split_by: &str) -> PyResult<SplitBy> {
    match split_by {
        "entropy" => Ok(SplitBy::Entropy),
        "edge" => Ok(SplitBy::Edge),
        "gini" => Ok(SplitBy::Gini),
        "twoing" => Ok(SplitBy::Twoing),
        _ => Err(PyValueError::new_err(
            "split_by must be entropy, edge, gini, or twoing",
        )),
    }
}

#[pyfunction]
#[pyo3(signature = (x, y, weights, max_depth, split_by="entropy", exact_splits=false, leaf_confidence="purity"))]
#[allow(clippy::too_many_arguments)]
fn fit_tree(
    py: Python<'_>,
    x: Matrix,
    y: Vec<f64>,
    weights: Vec<f64>,
    max_depth: usize,
    split_by: &str,
    exact_splits: bool,
    leaf_confidence: &str,
) -> PyResult<NativeClassifier> {
    if max_depth == 0 {
        return Err(PyValueError::new_err("tree needs positive depth"));
    }
    let split_by = parse_split_by(split_by)?;
    let leaf_confidence = match leaf_confidence {
        "purity" => LeafConfidence::Purity,
        "sign" => LeafConfidence::Sign,
        _ => {
            return Err(PyValueError::new_err(
                "leaf_confidence must be purity or sign",
            ));
        }
    };
    let (h, d) = fit_native(py, x, y, weights, |s, w| {
        let builder = DecisionTreeBuilder::new(s)
            .max_depth(max_depth)
            .split_by(split_by)
            .leaf_confidence(leaf_confidence);
        if exact_splits {
            builder.exact_splits()
        } else {
            builder
        }
        .build()
        .produce(s, w)
    })?;
    Ok(native(h, d))
}

#[pyfunction]
fn fit_bounded_linear(
    py: Python<'_>,
    x: Matrix,
    y: Vec<f64>,
    weights: Vec<f64>,
) -> PyResult<NativeClassifier> {
    let (h, d) = fit_native(py, x, y, weights, |s, w| BoundedLinear::new().produce(s, w))?;
    Ok(native(h, d))
}

#[pyfunction]
fn fit_logistic_regression(
    py: Python<'_>,
    x: Matrix,
    y: Vec<f64>,
    weights: Vec<f64>,
    regularization: f64,
    output: &str,
) -> PyResult<NativeClassifier> {
    let output = match output {
        "sign" => LinearOutput::Sign,
        "tanh" => LinearOutput::Tanh,
        _ => return Err(PyValueError::new_err("output must be sign or tanh")),
    };
    let (h, d) = fit_native(py, x, y, weights, |s, w| {
        LogisticRegression::new()
            .regularization(regularization)
            .output(output)
            .produce(s, w)
    })?;
    Ok(native(h, d))
}

/// Trains `TwoLayerNetwork`; `assumption_violated` reports a network whose
/// edge stayed below `min_edge`.
#[pyfunction]
#[pyo3(signature = (
    x, y, weights, hidden_units, activation, loss, output, optimizer, learning_rate,
    iterations, batch_size, regularization, seed, min_edge, max_retries
))]
#[allow(clippy::too_many_arguments)]
fn fit_two_layer_network(
    py: Python<'_>,
    x: Matrix,
    y: Vec<f64>,
    weights: Vec<f64>,
    hidden_units: usize,
    activation: &str,
    loss: &str,
    output: &str,
    optimizer: &str,
    learning_rate: f64,
    iterations: usize,
    batch_size: Option<usize>,
    regularization: f64,
    seed: u64,
    min_edge: f64,
    max_retries: usize,
) -> PyResult<NativeClassifier> {
    let invalid = |message: &str| Err(PyValueError::new_err(message.to_string()));
    let activation = match activation {
        "tanh" => Activation::Tanh,
        "relu" => Activation::Relu,
        "softplus" => Activation::Softplus,
        _ => return invalid("activation must be tanh, relu, or softplus"),
    };
    let loss = match loss {
        "logistic" => NetworkLoss::Logistic,
        "squared" => NetworkLoss::Squared,
        _ => return invalid("loss must be logistic or squared"),
    };
    let output = match output {
        "tanh" => NetworkOutput::Tanh,
        "sign" => NetworkOutput::Sign,
        _ => return invalid("output must be tanh or sign"),
    };
    if !(learning_rate.is_finite() && learning_rate > 0.0) {
        return invalid("learning_rate must be finite and positive");
    }
    let optimizer = match optimizer {
        "adopt" => AdaptiveOptimizer::Adopt(Adopt::new(learning_rate)),
        "adam" => AdaptiveOptimizer::Adam(Adam::new(learning_rate)),
        _ => return invalid("optimizer must be adopt or adam"),
    };
    if hidden_units == 0 || iterations == 0 || batch_size == Some(0) {
        return invalid("hidden_units, iterations, and batch_size must be positive");
    }
    if !(regularization.is_finite() && regularization >= 0.0) {
        return invalid("regularization must be finite and nonnegative");
    }
    if !(0.0..=1.0).contains(&min_edge) {
        return invalid("min_edge must lie in [0, 1]");
    }
    let (result, d) = fit_native(py, x, y, weights, |s, w| {
        let learner = TwoLayerNetwork::new(hidden_units)
            .activation(activation)
            .loss(loss)
            .output(output)
            .optimizer(optimizer)
            .iterations(iterations)
            .regularization(regularization)
            .seed(seed)
            .min_edge(min_edge)
            .max_retries(max_retries);
        let learner = match batch_size {
            Some(b) => learner.batch_size(b),
            None => learner,
        };
        let h = learner.produce(s, w);
        (h, learner.shortfalls() > 0)
    })?;
    let (h, shortfall) = result;
    Ok(NativeClassifier {
        assumption_violated: Some(shortfall),
        ..native(h, d)
    })
}

#[pyfunction]
fn fit_naive_bayes(
    py: Python<'_>,
    x: Matrix,
    y: Vec<f64>,
    weights: Vec<f64>,
    var_smoothing: f64,
) -> PyResult<NativeClassifier> {
    let (h, d) = fit_native(py, x, y, weights, |s, w| {
        NaiveBayes::new().var_smoothing(var_smoothing).produce(s, w)
    })?;
    Ok(native(h, d))
}

#[pyfunction]
#[pyo3(signature = (x, y, weights, bandwidth, centers=None, selection="largest", gamma=None))]
#[allow(clippy::too_many_arguments)]
fn fit_rbf(
    py: Python<'_>,
    x: Matrix,
    y: Vec<f64>,
    weights: Vec<f64>,
    bandwidth: f64,
    centers: Option<Vec<usize>>,
    selection: &str,
    gamma: Option<f64>,
) -> PyResult<NativeClassifier> {
    let selection = Selection::parse(selection, gamma)?;
    let (result, d) = fit_native(py, x, y, weights, |s, w| {
        let builder = RbfClassBuilder::new(s).bandwidth(bandwidth);
        let class = match centers {
            Some(rows) => builder.centers(rows),
            None => builder,
        }
        .build();
        let class = selection.apply(class);
        let h = class.produce(s, w);
        (h, class.assumption_violations() > 0)
    })?;
    let (h, violated) = result;
    let (index, sign) = (h.index, h.sign);
    Ok(NativeClassifier {
        index: Some(index),
        sign: Some(sign),
        assumption_violated: Some(violated),
        ..native(h, d)
    })
}

/// Returns `(j, sign, violated)` for the member `sign · columns[j]` that
/// `FiniteClass::produce` chooses under `weights` with the given selection
/// rule (see `Selection`); `violated` is true if no member reached
/// `gamma`.
#[pyfunction]
#[pyo3(signature = (columns, y, weights, with_negations, selection="largest", gamma=None))]
fn select_finite_class(
    columns: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Vec<f64>,
    with_negations: bool,
    selection: &str,
    gamma: Option<f64>,
) -> PyResult<(usize, f64, bool)> {
    // The table ignores features; one constant column gives the sample shape.
    let rows = vec![vec![0.0]; y.len()];
    let sample = Sample::<Real>::from_dense(&rows, &y).map_err(PyValueError::new_err)?;
    check_labels(&y)?;
    let sample = sample.with_target::<Binary>(y.clone());
    check_distribution(&weights, y.len())?;
    if columns.is_empty() {
        return Err(PyValueError::new_err(
            "the finite class needs at least one hypothesis",
        ));
    }
    for column in &columns {
        validate_scores(column, y.len())?;
    }
    let class = catch_unwind(AssertUnwindSafe(|| {
        let class = FiniteClass::from_table(&sample, columns);
        if with_negations {
            class.with_negations()
        } else {
            class
        }
    }))
    .map_err(panic_error)?;
    let class = Selection::parse(selection, gamma)?.apply(class);
    catch_unwind(AssertUnwindSafe(|| {
        let member = class.produce(&sample, &weights);
        (member.index, member.sign, class.assumption_violations() > 0)
    }))
    .map_err(panic_error)
}

/// Row indices of the parts used by `MajorityOfFive` on `n_samples` rows.
#[pyfunction]
fn majority_of_five_parts(
    n_samples: usize,
    n_parts: usize,
    seed: u64,
) -> PyResult<Vec<Vec<usize>>> {
    if n_parts == 0 || n_parts > n_samples {
        return Err(PyValueError::new_err(
            "n_parts must lie between 1 and the number of training examples",
        ));
    }
    let sample = Sample::dummy(n_samples);
    Ok(MajorityOfFive::init(&sample)
        .n_parts(n_parts)
        .seed(seed)
        .parts())
}

/// Rows that `BoostedLearner` draws for the weights `weights`: `sample_size`
/// of them (default: one per weight), with replacement, in increasing order.
#[pyfunction]
#[pyo3(signature = (weights, seed, sample_size=None))]
fn boosted_learner_rows(
    weights: Vec<f64>,
    seed: u64,
    sample_size: Option<usize>,
) -> PyResult<Vec<usize>> {
    if weights.is_empty() || weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err(PyValueError::new_err(
            "weights must be nonempty, finite, and nonnegative",
        ));
    }
    let total: f64 = weights.iter().sum();
    if !(total > 0.0 && total.is_finite()) {
        return Err(PyValueError::new_err(
            "weights must have a positive finite total",
        ));
    }
    if sample_size == Some(0) {
        return Err(PyValueError::new_err(
            "sample_size must be a positive integer",
        ));
    }
    let size = sample_size.unwrap_or(weights.len());
    Ok(resample(&weights, size, seed))
}

/// Row indices of the sub-samples used by `LarsenRitzert` on `n_samples`
/// rows.
#[pyfunction]
#[pyo3(signature = (n_samples, seed, max_subsamples=None))]
fn larsen_ritzert_subsamples(
    n_samples: usize,
    seed: u64,
    max_subsamples: Option<usize>,
) -> PyResult<Vec<Vec<usize>>> {
    let sample = Sample::dummy(n_samples);
    let learner = LarsenRitzert::init(&sample).seed(seed);
    let learner = match max_subsamples {
        Some(0) => {
            return Err(PyValueError::new_err(
                "max_subsamples must be a positive integer",
            ));
        }
        Some(count) => learner.max_subsamples(count),
        None => learner,
    };
    Ok(learner.subsamples())
}

#[pyclass]
struct NativeRegressor {
    model: RegressionTreeRegressor,
    n_features: usize,
}
#[pymethods]
impl NativeRegressor {
    fn predict(&self, x: Matrix) -> PyResult<Vec<f64>> {
        let features = x.features()?;
        if features.shape().1 != self.n_features {
            return Err(PyValueError::new_err("incorrect feature count"));
        }
        catch_unwind(AssertUnwindSafe(|| self.model.predict_all(&features))).map_err(panic_error)
    }
}

#[pyfunction]
#[pyo3(signature = (x, y, weights, max_depth, n_bins=None))]
fn fit_regression_tree(
    py: Python<'_>,
    x: Matrix,
    y: Vec<f64>,
    weights: Vec<f64>,
    max_depth: usize,
    n_bins: Option<usize>,
) -> PyResult<NativeRegressor> {
    // Targets are real values, so only finiteness is checked (by `Matrix::sample`).
    let sample = x.sample::<Real>(&y)?;
    check_distribution(&weights, y.len())?;
    if n_bins == Some(0) {
        return Err(PyValueError::new_err("n_bins must be positive"));
    }
    let n_features = sample.shape().1;
    let model = py
        .detach(|| {
            catch_unwind(AssertUnwindSafe(|| {
                let builder = RegressionTreeBuilder::new(&sample).max_depth(max_depth);
                match n_bins {
                    Some(n) => builder.n_bins(n),
                    None => builder,
                }
                .build()
                .produce(&sample, &weights)
            }))
        })
        .map_err(panic_error)?;
    Ok(NativeRegressor { model, n_features })
}

/// A regression ensemble over weak predictions supplied by Python.
#[pyclass]
struct RegressionModel {
    model: BoxedRegressor,
    scores: Scores,
    count: usize,
    #[pyo3(get)]
    n_iterations: usize,
    #[pyo3(get)]
    stop_reason: String,
    #[pyo3(get)]
    intercept: Option<f64>,
    #[pyo3(get)]
    coefficients: Option<Vec<f64>>,
    #[pyo3(get)]
    weights: Option<Vec<f64>>,
    // NGBoost: the log standard deviation, over the same weak predictions.
    log_scale: Option<BoxedRegressor>,
}
#[pymethods]
impl RegressionModel {
    /// NGBoost's predicted standard deviations `σ(x)`.
    fn predict_std(&mut self, predictions: Vec<Vec<f64>>, n_rows: usize) -> PyResult<Vec<f64>> {
        if self.log_scale.is_none() {
            return Err(PyValueError::new_err(
                "only NGBoost predicts a standard deviation",
            ));
        }
        let log_sigma = self.evaluate(predictions, n_rows, true)?;
        Ok(log_sigma.into_iter().map(f64::exp).collect())
    }

    fn predict(&mut self, predictions: Vec<Vec<f64>>, n_rows: usize) -> PyResult<Vec<f64>> {
        self.evaluate(predictions, n_rows, false)
    }
}

impl RegressionModel {
    /// The model (or, if `scale`, NGBoost's log standard deviation) on
    /// `n_rows` rows, given every weak hypothesis's predictions on them.
    fn evaluate(
        &mut self,
        predictions: Vec<Vec<f64>>,
        n_rows: usize,
        scale: bool,
    ) -> PyResult<Vec<f64>> {
        if n_rows == 0 || predictions.len() != self.count {
            return Err(PyValueError::new_err(
                "prediction matrix has incorrect dimensions",
            ));
        }
        for values in &predictions {
            validate_values(values, n_rows, false)?;
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            *self.scores.write().expect("confidence cache poisoned") = predictions;
            let model = match (&self.log_scale, scale) {
                (Some(log_scale), true) => log_scale,
                _ => &self.model,
            };
            model.predict_all(&Features::dummy(n_rows))
        }))
        .map_err(panic_error)?;
        if result.iter().any(|v| !v.is_finite()) {
            return Err(PyRuntimeError::new_err(
                "ensemble produced a non-finite prediction",
            ));
        }
        Ok(result)
    }
}

/// Fitted regression model, its stop reason, its diagnostics, AdaBoost.R2's
/// weights, and NGBoost's log standard deviation.
type FittedRegression = (
    BoxedRegressor,
    &'static str,
    Diagnostics,
    Option<Vec<f64>>,
    Option<BoxedRegressor>,
);

#[pyfunction]
#[pyo3(signature = (
    algorithm, y, callback, max_iterations, loss="squared", alpha=0.9, shrinkage=1.0,
    subsample=1.0, seed=0, natural_gradient=true,
))]
#[allow(clippy::too_many_arguments)]
fn train_regression(
    algorithm: &str,
    y: Vec<f64>,
    callback: Py<PyAny>,
    max_iterations: usize,
    loss: &str,
    alpha: f64,
    shrinkage: f64,
    subsample: f64,
    seed: u64,
    natural_gradient: bool,
) -> PyResult<RegressionModel> {
    if y.is_empty() || y.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(
            "target must be finite and have at least one value",
        ));
    }
    if max_iterations == 0 {
        return Err(PyValueError::new_err("max_iterations must be positive"));
    }
    if !(shrinkage > 0.0 && shrinkage <= 1.0) {
        return Err(PyValueError::new_err("shrinkage must lie in (0, 1]"));
    }
    if !(subsample > 0.0 && subsample <= 1.0) {
        return Err(PyValueError::new_err("subsample must lie in (0, 1]"));
    }
    let sample = Features::dummy(y.len())
        .with_labels::<Real>(y)
        .map_err(PyValueError::new_err)?;
    enum Kind {
        Gbm(RegressionLoss),
        R2(R2Loss),
        Ng,
    }
    let kind = match (algorithm, loss) {
        ("gradient_boosting", "squared") => Kind::Gbm(RegressionLoss::Squared),
        ("gradient_boosting", "absolute") => Kind::Gbm(RegressionLoss::Absolute),
        ("gradient_boosting", "huber") => {
            if !(alpha > 0.0 && alpha <= 1.0) {
                return Err(PyValueError::new_err("alpha must lie in (0, 1]"));
            }
            Kind::Gbm(RegressionLoss::Huber { alpha })
        }
        ("adaboost_r2", "linear") => Kind::R2(R2Loss::Linear),
        ("adaboost_r2", "square") => Kind::R2(R2Loss::Square),
        ("adaboost_r2", "exponential") => Kind::R2(R2Loss::Exponential),
        ("ngboost", _) => {
            // The marginal variance, as `NgBoost::preprocess` computes it;
            // the library panics when it is 0.
            let target = sample.target();
            let m = target.len() as f64;
            let mean = target.iter().sum::<f64>() / m;
            let var = target.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / m;
            if !(var > 0.0 && var.is_finite()) {
                return Err(PyValueError::new_err(
                    "NGBoost needs non-constant targets with a finite variance",
                ));
            }
            Kind::Ng
        }
        ("gradient_boosting" | "adaboost_r2", _) => {
            return Err(PyValueError::new_err("unknown loss"));
        }
        _ => return Err(PyValueError::new_err("unknown regression algorithm")),
    };
    let learner = CallbackLearner {
        callback,
        scores: Arc::new(RwLock::new(Vec::new())),
        error: RefCell::new(None),
        round: Cell::new(0),
        bounded: false,
    };
    let result = catch_unwind(AssertUnwindSafe(|| -> PyResult<FittedRegression> {
        let n = max_iterations;
        match kind {
            Kind::Gbm(loss) => {
                let mut b = GradientBoostingRegression::init(&sample)
                    .loss(loss)
                    .shrinkage(shrinkage)
                    .subsample(subsample)
                    .seed(seed)
                    .force_quit_at(n);
                let mut stop = stop_name(boost_loop(&mut b, &learner, n));
                if let Some(reason) = b.numerical_stop_reason() {
                    if reason.contains("zero") {
                        stop = "zero_hypothesis";
                    } else {
                        return Err(PyRuntimeError::new_err(format!(
                            "gradient boosting: {reason}"
                        )));
                    }
                }
                let f = b.postprocess();
                let diagnostics = Diagnostics {
                    intercept: Some(f.intercept),
                    coefficients: Some(f.coefficients.clone()),
                    ..Diagnostics::default()
                };
                Ok((Box::new(f), stop, diagnostics, None, None))
            }
            Kind::Ng => {
                let mut b = NgBoost::init(&sample)
                    .shrinkage(shrinkage)
                    .natural_gradient(natural_gradient)
                    .force_quit_at(n);
                let mut stop = stop_name(boost_loop(&mut b, &learner, n));
                if b.numerical_stop_reason().is_some() {
                    stop = "no_descent";
                }
                let f = b.postprocess();
                let log_scale: BoxedRegressor = Box::new(f.log_scale.clone());
                Ok((
                    Box::new(f),
                    stop,
                    Diagnostics::default(),
                    None,
                    Some(log_scale),
                ))
            }
            Kind::R2(loss) => {
                let mut b = AdaBoostR2::init(&sample)
                    .loss(loss)
                    .seed(seed)
                    .force_quit_at(n);
                let mut stop = stop_name(boost_loop(&mut b, &learner, n));
                stop = match b.stop_reason() {
                    None => stop,
                    Some(r) if r.contains("zero loss") => "zero_loss",
                    Some(r) if r.contains("first") => "first_round_weak",
                    Some(_) => "average_loss_half",
                };
                let f = b.postprocess();
                let weights = Some(f.weights.clone());
                Ok((Box::new(f), stop, Diagnostics::default(), weights, None))
            }
        }
    }));
    if let Some(error) = learner.error.into_inner() {
        return Err(error);
    }
    let (model, stop_reason, diagnostics, weights, log_scale) = result.map_err(panic_error)??;
    let count = learner
        .scores
        .read()
        .expect("confidence cache poisoned")
        .len();
    Ok(RegressionModel {
        model,
        scores: learner.scores,
        count,
        // NGBoost calls the weak learner twice per round.
        n_iterations: if log_scale.is_some() {
            count / 2
        } else {
            count
        },
        stop_reason: stop_reason.to_string(),
        intercept: diagnostics.intercept,
        coefficients: diagnostics.coefficients,
        weights,
        log_scale,
    })
}

/// Labels `0..n_class` with at least two different ones.
fn multiclass_target(labels: Vec<usize>, n_class: usize) -> PyResult<MulticlassTarget> {
    if labels.iter().all(|y| *y == labels[0]) {
        return Err(PyValueError::new_err(
            "training requires at least two classes",
        ));
    }
    MulticlassTarget::new(labels, n_class).map_err(PyValueError::new_err)
}

fn multiclass_sample(
    features: Features,
    target: &MulticlassTarget,
) -> PyResult<Sample<Multiclass>> {
    let classes = (0..target.n_class()).map(|k| k as f64).collect();
    let encoding = miniboosts::MulticlassEncoding::new(classes).map_err(PyValueError::new_err)?;
    let values: Vec<f64> = target.labels().iter().map(|&y| y as f64).collect();
    features
        .with_multiclass_labels(&values, &encoding)
        .map_err(PyValueError::new_err)
}

fn positive_depth(max_depth: usize) -> PyResult<()> {
    if max_depth == 0 {
        return Err(PyValueError::new_err("tree needs positive depth"));
    }
    Ok(())
}

/// A fitted native classifier over `K` classes.
#[pyclass]
struct NativeMulticlassClassifier {
    model: Box<dyn MulticlassClassifier + Send + Sync>,
    n_features: usize,
}
#[pymethods]
impl NativeMulticlassClassifier {
    fn predict(&self, x: Matrix) -> PyResult<Vec<usize>> {
        let features = x.features()?;
        if features.shape().1 != self.n_features {
            return Err(PyValueError::new_err("incorrect feature count"));
        }
        catch_unwind(AssertUnwindSafe(|| self.model.predict_all(&features))).map_err(panic_error)
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn fit_multiclass_tree(
    py: Python<'_>,
    x: Matrix,
    labels: Vec<usize>,
    n_class: usize,
    weights: Vec<f64>,
    max_depth: usize,
    split_by: &str,
    exact_splits: bool,
) -> PyResult<NativeMulticlassClassifier> {
    positive_depth(max_depth)?;
    let split_by = parse_split_by(split_by)?;
    check_distribution(&weights, labels.len())?;
    let target = multiclass_target(labels, n_class)?;
    let sample = multiclass_sample(x.features()?, &target)?;
    let model = py
        .detach(|| {
            catch_unwind(AssertUnwindSafe(|| {
                let builder = MulticlassTreeBuilder::new(&sample)
                    .max_depth(max_depth)
                    .split_by(split_by);
                if exact_splits {
                    builder.exact_splits()
                } else {
                    builder
                }
                .build()
                .produce(&sample, &weights)
            }))
        })
        .map_err(panic_error)?;
    let n_features = sample.shape().1;
    Ok(NativeMulticlassClassifier {
        model: Box::new(model),
        n_features,
    })
}

#[pyfunction]
fn fit_multiclass_naive_bayes(
    py: Python<'_>,
    x: Matrix,
    labels: Vec<usize>,
    n_class: usize,
    weights: Vec<f64>,
    var_smoothing: f64,
) -> PyResult<NativeMulticlassClassifier> {
    check_distribution(&weights, labels.len())?;
    let target = multiclass_target(labels, n_class)?;
    let sample = multiclass_sample(x.features()?, &target)?;
    let model = py
        .detach(|| {
            catch_unwind(AssertUnwindSafe(|| {
                MulticlassNaiveBayes::new()
                    .var_smoothing(var_smoothing)
                    .produce(&sample, &weights)
            }))
        })
        .map_err(panic_error)?;
    Ok(NativeMulticlassClassifier {
        model: Box::new(model),
        n_features: sample.shape().1,
    })
}

type Predictions = Arc<RwLock<Vec<Vec<usize>>>>;

/// A weak classifier over `K` classes supplied by Python: the class index of
/// every row.
#[derive(Clone)]
struct ClassHypothesis {
    index: usize,
    predictions: Predictions,
}
impl MulticlassClassifier for ClassHypothesis {
    fn predict(&self, _: &Features, row: usize) -> usize {
        self.predictions.read().expect("prediction cache poisoned")[self.index][row]
    }
}

fn validate_classes(values: &[usize], n: usize, n_class: usize) -> PyResult<()> {
    if values.len() != n {
        return Err(PyValueError::new_err(
            "weak prediction must have one class per row",
        ));
    }
    if let Some(row) = values.iter().position(|v| *v >= n_class) {
        return Err(PyValueError::new_err(format!(
            "invalid weak prediction at row {row}: class {} of {n_class}",
            values[row]
        )));
    }
    Ok(())
}

struct ClassCallbackLearner {
    callback: Py<PyAny>,
    predictions: Predictions,
    error: RefCell<Option<PyErr>>,
    round: Cell<usize>,
}
impl WeakLearner<Weighted<Multiclass>> for ClassCallbackLearner {
    type Hypothesis = ClassHypothesis;
    fn produce(&self, sample: &Sample<Multiclass>, dist: &[f64]) -> ClassHypothesis {
        self.round.set(self.round.get() + 1);
        let result = Python::attach(|py| {
            py.check_signals()?;
            let values: Vec<usize> = self
                .callback
                .call1(py, (dist.to_vec(), self.round.get()))?
                .extract(py)?;
            validate_classes(&values, sample.shape().0, sample.target().n_class())?;
            Ok::<_, PyErr>(values)
        });
        let values = match result {
            Ok(values) => values,
            Err(error) => {
                *self.error.borrow_mut() = Some(error);
                // As in `CallbackLearner`: unwind to the local catch boundary.
                resume_unwind(Box::new(()));
            }
        };
        let mut predictions = self.predictions.write().expect("prediction cache poisoned");
        predictions.push(values);
        ClassHypothesis {
            index: predictions.len() - 1,
            predictions: self.predictions.clone(),
        }
    }
}

/// The name of a multi-class booster's stop reason.
fn multiclass_stop(reason: Option<&str>) -> String {
    match reason {
        None => "max_iterations",
        Some(r) if r.contains("whole model") => "zero_error",
        Some(r) if r.contains("kept alone") => "first_round_weak",
        Some(_) => "no_advantage",
    }
    .to_string()
}

/// An ensemble of AdaBoost.M1 or SAMME over weak classifiers supplied by
/// Python.
#[pyclass]
struct PluralityModel {
    model: WeightedPlurality<ClassHypothesis>,
    predictions: Predictions,
    #[pyo3(get)]
    n_iterations: usize,
    #[pyo3(get)]
    stop_reason: String,
    #[pyo3(get)]
    weights: Vec<f64>,
}
#[pymethods]
impl PluralityModel {
    /// The votes of the classes on `n_rows` rows, row after row, given every
    /// weak hypothesis's predictions on them.
    fn votes(&mut self, predictions: Vec<Vec<usize>>, n_rows: usize) -> PyResult<Vec<f64>> {
        if n_rows == 0 || predictions.len() != self.n_iterations {
            return Err(PyValueError::new_err(
                "prediction matrix has incorrect dimensions",
            ));
        }
        let n_class = self.model.n_class;
        for values in &predictions {
            validate_classes(values, n_rows, n_class)?;
        }
        catch_unwind(AssertUnwindSafe(|| {
            *self.predictions.write().expect("prediction cache poisoned") = predictions;
            self.model.scores_all(&Features::dummy(n_rows), n_class)
        }))
        .map_err(panic_error)
    }
}

#[pyfunction]
fn train_multiclass(
    algorithm: &str,
    labels: Vec<usize>,
    n_class: usize,
    callback: Py<PyAny>,
    max_iterations: usize,
) -> PyResult<PluralityModel> {
    if max_iterations == 0 {
        return Err(PyValueError::new_err("max_iterations must be positive"));
    }
    let target = multiclass_target(labels, n_class)?;
    let sample = multiclass_sample(Features::dummy(target.labels().len()), &target)?;
    let learner = ClassCallbackLearner {
        callback,
        predictions: Arc::new(RwLock::new(Vec::new())),
        error: RefCell::new(None),
        round: Cell::new(0),
    };
    let result = catch_unwind(AssertUnwindSafe(|| match algorithm {
        "adaboost_m1" => {
            let mut b = AdaBoostM1::init(&sample).force_quit_at(max_iterations);
            Ok((b.run(&learner), multiclass_stop(b.stop_reason())))
        }
        "samme" => {
            let mut b = Samme::init(&sample).force_quit_at(max_iterations);
            Ok((b.run(&learner), multiclass_stop(b.stop_reason())))
        }
        _ => Err(PyValueError::new_err("unknown multi-class algorithm")),
    }));
    if let Some(error) = learner.error.into_inner() {
        return Err(error);
    }
    let (model, stop_reason) = result.map_err(panic_error)??;
    Ok(PluralityModel {
        weights: model.weights.clone(),
        model,
        predictions: learner.predictions,
        n_iterations: learner.round.get(),
        stop_reason,
    })
}

/// An ensemble of AdaBoost.M2 over native cost-sensitive trees.
#[pyclass]
struct ScoresModel {
    model: WeightedScores<MulticlassTreeClassifier>,
    n_features: usize,
    #[pyo3(get)]
    n_iterations: usize,
    #[pyo3(get)]
    stop_reason: String,
    #[pyo3(get)]
    weights: Vec<f64>,
}
#[pymethods]
impl ScoresModel {
    /// The scores of the classes for every row, row after row.
    fn votes(&self, x: Matrix) -> PyResult<Vec<f64>> {
        let features = x.features()?;
        if features.shape().1 != self.n_features {
            return Err(PyValueError::new_err("incorrect feature count"));
        }
        let n_class = self.model.n_class;
        catch_unwind(AssertUnwindSafe(|| {
            self.model.scores_all(&features, n_class)
        }))
        .map_err(panic_error)
    }
}

#[pyfunction]
fn train_adaboost_m2(
    py: Python<'_>,
    x: Matrix,
    labels: Vec<usize>,
    n_class: usize,
    max_depth: usize,
    exact_splits: bool,
    max_iterations: usize,
) -> PyResult<ScoresModel> {
    if max_iterations == 0 {
        return Err(PyValueError::new_err("max_iterations must be positive"));
    }
    positive_depth(max_depth)?;
    let target = multiclass_target(labels, n_class)?;
    let sample = multiclass_sample(x.features()?, &target)?;
    let (model, stop_reason, n_iterations) = py
        .detach(|| {
            catch_unwind(AssertUnwindSafe(|| {
                let builder = CostSensitiveTreeBuilder::new(&sample).max_depth(max_depth);
                let tree = if exact_splits {
                    builder.exact_splits()
                } else {
                    builder
                }
                .build();
                let mut b = AdaBoostM2::init(&sample).force_quit_at(max_iterations);
                b.preprocess();
                let mut rounds = 0;
                while rounds < max_iterations {
                    rounds += 1;
                    if b.boost(&tree, rounds).is_break() {
                        break;
                    }
                }
                let stop = multiclass_stop(b.stop_reason());
                (b.postprocess(), stop, rounds)
            }))
        })
        .map_err(panic_error)?;
    Ok(ScoresModel {
        weights: model.weights.clone(),
        model,
        n_features: sample.shape().1,
        n_iterations,
        stop_reason,
    })
}

/// An ensemble of AdaBoost.M2 over binary weak learners supplied by Python,
/// each of which scores one class.
#[pyclass]
struct PerClassModel {
    model: WeightedScores<OneClassScorer<Hypothesis>>,
    scores: Scores,
    /// For every vote, the number of the callback's call that made the
    /// hypothesis, from 0, and the class it scores.
    #[pyo3(get)]
    selected: Vec<(usize, usize)>,
    #[pyo3(get)]
    n_iterations: usize,
    #[pyo3(get)]
    stop_reason: String,
    #[pyo3(get)]
    weights: Vec<f64>,
}
#[pymethods]
impl PerClassModel {
    /// The scores of the classes on `n_rows` rows, row after row, given the
    /// confidences of the selected hypotheses on them.
    fn votes(&mut self, confidences: Vec<Vec<f64>>, n_rows: usize) -> PyResult<Vec<f64>> {
        if n_rows == 0 || confidences.len() != self.selected.len() {
            return Err(PyValueError::new_err(
                "confidence matrix has incorrect dimensions",
            ));
        }
        for values in &confidences {
            validate_scores(values, n_rows)?;
        }
        let n_class = self.model.n_class;
        catch_unwind(AssertUnwindSafe(|| {
            *self.scores.write().expect("confidence cache poisoned") = confidences;
            self.model.scores_all(&Features::dummy(n_rows), n_class)
        }))
        .map_err(panic_error)
    }
}

/// AdaBoost.M2 with `PerClass`: in every round `callback(weights, round,
/// labels)` is called once per class with labels `±1`.
#[pyfunction]
fn train_adaboost_m2_per_class(
    labels: Vec<usize>,
    n_class: usize,
    callback: Py<PyAny>,
    max_iterations: usize,
) -> PyResult<PerClassModel> {
    if max_iterations == 0 {
        return Err(PyValueError::new_err("max_iterations must be positive"));
    }
    let target = multiclass_target(labels, n_class)?;
    let sample = multiclass_sample(Features::dummy(target.labels().len()), &target)?;
    let learner = CallbackLearner {
        callback,
        scores: Arc::new(RwLock::new(Vec::new())),
        error: RefCell::new(None),
        round: Cell::new(0),
        bounded: true,
    };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let per_class = PerClass::new(&learner);
        let mut b = AdaBoostM2::init(&sample).force_quit_at(max_iterations);
        b.preprocess();
        for round in 1..=max_iterations {
            learner.round.set(round);
            if b.boost(&per_class, round).is_break() {
                break;
            }
        }
        let stop = multiclass_stop(b.stop_reason());
        (b.postprocess(), stop)
    }));
    if let Some(error) = learner.error.into_inner() {
        return Err(error);
    }
    let (mut model, stop_reason) = result.map_err(panic_error)?;
    let selected = model
        .hypotheses
        .iter()
        .map(|h| (h.hypothesis.index, h.class))
        .collect();
    // The other hypotheses are not needed for predictions.
    for (index, h) in model.hypotheses.iter_mut().enumerate() {
        h.hypothesis.index = index;
    }
    Ok(PerClassModel {
        weights: model.weights.clone(),
        model,
        scores: learner.scores,
        selected,
        n_iterations: learner.round.get(),
        stop_reason,
    })
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(train, m)?)?;
    m.add_function(wrap_pyfunction!(train_regression, m)?)?;
    m.add_function(wrap_pyfunction!(fit_multiclass_naive_bayes, m)?)?;
    m.add_function(wrap_pyfunction!(train_adaboost_m2_per_class, m)?)?;
    m.add_function(wrap_pyfunction!(train_multiclass, m)?)?;
    m.add_function(wrap_pyfunction!(train_adaboost_m2, m)?)?;
    m.add_function(wrap_pyfunction!(fit_multiclass_tree, m)?)?;
    m.add_function(wrap_pyfunction!(fit_tree, m)?)?;
    m.add_function(wrap_pyfunction!(fit_bounded_linear, m)?)?;
    m.add_function(wrap_pyfunction!(fit_logistic_regression, m)?)?;
    m.add_function(wrap_pyfunction!(fit_naive_bayes, m)?)?;
    m.add_function(wrap_pyfunction!(fit_two_layer_network, m)?)?;
    m.add_function(wrap_pyfunction!(fit_rbf, m)?)?;
    m.add_function(wrap_pyfunction!(select_finite_class, m)?)?;
    m.add_function(wrap_pyfunction!(fit_regression_tree, m)?)?;
    m.add_function(wrap_pyfunction!(majority_of_five_parts, m)?)?;
    m.add_function(wrap_pyfunction!(larsen_ritzert_subsamples, m)?)?;
    m.add_function(wrap_pyfunction!(boosted_learner_rows, m)?)?;
    m.add_class::<Model>()?;
    m.add_class::<NativeClassifier>()?;
    m.add_class::<NativeRegressor>()?;
    m.add_class::<RegressionModel>()?;
    Ok(())
}
