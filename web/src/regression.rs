//! The Regression tab: JavaScript supplies 1-D points `(x_i, y_i)`, Rust
//! trains a regression booster with regression trees and returns the
//! predicted curve on a grid over `x ∈ [-1, 1]`, with a timeline of
//! snapshots for the round slider and the mean squared error by round.
use crate::{CURVE_CAP, FRAME_CAP, Params, Thinned};
use miniboosts::{
    AdditiveModel, Features, R2Loss, Real, RegressionLoss, RegressionTree, RegressionTreeBuilder,
    RegressionTreeRegressor, Regressor, Sample, Weighted, WeightedMedian, core::CurrentHypothesis,
    prelude::*,
};
use std::{
    cell::{Cell, RefCell},
    ops::ControlFlow,
};
use wasm_bindgen::prelude::*;

/// Result of one regression run.
#[wasm_bindgen]
pub struct RegressionFit {
    curve: Vec<f64>,
    rounds: usize,
    stop_reason: String,
    note: String,
    train_mse: f64,
    test_mse: f64,
    timeline: Timeline,
}

#[wasm_bindgen]
impl RegressionFit {
    /// The final model's prediction at `x_k = -1 + 2k / (resolution - 1)`.
    #[wasm_bindgen(getter)]
    pub fn curve(&self) -> Vec<f64> {
        self.curve.clone()
    }
    /// Number of weak hypotheses produced.
    #[wasm_bindgen(getter)]
    pub fn rounds(&self) -> usize {
        self.rounds
    }
    /// `"algorithm_stop"` or `"max_iterations"`.
    #[wasm_bindgen(getter, js_name = stopReason)]
    pub fn stop_reason(&self) -> String {
        self.stop_reason.clone()
    }
    /// Why the algorithm stopped, if it stopped by itself.
    #[wasm_bindgen(getter)]
    pub fn note(&self) -> String {
        self.note.clone()
    }
    /// Mean squared error of the final model on the training points.
    #[wasm_bindgen(getter, js_name = trainMse)]
    pub fn train_mse(&self) -> f64 {
        self.train_mse
    }
    /// Mean squared error on the test points, or NaN without test points.
    #[wasm_bindgen(getter, js_name = testMse)]
    pub fn test_mse(&self) -> f64 {
        self.test_mse
    }
    /// Rounds whose errors are in `curveTrainMse` and `curveTestMse`.
    #[wasm_bindgen(getter, js_name = curveRounds)]
    pub fn curve_rounds(&self) -> Vec<u32> {
        self.timeline
            .curve
            .items
            .iter()
            .map(|(t, _)| *t as u32)
            .collect()
    }
    /// Training MSE of the snapshot after each round in `curveRounds`.
    #[wasm_bindgen(getter, js_name = curveTrainMse)]
    pub fn curve_train_mse(&self) -> Vec<f64> {
        self.timeline.curve.items.iter().map(|(_, e)| e.0).collect()
    }
    /// Test MSE of the snapshot after each round in `curveRounds` (NaN
    /// without test points).
    #[wasm_bindgen(getter, js_name = curveTestMse)]
    pub fn curve_test_mse(&self) -> Vec<f64> {
        self.timeline.curve.items.iter().map(|(_, e)| e.1).collect()
    }
    /// Rounds kept as timeline frames.
    #[wasm_bindgen(getter, js_name = frameRounds)]
    pub fn frame_rounds(&self) -> Vec<u32> {
        self.timeline
            .frames
            .items
            .iter()
            .map(|(t, _)| *t as u32)
            .collect()
    }
    /// For each frame, the snapshot's curve on the grid of `curve`.
    #[wasm_bindgen(getter, js_name = frameCurves)]
    pub fn frame_curves(&self) -> Vec<f32> {
        self.flat(|f| &f.curve)
    }
    /// For each frame, the snapshot's predictions on the training points.
    #[wasm_bindgen(getter, js_name = framePredictions)]
    pub fn frame_predictions(&self) -> Vec<f64> {
        self.flat(|f| &f.predictions)
    }
    /// For each frame, the example weights of that round: AdaBoost.R2's
    /// distribution `p` before the round, or the weights gradient boosting
    /// passed to the weak learner (uniform on the drawn rows).
    #[wasm_bindgen(getter, js_name = frameDists)]
    pub fn frame_dists(&self) -> Vec<f64> {
        self.flat(|f| &f.dist)
    }
}

impl RegressionFit {
    fn flat<T: Copy>(&self, f: impl Fn(&Frame) -> &Vec<T>) -> Vec<T> {
        self.timeline
            .frames
            .items
            .iter()
            .flat_map(|(_, frame)| f(frame).iter().copied())
            .collect()
    }
}

struct Frame {
    curve: Vec<f32>,
    predictions: Vec<f64>,
    dist: Vec<f64>,
}

struct Timeline {
    /// Training and test MSE.
    curve: Thinned<(f64, f64)>,
    frames: Thinned<Frame>,
}

/// Trains `algorithm` (`"adaboost_r2"` or `"gradient_boosting_regression"`)
/// with regression trees on the points `(xs[i], ys[i])` and evaluates it on
/// `resolution` grid points over `[-1, 1]` and on the held-out test points
/// `(test_xs[i], test_ys[i])`, which are not used for training.
///
/// `booster` holds `maxIterations`, `seed`, and for AdaBoost.R2 `r2Loss`
/// (`"linear"`, `"square"`, `"exponential"`), for gradient boosting
/// `regressionLoss` (`"squared"`, `"absolute"`, `"huber"`), `huberAlpha`,
/// `shrinkage`, and `subsample`. `weak` holds `maxDepth`.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn train_regression(
    algorithm: &str,
    xs: &[f64],
    ys: &[f64],
    test_xs: &[f64],
    test_ys: &[f64],
    booster: &JsValue,
    weak: &JsValue,
    resolution: usize,
) -> Result<RegressionFit, JsError> {
    let p = Params(booster);
    let limit = p.count("maxIterations", 1)?;
    let seed = p.count("seed", 0)? as u64;
    let depth = Params(weak).count("maxDepth", 1)?;
    let data = Data::new(xs, ys, test_xs, test_ys, resolution)?;
    let tree = RegressionTreeBuilder::new(&data.sample)
        .max_depth(depth)
        .build();
    match algorithm {
        "adaboost_r2" => {
            let loss = match p.text("r2Loss")?.as_str() {
                "linear" => R2Loss::Linear,
                "square" => R2Loss::Square,
                "exponential" => R2Loss::Exponential,
                _ => return Err(JsError::new("unknown AdaBoost.R2 loss")),
            };
            let booster = AdaBoostR2::init(&data.sample)
                .loss(loss)
                .force_quit_at(limit)
                .seed(seed);
            // Show the distribution p the round starts from; the weak
            // learner sees a bootstrap draw from it.
            run(
                booster,
                &data,
                &tree,
                limit,
                |b| Some(b.distribution().to_vec()),
                |b| b.stop_reason().map(str::to_owned),
            )
        }
        "gradient_boosting_regression" => {
            let loss = match p.text("regressionLoss")?.as_str() {
                "squared" => RegressionLoss::Squared,
                "absolute" => RegressionLoss::Absolute,
                "huber" => {
                    let alpha = p.num("huberAlpha");
                    if !(0.0 < alpha && alpha <= 1.0) {
                        return Err(JsError::new("the Huber quantile α must lie in (0, 1]"));
                    }
                    RegressionLoss::Huber { alpha }
                }
                _ => return Err(JsError::new("unknown regression loss")),
            };
            let shrinkage = p.num("shrinkage");
            if !(0.0 < shrinkage && shrinkage <= 1.0) {
                return Err(JsError::new("the shrinkage ν must lie in (0, 1]"));
            }
            let fraction = p.num("subsample");
            if !(0.0 < fraction && fraction <= 1.0) {
                return Err(JsError::new("the subsample fraction must lie in (0, 1]"));
            }
            let booster = GradientBoostingRegression::init(&data.sample)
                .loss(loss)
                .shrinkage(shrinkage)
                .subsample(fraction)
                .seed(seed)
                .force_quit_at(limit);
            run(
                booster,
                &data,
                &tree,
                limit,
                |_| None,
                |b| b.numerical_stop_reason().map(str::to_owned),
            )
        }
        _ => Err(JsError::new("unknown regression algorithm")),
    }
}

/// The training sample and the points snapshots are evaluated on: the
/// training rows, then the test rows, then the grid.
struct Data {
    sample: Sample<Real>,
    points: Features,
    targets: Vec<f64>,
    n_train: usize,
    n_test: usize,
}

impl Data {
    fn new(
        xs: &[f64],
        ys: &[f64],
        test_xs: &[f64],
        test_ys: &[f64],
        resolution: usize,
    ) -> Result<Self, JsError> {
        if xs.len() != ys.len() || test_xs.len() != test_ys.len() {
            return Err(JsError::new("coordinate arrays differ in length"));
        }
        if xs.len() < 2 {
            return Err(JsError::new("place at least two training points"));
        }
        if !(2..=2000).contains(&resolution) {
            return Err(JsError::new("resolution must lie in [2, 2000]"));
        }
        let row = |&x: &f64| vec![x];
        let rows = xs.iter().map(row).collect::<Vec<_>>();
        let sample = Sample::<Real>::from_dense(&rows, ys).map_err(|e| JsError::new(&e))?;
        let step = 2.0 / (resolution - 1) as f64;
        let grid = (0..resolution).map(|k| vec![-1.0 + step * k as f64]);
        let all = rows
            .into_iter()
            .chain(test_xs.iter().map(row))
            .chain(grid)
            .collect::<Vec<_>>();
        let points = Features::from_dense(&all).map_err(|e| JsError::new(&e))?;
        Ok(Self {
            sample,
            points,
            targets: [ys, test_ys].concat(),
            n_train: xs.len(),
            n_test: test_xs.len(),
        })
    }

    /// Training MSE, test MSE (NaN without test points), and the values on
    /// the grid, of `values` on the evaluation points.
    fn split<'v>(&self, values: &'v [f64]) -> (f64, f64, &'v [f64]) {
        let (n, m) = (self.n_train, self.n_test);
        let mse = |range: std::ops::Range<usize>| {
            let len = range.len() as f64;
            range
                .map(|i| (values[i] - self.targets[i]).powi(2))
                .sum::<f64>()
                / len
        };
        (mse(0..n), mse(n..n + m), &values[n + m..])
    }
}

/// Records the weak-learner calls: the weights of the latest call and every
/// hypothesis with its predictions on the evaluation points.
struct Recorder<'a> {
    inner: &'a RegressionTree,
    points: &'a Features,
    calls: Cell<usize>,
    dist: RefCell<Vec<f64>>,
    hypotheses: RefCell<Vec<RegressionTreeRegressor>>,
    predictions: RefCell<Vec<Vec<f64>>>,
}

impl WeakLearner<Weighted<Real>> for Recorder<'_> {
    type Hypothesis = RegressionTreeRegressor;
    fn produce(&self, sample: &Sample<Real>, dist: &[f64]) -> RegressionTreeRegressor {
        self.calls.set(self.calls.get() + 1);
        dist.clone_into(&mut self.dist.borrow_mut());
        let h = self.inner.produce(sample, dist);
        self.predictions
            .borrow_mut()
            .push(Regressor::predict_all(&h, self.points));
        self.hypotheses.borrow_mut().push(h.clone());
        h
    }
}

/// A weak hypothesis replaced by its cached predictions on the evaluation
/// points, so that snapshots are composed without evaluating trees again.
struct Cached<'c>(&'c [f64]);

impl Regressor for Cached<'_> {
    fn predict(&self, _: &Features, row: usize) -> f64 {
        self.0[row]
    }
}

/// Evaluates a model on the evaluation points. When its hypotheses are the
/// first ones the weak learner produced, in order, the model is rebuilt on
/// their cached predictions and evaluated by its own `predict_all`, so the
/// values are those of the model itself; otherwise (AdaBoost.R2 replaces its
/// model after a perfect fit) the trees are evaluated.
trait Snapshot {
    fn values(&self, recorder: &Recorder<'_>) -> Vec<f64>;
}

fn cached_prefix<'c>(
    hypotheses: &[RegressionTreeRegressor],
    recorder: &Recorder<'_>,
    predictions: &'c [Vec<f64>],
) -> Option<Vec<Cached<'c>>> {
    let produced = recorder.hypotheses.borrow();
    let prefix = hypotheses.len() <= produced.len()
        && hypotheses.iter().zip(produced.iter()).all(|(a, b)| a == b);
    prefix.then(|| {
        predictions[..hypotheses.len()]
            .iter()
            .map(|p| Cached(p))
            .collect()
    })
}

impl Snapshot for AdditiveModel<RegressionTreeRegressor> {
    fn values(&self, recorder: &Recorder<'_>) -> Vec<f64> {
        let predictions = recorder.predictions.borrow();
        match cached_prefix(&self.hypotheses, recorder, &predictions) {
            Some(hypotheses) => Regressor::predict_all(
                &AdditiveModel {
                    intercept: self.intercept,
                    coefficients: self.coefficients.clone(),
                    hypotheses,
                    link: self.link,
                },
                recorder.points,
            ),
            None => Regressor::predict_all(self, recorder.points),
        }
    }
}

impl Snapshot for WeightedMedian<RegressionTreeRegressor> {
    fn values(&self, recorder: &Recorder<'_>) -> Vec<f64> {
        let predictions = recorder.predictions.borrow();
        match cached_prefix(&self.hypotheses, recorder, &predictions) {
            Some(hypotheses) => Regressor::predict_all(
                &WeightedMedian {
                    weights: self.weights.clone(),
                    hypotheses,
                },
                recorder.points,
            ),
            None => Regressor::predict_all(self, recorder.points),
        }
    }
}

/// Runs at most `limit` rounds of `booster` and records the timeline after
/// every round that produced a hypothesis (thinned as in the Binary tab).
/// `weights` gives the example weights a round starts from, or `None` to
/// show those passed to the weak learner; `reason` the booster's own stop
/// reason.
fn run<B>(
    mut booster: B,
    data: &Data,
    tree: &RegressionTree,
    limit: usize,
    weights: impl Fn(&B) -> Option<Vec<f64>>,
    reason: impl Fn(&B) -> Option<String>,
) -> Result<RegressionFit, JsError>
where
    B: Booster<RegressionTreeRegressor, Problem = Weighted<Real>> + CurrentHypothesis,
    <B as Booster<RegressionTreeRegressor>>::Output: Snapshot,
    <B as CurrentHypothesis>::Output: Snapshot,
{
    let recorder = Recorder {
        inner: tree,
        points: &data.points,
        calls: Cell::new(0),
        dist: RefCell::new(Vec::new()),
        hypotheses: RefCell::new(Vec::new()),
        predictions: RefCell::new(Vec::new()),
    };
    let mut timeline = Timeline {
        curve: Thinned::new(CURVE_CAP),
        frames: Thinned::new(FRAME_CAP),
    };
    let frame = |values: &[f64], dist: Vec<f64>| Frame {
        curve: data.split(values).2.iter().map(|&v| v as f32).collect(),
        predictions: values[..data.n_train].to_vec(),
        dist,
    };
    booster.preprocess();
    let mut stop = "max_iterations";
    let mut dist = Vec::new();
    for round in 1..=limit {
        let before = weights(&booster);
        let calls = recorder.calls.get();
        let flow = booster.boost(&recorder, round);
        let t = recorder.calls.get();
        if t > calls {
            dist = before.unwrap_or_else(|| recorder.dist.borrow().clone());
            let (curve, want_frame) = (timeline.curve.wants(t), timeline.frames.wants(t));
            if curve || want_frame {
                let values = finite(booster.current_hypothesis().values(&recorder))?;
                if want_frame {
                    timeline.frames.push(t, frame(&values, dist.clone()));
                }
                if curve {
                    let (train, test, _) = data.split(&values);
                    timeline.curve.push(t, (train, test));
                }
            }
        }
        if let ControlFlow::Break(_) = flow {
            stop = "algorithm_stop";
            break;
        }
    }
    let rounds = recorder.calls.get();
    let note = reason(&booster).unwrap_or_default();
    let model = booster.postprocess();
    let values = finite(model.values(&recorder))?;
    let (train_mse, test_mse, curve) = data.split(&values);
    // The last round shows the final model.
    if rounds > 0 {
        timeline.curve.items.retain(|(t, _)| *t != rounds);
        timeline.curve.items.push((rounds, (train_mse, test_mse)));
        timeline.frames.items.retain(|(t, _)| *t != rounds);
        timeline.frames.items.push((rounds, frame(&values, dist)));
    }
    Ok(RegressionFit {
        curve: curve.to_vec(),
        rounds,
        stop_reason: stop.into(),
        note,
        train_mse,
        test_mse,
        timeline,
    })
}

fn finite(values: Vec<f64>) -> Result<Vec<f64>, JsError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(values)
    } else {
        Err(JsError::new("the model produced a non-finite prediction"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok<T>(result: Result<T, JsError>) -> T {
        result.unwrap_or_else(|_| panic!("unexpected JsError"))
    }

    /// 30 training points of a noisy sine, 10 test points, a 21-point grid.
    fn data() -> Data {
        let x = |i: usize, n: usize| -0.95 + 1.9 * i as f64 / (n - 1) as f64;
        let f = |x: f64, i: usize| (3.0 * x).sin() * 0.8 + 0.05 * ((i * 7 % 5) as f64 - 2.0);
        let xs = (0..30).map(|i| x(i, 30)).collect::<Vec<_>>();
        let ys = xs
            .iter()
            .enumerate()
            .map(|(i, &x)| f(x, i))
            .collect::<Vec<_>>();
        let txs = (0..10).map(|i| x(i, 10) + 0.01).collect::<Vec<_>>();
        let tys = txs
            .iter()
            .enumerate()
            .map(|(i, &x)| f(x, i))
            .collect::<Vec<_>>();
        ok(Data::new(&xs, &ys, &txs, &tys, 21))
    }

    fn tree(data: &Data, depth: usize) -> RegressionTree {
        RegressionTreeBuilder::new(&data.sample)
            .max_depth(depth)
            .build()
    }

    fn gbm(
        data: &Data,
        loss: RegressionLoss,
        subsample: f64,
    ) -> GradientBoostingRegression<'_, RegressionTreeRegressor> {
        GradientBoostingRegression::init(&data.sample)
            .loss(loss)
            .shrinkage(0.3)
            .subsample(subsample)
            .seed(5)
            .force_quit_at(40)
    }

    fn r2(data: &Data) -> AdaBoostR2<'_, RegressionTreeRegressor> {
        AdaBoostR2::init(&data.sample).force_quit_at(40).seed(5)
    }

    fn fit_gbm(data: &Data, loss: RegressionLoss, subsample: f64) -> RegressionFit {
        let t = tree(data, 2);
        ok(run(
            gbm(data, loss, subsample),
            data,
            &t,
            40,
            |_| None,
            |b| b.numerical_stop_reason().map(str::to_owned),
        ))
    }

    fn fit_r2(data: &Data) -> RegressionFit {
        let t = tree(data, 2);
        ok(run(
            r2(data),
            data,
            &t,
            40,
            |b| Some(b.distribution().to_vec()),
            |b| b.stop_reason().map(str::to_owned),
        ))
    }

    fn grid(data: &Data) -> Features {
        let rows = (0..21)
            .map(|k| vec![-1.0 + 0.1 * k as f64])
            .collect::<Vec<_>>();
        assert_eq!(data.points.shape().0, 30 + 10 + 21);
        Features::from_dense(&rows).unwrap()
    }

    // The curve composed from cached predictions equals the model's own
    // prediction bit for bit (the run is seeded, so training again gives
    // the same model).
    #[test]
    fn final_curves_equal_the_models_predictions() {
        let d = data();
        let g = grid(&d);
        for loss in [
            RegressionLoss::Squared,
            RegressionLoss::Absolute,
            RegressionLoss::Huber { alpha: 0.9 },
        ] {
            for fraction in [1.0, 0.5] {
                let fit = fit_gbm(&d, loss, fraction);
                let model = gbm(&d, loss, fraction).run(&tree(&d, 2));
                assert_eq!(
                    fit.curve,
                    Regressor::predict_all(&model, &g),
                    "{loss:?} {fraction}"
                );
            }
        }
        let fit = fit_r2(&d);
        let model = r2(&d).run(&tree(&d, 2));
        assert_eq!(fit.curve, Regressor::predict_all(&model, &g));
        // A round whose average loss reaches 1/2 calls the weak learner but
        // adds nothing; `rounds` counts the calls.
        assert!(fit.rounds == model.hypotheses.len() || fit.note.contains("1/2"));
    }

    #[test]
    fn last_frame_is_the_final_model() {
        let d = data();
        for fit in [fit_gbm(&d, RegressionLoss::Squared, 1.0), fit_r2(&d)] {
            let rounds = fit.frame_rounds();
            assert_eq!(*rounds.last().unwrap() as usize, fit.rounds);
            assert!(rounds.len() <= FRAME_CAP && rounds.windows(2).all(|w| w[0] < w[1]));
            let last = &fit.frame_curves()[(rounds.len() - 1) * 21..];
            let expected = fit.curve.iter().map(|&v| v as f32).collect::<Vec<_>>();
            assert_eq!(last, expected);
            assert_eq!(*fit.curve_train_mse().last().unwrap(), fit.train_mse);
            assert_eq!(fit.frame_predictions().len(), rounds.len() * 30);
            assert_eq!(fit.frame_dists().len(), rounds.len() * 30);
        }
    }

    // With ν < 1 every squared-loss step decreases the training MSE (the
    // line search minimizes it along h, and νρ lies between 0 and ρ).
    #[test]
    fn squared_loss_training_error_decreases() {
        let d = data();
        let fit = fit_gbm(&d, RegressionLoss::Squared, 1.0);
        let mse = fit.curve_train_mse();
        assert_eq!(fit.rounds, 40);
        assert!(mse.windows(2).all(|w| w[1] <= w[0] + 1e-15), "{mse:?}");
        assert!(mse[39] < 0.1 * mse[0]);
        assert!(fit.test_mse.is_finite());
    }

    #[test]
    fn mse_is_computed_on_the_right_points() {
        let d = data();
        let values = (0..61).map(|i| i as f64).collect::<Vec<_>>();
        let (train, test, grid) = d.split(&values);
        let mean = |r: std::ops::Range<usize>| {
            r.clone()
                .map(|i| (values[i] - d.targets[i]).powi(2))
                .sum::<f64>()
                / r.len() as f64
        };
        assert_eq!(train, mean(0..30));
        assert_eq!(test, mean(30..40));
        assert_eq!(grid, &values[40..]);
    }

    #[test]
    fn weights_are_r2s_distribution_and_gbms_subsample() {
        let d = data();
        let fit = fit_r2(&d);
        let dists = fit.frame_dists();
        // Round 1 starts from the uniform distribution.
        assert!(dists[..30].iter().all(|&p| (p - 1.0 / 30.0).abs() < 1e-15));
        for row in dists.chunks(30) {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        let fit = fit_gbm(&d, RegressionLoss::Squared, 0.5);
        for row in fit.frame_dists().chunks(30) {
            assert_eq!(row.iter().filter(|&&w| w > 0.0).count(), 15);
        }
    }

    // A perfect fit: AdaBoost.R2 keeps that hypothesis alone and stops;
    // gradient boosting stops when the residuals vanish.
    #[test]
    fn constant_targets_stop_with_a_note() {
        let xs = [-0.5, 0.0, 0.5];
        let ys = [0.25; 3];
        let d = ok(Data::new(&xs, &ys, &[], &[], 5));
        let fit = fit_r2(&d);
        assert_eq!(
            (fit.rounds, fit.stop_reason.as_str()),
            (1, "algorithm_stop")
        );
        assert!(fit.note.contains("zero loss"), "{}", fit.note);
        assert_eq!(fit.curve, vec![0.25; 5]);
        assert!(fit.test_mse.is_nan());
        let fit = fit_gbm(&d, RegressionLoss::Squared, 1.0);
        assert_eq!(
            (fit.rounds, fit.stop_reason.as_str()),
            (1, "algorithm_stop")
        );
        assert!(fit.note.contains("zero"), "{}", fit.note);
        assert_eq!(fit.curve, vec![0.25; 5]);
    }
}
