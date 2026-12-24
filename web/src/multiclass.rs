//! The Multi-class tab: JavaScript supplies 2-D points with class indices,
//! Rust trains a multi-class booster with the tree of its problem and returns
//! the scores of every class on a square grid, with a timeline of snapshots
//! for the round slider and the errors by round.
use crate::{CURVE_CAP, FRAME_CAP, FRAME_RESOLUTION, Params, Thinned, grid_rows};
use miniboosts::{
    AdaBoostM1, AdaBoostM2, CostMatrix, CostSensitive, CostSensitiveTreeBuilder, Features,
    LabelScorer, Multiclass, MulticlassClassifier, MulticlassTreeBuilder, MulticlassTreeClassifier,
    Problem, Samme, Sample, SplitBy, WeakLearner, Weighted, WeightedPlurality, WeightedScores,
    core::{Booster, CurrentHypothesis},
};
use std::{cell::RefCell, ops::ControlFlow};
use wasm_bindgen::prelude::*;

/// Result of one multi-class run.
#[wasm_bindgen]
pub struct MulticlassFit {
    scores: Vec<f32>,
    rounds: usize,
    stop_reason: String,
    note: String,
    threshold: f64,
    curve: Thinned<CurvePoint>,
    frames: Thinned<Frame>,
}

#[wasm_bindgen]
impl MulticlassFit {
    /// The final model's normalized votes on the `resolution × resolution`
    /// grid (rows from `y = 1` down, columns from `x = -1`): the score of
    /// class `l` at grid point `i` is at `i K + l`.
    #[wasm_bindgen(getter)]
    pub fn scores(&self) -> Vec<f32> {
        self.scores.clone()
    }
    /// Number of rounds that called the weak learner, including a last one
    /// whose hypothesis was not added.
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
    /// The weak error at which a hypothesis gets no vote: `1/2`, or
    /// `1 - 1/K` for SAMME.
    #[wasm_bindgen(getter)]
    pub fn threshold(&self) -> f64 {
        self.threshold
    }
    /// Rounds of the entries of `curveTrainError`, `curveTestError`, and
    /// `curveWeakError`.
    #[wasm_bindgen(getter, js_name = curveRounds)]
    pub fn curve_rounds(&self) -> Vec<u32> {
        self.curve.items.iter().map(|(t, _)| *t as u32).collect()
    }
    /// 0-1 error of each snapshot on the training points.
    #[wasm_bindgen(getter, js_name = curveTrainError)]
    pub fn curve_train_error(&self) -> Vec<f64> {
        self.curve.items.iter().map(|(_, c)| c.train).collect()
    }
    /// 0-1 error of each snapshot on the test points (NaN without them).
    #[wasm_bindgen(getter, js_name = curveTestError)]
    pub fn curve_test_error(&self) -> Vec<f64> {
        self.curve.items.iter().map(|(_, c)| c.test).collect()
    }
    /// The round's weighted error `ε_t` (AdaBoost.M1, SAMME) or pseudo-loss
    /// (AdaBoost.M2) under the distribution the round started from.
    #[wasm_bindgen(getter, js_name = curveWeakError)]
    pub fn curve_weak_error(&self) -> Vec<f64> {
        self.curve.items.iter().map(|(_, c)| c.weak).collect()
    }
    /// Rounds kept as timeline frames.
    #[wasm_bindgen(getter, js_name = frameRounds)]
    pub fn frame_rounds(&self) -> Vec<u32> {
        self.frames.items.iter().map(|(t, _)| *t as u32).collect()
    }
    /// For each frame, the snapshot's scores on the `frameResolution` grid,
    /// laid out as `scores`.
    #[wasm_bindgen(getter, js_name = frameScores)]
    pub fn frame_scores(&self) -> Vec<f32> {
        let frames = self.frames.items.iter();
        frames.flat_map(|(_, f)| f.scores.clone()).collect()
    }
    /// For each frame, the weight of every training point at the start of
    /// the round; for AdaBoost.M2 the sum over its wrong labels.
    #[wasm_bindgen(getter, js_name = frameDists)]
    pub fn frame_dists(&self) -> Vec<f64> {
        let frames = self.frames.items.iter();
        frames.flat_map(|(_, f)| f.dist.clone()).collect()
    }
    /// Side length of the grids in `frameScores`.
    #[wasm_bindgen(getter, js_name = frameResolution)]
    pub fn frame_resolution(&self) -> usize {
        FRAME_RESOLUTION
    }
}

#[derive(Clone, Copy)]
struct CurvePoint {
    train: f64,
    test: f64,
    weak: f64,
}

struct Frame {
    scores: Vec<f32>,
    dist: Vec<f64>,
}

/// Trains `algorithm` (`"samme"`, `"adaboost_m1"`, or `"adaboost_m2"`) on the
/// points `(xs[i], ys[i])` with the classes `labels[i]`, which must cover
/// `0..K`. The test points are not used for training; a test label `≥ K` is
/// a class without training points, which the model always gets wrong.
///
/// `booster` holds `maxIterations`; `weak` holds `maxDepth`, `exactSplits`,
/// and, except for AdaBoost.M2, `splitBy`. AdaBoost.M2 uses the
/// cost-sensitive tree, the others the multi-class tree.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn train_multiclass(
    algorithm: &str,
    xs: &[f64],
    ys: &[f64],
    labels: &[u32],
    test_xs: &[f64],
    test_ys: &[f64],
    test_labels: &[u32],
    booster: &JsValue,
    weak: &JsValue,
    resolution: usize,
) -> Result<MulticlassFit, JsError> {
    let limit = Params(booster).count("maxIterations", 1)?;
    let w = Params(weak);
    let tree = TreeSpec {
        depth: w.count("maxDepth", 1)?,
        exact: w.flag("exactSplits"),
        split: if algorithm == "adaboost_m2" {
            SplitBy::Entropy // unused: its tree splits by cost
        } else {
            match w.text("splitBy")?.as_str() {
                "entropy" => SplitBy::Entropy,
                "gini" => SplitBy::Gini,
                "twoing" => SplitBy::Twoing,
                "edge" => SplitBy::Edge,
                _ => return Err(JsError::new("unknown split criterion")),
            }
        },
    };
    let data = Data::new((xs, ys, labels), (test_xs, test_ys, test_labels)).map_err(js_error)?;
    train(algorithm, &data, &tree, limit, resolution).map_err(js_error)
}

fn js_error(message: String) -> JsError {
    JsError::new(&message)
}

/// The parameters of the tree learner.
struct TreeSpec {
    depth: usize,
    exact: bool,
    split: SplitBy,
}

fn train(
    algorithm: &str,
    data: &Data,
    spec: &TreeSpec,
    limit: usize,
    resolution: usize,
) -> Result<MulticlassFit, String> {
    if !(2..=400).contains(&resolution) {
        return Err("resolution must lie in [2, 400]".into());
    }
    let sample = &data.sample;
    let multiclass_tree = || {
        let tree = MulticlassTreeBuilder::new(sample)
            .max_depth(spec.depth)
            .split_by(spec.split);
        if spec.exact {
            tree.exact_splits()
        } else {
            tree
        }
        .build()
    };
    match algorithm {
        "adaboost_m1" => run(
            AdaBoostM1::init(sample).force_quit_at(limit),
            data,
            &multiclass_tree(),
            (limit, resolution, 0.5),
            |b| b.distribution().to_vec(),
            |b| b.stop_reason().map(str::to_owned),
        ),
        "samme" => run(
            Samme::init(sample).force_quit_at(limit),
            data,
            &multiclass_tree(),
            (limit, resolution, 1.0 - 1.0 / data.n_class() as f64),
            |b| b.distribution().to_vec(),
            |b| b.stop_reason().map(str::to_owned),
        ),
        "adaboost_m2" => {
            let tree = CostSensitiveTreeBuilder::new(sample).max_depth(spec.depth);
            let tree = if spec.exact {
                tree.exact_splits()
            } else {
                tree
            }
            .build();
            run(
                AdaBoostM2::init(sample).force_quit_at(limit),
                data,
                &tree,
                (limit, resolution, 0.5),
                |b| b.distribution().to_vec(),
                |b| b.stop_reason().map(str::to_owned),
            )
        }
        _ => Err("unknown multi-class algorithm".into()),
    }
}

/// Coordinates and class indices of a set of points.
type Points<'a> = (&'a [f64], &'a [f64], &'a [u32]);

/// The training sample and the points snapshots are evaluated on: the
/// training rows, then the test rows, then the grid of the frames.
struct Data {
    sample: Sample<Multiclass>,
    points: Features,
    test_labels: Vec<usize>,
}

impl Data {
    fn new(train: Points<'_>, test: Points<'_>) -> Result<Self, String> {
        let rows = |(xs, ys, labels): Points<'_>| {
            if xs.len() != ys.len() || xs.len() != labels.len() {
                return Err("coordinate and label arrays differ in length".to_owned());
            }
            Ok(xs
                .iter()
                .zip(ys)
                .map(|(&x, &y)| vec![x, y])
                .collect::<Vec<_>>())
        };
        let (mut all, test_rows) = (rows(train)?, rows(test)?);
        let labels = train.2;
        let n_class = labels.iter().max().map_or(0, |&l| l as usize + 1);
        if n_class < 2 || (0..n_class as u32).any(|l| !labels.contains(&l)) {
            return Err("place training points of at least two classes".into());
        }
        let targets = labels.iter().map(|&l| f64::from(l)).collect::<Vec<_>>();
        let sample = Sample::<Multiclass>::from_dense(&all, &targets)?;
        all.extend(test_rows);
        all.extend(grid_rows(FRAME_RESOLUTION));
        Ok(Self {
            sample,
            points: Features::from_dense(&all)?,
            test_labels: test.2.iter().map(|&l| l as usize).collect(),
        })
    }

    fn n_class(&self) -> usize {
        self.sample.target().n_class()
    }

    /// Training and test error (NaN without test points) of the scores of
    /// the evaluation points.
    fn errors(&self, scores: &[f64]) -> (f64, f64) {
        let error = |scores: &[f64], labels: &[usize]| {
            let rows = scores.chunks(self.n_class()).zip(labels);
            rows.filter(|&(row, &y)| argmax(row) != y).count() as f64 / labels.len() as f64
        };
        let labels = self.sample.target().labels();
        let (train, rest) = scores.split_at(labels.len() * self.n_class());
        (error(train, labels), error(rest, &self.test_labels))
    }

    /// The part of `scores` on the frame grid.
    fn grid(&self, scores: &[f64]) -> Vec<f32> {
        let before = self.sample.shape().0 + self.test_labels.len();
        to_f32(&scores[before * self.n_class()..])
    }
}

/// The class with the largest score, the smallest index on ties, as in the
/// library's combined hypotheses.
fn argmax(scores: &[f64]) -> usize {
    (1..scores.len()).fold(0, |best, l| if scores[l] > scores[best] { l } else { best })
}

fn to_f32(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&v| v as f32).collect()
}

/// A combined hypothesis of trees: its votes, and its scores on any points.
trait Combined: LabelScorer {
    fn parts(&self) -> (&[f64], &[MulticlassTreeClassifier]);
}

impl Combined for WeightedPlurality<MulticlassTreeClassifier> {
    fn parts(&self) -> (&[f64], &[MulticlassTreeClassifier]) {
        (&self.weights, &self.hypotheses)
    }
}

impl Combined for WeightedScores<MulticlassTreeClassifier> {
    fn parts(&self) -> (&[f64], &[MulticlassTreeClassifier]) {
        (&self.weights, &self.hypotheses)
    }
}

/// The weak error the booster computes from the distribution `d` a round
/// starts from and the predictions `h` on the training points.
trait WeakError: Problem<Label = Multiclass> {
    /// Computes the weak error.
    fn weak_error(labels: &[usize], d: &[f64], h: &[usize]) -> f64;
    /// The weight of every example under `d`.
    fn example_weights(n: usize, d: Vec<f64>) -> Vec<f64>;
}

impl WeakError for Weighted<Multiclass> {
    /// `ε = Σ_i D(i) 1[h(x_i) ≠ y_i]`.
    fn weak_error(labels: &[usize], d: &[f64], h: &[usize]) -> f64 {
        let rows = labels.iter().zip(d).zip(h);
        rows.filter(|((y, _), p)| y != p).map(|((_, d), _)| d).sum()
    }
    fn example_weights(_: usize, d: Vec<f64>) -> Vec<f64> {
        d
    }
}

impl WeakError for CostSensitive {
    /// The pseudo-loss `½ Σ_{i, l ≠ y_i} D(i, l) (1 - h(x_i, y_i) + h(x_i, l))`
    /// (Freund and Schapire 1997, Fig. 4) of a classifier, `h(x, l) = 1` for
    /// the predicted class and 0 for the others.
    fn weak_error(labels: &[usize], d: &[f64], h: &[usize]) -> f64 {
        let rows = d.chunks(d.len() / labels.len()).zip(labels.iter().zip(h));
        let loss = |(row, (&y, &p)): (&[f64], (&usize, &usize))| {
            if y == p {
                0.0
            } else {
                0.5 * (row.iter().sum::<f64>() + row[p])
            }
        };
        rows.map(loss).sum()
    }
    fn example_weights(n: usize, d: Vec<f64>) -> Vec<f64> {
        d.chunks(d.len() / n).map(|row| row.iter().sum()).collect()
    }
}

/// Records every hypothesis with its predictions on the evaluation points,
/// so that snapshots are composed without evaluating trees again.
struct Recorder<'a, W> {
    inner: &'a W,
    points: &'a Features,
    produced: RefCell<Vec<(MulticlassTreeClassifier, Vec<usize>)>>,
}

impl<W> Recorder<'_, W> {
    fn record(&self, h: &MulticlassTreeClassifier) {
        let predictions = h.predict_all(self.points);
        self.produced.borrow_mut().push((h.clone(), predictions));
    }

    /// The scores of `model` on the evaluation points. The boosters add
    /// their hypotheses in the order of the rounds, so the model's are the
    /// first ones produced; a hypothesis without error becomes the whole
    /// model instead, which is then the last one produced.
    fn scores(&self, model: &impl Combined, n_class: usize) -> Vec<f64> {
        let produced = self.produced.borrow();
        let (weights, hypotheses) = model.parts();
        let last = produced.len() - 1;
        let first = match hypotheses {
            [h] if *h == produced[last].0 => last,
            _ => 0,
        };
        let mut scores = vec![0.0; self.points.shape().0 * n_class];
        for ((w, h), (tree, predictions)) in weights.iter().zip(hypotheses).zip(&produced[first..])
        {
            debug_assert!(h == tree);
            for (row, &p) in scores.chunks_mut(n_class).zip(predictions) {
                row[p] += w;
            }
        }
        scores
    }
}

impl<W> WeakLearner<Weighted<Multiclass>> for Recorder<'_, W>
where
    W: WeakLearner<Weighted<Multiclass>, Hypothesis = MulticlassTreeClassifier>,
{
    type Hypothesis = MulticlassTreeClassifier;
    fn produce(&self, sample: &Sample<Multiclass>, dist: &[f64]) -> MulticlassTreeClassifier {
        let h = self.inner.produce(sample, dist);
        self.record(&h);
        h
    }
}

impl<W> WeakLearner<CostSensitive> for Recorder<'_, W>
where
    W: WeakLearner<CostSensitive, Hypothesis = MulticlassTreeClassifier>,
{
    type Hypothesis = MulticlassTreeClassifier;
    fn produce(&self, sample: &Sample<Multiclass>, costs: &CostMatrix) -> MulticlassTreeClassifier {
        let h = self.inner.produce(sample, costs);
        self.record(&h);
        h
    }
}

/// Runs at most `limit` rounds of `booster` and records the timeline after
/// every round that called the weak learner (thinned as in the Binary tab).
/// `distribution` and `reason` read the booster's distribution and stop
/// reason; `threshold` is the weak error at which a vote is zero.
fn run<'a, B, W>(
    mut booster: B,
    data: &'a Data,
    tree: &'a W,
    (limit, resolution, threshold): (usize, usize, f64),
    distribution: impl Fn(&B) -> Vec<f64>,
    reason: impl Fn(&B) -> Option<String>,
) -> Result<MulticlassFit, String>
where
    B: Booster<MulticlassTreeClassifier> + CurrentHypothesis,
    B::Problem: WeakError,
    Recorder<'a, W>: WeakLearner<B::Problem, Hypothesis = MulticlassTreeClassifier>,
    <B as Booster<MulticlassTreeClassifier>>::Output: Combined,
    <B as CurrentHypothesis>::Output: Combined,
{
    let recorder = Recorder {
        inner: tree,
        points: &data.points,
        produced: RefCell::new(Vec::new()),
    };
    let labels = data.sample.target().labels();
    let n_class = data.n_class();
    let mut curve = Thinned::new(CURVE_CAP);
    let mut frames = Thinned::new(FRAME_CAP);
    let mut last = None;
    booster.preprocess();
    let mut stop = "max_iterations";
    for round in 1..=limit {
        let dist = distribution(&booster);
        let flow = booster.boost(&recorder, round);
        if recorder.produced.borrow().len() == round {
            let weak = {
                let produced = recorder.produced.borrow();
                let h = &produced[round - 1].1[..labels.len()];
                <B::Problem as WeakError>::weak_error(labels, &dist, h)
            };
            let dist = <B::Problem as WeakError>::example_weights(labels.len(), dist);
            let point = |scores: &[f64]| {
                let (train, test) = data.errors(scores);
                CurvePoint { train, test, weak }
            };
            let (want_curve, want_frame) = (curve.wants(round), frames.wants(round));
            if want_curve || want_frame {
                let scores = recorder.scores(&booster.current_hypothesis(), n_class);
                if want_curve {
                    curve.push(round, point(&scores));
                }
                if want_frame {
                    let scores = data.grid(&scores);
                    let dist = dist.clone();
                    frames.push(round, Frame { scores, dist });
                }
            }
            last = Some((round, weak, dist));
        }
        if let ControlFlow::Break(_) = flow {
            stop = "algorithm_stop";
            break;
        }
    }
    let note = reason(&booster).unwrap_or_default();
    let model = booster.postprocess();
    let (rounds, weak, dist) = last.ok_or("the booster did not call the weak learner")?;
    // The last round shows the final model.
    let scores = recorder.scores(&model, n_class);
    let (train, test) = data.errors(&scores);
    curve.items.retain(|(t, _)| *t != rounds);
    curve.items.push((rounds, CurvePoint { train, test, weak }));
    let grid = data.grid(&scores);
    frames.items.retain(|(t, _)| *t != rounds);
    frames.items.push((rounds, Frame { scores: grid, dist }));
    let grid = Features::from_dense(&grid_rows(resolution))?;
    Ok(MulticlassFit {
        scores: to_f32(&model.scores_all(&grid, n_class)),
        rounds,
        stop_reason: stop.into(),
        note,
        threshold,
        curve,
        frames,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four balanced classes, one per quadrant, on a 6 × 6 lattice, except
    /// that the points in `relabeled` get other classes, and one test point
    /// per quadrant.
    fn quadrants(relabeled: &[(usize, u32)]) -> Data {
        let at = |k: usize| -0.75 + 0.3 * k as f64;
        let (xs, ys): (Vec<f64>, Vec<f64>) = (0..36).map(|i| (at(i % 6), at(i / 6))).unzip();
        let class = |(&x, &y): (&f64, &f64)| u32::from(x > 0.0) + 2 * u32::from(y > 0.0);
        let mut labels = xs.iter().zip(&ys).map(class).collect::<Vec<_>>();
        for &(i, label) in relabeled {
            labels[i] = label;
        }
        let (tx, ty) = ([-0.5, 0.5, -0.5, 0.5], [-0.5, -0.5, 0.5, 0.5]);
        Data::new((&xs, &ys, &labels), (&tx, &ty, &[0, 1, 2, 3])).unwrap()
    }

    fn fit(algorithm: &str, data: &Data, depth: usize, limit: usize) -> MulticlassFit {
        let spec = TreeSpec {
            depth,
            exact: false,
            split: SplitBy::Entropy,
        };
        train(algorithm, data, &spec, limit, 21).unwrap()
    }

    /// Stumps on four balanced quadrants, the page's example.
    ///
    /// A stump predicts two classes, so it errs on half of the weight:
    /// AdaBoost.M1 stops in round 1. SAMME continues with `ε_t = 1/4`, far
    /// below its threshold 3/4, but its rounds alternate between the two
    /// halves of the plane with splits of the same feature, so its training
    /// error stays 1/2: its weak-learning condition does not imply boosting
    /// (Mukherjee and Schapire 2013). AdaBoost.M2 fits the points.
    #[test]
    fn stumps_on_four_classes() {
        let data = quadrants(&[]);
        let m1 = fit("adaboost_m1", &data, 1, 20);
        assert_eq!((m1.rounds, m1.stop_reason.as_str()), (1, "algorithm_stop"));
        assert_eq!(m1.threshold, 0.5);
        assert!((m1.curve_weak_error()[0] - 0.5).abs() < 1e-12);
        assert!(m1.note.contains("kept alone"), "{}", m1.note);

        let samme = fit("samme", &data, 1, 20);
        assert_eq!((samme.rounds, samme.threshold), (20, 0.75));
        assert!(samme.curve_train_error().iter().all(|&e| e == 0.5));
        let weak = samme.curve_weak_error();
        assert!(weak[1..].iter().all(|e| (e - 0.25).abs() < 1e-9));

        let m2 = fit("adaboost_m2", &data, 1, 20);
        assert_eq!((m2.rounds, m2.threshold), (20, 0.5));
        assert_eq!(m2.curve_train_error().last(), Some(&0.0));
        assert_eq!(m2.curve_test_error().last(), Some(&0.0));
        assert!(m2.curve_weak_error().iter().all(|&e| e < 0.5));
    }

    /// A tree of depth 2 separates the quadrants: weak error 0, and every
    /// algorithm keeps that tree alone.
    #[test]
    fn a_perfect_tree_is_the_whole_model() {
        let data = quadrants(&[]);
        for algorithm in ["adaboost_m1", "samme", "adaboost_m2"] {
            let fit = fit(algorithm, &data, 2, 20);
            assert_eq!(fit.rounds, 1, "{algorithm}");
            assert_eq!(fit.curve_weak_error(), [0.0]);
            assert_eq!(fit.curve_train_error(), [0.0]);
            assert!(fit.scores.iter().all(|&s| s == 0.0 || s == 1.0));
        }
    }

    /// The composed snapshots are those of the library's own model, their
    /// scores sum to 1, and the weights of a frame sum to 1.
    #[test]
    fn snapshots_match_the_models() {
        // With two relabeled points no depth-2 tree is perfect.
        let data = quadrants(&[(0, 3), (20, 1)]);
        for algorithm in ["adaboost_m1", "samme", "adaboost_m2"] {
            let long = fit(algorithm, &data, 2, 8);
            assert!(long.rounds > 2, "{algorithm}: {}", long.note);
            for weak in &long.curve_weak_error()[..long.rounds - 1] {
                assert!(*weak < long.threshold, "{algorithm}: {weak}");
            }
            for (k, (round, frame)) in long.frames.items.iter().enumerate() {
                assert_eq!(*round, k + 1);
                assert!((frame.dist.iter().sum::<f64>() - 1.0).abs() < 1e-9);
                for row in frame.scores.chunks(4) {
                    assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-5);
                }
                // A run of `round` rounds ends with this snapshot.
                let short = fit(algorithm, &data, 2, *round);
                assert_eq!(short.frames.items[k].1.scores, frame.scores);
                // The grid of 41 points contains the one of 21, which the
                // library's model evaluated.
                for r in 0..21 {
                    for c in 0..21 {
                        for l in 0..4 {
                            let ours = frame.scores[(2 * r * 41 + 2 * c) * 4 + l];
                            let model = short.scores[(r * 21 + c) * 4 + l];
                            assert!((ours - model).abs() < 1e-6);
                        }
                    }
                }
            }
        }
    }

    /// A round whose hypothesis is not better than guessing is shown with
    /// its error, but its hypothesis is not part of the model.
    #[test]
    fn a_rejected_round_keeps_the_model() {
        // Three equal points of classes 0, 0, 1: round 1 errs on the last
        // (ε = 1/3) and doubles its weight, so round 2 has ε = 1/2.
        let xs = [-0.5; 3];
        let data = Data::new((&xs, &xs, &[0, 0, 1]), (&[], &[], &[])).unwrap();
        let fit = fit("adaboost_m1", &data, 1, 20);
        assert_eq!(fit.stop_reason, "algorithm_stop");
        assert_eq!(fit.rounds, 2);
        // There are no test points.
        assert!(fit.curve_test_error().iter().all(|e| e.is_nan()));
        let weak = fit.curve_weak_error();
        assert!((weak[fit.rounds - 1] - 0.5).abs() < 1e-9, "{weak:?}");
        let train = fit.curve_train_error();
        assert_eq!(train[fit.rounds - 1], train[fit.rounds - 2]);
    }

    #[test]
    fn invalid_input_is_an_error() {
        let one = Data::new((&[0.0, 0.1], &[0.0, 0.1], &[0, 0]), (&[], &[], &[]));
        assert!(one.is_err());
        let gap = Data::new((&[0.0, 0.1], &[0.0, 0.1], &[0, 2]), (&[], &[], &[]));
        assert!(gap.is_err());
        let short = Data::new((&[0.0, 0.1], &[0.0], &[0, 1]), (&[], &[], &[]));
        assert!(short.is_err());
        let spec = TreeSpec {
            depth: 1,
            exact: false,
            split: SplitBy::Entropy,
        };
        assert!(train("unknown", &quadrants(&[]), &spec, 5, 21).is_err());
        assert!(train("samme", &quadrants(&[]), &spec, 5, 1).is_err());
    }

    /// A test label without training points counts as an error.
    #[test]
    fn unseen_test_classes_are_errors() {
        let xs = [-0.5, 0.5];
        let data = Data::new((&xs, &xs, &[0, 1]), (&xs, &xs, &[0, 2])).unwrap();
        assert_eq!(fit("samme", &data, 1, 5).curve_test_error(), [0.5]);
    }
}
