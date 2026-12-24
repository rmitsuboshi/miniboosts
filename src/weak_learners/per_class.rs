//! [`PerClass`]: a binary weak learner used for `K` classes.

use crate::core::{
    Binary, Classifier, CostMatrix, CostSensitive, Features, LabelScorer, Multiclass, Sample,
    WeakLearner, Weighted,
};
use serde::{Deserialize, Serialize};

/// Solves [`CostSensitive`] with a binary weak learner, one class at a time.
///
/// The hypotheses are `h(x, l) = [l = r] g(x)` for a class `r` and a binary
/// classifier `g` with confidences in `[-1, 1]`. The total cost of `h` is
/// `Σ_i C(i,r) g(x_i)`, the negative edge of `g` for the labels `-sign C(i,r)`
/// and the weights `|C(i,r)|`. So the binary learner is called once per class
/// on that problem (weights normalized to sum to 1), and the pair `(r, g)` of
/// least total cost is returned, ties to the smallest `r`.
///
/// If the binary learner maximizes the edge exactly, the result is optimal
/// among these hypotheses.
///
/// # Limitations
/// - `K` calls of the binary learner per round.
/// - Every hypothesis scores a single class, so more rounds are needed than
///   with [`CostSensitiveTree`](crate::CostSensitiveTree).
/// - The labels of one call may all be equal; the binary learner must accept
///   that.
///
/// The reduction is elementary, from the linearity of the cost in `h`; it is
/// not an algorithm of a particular paper.
///
/// # Examples
/// ```
/// use miniboosts::prelude::*;
/// use miniboosts::{MulticlassClassifier, Sample};
///
/// let rows: Vec<Vec<f64>> = (0..6).map(|i| vec![i as f64]).collect();
/// let y = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0];
/// let sample = Sample::<Multiclass>::from_dense(&rows, &y).unwrap();
/// let stump = DecisionTreeBuilder::new(&sample).max_depth(1).build();
/// let f = AdaBoostM2::init(&sample).force_quit_at(20).run(&PerClass::new(stump));
/// assert_eq!(f.predict_all(&sample), vec![0, 0, 1, 1, 2, 2]);
///
/// // A learner built from a binary sample, here Gaussian bumps, takes the
/// // same features with any labels ±1; every call brings its own labels.
/// let binary = sample.with_target::<Binary>(vec![1.0; 6]);
/// let bumps = RbfClassBuilder::new(&binary).bandwidth(0.5).build();
/// let f = AdaBoostM2::init(&sample).force_quit_at(20).run(&PerClass::new(bumps));
/// assert_eq!(f.predict_all(&sample), vec![0, 0, 1, 1, 2, 2]);
/// ```
#[derive(Debug, Clone)]
pub struct PerClass<W> {
    learner: W,
}

impl<W> PerClass<W> {
    /// Wraps the binary weak learner `learner`.
    ///
    /// # Examples
    /// See [`PerClass`].
    pub fn new(learner: W) -> Self {
        Self { learner }
    }
}

/// The hypothesis of [`PerClass`]: `h(x, l) = g(x)` for one class `l` and `0`
/// for the others.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OneClassScorer<H> {
    /// The class that is scored.
    pub class: usize,
    /// The binary classifier `g`, whose confidence is the score.
    pub hypothesis: H,
}

impl<H: Classifier> LabelScorer for OneClassScorer<H> {
    fn score(&self, sample: &Features, row: usize, label: usize) -> f64 {
        if label == self.class {
            self.hypothesis.confidence(sample, row)
        } else {
            0.0
        }
    }

    fn scores_all(&self, sample: &Features, n_class: usize) -> Vec<f64> {
        let mut out = vec![0.0; sample.shape().0 * n_class];
        if self.class < n_class {
            let confidences = self.hypothesis.confidence_all(sample);
            for (row, g) in out.chunks_mut(n_class).zip(confidences) {
                row[self.class] = g;
            }
        }
        out
    }
}

impl<W> WeakLearner<CostSensitive> for PerClass<W>
where
    W: WeakLearner<Weighted<Binary>>,
    W::Hypothesis: Classifier,
{
    type Hypothesis = OneClassScorer<W::Hypothesis>;

    fn name(&self) -> &str {
        "Per-class binary learner"
    }

    fn info(&self) -> Option<Vec<(&str, String)>> {
        let mut info = vec![("Binary learner", self.learner.name().to_string())];
        info.extend(self.learner.info().unwrap_or_default());
        Some(info)
    }

    /// # Panics
    /// Panics if `costs` does not have one row per example, if all costs are
    /// zero, or if a hypothesis of the binary learner has a non-finite
    /// confidence.
    fn produce(&self, sample: &Sample<Multiclass>, costs: &CostMatrix) -> Self::Hypothesis {
        let n_examples = sample.shape().0;
        assert_eq!(
            costs.n_examples(),
            n_examples,
            "one row of costs per example"
        );
        let mut best: Option<(f64, Self::Hypothesis)> = None;
        for class in 0..costs.n_class() {
            let column: Vec<f64> = (0..n_examples).map(|i| costs.row(i)[class]).collect();
            let total: f64 = column.iter().map(|c| c.abs()).sum();
            if total == 0.0 {
                continue;
            }
            let labels = column.iter().map(|c| if *c < 0.0 { 1.0 } else { -1.0 });
            let binary = sample.with_target::<Binary>(labels.collect());
            let weights: Vec<f64> = column.iter().map(|c| c.abs() / total).collect();
            let hypothesis = self.learner.produce(&binary, &weights);
            let confidences = hypothesis.confidence_all(sample);
            let cost: f64 = column.iter().zip(confidences).map(|(c, g)| c * g).sum();
            assert!(cost.is_finite(), "confidences must be finite");
            if best.as_ref().is_none_or(|(least, _)| cost < *least) {
                best = Some((cost, OneClassScorer { class, hypothesis }));
            }
        }
        best.expect("the costs must not all be zero").1
    }
}
