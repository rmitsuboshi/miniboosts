//! AdaBoost.M2 (Freund and Schapire, 1997) as [`AdaBoostM2`].

use crate::core::{
    Booster, CostMatrix, CostSensitive, CurrentHypothesis, LabelScorer, Multiclass, Sample,
    WeakLearner, helpers,
};
use crate::hypotheses::WeightedScores;
use std::ops::ControlFlow;

use super::discrete::ZERO_VOTE;

/// The slack allowed when checking `|h(x_i,y_i) - h(x_i,l)| ≤ 1`, for scores
/// that are themselves rounded sums. Differences are clamped to `[-1, 1]`.
const SCORE_SLACK: f64 = 1e-9;

/// AdaBoost.M2: AdaBoost for `K` classes with weights over the wrong labels and
/// the pseudo-loss.
///
/// # Algorithm
/// Freund and Schapire (1997), Fig. 4. Weak hypotheses score labels,
/// `h_t(x, l)`. Starting from the uniform distribution `d` over the pairs
/// `(i, l)` with `l ≠ y_i` (the paper's `D_t(i) q_t(i,l)`), round `t`
/// 1. obtains `h_t` from the weak learner for the costs
///    [`CostMatrix::from_wrong_labels`]`(d)`;
/// 2. computes the pseudo-loss
///    `ε_t = 1/2 Σ_{i, l ≠ y_i} d(i,l) (1 - h_t(x_i,y_i) + h_t(x_i,l))`, which is
///    `(1 + Σ_i Σ_l C(i,l) h_t(x_i,l)) / 2`;
/// 3. sets `β_t = ε_t / (1 - ε_t)` and
///    `d(i,l) ∝ d(i,l) β_t^{(1 + h_t(x_i,y_i) - h_t(x_i,l)) / 2}`.
///
/// The output is `argmax_l Σ_t ln(1/β_t) h_t(x,l)` ([`WeightedScores`], weights
/// scaled to sum to 1). With weak classifiers and `K = 2` it equals
/// [`AdaBoostM1`](crate::AdaBoostM1).
///
/// The paper asks for scores in `[0, 1]`. Its proof only uses that
/// `(1 - h(x_i,y_i) + h(x_i,l)) / 2` lies in `[0, 1]`, so this implementation
/// checks `|h(x_i,y_i) - h(x_i,l)| ≤ 1` instead, which also admits
/// [`PerClass`](crate::PerClass). This relaxation is ours.
///
/// Weak learners solve [`CostSensitive`]:
/// [`CostSensitiveTree`](crate::CostSensitiveTree), or any binary weak learner
/// through [`PerClass`](crate::PerClass).
///
/// # Stopping
/// - at `force_quit_at` rounds;
/// - when `ε_t = 0`: `ln(1/β_t)` would be infinite, and the output is `h_t`
///   alone;
/// - when `ε_t ≥ 1/2`; `h_t` is discarded. If this happens in the first round,
///   `h_1` is returned alone, so that the output is a classifier. The paper has
///   no such rule; its vote `ln(1/β_t)` is then zero or negative.
///
/// A vote below `1e-12` counts as zero, to absorb rounding. Early stops are
/// reported by [`stop_reason`](Self::stop_reason).
///
/// # Guarantee
/// The training error of the output is at most
/// `(K - 1) 2^T Π_t √(ε_t (1 - ε_t))` (Theorem 11), so it vanishes if every
/// pseudo-loss is at most `1/2 - γ` for some `γ > 0`. A pseudo-loss below `1/2`
/// is a weaker demand than an error below `1/2`: a scorer that can only rule
/// out some wrong labels already meets it.
///
/// # Limitations
/// - `m K` weights, and a weak learner that understands costs.
/// - The guarantee concerns the training error only.
///
/// # Reference
/// Yoav Freund and Robert E. Schapire, *A Decision-Theoretic Generalization of
/// On-Line Learning and an Application to Boosting*, Journal of Computer and
/// System Sciences 55(1), 1997
/// ([paper](https://doi.org/10.1006/jcss.1997.1504)).
///
/// # Examples
/// ```
/// use miniboosts::prelude::*;
/// use miniboosts::{MulticlassClassifier, Sample};
///
/// // Three classes on a line, each in two separate intervals.
/// let rows: Vec<Vec<f64>> = (0..12).map(|i| vec![i as f64]).collect();
/// let y: Vec<f64> = (0..12).map(|i| f64::from(i / 2 % 3)).collect();
/// let sample = Sample::<Multiclass>::from_dense(&rows, &y).unwrap();
///
/// let tree = CostSensitiveTreeBuilder::new(&sample).max_depth(2).build();
/// let f = AdaBoostM2::init(&sample).force_quit_at(200).run(&tree);
/// let correct = f
///     .predict_all(&sample)
///     .iter()
///     .zip(sample.target().labels())
///     .filter(|(p, y)| p == y)
///     .count();
/// assert_eq!(correct, 12);
/// ```
#[derive(Debug)]
pub struct AdaBoostM2<'a, H> {
    sample: &'a Sample<Multiclass>,
    force_quit_at: usize,
    // `ln d(i,l)` at `i * K + l`; `-∞` at the correct labels.
    log_dist: Vec<f64>,
    dist: Vec<f64>,
    model: WeightedScores<H>,
    stop_reason: Option<&'static str>,
}

impl<'a, H> AdaBoostM2<'a, H> {
    /// Constructs AdaBoost.M2 for `sample` with at most 100 rounds.
    ///
    /// # Examples
    /// See [`AdaBoostM2`].
    pub fn init(sample: &'a Sample<Multiclass>) -> Self {
        Self {
            sample,
            force_quit_at: 100,
            log_dist: Vec::new(),
            dist: Vec::new(),
            model: WeightedScores::new(sample.target().n_class()),
            stop_reason: None,
        }
    }

    /// Sets the maximum number of rounds (default 100).
    ///
    /// # Examples
    /// See [`AdaBoostM2`].
    #[must_use]
    pub fn force_quit_at(mut self, iteration: usize) -> Self {
        self.force_quit_at = iteration;
        self
    }

    /// Returns why training stopped before the round limit, if it did.
    /// Reset by [`Booster::preprocess`].
    ///
    /// # Examples
    /// ```
    /// use miniboosts::prelude::*;
    /// use miniboosts::Sample;
    ///
    /// let rows: Vec<Vec<f64>> = (0..6).map(|i| vec![i as f64]).collect();
    /// // Two classes, separated by one threshold: the first tree is perfect.
    /// let y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    /// let sample = Sample::<Multiclass>::from_dense(&rows, &y).unwrap();
    /// let tree = CostSensitiveTreeBuilder::new(&sample).build();
    /// let mut booster = AdaBoostM2::init(&sample);
    /// let f = booster.run(&tree);
    /// assert_eq!(f.hypotheses.len(), 1);
    /// assert!(booster.stop_reason().is_some());
    /// ```
    pub fn stop_reason(&self) -> Option<&str> {
        self.stop_reason
    }

    /// The current distribution over the pairs of an example `i` and a label
    /// `l`, at the position `i * K + l`; zero for the correct labels.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::prelude::*;
    /// use miniboosts::Sample;
    ///
    /// let rows: Vec<Vec<f64>> = (0..6).map(|i| vec![i as f64]).collect();
    /// let y = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
    /// let sample = Sample::<Multiclass>::from_dense(&rows, &y).unwrap();
    /// let tree = CostSensitiveTreeBuilder::new(&sample).build();
    /// let mut booster = AdaBoostM2::init(&sample).force_quit_at(2);
    /// let _ = booster.run(&tree);
    /// let d = booster.distribution();
    /// assert_eq!((d.len(), d[0]), (18, 0.0));
    /// assert!((d.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    /// ```
    pub fn distribution(&self) -> &[f64] {
        &self.dist
    }

    fn keep_alone(&mut self, h: H, reason: &'static str) {
        self.model = WeightedScores::new(self.model.n_class);
        self.model.push(1.0, h);
        self.stop_reason = Some(reason);
    }
}

impl<H> Booster<H> for AdaBoostM2<'_, H>
where
    H: LabelScorer + Clone,
{
    type Problem = CostSensitive;
    type Output = WeightedScores<H>;

    fn name(&self) -> &str {
        "AdaBoost.M2"
    }

    fn info(&self) -> Option<Vec<(&str, String)>> {
        let (n_examples, n_feature) = self.sample.shape();
        Some(vec![
            ("# of examples", n_examples.to_string()),
            ("# of features", n_feature.to_string()),
            ("# of classes", self.model.n_class.to_string()),
            ("Max rounds", self.force_quit_at.to_string()),
        ])
    }

    fn preprocess(&mut self) {
        self.sample.assert_multiple_classes();
        let target = self.sample.target();
        let n_class = target.n_class();
        self.log_dist = vec![0.0; target.labels().len() * n_class];
        for (row, &y) in self.log_dist.chunks_mut(n_class).zip(target.labels()) {
            row[y] = f64::NEG_INFINITY;
        }
        self.dist = helpers::normalize_log_weights(&mut self.log_dist);
        self.model = WeightedScores::new(n_class);
        self.stop_reason = None;
    }

    fn boost<W>(&mut self, weak_learner: &W, iteration: usize) -> ControlFlow<usize>
    where
        W: WeakLearner<CostSensitive, Hypothesis = H>,
    {
        if iteration > self.force_quit_at || self.stop_reason.is_some() {
            return ControlFlow::Break(iteration - 1);
        }
        let target = self.sample.target();
        let n_class = target.n_class();
        let costs = CostMatrix::from_wrong_labels(target, &self.dist);
        let h = weak_learner.produce(self.sample, &costs);
        // Turn the scores into the margins h(x_i,y_i) - h(x_i,l). Their edge
        // under `d` is 1 - 2ε.
        let mut margins = h.scores_all(self.sample, n_class);
        for (row, &y) in margins.chunks_mut(n_class).zip(target.labels()) {
            let correct = row[y];
            for score in row {
                let margin = correct - *score;
                assert!(
                    margin.abs() <= 1.0 + SCORE_SLACK,
                    "AdaBoost.M2 needs scores with |h(x,y) - h(x,l)| <= 1, found {margin}"
                );
                *score = margin.clamp(-1.0, 1.0);
            }
        }
        // ln(1/β) = ln((1 - ε)/ε) = 2 atanh(1 - 2ε).
        let vote = 2.0 * helpers::log_weighted_edge_coefficient(&self.log_dist, &margins);
        if vote == f64::INFINITY {
            self.keep_alone(
                h,
                "the weak hypothesis has pseudo-loss 0: it is the whole model",
            );
            return ControlFlow::Break(iteration);
        }
        if vote <= ZERO_VOTE {
            if self.model.hypotheses.is_empty() {
                self.keep_alone(
                    h,
                    "the first weak hypothesis has pseudo-loss ≥ 1/2: kept alone",
                );
                return ControlFlow::Break(iteration);
            }
            self.stop_reason = Some("the pseudo-loss reached 1/2");
            return ControlFlow::Break(iteration - 1);
        }
        // The factor β^{1/2} common to all pairs cancels in the normalization.
        for (log, margin) in self.log_dist.iter_mut().zip(&margins) {
            *log -= 0.5 * vote * margin;
        }
        self.dist = helpers::normalize_log_weights(&mut self.log_dist);
        self.model.push(vote, h);
        ControlFlow::Continue(())
    }

    fn postprocess(&mut self) -> Self::Output {
        self.model.clone().normalized()
    }
}

impl<H> CurrentHypothesis for AdaBoostM2<'_, H>
where
    H: LabelScorer + Clone,
{
    type Output = WeightedScores<H>;
    fn current_hypothesis(&self) -> Self::Output {
        self.model.clone().normalized()
    }
}
