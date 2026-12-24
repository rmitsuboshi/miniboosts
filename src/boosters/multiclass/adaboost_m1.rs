//! AdaBoost.M1 (Freund and Schapire, 1997) as [`AdaBoostM1`].

use crate::core::{
    Booster, CurrentHypothesis, Multiclass, MulticlassClassifier, Sample, WeakLearner, Weighted,
};
use crate::hypotheses::WeightedPlurality;
use std::ops::ControlFlow;

use super::discrete::Discrete;

/// AdaBoost.M1: AdaBoost for `K` classes with weak classifiers that err on less
/// than half of the weight.
///
/// # Algorithm
/// Freund and Schapire (1997), Fig. 3. Starting from the uniform distribution
/// `p`, round `t`
/// 1. obtains a classifier `h_t` from the weak learner for `p`;
/// 2. computes its error `ε_t = Σ_i p_i [h_t(x_i) ≠ y_i]`;
/// 3. sets `β_t = ε_t / (1 - ε_t)` and `p_i ∝ p_i β_t^{1 - [h_t(x_i) ≠ y_i]}`,
///    so correctly classified examples lose weight.
///
/// The output is the vote `argmax_y Σ_t α_t [h_t(x) = y]` with
/// `α_t = ln(1/β_t)` ([`WeightedPlurality`], weights scaled to sum to 1). For
/// `K = 2` it equals [`Samme`](crate::Samme) and discrete AdaBoost.
///
/// # Stopping
/// - at `force_quit_at` rounds;
/// - when a weak hypothesis makes no error: `α_t` would be infinite, and the
///   output is that hypothesis alone (the paper leaves this case open);
/// - when `α_t ≤ 0`, i.e. `ε_t ≥ 1/2`; `h_t` is discarded. If this happens in
///   the first round, `h_1` is returned alone, so that the output is a
///   classifier. The paper aborts only if `ε_t > 1/2`;
///   at `ε_t = 1/2` the vote is zero and `p` does not change, so a deterministic
///   weak learner would return the same hypothesis forever.
///
/// A vote below `1e-12` counts as zero, to absorb rounding. Early stops are
/// reported by [`stop_reason`](Self::stop_reason).
///
/// # Guarantee
/// If every `ε_t ≤ 1/2`, the training error of the output is at most
/// `2^T Π_t √(ε_t (1 - ε_t)) ≤ exp(-2 Σ_t (1/2 - ε_t)²)` (Theorem 10). It does
/// not cover a first hypothesis returned with `ε_1 ≥ 1/2`.
///
/// # Limitations
/// - `ε_t < 1/2` is a strong demand for `K > 2`, where a random guess errs with
///   probability `1 - 1/K`. A decision stump predicts two classes, so on `K ≥ 4`
///   classes of equal weight it never meets it: use deeper trees,
///   [`Samme`](crate::Samme), or [`AdaBoostM2`](crate::AdaBoostM2).
/// - After the update, `h_t` has error exactly `1/2`. A weak learner that does
///   not minimize the error itself, such as a shallow tree split by entropy, may
///   return `h_t` again, which ends training early.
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
/// let tree = MulticlassTreeBuilder::new(&sample).max_depth(2).build();
/// let f = AdaBoostM1::init(&sample).force_quit_at(200).run(&tree);
/// let correct = f
///     .predict_all(&sample)
///     .iter()
///     .zip(sample.target().labels())
///     .filter(|(p, y)| p == y)
///     .count();
/// assert_eq!(correct, 12);
/// ```
#[derive(Debug)]
pub struct AdaBoostM1<'a, H> {
    rounds: Discrete<'a, H>,
}

impl<'a, H> AdaBoostM1<'a, H> {
    /// Constructs AdaBoost.M1 for `sample` with at most 100 rounds.
    ///
    /// # Examples
    /// See [`AdaBoostM1`].
    pub fn init(sample: &'a Sample<Multiclass>) -> Self {
        let constant = 0.0;
        let weak = [
            "the first weak hypothesis has error ≥ 1/2: kept alone",
            "the weighted error reached 1/2",
        ];
        Self {
            rounds: Discrete::new(sample, constant, weak),
        }
    }

    /// Sets the maximum number of rounds (default 100).
    ///
    /// # Examples
    /// See [`AdaBoostM1`].
    #[must_use]
    pub fn force_quit_at(mut self, iteration: usize) -> Self {
        self.rounds.force_quit_at = iteration;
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
    /// let tree = MulticlassTreeBuilder::new(&sample).build();
    /// let mut booster = AdaBoostM1::init(&sample);
    /// let f = booster.run(&tree);
    /// assert_eq!(f.hypotheses.len(), 1);
    /// assert!(booster.stop_reason().is_some());
    /// ```
    pub fn stop_reason(&self) -> Option<&str> {
        self.rounds.stop_reason
    }

    /// The current distribution over the examples.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::prelude::*;
    /// use miniboosts::Sample;
    ///
    /// let rows: Vec<Vec<f64>> = (0..6).map(|i| vec![i as f64]).collect();
    /// let y = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
    /// let sample = Sample::<Multiclass>::from_dense(&rows, &y).unwrap();
    /// let tree = MulticlassTreeBuilder::new(&sample).build();
    /// let mut booster = AdaBoostM1::init(&sample).force_quit_at(2);
    /// let _ = booster.run(&tree);
    /// assert!((booster.distribution().iter().sum::<f64>() - 1.0).abs() < 1e-12);
    /// ```
    pub fn distribution(&self) -> &[f64] {
        &self.rounds.dist
    }
}

impl<H> Booster<H> for AdaBoostM1<'_, H>
where
    H: MulticlassClassifier + Clone,
{
    type Problem = Weighted<Multiclass>;
    type Output = WeightedPlurality<H>;

    fn name(&self) -> &str {
        "AdaBoost.M1"
    }

    fn info(&self) -> Option<Vec<(&str, String)>> {
        Some(self.rounds.info())
    }

    fn preprocess(&mut self) {
        self.rounds.preprocess();
    }

    fn boost<W>(&mut self, weak_learner: &W, iteration: usize) -> ControlFlow<usize>
    where
        W: WeakLearner<Weighted<Multiclass>, Hypothesis = H>,
    {
        self.rounds.boost(weak_learner, iteration)
    }

    fn postprocess(&mut self) -> Self::Output {
        self.rounds.model()
    }
}

impl<H> CurrentHypothesis for AdaBoostM1<'_, H>
where
    H: MulticlassClassifier + Clone,
{
    type Output = WeightedPlurality<H>;
    fn current_hypothesis(&self) -> Self::Output {
        self.rounds.model()
    }
}
