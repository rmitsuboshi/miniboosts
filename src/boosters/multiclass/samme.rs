//! SAMME (Zhu, Zou, Rosset and Hastie, 2009) as [`Samme`].

use crate::core::{
    Booster, CurrentHypothesis, Multiclass, MulticlassClassifier, Sample, WeakLearner, Weighted,
};
use crate::hypotheses::WeightedPlurality;
use std::ops::ControlFlow;

use super::discrete::Discrete;

/// SAMME: *Stagewise Additive Modeling using a Multi-class Exponential loss
/// function*, AdaBoost for `K` classes with weak classifiers better than random
/// guessing.
///
/// # Algorithm
/// Zhu et al. (2009), Algorithm 2. Starting from the uniform distribution `p`,
/// round `t`
/// 1. obtains a classifier `h_t` from the weak learner for `p`;
/// 2. computes its error `ε_t = Σ_i p_i [h_t(x_i) ≠ y_i]`;
/// 3. sets `α_t = ln((1 - ε_t)/ε_t) + ln(K - 1)` (Eq. (1)) and
///    `p_i ∝ p_i exp(α_t [h_t(x_i) ≠ y_i])`.
///
/// The output is the vote `argmax_k Σ_t α_t [h_t(x) = k]`
/// ([`WeightedPlurality`], weights scaled to sum to 1). The term `ln(K - 1)` is
/// the only difference from [`AdaBoostM1`](crate::AdaBoostM1), and vanishes for
/// `K = 2`. `K` is the number of classes the sample declares
/// ([`MulticlassTarget::n_class`](crate::MulticlassTarget::n_class)).
///
/// # Stopping
/// - at `force_quit_at` rounds;
/// - when a weak hypothesis makes no error: `α_t` would be infinite, and the
///   output is that hypothesis alone (the paper leaves this case open);
/// - when `α_t ≤ 0`, i.e. `ε_t ≥ 1 - 1/K`; `h_t` is discarded. If this happens in
///   the first round, `h_1` is returned alone, so that the output is a
///   classifier. Algorithm 2 has no such rule, but the paper
///   requires `α_t > 0`.
///
/// A vote below `1e-12` counts as zero, to absorb rounding. Early stops are
/// reported by [`stop_reason`](Self::stop_reason).
///
/// # Guarantee
/// The algorithm is forward stagewise additive modeling for the multi-class
/// exponential loss `exp(-yᵀf(x)/K)`, whose population minimizer yields the Bayes
/// rule. The paper gives no bound on the training error.
///
/// # Limitations
/// - `ε_t < 1 - 1/K` makes `α_t` positive, but **does not suffice for boosting**:
///   Freund and Schapire (1997, Sec. 5) describe three classes where a hypothesis
///   is right at least half of the time, yet two classes cannot be told apart, so
///   no combination reaches a small error. The conditions that do suffice need
///   weights on (example, label) pairs (Mukherjee and Schapire, 2013), as in
///   [`AdaBoostM2`](crate::AdaBoostM2).
///
/// # Reference
/// Ji Zhu, Hui Zou, Saharon Rosset, and Trevor Hastie, *Multi-class AdaBoost*,
/// Statistics and Its Interface 2(3), 2009
/// ([paper](https://doi.org/10.4310/SII.2009.v2.n3.a8)).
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
/// let f = Samme::init(&sample).force_quit_at(200).run(&tree);
/// let correct = f
///     .predict_all(&sample)
///     .iter()
///     .zip(sample.target().labels())
///     .filter(|(p, y)| p == y)
///     .count();
/// assert_eq!(correct, 12);
/// ```
#[derive(Debug)]
pub struct Samme<'a, H> {
    rounds: Discrete<'a, H>,
}

impl<'a, H> Samme<'a, H> {
    /// Constructs SAMME for `sample` with at most 100 rounds.
    ///
    /// # Examples
    /// See [`Samme`].
    pub fn init(sample: &'a Sample<Multiclass>) -> Self {
        // ln(K - 1); a single class is rejected by `preprocess`.
        let constant = (sample.target().n_class().max(2) as f64 - 1.0).ln();
        let weak = [
            "the first weak hypothesis has error ≥ 1 - 1/K: kept alone",
            "the weighted error reached 1 - 1/K",
        ];
        Self {
            rounds: Discrete::new(sample, constant, weak),
        }
    }

    /// Sets the maximum number of rounds (default 100).
    ///
    /// # Examples
    /// See [`Samme`].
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
    /// let mut booster = Samme::init(&sample);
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
    /// let mut booster = Samme::init(&sample).force_quit_at(2);
    /// let _ = booster.run(&tree);
    /// assert!((booster.distribution().iter().sum::<f64>() - 1.0).abs() < 1e-12);
    /// ```
    pub fn distribution(&self) -> &[f64] {
        &self.rounds.dist
    }
}

impl<H> Booster<H> for Samme<'_, H>
where
    H: MulticlassClassifier + Clone,
{
    type Problem = Weighted<Multiclass>;
    type Output = WeightedPlurality<H>;

    fn name(&self) -> &str {
        "SAMME"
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

impl<H> CurrentHypothesis for Samme<'_, H>
where
    H: MulticlassClassifier + Clone,
{
    type Output = WeightedPlurality<H>;
    fn current_hypothesis(&self) -> Self::Output {
        self.rounds.model()
    }
}
