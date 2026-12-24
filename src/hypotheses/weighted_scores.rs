//! The weighted sum of label scorers, returned by
//! [`AdaBoostM2`](crate::AdaBoostM2).

use crate::core::{Features, LabelScorer, MulticlassClassifier};
use crate::hypotheses::weighted_plurality::first_argmax;
use serde::{Deserialize, Serialize};

/// The classifier `argmax_l Σ_t w_t h_t(x, l)` of label scorers `h_t` with
/// weights `w_t ≥ 0`.
///
/// The score of a class ([`LabelScorer`]) is that sum. A tie goes to the class
/// with the smallest index, so an empty model predicts the class `0`.
///
/// # Examples
/// ```
/// use miniboosts::{Features, LabelScorer, MulticlassClassifier, Sample, WeightedScores};
///
/// #[derive(Clone)]
/// struct Fixed([f64; 3]);
/// impl LabelScorer for Fixed {
///     fn score(&self, _: &Features, _: usize, label: usize) -> f64 {
///         self.0[label]
///     }
/// }
///
/// let mut f = WeightedScores::new(3);
/// f.push(1.0, Fixed([1.0, 0.5, 0.0]));
/// f.push(3.0, Fixed([0.0, 0.5, 0.25]));
/// let f = f.normalized();
/// let x = Sample::dummy(1);
/// assert_eq!(f.scores_all(&x, 3), vec![0.25, 0.5, 0.1875]);
/// assert_eq!(f.predict(&x, 0), 1);
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightedScores<H> {
    /// The weights `w_t ≥ 0`; `weights[t]` belongs to `hypotheses[t]`.
    pub weights: Vec<f64>,
    /// The hypotheses `h_t`.
    pub hypotheses: Vec<H>,
    /// The number of classes `K`.
    pub n_class: usize,
}

impl<H> WeightedScores<H> {
    /// Constructs the empty model over `n_class` classes.
    ///
    /// # Examples
    /// See [`WeightedScores`].
    pub fn new(n_class: usize) -> Self {
        Self {
            weights: Vec::new(),
            hypotheses: Vec::new(),
            n_class,
        }
    }

    /// Appends `hypothesis` with `weight`.
    ///
    /// # Panics
    /// Panics if `weight` is negative or not finite.
    ///
    /// # Examples
    /// See [`WeightedScores`].
    pub fn push(&mut self, weight: f64, hypothesis: H) {
        assert!(
            weight.is_finite() && weight >= 0.0,
            "weights must be finite and nonnegative"
        );
        self.weights.push(weight);
        self.hypotheses.push(hypothesis);
    }

    /// Scales the weights to sum to 1, which changes no prediction. A model
    /// whose weights are all zero, or an empty one, is left as it is.
    ///
    /// # Examples
    /// See [`WeightedScores`].
    #[must_use]
    pub fn normalized(mut self) -> Self {
        let total: f64 = self.weights.iter().sum();
        if total > 0.0 {
            self.weights.iter_mut().for_each(|w| *w /= total);
        }
        self
    }
}

impl<H: LabelScorer> LabelScorer for WeightedScores<H> {
    fn score(&self, sample: &Features, row: usize, label: usize) -> f64 {
        self.weights
            .iter()
            .zip(&self.hypotheses)
            .map(|(w, h)| w * h.score(sample, row, label))
            .sum()
    }

    /// # Panics
    /// Panics if `n_class` is not the model's.
    fn scores_all(&self, sample: &Features, n_class: usize) -> Vec<f64> {
        assert_eq!(
            n_class, self.n_class,
            "the model has another number of classes"
        );
        let mut out = vec![0.0; sample.shape().0 * n_class];
        for (w, h) in self.weights.iter().zip(&self.hypotheses) {
            for (sum, score) in out.iter_mut().zip(h.scores_all(sample, n_class)) {
                *sum += w * score;
            }
        }
        out
    }
}

impl<H: LabelScorer> MulticlassClassifier for WeightedScores<H> {
    fn predict(&self, sample: &Features, row: usize) -> usize {
        let scores: Vec<f64> = (0..self.n_class)
            .map(|label| self.score(sample, row, label))
            .collect();
        first_argmax(&scores)
    }

    fn predict_all(&self, sample: &Features) -> Vec<usize> {
        if self.n_class == 0 {
            return vec![0; sample.shape().0];
        }
        self.scores_all(sample, self.n_class)
            .chunks(self.n_class)
            .map(first_argmax)
            .collect()
    }
}
