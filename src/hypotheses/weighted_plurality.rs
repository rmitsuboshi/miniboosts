//! The weighted plurality vote of multi-class classifiers, returned by
//! [`AdaBoostM1`](crate::AdaBoostM1) and [`Samme`](crate::Samme).

use crate::core::{Features, LabelScorer, MulticlassClassifier};
use serde::{Deserialize, Serialize};

/// The position of the largest score; the first one on a tie, and `0` if
/// there are none.
pub(crate) fn first_argmax(scores: &[f64]) -> usize {
    (1..scores.len()).fold(0, |best, l| if scores[l] > scores[best] { l } else { best })
}

/// The weighted vote `argmax_l Σ_t w_t 1[h_t(x) = l]` of multi-class
/// classifiers `h_t` with weights `w_t ≥ 0`.
///
/// The score of a class ([`LabelScorer`]) is the weight that votes for it. A
/// tie goes to the class with the smallest index, so an empty model predicts
/// the class `0`.
///
/// # Examples
/// ```
/// use miniboosts::{Features, LabelScorer, MulticlassClassifier, Sample, WeightedPlurality};
///
/// #[derive(Clone)]
/// struct Always(usize);
/// impl MulticlassClassifier for Always {
///     fn predict(&self, _: &Features, _: usize) -> usize {
///         self.0
///     }
/// }
///
/// let mut f = WeightedPlurality::new(3);
/// f.push(3.0, Always(0));
/// f.push(2.0, Always(2));
/// f.push(3.0, Always(2));
/// let f = f.normalized();
/// let x = Sample::dummy(1);
/// assert_eq!(f.predict(&x, 0), 2);
/// assert_eq!(f.score(&x, 0, 2), 5.0 / 8.0);
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightedPlurality<H> {
    /// The weights `w_t ≥ 0`; `weights[t]` belongs to `hypotheses[t]`.
    pub weights: Vec<f64>,
    /// The hypotheses `h_t`.
    pub hypotheses: Vec<H>,
    /// The number of classes `K`.
    pub n_class: usize,
}

impl<H> WeightedPlurality<H> {
    /// Constructs the empty model over `n_class` classes.
    ///
    /// # Examples
    /// See [`WeightedPlurality`].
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
    /// See [`WeightedPlurality`].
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
    /// See [`WeightedPlurality`].
    #[must_use]
    pub fn normalized(mut self) -> Self {
        let total: f64 = self.weights.iter().sum();
        if total > 0.0 {
            self.weights.iter_mut().for_each(|w| *w /= total);
        }
        self
    }
}

impl<H: MulticlassClassifier> LabelScorer for WeightedPlurality<H> {
    fn score(&self, sample: &Features, row: usize, label: usize) -> f64 {
        self.weights
            .iter()
            .zip(&self.hypotheses)
            .filter(|(_, h)| h.predict(sample, row) == label)
            .map(|(w, _)| w)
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
            for (row, label) in h.predict_all(sample).into_iter().enumerate() {
                assert!(label < n_class, "a hypothesis predicted an unknown class");
                out[row * n_class + label] += w;
            }
        }
        out
    }
}

impl<H: MulticlassClassifier> MulticlassClassifier for WeightedPlurality<H> {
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
