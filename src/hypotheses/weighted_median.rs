//! The weighted median of regressors, returned by
//! [`AdaBoostR2`](crate::AdaBoostR2).

use crate::boosters::line_search::weighted_median;
use crate::core::{Features, Regressor};
use serde::{Deserialize, Serialize};

/// The weighted median `inf { y : Σ_{t : f_t(x) ≤ y} w_t ≥ (1/2) Σ_t w_t }`
/// of regressors `f_t` with nonnegative weights `w_t`: the smallest
/// prediction whose cumulative weight reaches half the total.
///
/// An empty model predicts `0`.
///
/// # Examples
/// ```
/// use miniboosts::{Features, Regressor, Sample, WeightedMedian};
///
/// #[derive(Clone)]
/// struct Constant(f64);
/// impl Regressor for Constant {
///     fn predict(&self, _: &Features, _: usize) -> f64 {
///         self.0
///     }
/// }
///
/// let sample = Sample::dummy(1);
/// let f = WeightedMedian {
///     weights: vec![1.0, 1.0, 3.0],
///     hypotheses: vec![Constant(1.0), Constant(5.0), Constant(3.0)],
/// };
/// // Sorted predictions 1, 3, 5 with weights 1, 3, 1: half of 5 is reached at 3.
/// assert_eq!(f.predict(&sample, 0), 3.0);
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightedMedian<H> {
    /// The weights `w_t ≥ 0`; `weights[t]` belongs to `hypotheses[t]`.
    pub weights: Vec<f64>,
    /// The regressors `f_t`.
    pub hypotheses: Vec<H>,
}

impl<H> WeightedMedian<H> {
    /// Constructs the empty model.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::{Regressor, Sample, WeightedMedian};
    /// use miniboosts::weak_learners::tree::regression_tree::RegressionTreeRegressor;
    ///
    /// let f: WeightedMedian<RegressionTreeRegressor> = WeightedMedian::new();
    /// assert_eq!(f.predict(&Sample::dummy(1), 0), 0.0);
    /// ```
    pub fn new() -> Self {
        Self {
            weights: Vec::new(),
            hypotheses: Vec::new(),
        }
    }

    /// Appends `hypothesis` with `weight`.
    ///
    /// # Panics
    /// Panics if `weight` is negative or not finite.
    ///
    /// # Examples
    /// See [`WeightedMedian`].
    pub fn push(&mut self, weight: f64, hypothesis: H) {
        assert!(
            weight.is_finite() && weight >= 0.0,
            "weights must be finite and nonnegative"
        );
        self.weights.push(weight);
        self.hypotheses.push(hypothesis);
    }
}

impl<H> Default for WeightedMedian<H> {
    fn default() -> Self {
        Self::new()
    }
}

impl<H: Regressor> Regressor for WeightedMedian<H> {
    fn predict(&self, sample: &Features, row: usize) -> f64 {
        if self.hypotheses.is_empty() {
            return 0.0;
        }
        let values: Vec<f64> = self
            .hypotheses
            .iter()
            .map(|h| h.predict(sample, row))
            .collect();
        weighted_median(&values, &self.weights)
    }
}
