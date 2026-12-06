//! [`NormalModel`]: a predictive Normal distribution whose mean and log
//! standard deviation are additive models, as produced by
//! [`NgBoost`](crate::NgBoost).
use crate::core::{Features, Regressor};
use crate::hypotheses::AdditiveModel;

use serde::{Deserialize, Serialize};

/// The predictive distribution `N(μ(x), σ(x)²)` with
/// `μ(x) = location(x)` and `log σ(x) = log_scale(x)`.
///
/// As a [`Regressor`] it predicts the mean `μ(x)`; the standard deviation
/// is [`std_dev`](Self::std_dev).
///
/// # Examples
/// ```
/// use miniboosts::{Features, NormalModel, RegressionTreeRegressor, Regressor};
///
/// let sample = Features::from_dense(&[vec![0.0]]).unwrap();
/// // No weak hypotheses yet: N(1.5, 2²).
/// let f = NormalModel::<RegressionTreeRegressor>::constant(1.5, 2f64.ln());
/// assert_eq!(Regressor::predict(&f, &sample, 0), 1.5);
/// assert!((f.std_dev(&sample, 0) - 2.0).abs() < 1e-15);
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalModel<H> {
    /// The mean `μ(x)`.
    pub location: AdditiveModel<H>,
    /// The log standard deviation `log σ(x)`.
    pub log_scale: AdditiveModel<H>,
}

impl<H> NormalModel<H> {
    /// The constant distribution `N(mean, exp(log_std_dev)²)`.
    ///
    /// # Examples
    /// See [`NormalModel`].
    pub fn constant(mean: f64, log_std_dev: f64) -> Self {
        // The link only matters if a model is used as a classifier.
        Self {
            location: AdditiveModel::new(mean, crate::ScoreLink::Clamp),
            log_scale: AdditiveModel::new(log_std_dev, crate::ScoreLink::Clamp),
        }
    }
}

impl<H: Regressor> NormalModel<H> {
    /// The standard deviation `σ(x)` of the example at `row`.
    ///
    /// # Examples
    /// See [`NormalModel`].
    pub fn std_dev(&self, sample: &Features, row: usize) -> f64 {
        Regressor::predict(&self.log_scale, sample, row).exp()
    }

    /// [`std_dev`](Self::std_dev) for every example, in row order.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::{Features, NormalModel, RegressionTreeRegressor};
    ///
    /// let sample = Features::from_dense(&[vec![0.0], vec![1.0]]).unwrap();
    /// let f = NormalModel::<RegressionTreeRegressor>::constant(0.0, 0.0);
    /// assert_eq!(f.std_dev_all(&sample), vec![1.0, 1.0]);
    /// ```
    pub fn std_dev_all(&self, sample: &Features) -> Vec<f64> {
        Regressor::predict_all(&self.log_scale, sample)
            .into_iter()
            .map(f64::exp)
            .collect()
    }
}

impl<H: Regressor> Regressor for NormalModel<H> {
    /// Returns the mean `μ(x)`.
    fn predict(&self, sample: &Features, row: usize) -> f64 {
        Regressor::predict(&self.location, sample, row)
    }

    fn predict_all(&self, sample: &Features) -> Vec<f64> {
        Regressor::predict_all(&self.location, sample)
    }
}

/// The negative log-likelihood `−log N(y; μ, σ²)` with `σ = exp(log_sigma)`,
/// the log score of NGBoost.
pub(crate) fn normal_nll(y: f64, mu: f64, log_sigma: f64) -> f64 {
    let z = (y - mu) * (-log_sigma).exp();
    log_sigma + 0.5 * z * z + 0.5 * (2.0 * std::f64::consts::PI).ln()
}
