//! [`MulticlassNaiveBayes`]: weighted Gaussian naive Bayes for `K` classes.

use super::naive_bayes::{log_density, normalized, smoothing_term};
use crate::core::sample::feature::{separable_sum_at, separable_sums};
use crate::core::{Features, Multiclass, MulticlassClassifier, Sample, WeakLearner, Weighted};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Weighted Gaussian naive Bayes for `K` classes, a weak learner for
/// [`AdaBoostM1`](crate::AdaBoostM1) and [`Samme`](crate::Samme).
///
/// # Algorithm
/// [`NaiveBayes`](crate::NaiveBayes) with `K` classes instead of two. Given a
/// distribution `d` (normalized here to sum to one), for each class `l` and
/// feature `k`:
/// ```txt
/// π_l      = Σ_{i: y_i = l} d_i,
/// μ_{l,k}  = Σ_{i: y_i = l} d_i x_{ik} / π_l,
/// σ²_{l,k} = Σ_{i: y_i = l} d_i (x_{ik} - μ_{l,k})² / π_l + s,
/// h(x)     = argmax_l [ln π_l + Σ_k ln N(x_k; μ_{l,k}, σ²_{l,k})],
/// ```
/// with the same smoothing term `s` as [`NaiveBayes`](crate::NaiveBayes).
/// Ties go to the smallest class. A class without weight is never predicted.
/// Two classes meet where a quadratic function of `x` is zero, so the
/// boundaries are curves rather than the axis-parallel lines of a tree.
///
/// This is the textbook classifier, as in scikit-learn's `GaussianNB`, not an
/// algorithm of a particular paper.
///
/// # Guarantee
/// None on the weighted error: naive Bayes fits a generative model and does
/// not minimize the error over any class. It may miss the error below `1/2`
/// that AdaBoost.M1 needs, or the `1 - 1/K` of SAMME; the booster then stops.
///
/// # Limitations
/// - The Gaussian model and the independence of features given the class are
///   assumptions about the data, not checked.
/// - A model that already fits the data well leaves the booster little to
///   improve: it often stops after a few rounds.
/// - Each call takes `O(K m d)` time for `m` examples and `d` features.
///
/// # Parameters
/// | Builder method | Default | Meaning |
/// | --- | --- | --- |
/// | [`var_smoothing`](MulticlassNaiveBayes::var_smoothing) | `1e-9` | `ε`, as scikit-learn's default. |
///
/// # Examples
/// ```
/// use miniboosts::prelude::*;
/// use miniboosts::{MulticlassClassifier, Sample};
///
/// // Class 1 lies between the two halves of class 0; class 2 is far away.
/// let rows: Vec<Vec<f64>> = [-3., -2., 2., 3., -0.5, 0., 0.5, 9., 10.]
///     .iter()
///     .map(|&x| vec![x])
///     .collect();
/// let y = [0., 0., 0., 0., 1., 1., 1., 2., 2.];
/// let sample = Sample::<Multiclass>::from_dense(&rows, &y).unwrap();
/// let f = Samme::init(&sample).run(&MulticlassNaiveBayes::new());
/// assert_eq!(f.predict_all(&sample), vec![0, 0, 0, 0, 1, 1, 1, 2, 2]);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct MulticlassNaiveBayes {
    var_smoothing: f64,
}

impl Default for MulticlassNaiveBayes {
    fn default() -> Self {
        Self::new()
    }
}

impl MulticlassNaiveBayes {
    /// Constructs the learner with `var_smoothing = 1e-9`.
    ///
    /// # Examples
    /// See [`MulticlassNaiveBayes`].
    pub fn new() -> Self {
        Self {
            var_smoothing: 1e-9,
        }
    }

    /// Sets `ε`, the fraction of the largest feature variance added to every
    /// class variance.
    ///
    /// # Panics
    /// Panics if `var_smoothing` is not finite and positive.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::MulticlassNaiveBayes;
    ///
    /// let learner = MulticlassNaiveBayes::new().var_smoothing(0.1);
    /// ```
    #[must_use]
    pub fn var_smoothing(mut self, var_smoothing: f64) -> Self {
        assert!(
            var_smoothing.is_finite() && var_smoothing > 0.0,
            "var_smoothing must be finite and positive"
        );
        self.var_smoothing = var_smoothing;
        self
    }
}

impl WeakLearner<Weighted<Multiclass>> for MulticlassNaiveBayes {
    type Hypothesis = MulticlassNaiveBayesClassifier;

    fn name(&self) -> &str {
        "Gaussian naive Bayes"
    }

    fn info(&self) -> Option<Vec<(&str, String)>> {
        Some(vec![("Variance smoothing", self.var_smoothing.to_string())])
    }

    /// Fits the weighted model; see [`MulticlassNaiveBayes`].
    ///
    /// # Panics
    /// Panics if `dist` has the wrong length, a negative or non-finite entry,
    /// or zero sum.
    fn produce(&self, sample: &Sample<Multiclass>, dist: &[f64]) -> Self::Hypothesis {
        let dist = normalized(dist, sample.shape().0);
        let smoothing = smoothing_term(self.var_smoothing, sample, &dist);
        let mut priors = vec![0.0; sample.target().n_class()];
        for (&label, d) in sample.target().labels().iter().zip(&dist) {
            priors[label] += d;
        }
        let labels: Vec<f64> = sample.target().labels().iter().map(|&l| l as f64).collect();
        let classes = priors
            .into_iter()
            .enumerate()
            .filter(|(_, prior)| *prior > 0.0)
            .map(|(class, prior)| ClassGaussians {
                class,
                log_prior: prior.ln(),
                gaussians: sample
                    .features()
                    .iter()
                    .map(|feature| {
                        let (mean, var) = feature.weighted_mean_and_variance_for_label(
                            class as f64,
                            &labels,
                            &dist,
                        );
                        (mean, var + smoothing)
                    })
                    .collect(),
            })
            .collect();
        MulticlassNaiveBayesClassifier {
            feature_names: sample.shared_names(),
            classes,
        }
    }
}

/// The hypothesis of [`MulticlassNaiveBayes`]: the class with the largest
/// posterior probability.
///
/// Features are read by name, so a test sample with the same columns in
/// another order is evaluated correctly.
///
/// # Examples
/// See [`MulticlassNaiveBayes`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MulticlassNaiveBayesClassifier {
    feature_names: Arc<[String]>,
    // The classes with positive weight, in increasing order; at least one.
    classes: Vec<ClassGaussians>,
}

/// The fitted model of one class.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ClassGaussians {
    class: usize,
    log_prior: f64,
    // (mean, variance) per feature.
    gaussians: Vec<(f64, f64)>,
}

impl MulticlassClassifier for MulticlassNaiveBayesClassifier {
    fn predict(&self, sample: &Features, row: usize) -> usize {
        let columns = sample.columns(&self.feature_names);
        let mut best = (self.classes[0].class, f64::NEG_INFINITY);
        for model in &self.classes {
            // Adds in the same order as `separable_sums`: same rounding.
            let value = model.log_prior
                + separable_sum_at(&columns, row, |k, x| log_density(model.gaussians[k], x));
            if value > best.1 {
                best = (model.class, value);
            }
        }
        best.0
    }

    /// Same classes as [`MulticlassClassifier::predict`] row by row. A sparse
    /// feature takes time proportional to its stored entries.
    fn predict_all(&self, sample: &Features) -> Vec<usize> {
        let columns = sample.columns(&self.feature_names);
        let mut best = vec![(self.classes[0].class, f64::NEG_INFINITY); sample.shape().0];
        for model in &self.classes {
            let sums = separable_sums(&columns, best.len(), |k, x| {
                log_density(model.gaussians[k], x)
            });
            for (best, sum) in best.iter_mut().zip(sums) {
                let value = model.log_prior + sum;
                if value > best.1 {
                    *best = (model.class, value);
                }
            }
        }
        best.into_iter().map(|(class, _)| class).collect()
    }
}
