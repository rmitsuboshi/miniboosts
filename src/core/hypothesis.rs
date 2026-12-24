//! Prediction traits: [`Classifier`] for confidence-rated binary classifiers,
//! [`Regressor`] for real-valued predictors, and [`MulticlassClassifier`] and
//! [`LabelScorer`] for `K` classes.
use crate::core::Features;
use std::sync::Arc;

/// A confidence-rated binary classifier.
///
/// Implementors only need to provide [`Classifier::confidence`]; the other
/// methods are derived from it.
///
/// Boosters in this crate assume that confidences lie in `[-1, 1]`
/// (**confidence-rated hypotheses**); the sign is the predicted label and the
/// magnitude is the confidence. This range is not checked by the trait.
/// For a fixed sample and row, `confidence` must return the same value on
/// every call; some boosters cache margins.
///
/// # Examples
/// A hand-written confidence-rated classifier: `clamp(x / scale, -1, 1)`.
/// ```
/// use std::io::BufReader;
/// use miniboosts::{Classifier, Features, Sample};
///
/// struct Ramp {
///     scale: f64,
/// }
///
/// impl Classifier for Ramp {
///     fn confidence(&self, sample: &Features, row: usize) -> f64 {
///         (sample["x"][row] / self.scale).clamp(-1.0, 1.0)
///     }
/// }
///
/// let csv = b"x,class\n-4,-1\n-1,-1\n0,1\n1,1\n4,1\n";
/// let sample: Sample = Features::from_reader(BufReader::new(&csv[..]), true)
///     .unwrap()
///     .set_target("class")
///     .unwrap();
/// let h = Ramp { scale: 2.0 };
///
/// // One example at a time ...
/// assert_eq!(h.confidence(&sample, 1), -0.5);
/// assert_eq!(h.predict(&sample, 1), -1);
/// // ... or every example in row order.
/// assert_eq!(h.confidence_all(&sample), vec![-1.0, -0.5, 0.0, 0.5, 1.0]);
/// // A confidence of exactly 0 predicts +1.
/// assert_eq!(h.predict_all(&sample), vec![-1, -1, 1, 1, 1]);
///
/// // Training accuracy from `predict_all`.
/// let correct = h
///     .predict_all(&sample)
///     .into_iter()
///     .zip(sample.target())
///     .filter(|&(p, &y)| p as f64 == y)
///     .count();
/// assert_eq!(correct, 5);
/// ```
pub trait Classifier {
    /// Returns the confidence value, in `[-1, 1]`, for the example at index
    /// `row` of `sample`.
    ///
    /// Implementations typically panic if `row` is out of bounds or if
    /// `sample` lacks a feature the hypothesis uses.
    fn confidence(&self, sample: &Features, row: usize) -> f64;

    /// Predicts the label (`-1` or `+1`) of the example at index `row` of
    /// `sample`: `+1` if `confidence >= 0` and `-1` otherwise.
    /// A confidence of exactly `0` (or `-0.0`) is mapped to `+1`;
    /// a NaN confidence is mapped to `-1`.
    fn predict(&self, sample: &Features, row: usize) -> i64 {
        let conf = self.confidence(sample, row);
        if conf >= 0.0 { 1 } else { -1 }
    }

    /// Returns [`Classifier::confidence`] for every example of `sample`,
    /// in row order. Boosters compute training margins through this method,
    /// so an override must return the same values as `confidence`.
    fn confidence_all(&self, sample: &Features) -> Vec<f64> {
        let n_sample = sample.shape().0;
        (0..n_sample)
            .map(|row| self.confidence(sample, row))
            .collect::<Vec<_>>()
    }

    /// Returns [`Classifier::predict`] for every example of `sample`,
    /// in row order.
    fn predict_all(&self, sample: &Features) -> Vec<i64> {
        let n_sample = sample.shape().0;
        (0..n_sample)
            .map(|row| self.predict(sample, row))
            .collect::<Vec<_>>()
    }
}

/// Forwards to the shared classifier, so that type-erased hypotheses such as
/// [`DynClassifier`](crate::weak_learners::union::DynClassifier) can be
/// combined by boosters.
///
/// # Examples
/// ```
/// use std::sync::Arc;
/// use miniboosts::{Classifier, Features, Sample};
///
/// struct Positive;
/// impl Classifier for Positive {
///     fn confidence(&self, _: &Features, _: usize) -> f64 {
///         0.5
///     }
/// }
///
/// let sample = Sample::dummy(1);
/// let h: Arc<dyn Classifier> = Arc::new(Positive);
/// assert_eq!(h.confidence(&sample, 0), 0.5);
/// assert_eq!(h.predict(&sample, 0), 1);
/// ```
impl<H: Classifier + ?Sized> Classifier for Arc<H> {
    fn confidence(&self, sample: &Features, row: usize) -> f64 {
        (**self).confidence(sample, row)
    }

    fn predict(&self, sample: &Features, row: usize) -> i64 {
        (**self).predict(sample, row)
    }

    fn confidence_all(&self, sample: &Features) -> Vec<f64> {
        (**self).confidence_all(sample)
    }

    fn predict_all(&self, sample: &Features) -> Vec<i64> {
        (**self).predict_all(sample)
    }
}

/// A real-valued predictor.
///
/// Implementors only need to provide [`Regressor::predict`].
///
/// [`crate::GradientBoosting`] and [`crate::LogitBoost`] combine regressors
/// returned by a regression weak learner such as [`crate::RegressionTree`]
/// into an [`crate::AdditiveModel`]. The trait is also implemented by
/// [`crate::WeightedMajority`] and by tree nodes, so user-defined regression
/// hypotheses can be combined.
///
/// # Examples
/// ```
/// use miniboosts::{Regressor, Features, Sample, WeightedMajority};
///
/// // A linear model `w * x_0 + b`.
/// struct Linear {
///     w: f64,
///     b: f64,
/// }
///
/// impl Regressor for Linear {
///     fn predict(&self, sample: &Features, row: usize) -> f64 {
///         self.w * sample["feature_0"][row] + self.b
///     }
/// }
///
/// let rows = vec![vec![0.0], vec![1.0], vec![2.0]];
/// let sample = Features::from_dense(&rows).unwrap();
/// let f = Linear { w: 2.0, b: 1.0 };
/// assert_eq!(f.predict(&sample, 2), 5.0);
/// assert_eq!(f.predict_all(&sample), vec![1.0, 3.0, 5.0]);
///
/// // A weighted sum of regressors is again a regressor:
/// // 0.5 * (2x + 1) + 0.5 * (0x + 3) = x + 2.
/// let mut sum = WeightedMajority { weights: vec![], hypotheses: vec![] };
/// sum.push(0.5, f);
/// sum.push(0.5, Linear { w: 0.0, b: 3.0 });
/// assert_eq!(sum.predict_all(&sample), vec![2.0, 3.0, 4.0]);
/// ```
pub trait Regressor {
    /// Predicts the target value of the example at index `row` of `sample`.
    fn predict(&self, sample: &Features, row: usize) -> f64;

    /// Returns [`Regressor::predict`] for every example of `sample`,
    /// in row order.
    fn predict_all(&self, sample: &Features) -> Vec<f64> {
        let n_sample = sample.shape().0;
        (0..n_sample)
            .map(|row| self.predict(sample, row))
            .collect::<Vec<_>>()
    }
}

/// A classifier over `K` classes, which predicts a class index.
///
/// # Examples
/// ```
/// use miniboosts::{Features, MulticlassClassifier};
///
/// /// The integer part of `x`, as a class among 0, 1, and 2.
/// struct Floor;
/// impl MulticlassClassifier for Floor {
///     fn predict(&self, sample: &Features, row: usize) -> usize {
///         sample["feature_0"][row].clamp(0.0, 2.0) as usize
///     }
/// }
///
/// let x = Features::from_dense(&[vec![0.3], vec![1.7], vec![9.0]]).unwrap();
/// assert_eq!(Floor.predict_all(&x), vec![0, 1, 2]);
/// ```
pub trait MulticlassClassifier {
    /// Predicts the class index of the example at index `row` of `sample`.
    fn predict(&self, sample: &Features, row: usize) -> usize;

    /// Returns [`MulticlassClassifier::predict`] for every example of
    /// `sample`, in row order.
    fn predict_all(&self, sample: &Features) -> Vec<usize> {
        (0..sample.shape().0)
            .map(|row| self.predict(sample, row))
            .collect()
    }
}

/// A hypothesis `h : X × Y → R` that scores every class of an example.
///
/// A classifier is the special case `h(x, l) = 1` if it predicts `l` and `0`
/// otherwise. There is no blanket implementation, because a combined
/// hypothesis predicts a class and has scores of its own.
///
/// # Examples
/// ```
/// use miniboosts::{Features, LabelScorer};
///
/// /// Scores the class 1 by `x` and the others by 0.
/// struct VoteForOne;
/// impl LabelScorer for VoteForOne {
///     fn score(&self, sample: &Features, row: usize, label: usize) -> f64 {
///         if label == 1 { sample["feature_0"][row] } else { 0.0 }
///     }
/// }
///
/// let x = Features::from_dense(&[vec![0.5], vec![-1.0]]).unwrap();
/// // One row of scores per example.
/// assert_eq!(VoteForOne.scores_all(&x, 2), vec![0.0, 0.5, 0.0, -1.0]);
/// ```
pub trait LabelScorer {
    /// Returns the score of the class `label` for the example at index `row`
    /// of `sample`.
    fn score(&self, sample: &Features, row: usize, label: usize) -> f64;

    /// Returns the scores of the classes `0..n_class` for every example: the
    /// score of class `l` for row `i` is at `i * n_class + l`. An override must
    /// return the same values as [`LabelScorer::score`].
    fn scores_all(&self, sample: &Features, n_class: usize) -> Vec<f64> {
        (0..sample.shape().0)
            .flat_map(|row| (0..n_class).map(move |label| (row, label)))
            .map(|(row, label)| self.score(sample, row, label))
            .collect()
    }
}
