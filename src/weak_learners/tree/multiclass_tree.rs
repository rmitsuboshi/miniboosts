//! A weighted classification tree over `K` classes ([`MulticlassTree`]), the
//! weak learner of [`AdaBoostM1`](crate::AdaBoostM1) and
//! [`Samme`](crate::Samme).

use super::class_tree::{BinnedFeatures, Criterion};
use super::decision_tree::SplitBy;
use super::decision_tree::builder::{DEFAULT_MAX_DEPTH, DEFAULT_NBIN};
use crate::core::{Features, Multiclass, MulticlassTarget, Sample, WeakLearner, Weighted};
use crate::hypotheses::weighted_plurality::first_argmax;

pub use super::class_tree::{ClassNode, MulticlassTreeClassifier};

/// Configures and builds a [`MulticlassTree`] weak learner.
///
/// # Parameters
/// | Method | Default | Meaning |
/// |---|---|---|
/// | [`max_depth`](Self::max_depth) | `2` | maximal number of split levels (`>= 1`) |
/// | [`split_by`](Self::split_by) | [`SplitBy::Entropy`] | splitting criterion |
/// | [`set_nbins`](Self::set_nbins) | `min(distinct values, 255)` | maximal number of bins of one feature |
/// | [`exact_splits`](Self::exact_splits) | off | thresholds between all distinct values, however many |
///
/// The defaults are those of [`DecisionTreeBuilder`](crate::DecisionTreeBuilder).
///
/// # Examples
/// ```
/// use miniboosts::prelude::*;
/// use miniboosts::{MulticlassClassifier, Sample};
///
/// let rows: Vec<Vec<f64>> = (0..6).map(|i| vec![i as f64]).collect();
/// let y = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0];
/// let sample = Sample::<Multiclass>::from_dense(&rows, &y).unwrap();
/// let mut builder = MulticlassTreeBuilder::new(&sample)
///     .max_depth(2)
///     .split_by(SplitBy::Gini);
/// builder.set_nbins("feature_0", 6);
/// let h = builder.exact_splits().build().produce(&sample, &[1.0 / 6.0; 6]);
/// assert_eq!(h.predict_all(&sample), vec![0, 0, 1, 1, 2, 2]);
/// ```
#[derive(Clone, Debug)]
pub struct MulticlassTreeBuilder<'a> {
    features: &'a Features,
    n_bins: Vec<usize>,
    max_depth: usize,
    split_by: SplitBy,
    exact_splits: bool,
}

impl<'a> MulticlassTreeBuilder<'a> {
    /// Creates a builder for the features of `sample` with the defaults.
    /// Only the columns are read.
    ///
    /// # Examples
    /// See [`MulticlassTreeBuilder`].
    pub fn new(sample: &'a Features) -> Self {
        Self {
            features: sample,
            n_bins: vec![DEFAULT_NBIN; sample.features().len()],
            max_depth: DEFAULT_MAX_DEPTH,
            split_by: SplitBy::Entropy,
            exact_splits: false,
        }
    }

    /// Sets the maximal number of split levels.
    ///
    /// # Panics
    /// Panics if `depth` is zero.
    ///
    /// # Examples
    /// See [`MulticlassTreeBuilder`].
    #[must_use]
    pub fn max_depth(mut self, depth: usize) -> Self {
        assert!(depth > 0, "Tree must have positive depth");
        self.max_depth = depth;
        self
    }

    /// Sets the splitting criterion; see [`MulticlassTree`].
    ///
    /// # Examples
    /// See [`MulticlassTreeBuilder`].
    #[must_use]
    pub fn split_by(mut self, split_by: SplitBy) -> Self {
        self.split_by = split_by;
        self
    }

    /// Sets the maximal number of bins of the feature `name`.
    ///
    /// # Panics
    /// Panics if there is no such feature or `n_bins` is zero.
    ///
    /// # Examples
    /// See [`MulticlassTreeBuilder`].
    pub fn set_nbins<S: AsRef<str>>(&mut self, name: S, n_bins: usize) {
        assert!(n_bins > 0, "a feature needs at least one bin");
        let name = name.as_ref();
        let k = self
            .features
            .features()
            .iter()
            .position(|f| f.name() == name)
            .unwrap_or_else(|| panic!("The feature named `{name}` does not exist"));
        self.n_bins[k] = n_bins;
    }

    /// Considers a threshold between every pair of consecutive distinct
    /// values, ignoring the numbers of bins.
    ///
    /// # Examples
    /// See [`MulticlassTreeBuilder`].
    #[must_use]
    pub fn exact_splits(mut self) -> Self {
        self.exact_splits = true;
        self
    }

    /// Bins the features and returns the weak learner.
    ///
    /// # Panics
    /// Panics if a feature is empty or holds a non-finite value.
    ///
    /// # Examples
    /// See [`MulticlassTreeBuilder`].
    pub fn build(self) -> MulticlassTree {
        MulticlassTree {
            features: BinnedFeatures::new(self.features, &self.n_bins, self.exact_splits),
            max_depth: self.max_depth,
            split_by: self.split_by,
        }
    }
}

/// A decision tree for `K` classes, grown greedily on a distribution over the
/// examples (the problem [`Weighted<Multiclass>`](crate::Weighted)).
///
/// It is the multi-class counterpart of [`DecisionTree`](crate::DecisionTree),
/// which stays binary. With `L_k` and `R_k` the weights of class `k` on the two
/// sides of a split and the notation of [`SplitBy`], the criteria are:
/// - [`SplitBy::Entropy`], [`SplitBy::Gini`], [`SplitBy::Twoing`]: as defined
///   there, with the sums over `K` classes (Breiman et al., 1984);
/// - [`SplitBy::Edge`]: maximizes the weighted accuracy
///   `max_k L_k + max_k R_k` of the split. For `K = 2` this has the same
///   maxima as the binary definition.
///
/// A node is split only if that improves the criterion strictly. A leaf
/// predicts the class with the largest weight; ties go to the smallest index.
/// Examples of weight zero are ignored.
///
/// # Limitations
/// - A tree of depth `D` predicts at most `2^D` classes. In particular a stump
///   errs on at least `1 - 2/K` of `K` classes of equal weight, too much for
///   AdaBoost.M1 when `K >= 4`.
/// - Greedy: no split is made that only pays off one level deeper.
/// - Training values must be finite. In prediction, NaN goes right.
///
/// # Reference
/// Leo Breiman, Jerome Friedman, Richard Olshen, Charles Stone,
/// *Classification and Regression Trees*, Wadsworth, 1984
/// ([publisher](https://doi.org/10.1201/9781315139470)).
///
/// # Examples
/// See [`MulticlassTreeBuilder`].
#[derive(Debug)]
pub struct MulticlassTree {
    features: BinnedFeatures,
    max_depth: usize,
    split_by: SplitBy,
}

struct Weights<'a> {
    target: &'a MulticlassTarget,
    dist: &'a [f64],
    split_by: SplitBy,
}

/// `W ln W - Σ_k w_k ln w_k`: `W` times the entropy of the node.
fn entropy(w: &[f64]) -> f64 {
    let total: f64 = w.iter().sum();
    w.iter()
        .filter(|&&x| x > 0.0)
        .map(|x| x * (total / x).ln())
        .sum()
}

/// `W` times the Gini index of the node.
fn gini(w: &[f64]) -> f64 {
    let total: f64 = w.iter().sum();
    if total > 0.0 {
        w.iter().map(|x| x * (1.0 - x / total)).sum()
    } else {
        0.0
    }
}

fn max(w: &[f64]) -> f64 {
    w.iter().copied().fold(0.0, f64::max)
}

fn twoing(left: &[f64], right: &[f64]) -> f64 {
    let (l, r): (f64, f64) = (left.iter().sum(), right.iter().sum());
    if l <= 0.0 || r <= 0.0 {
        return 0.0;
    }
    let distance: f64 = left
        .iter()
        .zip(right)
        .map(|(a, b)| (a / l - b / r).abs())
        .sum();
    (l / (l + r)) * (r / (l + r)) * distance * distance / 4.0
}

impl Criterion for Weights<'_> {
    fn n_class(&self) -> usize {
        self.target.n_class()
    }

    fn add(&self, row: usize, sums: &mut [f64]) {
        sums[self.target.labels()[row]] += self.dist[row];
    }

    // The node's weight `W` is the same for all its splits, so the impurities
    // are not divided by it.
    fn split_loss(&self, left: &[f64], right: &[f64]) -> f64 {
        match self.split_by {
            SplitBy::Entropy => entropy(left) + entropy(right),
            SplitBy::Gini => gini(left) + gini(right),
            SplitBy::Edge => -(max(left) + max(right)),
            SplitBy::Twoing => -twoing(left, right),
        }
    }

    fn leaf_loss(&self, total: &[f64]) -> f64 {
        match self.split_by {
            SplitBy::Entropy => entropy(total),
            SplitBy::Gini => gini(total),
            SplitBy::Edge => -max(total),
            SplitBy::Twoing => 0.0,
        }
    }

    fn leaf_class(&self, total: &[f64]) -> usize {
        first_argmax(total)
    }
}

impl WeakLearner<Weighted<Multiclass>> for MulticlassTree {
    type Hypothesis = MulticlassTreeClassifier;

    fn name(&self) -> &str {
        "Multi-class decision tree"
    }

    fn info(&self) -> Option<Vec<(&str, String)>> {
        Some(vec![
            ("# of bins (max)", self.features.max_bins().to_string()),
            ("Max depth", self.max_depth.to_string()),
            ("Split criterion", self.split_by.to_string()),
        ])
    }

    /// # Panics
    /// Panics if `dist` does not hold one finite nonnegative weight per
    /// example with a positive sum.
    fn produce(&self, sample: &Sample<Multiclass>, dist: &[f64]) -> Self::Hypothesis {
        let n_examples = sample.shape().0;
        assert_eq!(dist.len(), n_examples, "one weight per example");
        assert!(
            dist.iter().all(|d| d.is_finite() && *d >= 0.0),
            "weights must be finite and nonnegative"
        );
        let indices: Vec<usize> = (0..n_examples).filter(|&i| dist[i] > 0.0).collect();
        assert!(!indices.is_empty(), "the weights must have positive mass");
        let criterion = Weights {
            target: sample.target(),
            dist,
            split_by: self.split_by,
        };
        MulticlassTreeClassifier {
            root: self
                .features
                .grow(sample, &criterion, indices, self.max_depth),
        }
    }
}
