//! A cost-sensitive classification tree over `K` classes
//! ([`CostSensitiveTree`]), a weak learner of
//! [`AdaBoostM2`](crate::AdaBoostM2).

use super::class_tree::{BinnedFeatures, Criterion, MulticlassTreeClassifier};
use super::decision_tree::builder::{DEFAULT_MAX_DEPTH, DEFAULT_NBIN};
use crate::core::{CostMatrix, CostSensitive, Features, Multiclass, Sample, WeakLearner};

/// Configures and builds a [`CostSensitiveTree`] weak learner.
///
/// # Parameters
/// | Method | Default | Meaning |
/// |---|---|---|
/// | [`max_depth`](Self::max_depth) | `2` | maximal number of split levels (`>= 1`) |
/// | [`set_nbins`](Self::set_nbins) | `min(distinct values, 255)` | maximal number of bins of one feature |
/// | [`exact_splits`](Self::exact_splits) | off | thresholds between all distinct values, however many |
///
/// The defaults are those of [`DecisionTreeBuilder`](crate::DecisionTreeBuilder).
///
/// # Examples
/// ```
/// use miniboosts::prelude::*;
/// use miniboosts::{CostMatrix, MulticlassClassifier, Sample};
///
/// let rows: Vec<Vec<f64>> = (0..3).map(|i| vec![i as f64]).collect();
/// let sample = Sample::<Multiclass>::from_dense(&rows, &[0.0, 1.0, 2.0]).unwrap();
/// // Costs of predicting the classes 0, 1, 2 for each example.
/// let costs = vec![0.0, 1.0, 1.0,  5.0, 0.0, 1.0,  1.0, 3.0, 0.0];
/// let costs = CostMatrix::new(costs, 3).unwrap();
/// let mut builder = CostSensitiveTreeBuilder::new(&sample).max_depth(1);
/// builder.set_nbins("feature_0", 3);
/// let h = builder.exact_splits().build().produce(&sample, &costs);
/// // Errs on the second example, where that costs 1.
/// assert_eq!(h.predict_all(&sample), vec![0, 2, 2]);
/// ```
#[derive(Clone, Debug)]
pub struct CostSensitiveTreeBuilder<'a> {
    features: &'a Features,
    n_bins: Vec<usize>,
    max_depth: usize,
    exact_splits: bool,
}

impl<'a> CostSensitiveTreeBuilder<'a> {
    /// Creates a builder for the features of `sample` with the defaults.
    /// Only the columns are read.
    ///
    /// # Examples
    /// See [`CostSensitiveTreeBuilder`].
    pub fn new(sample: &'a Features) -> Self {
        Self {
            features: sample,
            n_bins: vec![DEFAULT_NBIN; sample.features().len()],
            max_depth: DEFAULT_MAX_DEPTH,
            exact_splits: false,
        }
    }

    /// Sets the maximal number of split levels.
    ///
    /// # Panics
    /// Panics if `depth` is zero.
    ///
    /// # Examples
    /// See [`CostSensitiveTreeBuilder`].
    #[must_use]
    pub fn max_depth(mut self, depth: usize) -> Self {
        assert!(depth > 0, "Tree must have positive depth");
        self.max_depth = depth;
        self
    }

    /// Sets the maximal number of bins of the feature `name`.
    ///
    /// # Panics
    /// Panics if there is no such feature or `n_bins` is zero.
    ///
    /// # Examples
    /// See [`CostSensitiveTreeBuilder`].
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
    /// See [`CostSensitiveTreeBuilder`].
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
    /// See [`CostSensitiveTreeBuilder`].
    pub fn build(self) -> CostSensitiveTree {
        CostSensitiveTree {
            features: BinnedFeatures::new(self.features, &self.n_bins, self.exact_splits),
            max_depth: self.max_depth,
        }
    }
}

/// A decision tree grown greedily to minimize the total cost
/// `Σ_i C(i, h(x_i))` of a [`CostMatrix`] (the problem
/// [`CostSensitive`]).
///
/// With `C_L(l)` and `C_R(l)` the total costs of predicting class `l` on the
/// two sides, a split minimizes `min_l C_L(l) + min_l C_R(l)`, and a leaf
/// predicts the class of least cost; ties go to the smallest index. At depth 1
/// this is the best stump over the bins. Entropy and Gini have no counterpart,
/// because costs may have any sign.
///
/// The labels of the sample are not used: the costs hold all the information.
///
/// # Limitations
/// - Greedy, like every criterion based on the error itself: no split is made
///   that only pays off one level deeper. Entropy
///   ([`MulticlassTree`](crate::MulticlassTree)) sees some of these.
/// - Training values must be finite. In prediction, NaN goes right.
///
/// # Reference
/// The problem is that of Indraneel Mukherjee and Robert E. Schapire, *A Theory
/// of Multiclass Boosting*, JMLR 14, 2013
/// ([paper](https://jmlr.org/papers/v14/mukherjee13a.html)). The greedy tree is
/// the usual top-down scheme with that objective, not an algorithm of the paper.
///
/// # Examples
/// See [`CostSensitiveTreeBuilder`].
#[derive(Debug)]
pub struct CostSensitiveTree {
    features: BinnedFeatures,
    max_depth: usize,
}

struct Costs<'a>(&'a CostMatrix);

fn min(costs: &[f64]) -> f64 {
    costs.iter().copied().fold(f64::INFINITY, f64::min)
}

impl Criterion for Costs<'_> {
    fn n_class(&self) -> usize {
        self.0.n_class()
    }

    fn add(&self, row: usize, sums: &mut [f64]) {
        let costs = self.0.row(row);
        sums.iter_mut().zip(costs).for_each(|(s, c)| *s += c);
    }

    fn split_loss(&self, left: &[f64], right: &[f64]) -> f64 {
        min(left) + min(right)
    }

    fn leaf_loss(&self, total: &[f64]) -> f64 {
        min(total)
    }

    fn leaf_class(&self, total: &[f64]) -> usize {
        let least = min(total);
        total.iter().position(|c| *c == least).unwrap_or(0)
    }
}

impl WeakLearner<CostSensitive> for CostSensitiveTree {
    type Hypothesis = MulticlassTreeClassifier;

    fn name(&self) -> &str {
        "Cost-sensitive decision tree"
    }

    fn info(&self) -> Option<Vec<(&str, String)>> {
        Some(vec![
            ("# of bins (max)", self.features.max_bins().to_string()),
            ("Max depth", self.max_depth.to_string()),
        ])
    }

    /// # Panics
    /// Panics if `costs` does not have one row per example.
    fn produce(&self, sample: &Sample<Multiclass>, costs: &CostMatrix) -> Self::Hypothesis {
        let n_examples = sample.shape().0;
        assert_eq!(
            costs.n_examples(),
            n_examples,
            "one row of costs per example"
        );
        // An example whose costs are all zero does not matter.
        let indices: Vec<usize> = (0..n_examples)
            .filter(|&i| costs.row(i).iter().any(|c| *c != 0.0))
            .collect();
        MulticlassTreeClassifier {
            root: self
                .features
                .grow(sample, &Costs(costs), indices, self.max_depth),
        }
    }
}
