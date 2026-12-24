//! The code shared by the trees that predict one of `K` classes
//! ([`multiclass_tree`](super::multiclass_tree) and
//! [`cost_sensitive_tree`](super::cost_sensitive_tree)): bins, growing, and
//! the classifier. Both trees sum one number per class over the examples of a
//! node; they differ in the numbers and in the loss of a split.

use crate::core::binning::{BinIndex, Bins};
use crate::core::tree::{LeftRight, Splitter};
use crate::core::{Feature, Features, LabelScorer, MulticlassClassifier};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// The bins of every feature of the builder's sample, in column order.
#[derive(Debug)]
pub(super) struct BinnedFeatures {
    bins: Vec<(String, Bins)>,
    // The features of the builder's sample and, for each, the bin of every
    // value: used when `grow` gets a sample with these very features.
    features: Arc<Vec<Feature>>,
    bin_index: Vec<BinIndex>,
}

/// What a tree minimizes.
pub(super) trait Criterion: Sync {
    /// The number of classes.
    fn n_class(&self) -> usize;
    /// Adds the example `row` to the sums per class.
    fn add(&self, row: usize, sums: &mut [f64]);
    /// The loss of a split into nodes with the sums `left` and `right`.
    fn split_loss(&self, left: &[f64], right: &[f64]) -> f64;
    /// The loss of not splitting the node with the sums `total`.
    fn leaf_loss(&self, total: &[f64]) -> f64;
    /// The class a leaf with the sums `total` predicts.
    fn leaf_class(&self, total: &[f64]) -> usize;
}

fn accumulate(into: &mut [f64], from: &[f64]) {
    into.iter_mut().zip(from).for_each(|(a, b)| *a += b);
}

impl BinnedFeatures {
    /// Bins the features: at most `n_bins[k]` bins for the feature `k`, or one
    /// bin per distinct value if `exact`.
    pub(super) fn new(sample: &Features, n_bins: &[usize], exact: bool) -> Self {
        let features = sample.features();
        let bins: Vec<(String, Bins)> = features
            .iter()
            .zip(n_bins)
            .map(|(feature, &n)| {
                let bins = if exact {
                    Bins::per_value(feature)
                } else {
                    Bins::quantile(feature, n)
                };
                (feature.name().to_string(), bins)
            })
            .collect();
        let bin_index = bins
            .iter()
            .zip(features)
            .map(|((_, bins), feature)| bins.index(feature))
            .collect();
        Self {
            bins,
            features: Arc::clone(sample.shared_features()),
            bin_index,
        }
    }

    /// The largest number of bins of one feature.
    pub(super) fn max_bins(&self) -> usize {
        self.bins.iter().map(|(_, b)| b.len()).max().unwrap_or(0)
    }

    /// Grows a tree of at most `depth` levels of splits on the examples
    /// `indices` (increasing).
    pub(super) fn grow<C: Criterion>(
        &self,
        sample: &Features,
        criterion: &C,
        indices: Vec<usize>,
        depth: usize,
    ) -> ClassNode {
        let mut total = vec![0.0; criterion.n_class()];
        for &i in &indices {
            criterion.add(i, &mut total);
        }
        let leaf = ClassNode::Leaf {
            class: criterion.leaf_class(&total),
        };
        if depth == 0 || indices.len() < 2 {
            return leaf;
        }
        let cached = Arc::ptr_eq(sample.shared_features(), &self.features);
        // The features are independent, so they are searched in parallel; each
        // sum runs over `indices` in order, whatever the number of threads.
        let per_feature: Vec<Option<(f64, f64)>> = (0..self.bins.len())
            .into_par_iter()
            .map(|k| self.best_threshold(k, sample, criterion, &indices, cached))
            .collect();

        // Ties go to the first feature in order, then to its first boundary.
        let mut best: Option<(&str, f64)> = None;
        let mut best_loss = criterion.leaf_loss(&total);
        for ((name, _), candidate) in self.bins.iter().zip(per_feature) {
            if let Some((loss, threshold)) = candidate {
                if loss < best_loss {
                    best_loss = loss;
                    best = Some((name, threshold));
                }
            }
        }
        let Some((name, threshold)) = best else {
            return leaf;
        };
        let (left, right) = sample[name].partition_rows(indices, threshold);
        if left.is_empty() || right.is_empty() {
            return leaf;
        }
        let left = self.grow(sample, criterion, left, depth - 1);
        let right = self.grow(sample, criterion, right, depth - 1);
        match (&left, &right) {
            // The split changes no prediction.
            (ClassNode::Leaf { class: l }, ClassNode::Leaf { class: r }) if l == r => left,
            _ => ClassNode::Branch {
                rule: Splitter::new(name, threshold),
                left: Box::new(left),
                right: Box::new(right),
            },
        }
    }

    /// The least loss over the bin boundaries of the feature `k`, with its
    /// threshold; the first one on a tie.
    fn best_threshold<C: Criterion>(
        &self,
        k: usize,
        sample: &Features,
        criterion: &C,
        indices: &[usize],
        cached: bool,
    ) -> Option<(f64, f64)> {
        let (name, bins) = &self.bins[k];
        let n_class = criterion.n_class();
        let n_bins = bins.as_slice().len();
        let mut sums = vec![0.0; n_bins * n_class];
        let mut present = vec![false; n_bins];
        let mut add = |i: usize, bin: usize| {
            criterion.add(i, &mut sums[bin * n_class..(bin + 1) * n_class]);
            present[bin] = true;
        };
        match cached.then(|| &self.bin_index[k]) {
            Some(BinIndex::Dense(bin_of_row)) => bin_of_row.for_each(indices, add),
            Some(BinIndex::Sparse { bin_of_entry, zero }) => {
                let mut entries = self.features[k].cursor();
                for &i in indices {
                    add(i, entries.entry(i).map_or(*zero, |p| bin_of_entry.get(p)));
                }
            }
            None => {
                let mut feature = sample[name.as_str()].cursor();
                for &i in indices {
                    add(i, bins.index_of(feature.value(i)));
                }
            }
        }
        let occupied: Vec<usize> = (0..n_bins).filter(|&b| present[b]).collect();
        let at = |b: usize| &sums[b * n_class..(b + 1) * n_class];
        // `right[j]` sums the occupied bins after the `j`-th. Summing them,
        // rather than subtracting the left side from the total, keeps sums of
        // nonnegative numbers nonnegative.
        let mut right = vec![vec![0.0; n_class]; occupied.len()];
        for j in (1..occupied.len()).rev() {
            let mut sum = right[j].clone();
            accumulate(&mut sum, at(occupied[j]));
            right[j - 1] = sum;
        }
        let mut left = vec![0.0; n_class];
        let mut best: Option<(f64, f64)> = None;
        for (pair, right) in occupied.windows(2).zip(&right) {
            accumulate(&mut left, at(pair[0]));
            let loss = criterion.split_loss(&left, right);
            if best.is_none_or(|(b, _)| loss < b) {
                let threshold = f64::midpoint(
                    bins.as_slice()[pair[0]].end(),
                    bins.as_slice()[pair[1]].start(),
                );
                best = Some((loss, threshold));
            }
        }
        best
    }
}

/// A node of a [`MulticlassTreeClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ClassNode {
    /// An inner node.
    Branch {
        /// The split rule: values below the threshold go left.
        rule: Splitter,
        /// The child for examples that go left.
        left: Box<Self>,
        /// The child for the other examples.
        right: Box<Self>,
    },
    /// A node without children.
    Leaf {
        /// The class index predicted.
        class: usize,
    },
}

impl ClassNode {
    fn predict_rows(&self, sample: &Features, rows: Vec<usize>, out: &mut [usize]) {
        match self {
            Self::Branch { rule, left, right } => {
                // Same rule as `Splitter::split`: NaN goes right.
                let (l, r) = sample[&rule.feature].partition_rows(rows, rule.threshold);
                left.predict_rows(sample, l, out);
                right.predict_rows(sample, r, out);
            }
            Self::Leaf { class } => rows.into_iter().for_each(|row| out[row] = *class),
        }
    }
}

/// A decision tree that predicts one of `K` classes, the hypothesis of
/// [`MulticlassTree`](crate::MulticlassTree) and
/// [`CostSensitiveTree`](crate::CostSensitiveTree).
///
/// As a [`LabelScorer`] it scores the predicted class 1 and the others 0.
///
/// # Examples
/// ```
/// use miniboosts::{LabelScorer, Multiclass, MulticlassClassifier, Sample, WeakLearner};
/// use miniboosts::MulticlassTreeBuilder;
///
/// let rows = [vec![0.0], vec![1.0], vec![2.0]];
/// let sample = Sample::<Multiclass>::from_dense(&rows, &[0.0, 1.0, 2.0]).unwrap();
/// let tree = MulticlassTreeBuilder::new(&sample).build();
/// let h = tree.produce(&sample, &[1.0 / 3.0; 3]);
/// assert_eq!(h.predict_all(&sample), vec![0, 1, 2]);
/// assert_eq!((h.score(&sample, 1, 1), h.score(&sample, 1, 2)), (1.0, 0.0));
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MulticlassTreeClassifier {
    /// The root node.
    pub root: ClassNode,
}

impl MulticlassClassifier for MulticlassTreeClassifier {
    fn predict(&self, sample: &Features, row: usize) -> usize {
        let mut node = &self.root;
        loop {
            match node {
                ClassNode::Leaf { class } => return *class,
                ClassNode::Branch { rule, left, right } => {
                    node = match rule.split(sample, row) {
                        LeftRight::Left => left,
                        LeftRight::Right => right,
                    }
                }
            }
        }
    }

    fn predict_all(&self, sample: &Features) -> Vec<usize> {
        let n_sample = sample.shape().0;
        let mut out = vec![0; n_sample];
        self.root
            .predict_rows(sample, (0..n_sample).collect(), &mut out);
        out
    }
}

impl LabelScorer for MulticlassTreeClassifier {
    fn score(&self, sample: &Features, row: usize, label: usize) -> f64 {
        f64::from(u8::from(self.predict(sample, row) == label))
    }

    fn scores_all(&self, sample: &Features, n_class: usize) -> Vec<f64> {
        let mut out = vec![0.0; sample.shape().0 * n_class];
        for (row, class) in self.predict_all(sample).into_iter().enumerate() {
            if class < n_class {
                out[row * n_class + class] = 1.0;
            }
        }
        out
    }
}
