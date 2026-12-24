//! [`CostMatrix`]: the feedback of the problem
//! [`CostSensitive`](crate::CostSensitive).

use crate::core::label::MulticlassTarget;

/// A cost `C(i, l)` for every example `i` and class `l`.
///
/// A weak learner for [`CostSensitive`](crate::CostSensitive) minimizes
/// `Σ_i Σ_l C(i,l) h(x_i,l)`; for a classifier, `h(x,l) = [h(x) = l]`, this is
/// the total cost `Σ_i C(i, h(x_i))` (Mukherjee and Schapire, 2013). Costs may
/// have any sign. Boosters that keep weights of another form turn them into
/// costs:
///
/// | Weights | `C(i, y_i)` | `C(i, l)`, `l ≠ y_i` | Constructor |
/// |---|---|---|---|
/// | `p` over the examples | `0` | `p_i` | [`from_examples`](Self::from_examples) |
/// | `d` over the wrong labels (AdaBoost.M2) | `-Σ_l d(i,l)` | `d(i,l)` | [`from_wrong_labels`](Self::from_wrong_labels) |
/// | `D` over all labels | `-D(i,y_i)` | `D(i,l)` | [`from_label_weights`](Self::from_label_weights) |
///
/// Adding a constant to a row changes the total cost of all classifiers
/// equally, but not that of all [`LabelScorer`](crate::LabelScorer)s, so
/// `from_examples` is meant for classifiers only.
///
/// # Examples
/// ```
/// use miniboosts::{CostMatrix, MulticlassTarget};
///
/// let y = MulticlassTarget::new(vec![0, 2], 3).unwrap();
/// let costs = CostMatrix::from_examples(&y, &[0.25, 0.75]);
/// assert_eq!(costs.row(0), &[0.0, 0.25, 0.25]);
/// assert_eq!(costs.row(1), &[0.75, 0.75, 0.0]);
///
/// let costs = CostMatrix::from_wrong_labels(&y, &[0.0, 0.5, 0.25, 0.125, 0.125, 0.0]);
/// assert_eq!(costs.row(0), &[-0.75, 0.5, 0.25]);
/// assert_eq!(costs.row(1), &[0.125, 0.125, -0.25]);
///
/// let costs = CostMatrix::from_label_weights(&y, &[0.5, 0.0, 0.0, 0.25, 0.0, 0.25]);
/// assert_eq!(costs.row(0), &[-0.5, 0.0, 0.0]);
/// assert_eq!(costs.row(1), &[0.25, 0.0, -0.25]);
///
/// assert!(CostMatrix::new(vec![0.0, f64::NAN], 2).is_err());
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct CostMatrix {
    costs: Vec<f64>,
    n_class: usize,
}

impl CostMatrix {
    /// Makes a matrix from its rows, one after the other: `C(i, l)` is
    /// `costs[i * n_class + l]`.
    ///
    /// # Errors
    /// Returns an error if `n_class` is zero, `costs` does not consist of
    /// whole rows, or a cost is not finite.
    ///
    /// # Examples
    /// See [`CostMatrix`].
    pub fn new(costs: Vec<f64>, n_class: usize) -> Result<Self, String> {
        if n_class == 0 || costs.len() % n_class != 0 {
            return Err(format!(
                "{} costs do not form rows of {n_class} classes",
                costs.len()
            ));
        }
        if costs.iter().any(|c| !c.is_finite()) {
            return Err("costs must be finite".into());
        }
        Ok(Self { costs, n_class })
    }

    /// Costs `weights[i]` for every wrong label of the example `i`, so that a
    /// classifier's total cost is its weighted error. For classifiers only.
    ///
    /// # Panics
    /// Panics if there is not one finite nonnegative weight per example.
    ///
    /// # Examples
    /// See [`CostMatrix`].
    pub fn from_examples(target: &MulticlassTarget, weights: &[f64]) -> Self {
        assert_eq!(
            weights.len(),
            target.labels().len(),
            "one weight per example"
        );
        let n_class = target.n_class();
        let pairs = weights
            .iter()
            .flat_map(|w| std::iter::repeat_n(*w, n_class));
        let mut matrix = Self::checked(pairs.collect(), n_class);
        for (row, &y) in matrix.costs.chunks_mut(n_class).zip(target.labels()) {
            row[y] = 0.0;
        }
        matrix
    }

    /// Makes the costs of weights over (example, wrong label) pairs:
    /// `Σ_i Σ_l C(i,l) h(x_i,l) = Σ_i Σ_{l ≠ y_i} d(i,l) (h(x_i,l) - h(x_i,y_i))`.
    ///
    /// `weights[i * n_class + l]` is `d(i, l)`; `d(i, y_i)` must be zero.
    ///
    /// # Panics
    /// Panics if there is not one finite nonnegative weight per pair, or if a
    /// correct label has a weight.
    ///
    /// # Examples
    /// See [`CostMatrix`].
    pub fn from_wrong_labels(target: &MulticlassTarget, weights: &[f64]) -> Self {
        let mut matrix = Self::pairs(target, weights);
        for (row, &y) in matrix
            .costs
            .chunks_mut(target.n_class())
            .zip(target.labels())
        {
            assert!(row[y] == 0.0, "a correct label must have weight zero");
            row[y] = -row.iter().sum::<f64>();
        }
        matrix
    }

    /// Makes the costs of weights over all (example, label) pairs:
    /// `C(i,l) = D(i,l)` for a wrong label and `-D(i,l)` for the correct one.
    ///
    /// `weights[i * n_class + l]` is `D(i, l)`.
    ///
    /// # Panics
    /// Panics if there is not one finite nonnegative weight per pair.
    ///
    /// # Examples
    /// See [`CostMatrix`].
    pub fn from_label_weights(target: &MulticlassTarget, weights: &[f64]) -> Self {
        let mut matrix = Self::pairs(target, weights);
        for (row, &y) in matrix
            .costs
            .chunks_mut(target.n_class())
            .zip(target.labels())
        {
            row[y] = -row[y];
        }
        matrix
    }

    fn pairs(target: &MulticlassTarget, weights: &[f64]) -> Self {
        assert_eq!(
            weights.len(),
            target.labels().len() * target.n_class(),
            "one weight per example and class"
        );
        Self::checked(weights.to_vec(), target.n_class())
    }

    fn checked(costs: Vec<f64>, n_class: usize) -> Self {
        assert!(
            costs.iter().all(|w| w.is_finite() && *w >= 0.0),
            "weights must be finite and nonnegative"
        );
        assert!(n_class > 0, "costs need at least one class");
        Self { costs, n_class }
    }

    /// Returns the costs `C(i, ·)` of the example `i`, one per class.
    ///
    /// # Panics
    /// Panics if `i` is out of range.
    pub fn row(&self, i: usize) -> &[f64] {
        &self.costs[i * self.n_class..(i + 1) * self.n_class]
    }

    /// Returns the number of examples.
    pub fn n_examples(&self) -> usize {
        self.costs.len() / self.n_class
    }

    /// Returns the number of classes.
    pub fn n_class(&self) -> usize {
        self.n_class
    }
}
