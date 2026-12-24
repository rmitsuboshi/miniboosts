//! Problems: what a booster asks of its weak learner in each round.
//!
//! A problem names a label type (the [`Sample`](crate::Sample) the weak
//! learner receives) and a feedback type (what else it receives, e.g. a
//! distribution over the examples). A weak learner implements
//! [`WeakLearner<P>`](crate::WeakLearner) for each problem `P` it solves, and
//! a booster names the one problem it poses
//! ([`Booster::Problem`](crate::Booster::Problem)), so a booster and a weak
//! learner fit together exactly when the compiler accepts them.
//!
//! | Problem | Sample | Feedback | Posed by |
//! |---|---|---|---|
//! | [`Weighted<Binary>`] | `Sample<Binary>` | distribution over the examples | the binary boosters except the two below |
//! | [`Weighted<Real>`] | `Sample<Real>` | weights over the examples | [`GradientBoosting`](crate::GradientBoosting), [`LogitBoost`](crate::LogitBoost), and the regression boosters [`AdaBoostR2`](crate::AdaBoostR2), [`GradientBoostingRegression`](crate::GradientBoostingRegression), [`NgBoost`](crate::NgBoost) |
//! | [`Weighted<Multiclass>`] | `Sample<Multiclass>` | distribution over the examples | [`AdaBoostM1`](crate::AdaBoostM1), [`Samme`](crate::Samme) |
//! | [`CostSensitive`] | `Sample<Multiclass>` | [`CostMatrix`] | [`AdaBoostM2`](crate::AdaBoostM2) |
//!
//! There are two multi-class problems because a distribution over the examples
//! is not enough in general: Mukherjee and Schapire (2013) characterize when
//! boosting is possible by costs of (example, label) pairs.
//!
//! A weak-learner type of this crate implements one problem. With two, the
//! compiler could not infer the problem of a direct call of
//! [`WeakLearner::produce`](crate::WeakLearner::produce).
//!
//! Planned, not implemented: `Hinted` (a distribution over the examples and a
//! list of candidate labels for each; Brukhim et al., 2023), `Pairwise` (a
//! distribution over example pairs; RankBoost), and `Weighted<Ranking>`
//! (RankBoost.B).
//!
//! [`Weighted<Multiclass>`]: Weighted
//! [`Weighted<Binary>`]: Weighted
//! [`Weighted<Real>`]: Weighted

use crate::core::cost_matrix::CostMatrix;
use crate::core::label::{Label, Multiclass};
use std::marker::PhantomData;

/// What a booster hands its weak learner each round: a
/// [`Sample<Self::Label>`](crate::Sample) and a [`Problem::Feedback`].
///
/// A problem is a marker type, never constructed.
pub trait Problem {
    /// The label type of the sample the weak learner receives.
    type Label: Label;
    /// What the weak learner receives besides the sample.
    type Feedback: ?Sized;
}

/// A sample of label type `L` with one nonnegative weight per example.
///
/// Binary boosters pass a probability vector (the distribution `d_t` of the
/// boosting literature); gradient boosting passes uniform weights.
///
/// # Examples
/// A weak learner for this problem implements
/// `WeakLearner<Weighted<Binary>>`, which is also the default
/// `WeakLearner` (`impl WeakLearner for ...`).
/// ```
/// use miniboosts::{Binary, Classifier, Features, Sample, WeakLearner, Weighted};
///
/// struct Positive;
/// impl Classifier for Positive {
///     fn confidence(&self, _: &Features, _: usize) -> f64 {
///         1.0
///     }
/// }
///
/// struct AlwaysPositive;
/// impl WeakLearner<Weighted<Binary>> for AlwaysPositive {
///     type Hypothesis = Positive;
///     fn produce(&self, _: &Sample<Binary>, _: &[f64]) -> Positive {
///         Positive
///     }
/// }
/// # let sample = Sample::dummy(2);
/// # assert_eq!(AlwaysPositive.produce(&sample, &[0.5, 0.5]).predict(&sample, 0), 1);
/// ```
pub struct Weighted<L>(PhantomData<L>);

impl<L: Label> Problem for Weighted<L> {
    type Label = L;
    type Feedback = [f64];
}

/// A multi-class sample with a cost for every example and class
/// ([`CostMatrix`]).
///
/// The weak learner looks for a hypothesis with a small total cost
/// `Σ_i Σ_l C(i,l) h(x_i,l)`, where `h` is a
/// [`LabelScorer`](crate::LabelScorer); for a classifier this is
/// `Σ_i C(i, h(x_i))`. This is the framework of Indraneel Mukherjee and
/// Robert E. Schapire, *A Theory of Multiclass Boosting*, JMLR 14, 2013
/// ([paper](https://jmlr.org/papers/v14/mukherjee13a.html)), stated there for
/// classifiers. Which matrices occur and how small the cost must be is up to the
/// booster; the weak learner only minimizes.
///
/// # Examples
/// ```
/// use miniboosts::prelude::*;
/// use miniboosts::{CostMatrix, CostSensitive, Features, LabelScorer, Sample};
///
/// /// Scores one class by 1, whatever the example.
/// struct Always(usize);
/// impl LabelScorer for Always {
///     fn score(&self, _: &Features, _: usize, label: usize) -> f64 {
///         f64::from(u8::from(label == self.0))
///     }
/// }
///
/// struct CheapestClass;
/// impl WeakLearner<CostSensitive> for CheapestClass {
///     type Hypothesis = Always;
///     fn produce(&self, _: &Sample<Multiclass>, costs: &CostMatrix) -> Always {
///         let total = |l: usize| (0..costs.n_examples()).map(|i| costs.row(i)[l]).sum::<f64>();
///         let least = (0..costs.n_class()).min_by(|&a, &b| total(a).total_cmp(&total(b)));
///         Always(least.unwrap())
///     }
/// }
///
/// let sample = Sample::<Multiclass>::from_dense(&[vec![0.0], vec![1.0]], &[0.0, 1.0]).unwrap();
/// let costs = CostMatrix::new(vec![0.0, 2.0, 1.0, 0.0], 2).unwrap();
/// assert_eq!(CheapestClass.produce(&sample, &costs).score(&sample, 0, 0), 1.0);
/// ```
pub struct CostSensitive;

impl Problem for CostSensitive {
    type Label = Multiclass;
    type Feedback = CostMatrix;
}
