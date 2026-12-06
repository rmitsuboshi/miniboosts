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
//! | [`Weighted<Binary>`] | `Sample<Binary>` | distribution over the examples | every booster except the two below |
//! | [`Weighted<Real>`] | `Sample<Real>` | weights over the examples | [`GradientBoosting`](crate::GradientBoosting), [`LogitBoost`](crate::LogitBoost), and the regression boosters [`AdaBoostR2`](crate::AdaBoostR2), [`GradientBoostingRegression`](crate::GradientBoostingRegression), [`NgBoost`](crate::NgBoost) |
//!
//! Planned, not implemented: `Weighted<Multiclass>` (AdaBoost.M1, SAMME),
//! `LabelWeighted` (weights over example–label pairs; AdaBoost.MH, M2),
//! `CostSensitive` (a cost matrix; Mukherjee–Schapire), `Pairwise` (a
//! distribution over example pairs; RankBoost), and `Weighted<Ranking>`
//! (RankBoost.B).
//!
//! [`Weighted<Binary>`]: Weighted
//! [`Weighted<Real>`]: Weighted

use crate::core::label::Label;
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
