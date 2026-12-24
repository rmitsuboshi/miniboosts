//! Combined hypotheses returned by the boosters.
//!
//! - [`WeightedMajority`]: an owned weighted vote `Σ_t w_t h_t(x)`, returned
//!   by every booster except [`GraphSeparationBoosting`](crate::boosters::binary::graph_separation_boosting::GraphSeparationBoosting).
//! - [`RefWeightedMajority`]: the same weighted vote over borrowed slices.
//! - [`AdditiveModel`]: an additive model `c_0 + Σ_t c_t f_t(x)` of real-valued
//!   hypotheses, returned by [`GradientBoosting`](crate::GradientBoosting)
//!   and [`LogitBoost`](crate::LogitBoost).
//! - [`MajorityVote`]: an unweighted vote of predicted labels, returned by
//!   [`BoostByMajority`](crate::BoostByMajority).
//! - [`WeightedMedian`]: the weighted median returned by
//!   [`AdaBoostR2`](crate::AdaBoostR2).
//! - [`WeightedPlurality`]: a weighted vote over `K` classes, returned by
//!   [`AdaBoostM1`](crate::AdaBoostM1) and [`Samme`](crate::Samme).
//! - [`WeightedScores`]: a weighted sum of label scores, returned by
//!   [`AdaBoostM2`](crate::AdaBoostM2).
//! - [`NormalModel`]: the Normal predictive distribution returned by
//!   [`NgBoost`](crate::NgBoost).
//! - [`NaiveAggregation`]: the lookup rule returned by
//!   [`GraphSeparationBoosting`](crate::boosters::binary::graph_separation_boosting::GraphSeparationBoosting).

pub mod additive_model;
pub mod majority_vote;
pub mod naive_aggregation;
pub mod normal_model;
pub mod weighted_majority;
pub mod weighted_median;
pub mod weighted_plurality;
pub mod weighted_scores;

pub use additive_model::{AdditiveModel, ScoreLink};
pub use majority_vote::MajorityVote;
pub use naive_aggregation::NaiveAggregation;
pub use normal_model::NormalModel;
pub use weighted_majority::{RefWeightedMajority, WeightedMajority};
pub use weighted_median::WeightedMedian;
pub use weighted_plurality::WeightedPlurality;
pub use weighted_scores::WeightedScores;
