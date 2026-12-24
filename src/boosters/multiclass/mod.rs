//! Boosters for classification with `K ≥ 2` classes
//! ([`Sample<Multiclass>`](crate::Sample)).
//!
//! | Booster | Weak learner sees | Output | Source |
//! |---|---|---|---|
//! | [`AdaBoostM1`](adaboost_m1::AdaBoostM1) | a distribution over the examples | [`WeightedPlurality`](crate::WeightedPlurality) | Freund and Schapire (1997) |
//! | [`AdaBoostM2`](adaboost_m2::AdaBoostM2) | costs of the labels | [`WeightedScores`](crate::WeightedScores) | Freund and Schapire (1997) |
//! | [`Samme`](samme::Samme) | a distribution over the examples | [`WeightedPlurality`](crate::WeightedPlurality) | Zhu et al. (2009) |
//!
//! They need different weak learners: AdaBoost.M1 an error below `1/2`, SAMME one
//! below `1 - 1/K` (with no guarantee on the training error), and AdaBoost.M2 a
//! pseudo-loss below `1/2`, for which the weak learner must take costs.

pub mod adaboost_m1;
pub mod adaboost_m2;
mod discrete;
pub mod samme;
