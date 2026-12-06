//! Boosters for regression: real-valued targets
//! ([`Sample<Real>`](crate::Sample)), output a [`Regressor`](crate::Regressor).
//!
//! | Booster | Weak learner sees | Output | Source |
//! |---|---|---|---|
//! | [`AdaBoostR2`](adaboost_r2::AdaBoostR2) | targets `y`, a distribution | [`WeightedMedian`](crate::WeightedMedian) | Drucker (1997) |
//! | [`GradientBoostingRegression`](gradient_boosting::GradientBoostingRegression) | pseudo-residuals, uniform weights on the (sub)sample | [`AdditiveModel`](crate::AdditiveModel) | Friedman (2001, 2002) |
//! | [`NgBoost`](ngboost::NgBoost) | natural gradients of the log score for `μ` and `log σ`, uniform weights | [`NormalModel`](crate::NormalModel) | Duan et al. (2020) |
//!
//! All pose [`Weighted<Real>`](crate::Weighted): any weak learner that fits
//! weighted real targets, such as
//! [`RegressionTree`](crate::weak_learners::tree::regression_tree::RegressionTree).

pub mod adaboost_r2;
pub mod gradient_boosting;
pub mod ngboost;
