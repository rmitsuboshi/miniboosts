//! Boosting algorithms, grouped by the task they solve.
//!
//! Every booster implements [`Booster`](crate::core::Booster): it is built
//! from a training [`Sample`](crate::core::Sample) with `init`, configured
//! with builder methods, and trained with
//! [`Booster::run`](crate::core::Booster::run). The weak learners it accepts
//! are fixed by the problem it poses ([`Booster::Problem`](crate::core::Booster::Problem)).
//!
//! - [`binary`]: binary classification with labels `-1` and `+1`.
//! - [`multiclass`]: classification with `K` classes.
//! - [`regression`]: regression with real-valued targets.
//!
//! All boosters are also exported at the crate root and in the prelude.

pub mod binary;
pub(crate) mod line_search;
pub mod multiclass;
pub mod regression;
