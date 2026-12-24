//! Tree weak learners, which share the binning of feature values
//! ([`crate::core::binning`]) and the split rules ([`crate::core::tree`]):
//! - [`decision_tree`]: a weighted classification tree;
//! - [`regression_tree`]: a weighted least-squares regression tree for the
//!   boosters that fit real-valued responses;
//! - [`multiclass_tree`]: a weighted classification tree for `K` classes;
//! - [`cost_sensitive_tree`]: a tree that minimizes a cost per example and
//!   class.

mod class_tree;
pub mod cost_sensitive_tree;
pub mod decision_tree;
pub mod multiclass_tree;
pub mod regression_tree;
