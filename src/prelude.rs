//! This module re-exports frequently used structs and traits.
//!
//! `use miniboosts::prelude::*;` imports
//! - the traits [`Booster`], [`WeakLearner`], [`Classifier`], and the file
//!   reader [`SampleReader`];
//! - every booster ([`AdaBoost`], [`AdaBoostV`], [`ArcGv`],
//!   [`BoostByMajority`], [`BrownBoost`], [`CorrectiveErlpBoost`],
//!   [`ErlpBoost`], [`GradientBoosting`] with [`GbmLoss`],
//!   [`GraphSeparationBoosting`], [`LogitBoost`], [`LpBoost`], [`MadaBoost`],
//!   [`MlpBoost`], [`RobustBoost`], [`SmoothBoost`], [`SoftBoost`],
//!   [`SparsiBoost`], [`TotalBoost`]), the sub-sample majorities
//!   [`MajorityOfFive`] and [`LarsenRitzert`], the multi-class boosters
//!   [`AdaBoostM1`], [`AdaBoostM2`], and [`Samme`], and the regression boosters
//!   [`AdaBoostR2`] with [`R2Loss`], [`GradientBoostingRegression`] with
//!   [`RegressionLoss`], and [`NgBoost`];
//! - the weak learners' entry points: the decision tree's
//!   [`DecisionTreeBuilder`], [`SplitBy`], and [`LeafConfidence`], [`FiniteClass`],
//!   [`RbfClassBuilder`], [`BoundedLinear`], [`LogisticRegression`] with
//!   [`LinearOutput`], [`NaiveBayes`], [`RegressionTreeBuilder`],
//!   [`MulticlassTreeBuilder`], [`MulticlassNaiveBayes`],
//!   [`CostSensitiveTreeBuilder`], [`PerClass`],
//!   [`TwoLayerNetwork`], [`WeakLearnerUnion`], and [`BoostedLearner`].
//!
//! It does **not** import [`Sample`](crate::Sample),
//! [`Regressor`](crate::Regressor),
//! [`MulticlassClassifier`](crate::MulticlassClassifier),
//! [`LabelScorer`](crate::LabelScorer), the combined hypotheses
//! ([`WeightedMajority`](crate::WeightedMajority),
//! [`NaiveAggregation`](crate::NaiveAggregation)), or the logging types;
//! import those from the crate root.
//!
//! # Examples
//! ```
//! use std::io::BufReader;
//! use miniboosts::prelude::*;
//! use miniboosts::Sample; // not part of the prelude
//!
//! let csv = b"x,y,class\n-2,0,-1\n-1,1,-1\n-1,-1,-1\n1,0,1\n2,1,1\n1,-1,1\n";
//! let sample = Features::from_reader(BufReader::new(&csv[..]), true)
//!     .unwrap()
//!     .set_target("class").unwrap();
//!
//! // `DecisionTreeBuilder`, `SplitBy`, `AdaBoost`, and the traits providing
//! // `run` (`Booster`) and `predict_all` (`Classifier`) all come from the
//! // prelude.
//! let tree = DecisionTreeBuilder::new(&sample)
//!     .max_depth(1)
//!     .split_by(SplitBy::Entropy)
//!     .build();
//! let f = AdaBoost::init(&sample).tolerance(0.1).run(&tree);
//! assert_eq!(f.predict_all(&sample), vec![-1, -1, -1, 1, 1, 1]);
//!
//! // Any other booster is used the same way, e.g. LPBoost (capping
//! // parameter `nu = 1`, i.e. hard margin).
//! let f = LpBoost::init(&sample).nu(1.0).run(&tree);
//! assert_eq!(f.predict_all(&sample), vec![-1, -1, -1, 1, 1, 1]);
//! ```

pub use crate::core::{
    Binary, Booster, Classifier, Features, Multiclass, Real, SampleReader, WeakLearner, Weighted,
};

pub use crate::boosters::binary::adaboost::AdaBoost;
pub use crate::boosters::binary::adaboostv::AdaBoostV;
pub use crate::boosters::binary::arcgv::ArcGv;
pub use crate::boosters::binary::bbm::BoostByMajority;
pub use crate::boosters::binary::brownboost::BrownBoost;
pub use crate::boosters::binary::corrective_erlpboost::CorrectiveErlpBoost;
pub use crate::boosters::binary::erlpboost::ErlpBoost;
pub use crate::boosters::binary::gradient_boosting::{GbmLoss, GradientBoosting};
pub use crate::boosters::binary::graph_separation_boosting::GraphSeparationBoosting;
pub use crate::boosters::binary::logitboost::LogitBoost;
pub use crate::boosters::binary::lpboost::LpBoost;
pub use crate::boosters::binary::madaboost::MadaBoost;
pub use crate::boosters::binary::mlpboost::MlpBoost;
pub use crate::boosters::binary::robustboost::RobustBoost;
pub use crate::boosters::binary::smoothboost::SmoothBoost;
pub use crate::boosters::binary::softboost::SoftBoost;
pub use crate::boosters::binary::sparsiboost::SparsiBoost;
pub use crate::boosters::binary::subsample_majority::{LarsenRitzert, MajorityOfFive};
pub use crate::boosters::binary::totalboost::TotalBoost;
pub use crate::boosters::multiclass::adaboost_m1::AdaBoostM1;
pub use crate::boosters::multiclass::adaboost_m2::AdaBoostM2;
pub use crate::boosters::multiclass::samme::Samme;
pub use crate::boosters::regression::adaboost_r2::{AdaBoostR2, R2Loss};
pub use crate::boosters::regression::gradient_boosting::{
    GradientBoostingRegression, RegressionLoss,
};
pub use crate::boosters::regression::ngboost::NgBoost;
pub use crate::weak_learners::boosted::BoostedLearner;
pub use crate::weak_learners::finite_class::FiniteClass;
pub use crate::weak_learners::linear::{BoundedLinear, LinearOutput, LogisticRegression};
pub use crate::weak_learners::multiclass_naive_bayes::MulticlassNaiveBayes;
pub use crate::weak_learners::naive_bayes::NaiveBayes;
pub use crate::weak_learners::neural_network::TwoLayerNetwork;
pub use crate::weak_learners::per_class::PerClass;
pub use crate::weak_learners::rbf::RbfClassBuilder;
pub use crate::weak_learners::tree::cost_sensitive_tree::CostSensitiveTreeBuilder;
pub use crate::weak_learners::tree::decision_tree::{DecisionTreeBuilder, LeafConfidence, SplitBy};
pub use crate::weak_learners::tree::multiclass_tree::MulticlassTreeBuilder;
pub use crate::weak_learners::tree::regression_tree::RegressionTreeBuilder;
pub use crate::weak_learners::union::WeakLearnerUnion;
