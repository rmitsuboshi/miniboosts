#![warn(missing_docs)]
#![doc = include_str!("../README.md")]
#![doc = include_str!("../docs/logging.md")]

pub mod boosters;
pub mod core;
pub mod hypotheses;
pub mod logging;
pub mod optimization;
pub mod weak_learners;

pub mod prelude;

pub use crate::core::{
    Binary, BinaryEncoding, Booster, Classifier, DynWeakLearner, Features, Label, Problem, Real,
    Regressor, Sample, SampleReader, WeakLearner, Weighted,
};
pub use crate::hypotheses::{
    AdditiveModel, MajorityVote, NaiveAggregation, ScoreLink, WeightedMajority,
};
pub use crate::logging::*;
pub use crate::optimization::*;

pub use crate::boosters::adaboost::AdaBoost;
pub use crate::boosters::adaboostv::AdaBoostV;
pub use crate::boosters::arcgv::ArcGv;
pub use crate::boosters::bbm::BoostByMajority;
pub use crate::boosters::brownboost::BrownBoost;
pub use crate::boosters::corrective_erlpboost::CorrectiveErlpBoost;
pub use crate::boosters::erlpboost::ErlpBoost;
pub use crate::boosters::gradient_boosting::{GbmLoss, GradientBoosting};
pub use crate::boosters::graph_separation_boosting::GraphSeparationBoosting;
pub use crate::boosters::logitboost::LogitBoost;
pub use crate::boosters::lpboost::LpBoost;
pub use crate::boosters::madaboost::MadaBoost;
pub use crate::boosters::mlpboost::MlpBoost;
pub use crate::boosters::robustboost::RobustBoost;
pub use crate::boosters::smoothboost::SmoothBoost;
pub use crate::boosters::softboost::SoftBoost;
pub use crate::boosters::sparsiboost::SparsiBoost;
pub use crate::boosters::subsample_majority::{LarsenRitzert, MajorityOfFive};
pub use crate::boosters::totalboost::TotalBoost;

pub use crate::weak_learners::boosted::{BoostedHypothesis, BoostedLearner};
pub use crate::weak_learners::finite_class::{ClassMember, FiniteClass, TableHypothesis};
pub use crate::weak_learners::linear::{
    BoundedLinear, LinearClassifier, LinearOutput, LogisticRegression,
};
pub use crate::weak_learners::naive_bayes::{NaiveBayes, NaiveBayesClassifier};
pub use crate::weak_learners::neural_network::{TwoLayerNetwork, TwoLayerNetworkClassifier};
pub use crate::weak_learners::rbf::{RbfClassBuilder, RbfHypothesis};
pub use crate::weak_learners::tree::decision_tree::{
    DecisionTree, DecisionTreeBuilder, DecisionTreeClassifier, LeafConfidence, SplitBy, node,
    split_by,
};
pub use crate::weak_learners::tree::regression_tree::{
    RegressionTree, RegressionTreeBuilder, RegressionTreeRegressor,
};
pub use crate::weak_learners::union::{DynClassifier, WeakLearnerUnion};
