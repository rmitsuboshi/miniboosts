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
    Binary, BinaryEncoding, Booster, Classifier, CostMatrix, CostSensitive, DynWeakLearner,
    Features, Label, LabelScorer, Multiclass, MulticlassClassifier, MulticlassEncoding,
    MulticlassTarget, Problem, Real, Regressor, Sample, SampleReader, WeakLearner, Weighted,
};
pub use crate::hypotheses::{
    AdditiveModel, MajorityVote, NaiveAggregation, NormalModel, ScoreLink, WeightedMajority,
    WeightedMedian, WeightedPlurality, WeightedScores,
};
pub use crate::logging::*;
pub use crate::optimization::*;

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

pub use crate::weak_learners::boosted::{BoostedHypothesis, BoostedLearner};
pub use crate::weak_learners::finite_class::{ClassMember, FiniteClass, TableHypothesis};
pub use crate::weak_learners::linear::{
    BoundedLinear, LinearClassifier, LinearOutput, LogisticRegression,
};
pub use crate::weak_learners::multiclass_naive_bayes::{
    MulticlassNaiveBayes, MulticlassNaiveBayesClassifier,
};
pub use crate::weak_learners::naive_bayes::{NaiveBayes, NaiveBayesClassifier};
pub use crate::weak_learners::neural_network::{TwoLayerNetwork, TwoLayerNetworkClassifier};
pub use crate::weak_learners::per_class::{OneClassScorer, PerClass};
pub use crate::weak_learners::rbf::{RbfClassBuilder, RbfHypothesis};
pub use crate::weak_learners::tree::cost_sensitive_tree::{
    CostSensitiveTree, CostSensitiveTreeBuilder,
};
pub use crate::weak_learners::tree::decision_tree::{
    DecisionTree, DecisionTreeBuilder, DecisionTreeClassifier, LeafConfidence, SplitBy, node,
    split_by,
};
pub use crate::weak_learners::tree::multiclass_tree::{
    ClassNode, MulticlassTree, MulticlassTreeBuilder, MulticlassTreeClassifier,
};
pub use crate::weak_learners::tree::regression_tree::{
    RegressionTree, RegressionTreeBuilder, RegressionTreeRegressor,
};
pub use crate::weak_learners::union::{DynClassifier, WeakLearnerUnion};
