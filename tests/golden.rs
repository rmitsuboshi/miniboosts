//! Golden outputs: every booster and weak learner, trained on a fixed part of
//! the German credit data and evaluated on another, must reproduce the
//! recorded predictions and confidences bit for bit.
//!
//! The fixtures in `tests/golden/` were recorded before the task-typed
//! refactor. They pin today's numerical behavior: a change in any value is a
//! change in an algorithm, not in its types. Regenerate them only for an
//! intended numerical change, with
//! `MINIBOOSTS_BLESS=1 cargo test --release --test golden`.
//!
//! The values pass through `f64::exp`, `ln` and friends, which come from the
//! platform's libm, so their last bits differ between operating systems. The
//! fixtures were recorded on `aarch64-apple-darwin` and the tests run only
//! there (CI's `macos-latest` runner); elsewhere they are ignored.
use miniboosts::prelude::*;
use miniboosts::{Classifier, Regressor, Sample};
use serde_json::{Value, json};
use std::path::PathBuf;

const TRAIN: std::ops::Range<usize> = 0..200;
const EVAL: std::ops::Range<usize> = 200..300;
const ROUNDS: usize = 20;

fn german() -> Sample {
    SampleReader::default()
        .file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/german.csv"
        ))
        .has_header(true)
        .target_feature("class")
        .read()
        .unwrap()
}

fn data() -> (Sample, Sample) {
    let sample = german();
    let rows = |r: std::ops::Range<usize>| r.collect::<Vec<_>>();
    (
        sample.select_rows(&rows(TRAIN)),
        sample.select_rows(&rows(EVAL)),
    )
}

fn fixture(case: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(format!("{case}.json"))
}

fn hex(values: &[f64]) -> Vec<String> {
    values
        .iter()
        .map(|v| format!("{:016x}", v.to_bits()))
        .collect()
}

/// Writes the fixture under `MINIBOOSTS_BLESS=1`; otherwise compares with it.
fn check(case: &str, predict: Vec<i64>, values: Vec<f64>) {
    let got = json!({ "predict": predict, "values": hex(&values) });
    let path = fixture(case);
    if std::env::var_os("MINIBOOSTS_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let text = serde_json::to_string_pretty(&got).unwrap();
        std::fs::write(&path, text + "\n").unwrap();
        return;
    }
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{case}: missing fixture {}: {e}", path.display()));
    let want: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        got["predict"], want["predict"],
        "{case}: predictions differ"
    );
    assert_eq!(got["values"], want["values"], "{case}: values differ");
}

fn check_classifier<H: Classifier>(case: &str, f: &H, eval: &Sample) {
    check(case, f.predict_all(eval), f.confidence_all(eval));
}

fn tree(train: &Sample) -> impl WeakLearner<Hypothesis = miniboosts::DecisionTreeClassifier> + '_ {
    DecisionTreeBuilder::new(train).max_depth(2).build()
}

fn regression_tree(train: &Sample) -> miniboosts::RegressionTree {
    RegressionTreeBuilder::new(train).max_depth(2).build()
}

macro_rules! booster_case {
    ($name:ident, $booster:expr) => {
        #[cfg_attr(
            not(all(target_arch = "aarch64", target_os = "macos")),
            ignore = "fixtures are bit patterns recorded on aarch64-apple-darwin"
        )]
        #[test]
        fn $name() {
            let (train, eval) = data();
            let learner = tree(&train);
            #[allow(clippy::redundant_closure_call)]
            let f = ($booster)(&train).run(&learner);
            check_classifier(stringify!($name), &f, &eval);
        }
    };
}

booster_case!(adaboost, |s| AdaBoost::init(s).force_quit_at(ROUNDS));
booster_case!(adaboostv, |s| AdaBoostV::init(s).force_quit_at(ROUNDS));
booster_case!(arcgv, |s| ArcGv::init(s).force_quit_at(ROUNDS));
booster_case!(bbm, |s| BoostByMajority::init(s).gamma(0.2).tolerance(0.1));
booster_case!(brownboost, |s| BrownBoost::init(s)
    .tolerance(0.2)
    .force_quit_at(ROUNDS));
booster_case!(corrective_erlpboost, |s| CorrectiveErlpBoost::init(s)
    .tolerance(0.1)
    .nu(10.0));
booster_case!(erlpboost, |s| ErlpBoost::init(s).tolerance(0.1).nu(10.0));
booster_case!(graph_separation_boosting, GraphSeparationBoosting::init);
booster_case!(lpboost, |s| LpBoost::init(s).tolerance(0.1).nu(10.0));
booster_case!(madaboost, |s| MadaBoost::init(s).force_quit_at(ROUNDS));
booster_case!(mlpboost, |s| MlpBoost::init(s).tolerance(0.1).nu(10.0));
booster_case!(robustboost, |s| RobustBoost::init(s)
    .tolerance(0.2)
    .theta(0.1)
    .force_quit_at(ROUNDS));
booster_case!(smoothboost, |s| SmoothBoost::init(s).kappa(0.1).gamma(0.1));
booster_case!(softboost, |s| SoftBoost::init(s).tolerance(0.1).nu(10.0));
booster_case!(sparsiboost, |s| SparsiBoost::init(s)
    .n_hypotheses(5)
    .seed(42));
booster_case!(totalboost, |s| TotalBoost::init(s).tolerance(0.1));
booster_case!(majority_of_five, |s| MajorityOfFive::init(s)
    .seed(3)
    .booster(|part, w| AdaBoost::init(part).force_quit_at(8).run(w)));
booster_case!(larsen_ritzert, |s| LarsenRitzert::init(s)
    .seed(3)
    .max_subsamples(9)
    .booster(|part, w| AdaBoost::init(part).force_quit_at(8).run(w)));

#[cfg_attr(
    not(all(target_arch = "aarch64", target_os = "macos")),
    ignore = "fixtures are bit patterns recorded on aarch64-apple-darwin"
)]
#[test]
fn logitboost() {
    let (train, eval) = data();
    let f = LogitBoost::init(&train)
        .force_quit_at(ROUNDS)
        .run(&regression_tree(&train));
    check_classifier("logitboost", &f, &eval);
}

fn gbm(case: &str, loss: GbmLoss) {
    let (train, eval) = data();
    let f = GradientBoosting::init(&train)
        .loss(loss)
        .force_quit_at(ROUNDS)
        .run(&regression_tree(&train));
    check_classifier(case, &f, &eval);
}

#[cfg_attr(
    not(all(target_arch = "aarch64", target_os = "macos")),
    ignore = "fixtures are bit patterns recorded on aarch64-apple-darwin"
)]
#[test]
fn gbm_logistic() {
    gbm("gbm_logistic", GbmLoss::Logistic);
}

#[cfg_attr(
    not(all(target_arch = "aarch64", target_os = "macos")),
    ignore = "fixtures are bit patterns recorded on aarch64-apple-darwin"
)]
#[test]
fn gbm_exponential() {
    gbm("gbm_exponential", GbmLoss::Exponential);
}

#[cfg_attr(
    not(all(target_arch = "aarch64", target_os = "macos")),
    ignore = "fixtures are bit patterns recorded on aarch64-apple-darwin"
)]
#[test]
fn gbm_squared() {
    gbm("gbm_squared", GbmLoss::Squared);
}

fn ada<W>(case: &str, train: &Sample, eval: &Sample, learner: &W)
where
    W: WeakLearner,
    W::Hypothesis: Classifier + Clone,
{
    let f = AdaBoost::init(train).force_quit_at(ROUNDS).run(learner);
    check_classifier(case, &f, eval);
}

#[cfg_attr(
    not(all(target_arch = "aarch64", target_os = "macos")),
    ignore = "fixtures are bit patterns recorded on aarch64-apple-darwin"
)]
#[test]
fn ada_naive_bayes() {
    let (train, eval) = data();
    ada("ada_naive_bayes", &train, &eval, &NaiveBayes::new());
}

#[cfg_attr(
    not(all(target_arch = "aarch64", target_os = "macos")),
    ignore = "fixtures are bit patterns recorded on aarch64-apple-darwin"
)]
#[test]
fn ada_bounded_linear() {
    let (train, eval) = data();
    ada("ada_bounded_linear", &train, &eval, &BoundedLinear::new());
}

#[cfg_attr(
    not(all(target_arch = "aarch64", target_os = "macos")),
    ignore = "fixtures are bit patterns recorded on aarch64-apple-darwin"
)]
#[test]
fn ada_logistic_regression() {
    let (train, eval) = data();
    let learner = LogisticRegression::new().output(LinearOutput::Sign);
    ada("ada_logistic_regression", &train, &eval, &learner);
}

#[cfg_attr(
    not(all(target_arch = "aarch64", target_os = "macos")),
    ignore = "fixtures are bit patterns recorded on aarch64-apple-darwin"
)]
#[test]
fn ada_rbf() {
    let (train, eval) = data();
    let learner = RbfClassBuilder::new(&train)
        .bandwidth(6.0)
        .centers((0..40).collect())
        .build();
    ada("ada_rbf", &train, &eval, &learner);
}

#[cfg_attr(
    not(all(target_arch = "aarch64", target_os = "macos")),
    ignore = "fixtures are bit patterns recorded on aarch64-apple-darwin"
)]
#[test]
fn ada_two_layer_network() {
    let (train, eval) = data();
    let learner = TwoLayerNetwork::new(4).iterations(50).seed(1);
    ada("ada_two_layer_network", &train, &eval, &learner);
}

#[cfg_attr(
    not(all(target_arch = "aarch64", target_os = "macos")),
    ignore = "fixtures are bit patterns recorded on aarch64-apple-darwin"
)]
#[test]
fn ada_union() {
    let (train, eval) = data();
    let learner = WeakLearnerUnion::new()
        .with(DecisionTreeBuilder::new(&train).max_depth(1).build())
        .with(NaiveBayes::new());
    ada("ada_union", &train, &eval, &learner);
}

#[cfg_attr(
    not(all(target_arch = "aarch64", target_os = "macos")),
    ignore = "fixtures are bit patterns recorded on aarch64-apple-darwin"
)]
#[test]
fn ada_boosted_learner() {
    let (train, eval) = data();
    let learner = BoostedLearner::new(
        |s: &Sample, w| AdaBoost::init(s).force_quit_at(5).run(w),
        DecisionTreeBuilder::new(&train).max_depth(1).build(),
    )
    .seed(7);
    ada("ada_boosted_learner", &train, &eval, &learner);
}

#[cfg_attr(
    not(all(target_arch = "aarch64", target_os = "macos")),
    ignore = "fixtures are bit patterns recorded on aarch64-apple-darwin"
)]
#[test]
fn regression_tree_alone() {
    let (train, eval) = data();
    let m = train.shape().0;
    let targets = train.with_target::<miniboosts::Real>(train.target().clone());
    let h = regression_tree(&train).produce(&targets, &vec![1.0 / m as f64; m]);
    check("regression_tree", Vec::new(), h.predict_all(&eval));
}
