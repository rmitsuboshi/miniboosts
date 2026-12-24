#[path = "support/mod.rs"]
mod support;

use miniboosts::DecisionTreeBuilder;
use miniboosts::TotalBoost;

#[test]
fn learns_separable_sample() {
    let sample = support::separable_sample();
    let learner = DecisionTreeBuilder::new(&sample).max_depth(1).build();
    let booster = TotalBoost::init(&sample).tolerance(0.01);
    support::check_training(booster, &learner, &sample, 0.0);
}

#[test]
fn conflicting_labels_stop_with_a_finite_model() {
    use miniboosts::{Booster, Classifier, Features};
    use std::io::{BufReader, Cursor};
    // Identical features with opposite labels cannot be separated.
    let sample = Features::from_reader(BufReader::new(Cursor::new("x,class\n0,-1\n0,1\n")), true)
        .unwrap()
        .set_target("class")
        .unwrap();
    let learner = DecisionTreeBuilder::new(&sample).max_depth(1).build();
    let mut booster = TotalBoost::init(&sample).tolerance(0.01);
    booster.preprocess();
    assert!((1..=10).any(|i| booster.boost(&learner, i).is_break()));
    let model = booster.postprocess();
    assert!((0..2).all(|row| model.confidence(&sample, row).is_finite()));
    let errors = model
        .predict_all(&sample)
        .iter()
        .zip(sample.target())
        .filter(|(prediction, target)| **prediction as f64 != **target)
        .count();
    assert_eq!(errors, 1);
}

/// The web demo's "Outliers" data with stumps, where SoftBoost's soft-margin
/// LP once ended at `AlmostSolved` and panicked; this booster shares
/// `soft_margin_optimization` for its snapshots or final weights.
#[test]
fn outliers_snapshots_are_finite() {
    let sample = support::outliers_sample();
    let learner = DecisionTreeBuilder::new(&sample).max_depth(1).build();
    let booster = TotalBoost::init(&sample).tolerance(0.01);
    support::check_snapshots(booster, &learner, &sample, 300);
}
