//! The logger runs any booster, not only those posing `Weighted<Binary>`.
use miniboosts::prelude::*;
use miniboosts::{Classifier, LoggerBuilder, LoggingSoftMarginObjective, Sample};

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

fn zero_one<H: Classifier>(sample: &Sample, f: &H) -> f64 {
    let wrong = f
        .predict_all(sample)
        .iter()
        .zip(sample.target())
        .filter(|&(&p, &y)| p as f64 != y)
        .count();
    wrong as f64 / sample.shape().0 as f64
}

#[test]
fn logs_gradient_boosting() {
    let sample = german();
    let train = sample.select_rows(&(0..200).collect::<Vec<_>>());
    let test = sample.select_rows(&(200..300).collect::<Vec<_>>());
    let tree = RegressionTreeBuilder::new(&train).max_depth(2).build();
    let booster = GradientBoosting::init(&train).force_quit_at(4);
    let mut logger = LoggerBuilder::new()
        .booster(booster)
        .weak_learner(tree)
        .train_sample(&train)
        .test_sample(&test)
        .objective_function(LoggingSoftMarginObjective::new(1.0))
        .loss_function(zero_one)
        .print_every(usize::MAX)
        .build();
    let path = std::env::temp_dir().join(format!("miniboosts-log-gbm-{}.csv", std::process::id()));
    let f = logger.run(&path).unwrap();
    let csv = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let rows: Vec<&str> = csv.lines().collect();
    assert_eq!(rows[0], "ObjectiveValue,TrainLoss,TestLoss,Time");
    // Four rounds, then the call that signals the stop, which is logged too.
    assert_eq!(rows.len(), 1 + 5);
    // The logged run returns the same classifier as an unlogged one.
    let tree = RegressionTreeBuilder::new(&train).max_depth(2).build();
    let g = GradientBoosting::init(&train).force_quit_at(4).run(&tree);
    assert_eq!(f.confidence_all(&test), g.confidence_all(&test));
}
