//! A decision tree caches the bins of the features it was built on. A sample
//! that shares those features but has other labels (`Sample::with_target`)
//! must give the same tree as a freshly built learner, i.e. the cache must
//! not carry the builder's labels.
use miniboosts::prelude::*;
use miniboosts::{Binary, Classifier, Sample};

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

fn bits(values: Vec<f64>) -> Vec<u64> {
    values.into_iter().map(f64::to_bits).collect()
}

#[test]
fn relabeled_sample_matches_fresh_tree() {
    let sample = german().select_rows(&(0..200).collect::<Vec<_>>());
    let m = sample.shape().0;
    // Flip every third label: the split changes, so a stale cache shows.
    let relabeled: Vec<f64> = sample
        .target()
        .iter()
        .enumerate()
        .map(|(i, &y)| if i % 3 == 0 { -y } else { y })
        .collect();
    let t = sample.with_target::<Binary>(relabeled.clone());
    let dist = vec![1.0 / m as f64; m];

    let cached = DecisionTreeBuilder::new(&sample)
        .max_depth(3)
        .build()
        .produce(&t, &dist);

    let rebuilt = sample.with_target::<Binary>(relabeled);
    let rebuilt = rebuilt.select_rows(&(0..m).collect::<Vec<_>>());
    let fresh = DecisionTreeBuilder::new(&rebuilt)
        .max_depth(3)
        .build()
        .produce(&rebuilt, &dist);

    assert_eq!(
        bits(cached.confidence_all(&t)),
        bits(fresh.confidence_all(&t))
    );
}
