//! Typed labels: `Sample<Binary>` accepts only ±1, `Sample<Real>` any finite
//! value, and `BinaryEncoding` maps two other values to ±1.
use miniboosts::prelude::*;
use miniboosts::{Binary, BinaryEncoding, Features, Real, Sample};
use std::io::BufReader;

fn three_rows() -> Features {
    Features::from_dense(&[vec![0.0], vec![1.0], vec![2.0]]).unwrap()
}

#[test]
fn binary_rejects_zero_one() {
    let error = three_rows()
        .with_labels::<Binary>(vec![0.0, 1.0, 1.0])
        .unwrap_err();
    assert!(error.contains("-1 or +1"), "{error}");
}

#[test]
fn binary_error_points_to_encoding() {
    let error = three_rows()
        .with_labels::<Binary>(vec![0.0, 1.0, 1.0])
        .unwrap_err();
    assert!(error.contains("BinaryEncoding"), "{error}");
}

#[test]
fn labels_need_one_value_per_row() {
    assert!(three_rows().with_labels::<Binary>(vec![1.0]).is_err());
}

#[test]
fn one_class_sample_is_constructible() {
    let sample = three_rows()
        .with_labels::<Binary>(vec![1.0, 1.0, 1.0])
        .unwrap();
    assert_eq!(sample.target(), &[1.0, 1.0, 1.0]);
}

#[test]
#[should_panic(expected = "Expected 2 kinds")]
fn booster_panics_on_one_class() {
    let sample = three_rows()
        .with_labels::<Binary>(vec![1.0, 1.0, 1.0])
        .unwrap();
    let stump = DecisionTreeBuilder::new(&sample).max_depth(1).build();
    let _ = AdaBoost::init(&sample).run(&stump);
}

#[test]
fn real_accepts_any_finite() {
    let sample = three_rows()
        .with_labels::<Real>(vec![0.5, -3.0, 7.0])
        .unwrap();
    assert_eq!(sample.target(), &[0.5, -3.0, 7.0]);
    assert!(
        three_rows()
            .with_labels::<Real>(vec![0.0, f64::INFINITY, 1.0])
            .is_err()
    );
}

#[test]
fn with_target_shares_features() {
    let sample: Sample = three_rows().with_labels(vec![-1.0, 1.0, 1.0]).unwrap();
    let residuals = sample.with_target::<Real>(vec![0.5, -0.5, 0.25]);
    assert!(residuals.same_features(&sample));
    let rebuilt = three_rows();
    assert!(!rebuilt.same_features(&sample));
}

#[test]
fn sample_derefs_to_features() {
    let sample: Sample = three_rows().with_labels(vec![-1.0, 1.0, 1.0]).unwrap();
    assert_eq!(sample.shape(), (3, 1));
    let stump = DecisionTreeBuilder::new(&sample).max_depth(1).build();
    let f = AdaBoost::init(&sample).force_quit_at(1).run(&stump);
    // A labeled sample and its features predict alike.
    let features: &Features = &sample;
    assert_eq!(f.predict_all(&sample), f.predict_all(features));
}

#[test]
fn encoding_from_values_orders_like_python() {
    let encoding = BinaryEncoding::from_values(&[1.0, 0.0, 1.0]).unwrap();
    assert_eq!((encoding.negative, encoding.positive), (0.0, 1.0));
    assert_eq!(encoding.encode(&[0.0, 1.0]).unwrap(), vec![-1.0, 1.0]);
    assert_eq!((encoding.decode(-1), encoding.decode(1)), (0.0, 1.0));
}

#[test]
fn encoding_rejects_third_value() {
    let encoding = BinaryEncoding::new(0.0, 1.0).unwrap();
    assert!(encoding.encode(&[0.0, 2.0]).is_err());
}

#[test]
fn encoding_from_values_needs_two_classes() {
    assert!(BinaryEncoding::from_values(&[3.0, 3.0]).is_err());
    assert!(BinaryEncoding::from_values(&[0.0, 1.0, 2.0]).is_err());
}

#[test]
fn set_binary_target_encodes_column() {
    let csv = b"x,class\n0,2\n1,7\n2,2\n";
    let encoding = BinaryEncoding::new(2.0, 7.0).unwrap();
    let sample = Features::from_reader(BufReader::new(&csv[..]), true)
        .unwrap()
        .set_binary_target("class", &encoding)
        .unwrap();
    assert_eq!(sample.target(), &[-1.0, 1.0, -1.0]);
    assert_eq!(sample.shape(), (3, 1));
}

#[test]
fn set_target_rejects_missing_column() {
    let csv = b"x,class\n0,1\n";
    let result = Features::from_reader(BufReader::new(&csv[..]), true)
        .unwrap()
        .set_target::<Binary>("label");
    assert!(result.is_err());
}
