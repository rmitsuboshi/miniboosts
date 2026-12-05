//! Label types: what the target of a [`Sample`](crate::Sample) means.
//!
//! A [`Sample<L>`](crate::Sample) holds features and a target whose meaning
//! is given by the label type `L`:
//!
//! | Label | Target | Used by |
//! |---|---|---|
//! | [`Binary`] | `Vec<f64>`, every value `-1.0` or `+1.0` | every booster of this crate |
//! | [`Real`] | `Vec<f64>`, every value finite | regression weak learners |
//!
//! The target is checked once, when the sample is made
//! ([`Features::set_target`](crate::Features::set_target),
//! [`Features::with_labels`](crate::Features::with_labels),
//! [`Sample::from_dense`](crate::Sample::from_dense), ...), so a booster or
//! weak learner that takes a `Sample<Binary>` can rely on labels `±1` without
//! checking them again. Labels encoded otherwise (e.g. `{0, 1}`) are mapped to
//! `±1` with a [`BinaryEncoding`].

use serde::{Deserialize, Serialize};
use std::fmt::Debug;

/// The meaning of the target of a [`Sample`](crate::Sample).
///
/// A label type is a marker: it has no value of its own and only names the
/// target's storage ([`Label::Target`]) and the check that values must pass
/// to become a target ([`Label::from_values`]).
pub trait Label: Clone + Debug + Send + Sync + 'static {
    /// The stored target, one entry per example.
    type Target: Clone + Debug + Send + Sync;

    /// Checks raw values (one per example) and turns them into a target.
    ///
    /// # Errors
    /// Returns a message naming the offending values if they are not valid
    /// labels of this type.
    fn from_values(values: Vec<f64>) -> Result<Self::Target, String>;

    /// Returns the number of examples the target describes.
    fn len(target: &Self::Target) -> usize;

    /// Returns the target of the examples `rows`, in that order (a row may
    /// repeat).
    ///
    /// # Panics
    /// Panics if a row is out of range.
    fn select(target: &Self::Target, rows: &[usize]) -> Self::Target;
}

/// Binary classification labels: every value is `-1.0` or `+1.0`.
///
/// Both classes need not be present (a test split may hold one class);
/// boosters check that the training sample has both
/// ([`Sample::assert_both_classes`](crate::Sample::assert_both_classes)).
///
/// # Examples
/// ```
/// use miniboosts::{Binary, Label};
///
/// assert_eq!(Binary::from_values(vec![-1.0, 1.0]).unwrap(), vec![-1.0, 1.0]);
/// let error = Binary::from_values(vec![0.0, 1.0]).unwrap_err();
/// assert!(error.contains("BinaryEncoding"));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binary;

/// Real-valued targets, e.g. the working responses that gradient boosting
/// and LogitBoost hand to a regression weak learner. Every value is finite.
///
/// # Examples
/// ```
/// use miniboosts::{Label, Real};
///
/// assert!(Real::from_values(vec![0.5, -3.0]).is_ok());
/// assert!(Real::from_values(vec![f64::NAN]).is_err());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Real;

/// Up to five values, comma-separated, followed by `, ...` if there are more.
fn listing(values: &[f64]) -> String {
    let shown = values
        .iter()
        .take(5)
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if values.len() > 5 {
        format!("{shown}, ...")
    } else {
        shown
    }
}

fn select_rows(target: &[f64], rows: &[usize]) -> Vec<f64> {
    rows.iter().map(|&i| target[i]).collect()
}

impl Label for Binary {
    type Target = Vec<f64>;

    fn from_values(values: Vec<f64>) -> Result<Vec<f64>, String> {
        let invalid = values
            .iter()
            .copied()
            .filter(|&y| y != 1.0 && y != -1.0)
            .collect::<Vec<_>>();
        if invalid.is_empty() {
            Ok(values)
        } else {
            Err(format!(
                "binary labels must be -1 or +1; found [{}]. \
                 Use `BinaryEncoding` to map two other values to -1 and +1.",
                listing(&invalid)
            ))
        }
    }

    fn len(target: &Vec<f64>) -> usize {
        target.len()
    }

    fn select(target: &Vec<f64>, rows: &[usize]) -> Vec<f64> {
        select_rows(target, rows)
    }
}

impl Label for Real {
    type Target = Vec<f64>;

    fn from_values(values: Vec<f64>) -> Result<Vec<f64>, String> {
        if values.iter().all(|v| v.is_finite()) {
            Ok(values)
        } else {
            Err("target must be finite and have one value per row".into())
        }
    }

    fn len(target: &Vec<f64>) -> usize {
        target.len()
    }

    fn select(target: &Vec<f64>, rows: &[usize]) -> Vec<f64> {
        select_rows(target, rows)
    }
}

/// A map between two label values and the binary labels `-1` and `+1`.
///
/// [`BinaryEncoding::from_values`] orders the two values like the Python
/// estimators of this crate (`numpy.unique` order): the smaller becomes `-1`
/// and the larger `+1`. [`BinaryEncoding::new`] fixes them explicitly.
/// [`BinaryEncoding::decode`] maps a prediction back to the original value.
///
/// # Examples
/// ```
/// use miniboosts::{BinaryEncoding, Features, Sample};
///
/// let y = [1.0, 0.0, 1.0];
/// let encoding = BinaryEncoding::from_values(&y).unwrap();
/// assert_eq!((encoding.negative, encoding.positive), (0.0, 1.0));
///
/// let rows = vec![vec![0.0], vec![1.0], vec![2.0]];
/// let sample: Sample = Features::from_dense(&rows)
///     .unwrap()
///     .with_labels(encoding.encode(&y).unwrap())
///     .unwrap();
/// assert_eq!(sample.target(), &[1.0, -1.0, 1.0]);
/// assert_eq!(encoding.decode(-1), 0.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BinaryEncoding {
    /// The value mapped to `-1`.
    pub negative: f64,
    /// The value mapped to `+1`.
    pub positive: f64,
}

impl BinaryEncoding {
    /// Maps `negative` to `-1` and `positive` to `+1`.
    ///
    /// # Errors
    /// Returns an error if a value is not finite or the two are equal.
    pub fn new(negative: f64, positive: f64) -> Result<Self, String> {
        if !negative.is_finite() || !positive.is_finite() {
            return Err("binary encoding values must be finite".into());
        }
        if negative == positive {
            return Err(format!(
                "binary encoding values must differ; got {negative} twice"
            ));
        }
        Ok(Self { negative, positive })
    }

    /// Takes the two distinct values of `values`, mapping the smaller to `-1`
    /// and the larger to `+1`.
    ///
    /// # Errors
    /// Returns an error if `values` does not hold exactly two distinct
    /// values, or holds a non-finite one.
    pub fn from_values(values: &[f64]) -> Result<Self, String> {
        let mut distinct = values.to_vec();
        if distinct.iter().any(|v| !v.is_finite()) {
            return Err("binary encoding values must be finite".into());
        }
        distinct.sort_by(f64::total_cmp);
        distinct.dedup();
        match distinct[..] {
            [negative, positive] => Self::new(negative, positive),
            _ => Err(format!(
                "exactly two classes are required; got {} ([{}])",
                distinct.len(),
                listing(&distinct)
            )),
        }
    }

    /// Maps every value to `-1` or `+1`.
    ///
    /// # Errors
    /// Returns an error naming the first value that is neither
    /// [`BinaryEncoding::negative`] nor [`BinaryEncoding::positive`].
    pub fn encode(&self, values: &[f64]) -> Result<Vec<f64>, String> {
        values
            .iter()
            .map(|&v| {
                if v == self.negative {
                    Ok(-1.0)
                } else if v == self.positive {
                    Ok(1.0)
                } else {
                    Err(format!(
                        "label {v} is neither {} (-1) nor {} (+1)",
                        self.negative, self.positive
                    ))
                }
            })
            .collect()
    }

    /// Maps a binary prediction back: a negative `prediction` to
    /// [`BinaryEncoding::negative`], any other to
    /// [`BinaryEncoding::positive`] (the sign convention of
    /// [`Classifier::predict`](crate::Classifier::predict)).
    pub fn decode(&self, prediction: i64) -> f64 {
        if prediction < 0 {
            self.negative
        } else {
            self.positive
        }
    }
}
