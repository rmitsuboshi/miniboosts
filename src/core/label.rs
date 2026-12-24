//! Label types: what the target of a [`Sample`](crate::Sample) means.
//!
//! A [`Sample<L>`](crate::Sample) holds features and a target whose meaning
//! is given by the label type `L`:
//!
//! | Label | Target | Used by |
//! |---|---|---|
//! | [`Binary`] | `Vec<f64>`, every value `-1.0` or `+1.0` | binary boosters |
//! | [`Real`] | `Vec<f64>`, every value finite | regression weak learners |
//! | [`Multiclass`] | [`MulticlassTarget`], class indices `0..K` | multi-class boosters |
//!
//! The target is checked once, when the sample is made
//! ([`Features::set_target`](crate::Features::set_target),
//! [`Features::with_labels`](crate::Features::with_labels),
//! [`Sample::from_dense`](crate::Sample::from_dense), ...), so a booster or
//! weak learner that takes a `Sample<Binary>` can rely on labels `±1` without
//! checking them again. Labels encoded otherwise (e.g. `{0, 1}`) are mapped to
//! `±1` with a [`BinaryEncoding`], and to class indices with a
//! [`MulticlassEncoding`].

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

/// Labels of `K`-class classification, stored as class indices
/// ([`MulticlassTarget`]).
///
/// Raw values are read as indices only if they are exactly `0, 1, ..., K - 1`
/// with **every class present**. Boosters use `K` in their updates, so
/// guessing it wrongly would silently change their results: `{1, 2, 3}` would
/// give `K = 4`, and a split without its last class `K - 1`. Use a
/// [`MulticlassEncoding`] for other values and for such splits.
///
/// # Examples
/// ```
/// use miniboosts::{Label, Multiclass};
///
/// let target = Multiclass::from_values(vec![2.0, 0.0, 1.0]).unwrap();
/// assert_eq!((target.labels(), target.n_class()), (&[2, 0, 1][..], 3));
/// let error = Multiclass::from_values(vec![1.0, 2.0, 3.0]).unwrap_err();
/// assert!(error.contains("MulticlassEncoding"));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Multiclass;

/// The target of a [`Sample<Multiclass>`](crate::Sample): one class index
/// below [`n_class`](Self::n_class) per example.
///
/// Not every class needs to occur (a test split may lack one).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MulticlassTarget {
    labels: Vec<usize>,
    n_class: usize,
}

impl MulticlassTarget {
    /// Makes a target of `labels` with `n_class` classes.
    ///
    /// # Errors
    /// Returns an error if a label is `n_class` or more.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::MulticlassTarget;
    ///
    /// assert_eq!(MulticlassTarget::new(vec![0, 1], 3).unwrap().n_class(), 3);
    /// assert!(MulticlassTarget::new(vec![0, 3], 3).is_err());
    /// ```
    pub fn new(labels: Vec<usize>, n_class: usize) -> Result<Self, String> {
        match labels.iter().find(|&&y| y >= n_class) {
            Some(y) => Err(format!("class {y} is out of range for {n_class} classes")),
            None => Ok(Self { labels, n_class }),
        }
    }

    /// Returns the class index of every example.
    pub fn labels(&self) -> &[usize] {
        &self.labels
    }

    /// Returns the number of classes `K`, whether or not all of them occur.
    pub fn n_class(&self) -> usize {
        self.n_class
    }
}

impl Label for Multiclass {
    type Target = MulticlassTarget;

    fn from_values(values: Vec<f64>) -> Result<MulticlassTarget, String> {
        let encoding = if values.is_empty() {
            MulticlassEncoding { classes: vec![] }
        } else {
            MulticlassEncoding::from_values(&values)?
        };
        let indices = encoding.classes.iter().enumerate();
        if indices.clone().all(|(k, &class)| class == k as f64) {
            encoding.encode(&values)
        } else {
            Err(format!(
                "class labels must be 0, 1, ..., K - 1 with every class present; found [{}]. \
                 Use `MulticlassEncoding` for other values or a sample without some class.",
                listing(&encoding.classes)
            ))
        }
    }

    fn len(target: &MulticlassTarget) -> usize {
        target.labels.len()
    }

    fn select(target: &MulticlassTarget, rows: &[usize]) -> MulticlassTarget {
        MulticlassTarget {
            labels: rows.iter().map(|&i| target.labels[i]).collect(),
            n_class: target.n_class,
        }
    }
}

/// A map between `K` original label values and the class indices `0..K`, in
/// increasing order of the values.
///
/// Make it once from the whole data (or the list of classes) and use it for
/// every split, so that all of them agree on `K` and on the indices.
///
/// # Examples
/// ```
/// use miniboosts::{Features, MulticlassEncoding};
///
/// let encoding = MulticlassEncoding::from_values(&[3.0, 1.0, 7.0, 1.0]).unwrap();
/// assert_eq!(encoding.classes(), &[1.0, 3.0, 7.0]);
///
/// // A split that lacks the class 7 still has three classes.
/// let split = Features::from_dense(&[vec![0.5], vec![1.5]]).unwrap();
/// let split = split.with_multiclass_labels(&[3.0, 1.0], &encoding).unwrap();
/// assert_eq!(split.target().labels(), &[1, 0]);
/// assert_eq!(split.target().n_class(), 3);
/// assert_eq!(encoding.decode(1), 3.0);
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MulticlassEncoding {
    classes: Vec<f64>,
}

impl MulticlassEncoding {
    /// Makes the encoding whose classes are the distinct values of `classes`.
    ///
    /// # Errors
    /// Returns an error if `classes` is empty, or holds a non-finite value or
    /// the same value twice.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::MulticlassEncoding;
    ///
    /// let encoding = MulticlassEncoding::new(vec![5.0, 2.0, 9.0]).unwrap();
    /// assert_eq!(encoding.classes(), &[2.0, 5.0, 9.0]);
    /// assert!(MulticlassEncoding::new(vec![2.0, 2.0]).is_err());
    /// ```
    pub fn new(classes: Vec<f64>) -> Result<Self, String> {
        let n_given = classes.len();
        let encoding = Self::from_values(&classes)?;
        if encoding.n_class() == n_given {
            Ok(encoding)
        } else {
            Err("the classes of an encoding must differ".into())
        }
    }

    /// Makes the encoding of the distinct values among `values`.
    ///
    /// # Errors
    /// Returns an error if `values` is empty or holds a non-finite value.
    ///
    /// # Examples
    /// See [`MulticlassEncoding`].
    pub fn from_values(values: &[f64]) -> Result<Self, String> {
        if values.is_empty() {
            return Err("an encoding needs at least one class".into());
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err("class labels must be finite".into());
        }
        let mut classes = values.to_vec();
        classes.sort_by(f64::total_cmp);
        classes.dedup();
        Ok(Self { classes })
    }

    /// Returns the original values; `classes()[k]` has the index `k`.
    pub fn classes(&self) -> &[f64] {
        &self.classes
    }

    /// Returns the number of classes `K`.
    pub fn n_class(&self) -> usize {
        self.classes.len()
    }

    /// Maps original values to class indices.
    ///
    /// # Errors
    /// Returns an error naming the first value that is not a class.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::MulticlassEncoding;
    ///
    /// let encoding = MulticlassEncoding::new(vec![10.0, 20.0]).unwrap();
    /// assert_eq!(encoding.encode(&[20.0, 10.0]).unwrap().labels(), &[1, 0]);
    /// assert!(encoding.encode(&[30.0]).is_err());
    /// ```
    pub fn encode(&self, values: &[f64]) -> Result<MulticlassTarget, String> {
        let labels = values
            .iter()
            .map(|&v| {
                let k = self.classes.partition_point(|&class| class < v);
                if self.classes.get(k) == Some(&v) {
                    Ok(k)
                } else {
                    Err(format!(
                        "label {v} is not one of the classes [{}]",
                        listing(&self.classes)
                    ))
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        MulticlassTarget::new(labels, self.n_class())
    }

    /// Maps a class index back to its original value.
    ///
    /// # Panics
    /// Panics if `class` is `K` or more.
    ///
    /// # Examples
    /// See [`MulticlassEncoding`].
    pub fn decode(&self, class: usize) -> f64 {
        self.classes[class]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiclass_values_must_be_all_indices() {
        for bad in [
            vec![1.0, 2.0, 3.0],
            vec![0.0, 2.0],
            vec![0.0, 0.5, 1.0],
            vec![-1.0, 0.0, 1.0],
            vec![0.0, f64::NAN],
        ] {
            assert!(Multiclass::from_values(bad.clone()).is_err(), "{bad:?}");
        }
        assert_eq!(Multiclass::from_values(vec![]).unwrap().n_class(), 0);
        // The two zeros are one class.
        let target = Multiclass::from_values(vec![0.0, -0.0, 1.0]).unwrap();
        assert_eq!((target.labels(), target.n_class()), (&[0, 0, 1][..], 2));
    }

    #[test]
    fn selected_rows_keep_the_number_of_classes() {
        let target = Multiclass::from_values(vec![0.0, 1.0, 2.0]).unwrap();
        let part = Multiclass::select(&target, &[1, 0, 1]);
        assert_eq!((part.labels(), part.n_class()), (&[1, 0, 1][..], 3));
    }

    #[test]
    fn multiclass_encoding_round_trips() {
        let y = [4.0, -2.0, 0.5, 4.0];
        let encoding = MulticlassEncoding::from_values(&y).unwrap();
        let encoded = encoding.encode(&y).unwrap();
        assert_eq!(encoded.labels(), &[2, 0, 1, 2]);
        let decoded: Vec<f64> = encoded
            .labels()
            .iter()
            .map(|&k| encoding.decode(k))
            .collect();
        assert_eq!(decoded, y);
        assert!(encoding.encode(&[f64::NAN]).is_err());
        assert!(MulticlassEncoding::from_values(&[]).is_err());
    }
}
