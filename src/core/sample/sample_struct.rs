//! [`Features`], a column-oriented set of examples, and [`Sample`], the
//! features together with a typed target.
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::mem;
use std::ops::{Deref, DerefMut, Index};
use std::path::Path;
use std::sync::{Arc, OnceLock};

use super::feature::*;
use crate::core::label::{Binary, BinaryEncoding, Label, Multiclass, MulticlassEncoding};
use rayon::prelude::*;

/// A column-oriented set of `m` examples with `n` features, without labels.
///
/// Each column is a [`Feature`] (dense or sparse) addressed by name, e.g.,
/// `features["x"][i]`. Data to predict on is a `Features`; data to train on
/// is a [`Sample`], which adds a target and derefs to its `Features`, so every
/// method here is also a method of a sample.
///
/// # Construction
/// - [`Features::from_reader`]: CSV text from any reader.
/// - [`Features::from_dense`], [`Features::from_columns`],
///   [`Features::from_csc`], [`Features::from_csr`]: in-memory matrices.
/// - [`crate::SampleReader`]: CSV or SVMlight files, read into a [`Sample`].
///
/// [`Features::set_target`] turns one column into the target, and
/// [`Features::with_labels`] adds a target given separately.
///
/// # File formats
/// **CSV.** Comma-separated values, one example per line. With a header, the
/// first line gives column names (used verbatim, without trimming). Without a
/// header, columns are named `Feat. [1]`, ..., `Feat. [n]` (1-based). Values
/// are trimmed and parsed as `f64`. The label column must then be selected
/// with [`Features::set_target`].
///
/// **SVMlight.** Each line is
/// ```txt
/// y index:value index:value ...
/// ```
/// where `y` is the label (parsed as `f64`), `index` is a nonnegative integer
/// feature index, and `value` is an `f64`. Omitted entries are zero and
/// features are stored sparsely. Index `k` is named `Feat. [k+1]`, and
/// features with no nonzero entry (e.g., index `0` of a 1-indexed file) are
/// removed, so column positions may differ from the file's indices.
/// The SVMlight format is conventionally 1-indexed, whereas
/// `sklearn.datasets.dump_svmlight_file` writes 0-indexed files by default.
/// Blank lines, text after `#`, and `qid:` fields are ignored.
///
/// # Examples
/// Read CSV text and access features by name.
/// ```
/// use std::io::BufReader;
/// use miniboosts::Features;
///
/// let csv = b"x,y\n-2,0\n-1,1\n";
/// let features = Features::from_reader(BufReader::new(&csv[..]), true).unwrap();
/// assert_eq!(features.shape(), (2, 2));
/// assert_eq!(features["x"][1], -1.0);
/// let names: Vec<&str> = features.features().iter().map(|f| f.name()).collect();
/// assert_eq!(names, ["x", "y"]);
/// ```
#[derive(Debug, Clone)]
pub struct Features {
    // Shared between a sample and its copies with another target
    // (`with_target`); a method that changes them copies them first.
    pub(super) name_to_index: Arc<HashMap<String, usize>>,
    pub(super) features: Arc<Vec<Feature>>,
    // The feature names in column order, made on first use and shared with
    // the hypotheses that record them; cleared when the features change.
    pub(super) names: OnceLock<Arc<[String]>>,
    pub(super) n_sample: usize,
    pub(super) n_feature: usize,
}

/// [`Features`] together with a target whose meaning is given by the label
/// type `L` ([`Binary`] by default, see [`crate::core::label`]).
///
/// The target is checked when the sample is made, so a `Sample<Binary>`
/// always has labels `-1` and `+1`. A sample derefs to its [`Features`]:
/// `sample.shape()`, `sample["x"]`, and passing `&sample` where `&Features`
/// is expected (e.g. to [`Classifier::predict_all`](crate::Classifier::predict_all))
/// all work.
///
/// # Examples
/// Read CSV text, select the label column, and access the examples.
/// ```
/// use std::io::BufReader;
/// use miniboosts::{Features, Sample};
///
/// let csv = b"x,y,class\n-2,0,-1\n-1,1,-1\n-1,-1,-1\n1,0,1\n2,1,1\n1,-1,1\n";
/// let sample: Sample = Features::from_reader(BufReader::new(&csv[..]), true)
///     .unwrap()
///     .set_target("class")
///     .unwrap();
///
/// // 6 examples, 2 features; the label column is not a feature.
/// assert_eq!(sample.shape(), (6, 2));
/// assert_eq!(sample.target(), &[-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]);
/// assert_eq!(sample["x"][4], 2.0);
///
/// // `at(i)` returns one example as `(features in column order, label)`.
/// assert_eq!(sample.at(1), (vec![-1.0, 1.0], -1.0));
/// ```
///
/// Hold out a test set with [`Sample::split`], train on the rest, and
/// evaluate the accuracy on the held-out examples.
/// ```
/// # use std::io::BufReader;
/// use miniboosts::prelude::*;
/// use miniboosts::{Features, Sample};
///
/// # let csv = b"x,y,class\n-2,0,-1\n-1,1,-1\n-1,-1,-1\n1,0,1\n2,1,1\n1,-1,1\n";
/// # let sample: Sample = Features::from_reader(BufReader::new(&csv[..]), true)
/// #     .unwrap()
/// #     .set_target("class")
/// #     .unwrap();
/// // Rows 2 and 5 (one per class) form the test set.
/// let (train, test) = sample.split([2, 5, 0, 1, 3, 4], 0, 2);
/// assert_eq!((train.shape().0, test.shape().0), (4, 2));
///
/// let tree = DecisionTreeBuilder::new(&train).max_depth(1).build();
/// let f = AdaBoost::init(&train).run(&tree);
///
/// // The data are separable by a threshold on `x`, which the stump finds.
/// let predictions = f.predict_all(&test);
/// let n_correct = predictions
///     .iter()
///     .zip(test.target())
///     .filter(|&(&p, &y)| p as f64 == y)
///     .count();
/// assert_eq!(n_correct, test.shape().0);
/// ```
#[derive(Debug, Clone)]
pub struct Sample<L: Label = Binary> {
    pub(super) features: Features,
    pub(super) target: L::Target,
}

impl<L: Label> Deref for Sample<L> {
    type Target = Features;

    fn deref(&self) -> &Features {
        &self.features
    }
}

impl<L: Label> DerefMut for Sample<L> {
    fn deref_mut(&mut self) -> &mut Features {
        &mut self.features
    }
}

impl Features {
    /// Constructs owned, column-oriented data from a dense row-major matrix
    /// `rows` (`rows[i][j]` is feature `j` of example `i`).
    /// Feature names are `feature_0`, `feature_1`, and so on (0-based).
    /// [`Sample::from_dense`] makes a labeled sample in one step.
    ///
    /// # Errors
    /// Returns an error for empty or ragged matrices or non-finite entries.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::Features;
    ///
    /// let rows = vec![vec![-1.0, 0.5], vec![2.0, 0.0], vec![3.0, -0.5]];
    /// let features = Features::from_dense(&rows).unwrap();
    /// assert_eq!(features.shape(), (3, 2));
    /// assert_eq!(features["feature_1"][2], -0.5);
    ///
    /// // Ragged rows and non-finite values are rejected.
    /// assert!(Features::from_dense(&[vec![1.0], vec![1.0, 2.0]]).is_err());
    /// assert!(Features::from_dense(&[vec![f64::NAN]]).is_err());
    /// ```
    pub fn from_dense(rows: &[Vec<f64>]) -> Result<Self, String> {
        let n_sample = rows.len();
        let n_feature = rows.first().map_or(0, Vec::len);
        if n_sample == 0 || n_feature == 0 {
            return Err("dense data must contain at least one row and one feature".into());
        }
        for (row, values) in rows.iter().enumerate() {
            if values.len() != n_feature {
                return Err(format!("row {row} has a different number of features"));
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err(format!("row {row} contains a non-finite feature"));
            }
        }
        let features = (0..n_feature)
            .map(|column| Feature::Dense {
                name: format!("feature_{column}"),
                vals: rows.iter().map(|row| row[column]).collect(),
            })
            .collect::<Vec<_>>();
        let name_to_index = features
            .iter()
            .enumerate()
            .map(|(index, feature)| (feature.name().to_owned(), index))
            .collect();
        Ok(Self {
            name_to_index: Arc::new(name_to_index),
            features: Arc::new(features),
            n_sample,
            n_feature,
            names: OnceLock::new(),
        })
    }

    /// Constructs data from dense columns: `columns[j][i]` is feature `j` of
    /// example `i`. The columns are taken as they are, without a copy, which
    /// makes this the constructor to use for a matrix that is already stored
    /// column by column (for example in column-major, "Fortran", order).
    /// Feature names are those of [`Features::from_dense`], which gives the
    /// same features from the rows.
    ///
    /// # Errors
    /// Returns an error if there is no column or no row, if the columns
    /// differ in length, or for a non-finite entry.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::Features;
    ///
    /// // The matrix [[-1, 0.5], [2, 0], [3, -0.5]].
    /// let columns = vec![vec![-1.0, 2.0, 3.0], vec![0.5, 0.0, -0.5]];
    /// let features = Features::from_columns(columns).unwrap();
    /// assert_eq!(features.shape(), (3, 2));
    /// assert_eq!(features["feature_1"][2], -0.5);
    ///
    /// assert!(Features::from_columns(vec![vec![1.0], vec![1.0, 2.0]]).is_err());
    /// ```
    pub fn from_columns(columns: Vec<Vec<f64>>) -> Result<Self, String> {
        let n_feature = columns.len();
        let n_sample = columns.first().map_or(0, Vec::len);
        if n_sample == 0 || n_feature == 0 {
            return Err("dense data must contain at least one row and one feature".into());
        }
        for (column, values) in columns.iter().enumerate() {
            if values.len() != n_sample {
                return Err(format!("feature {column} has a different number of rows"));
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err(format!("feature {column} contains a non-finite value"));
            }
        }
        let features = columns
            .into_iter()
            .enumerate()
            .map(|(column, vals)| Feature::Dense {
                name: format!("feature_{column}"),
                vals,
            })
            .collect::<Vec<_>>();
        let name_to_index = features
            .iter()
            .enumerate()
            .map(|(index, feature)| (feature.name().to_owned(), index))
            .collect();
        Ok(Self {
            name_to_index: Arc::new(name_to_index),
            features: Arc::new(features),
            n_sample,
            n_feature,
            names: OnceLock::new(),
        })
    }

    /// Constructs owned data with sparse features from a matrix in compressed
    /// sparse column (CSC) form, the layout of `scipy.sparse.csc_matrix`:
    /// feature `j` has the entries `indptr[j]..indptr[j + 1]`, whose rows are
    /// `indices[k]` and whose values are `data[k]`. Rows without an entry are
    /// zero. Feature names are `feature_0`, `feature_1`, and so on (0-based),
    /// as in [`Features::from_dense`], and no feature is removed, not even an
    /// all-zero one. Entries whose value is `0.0` are not stored.
    ///
    /// # Errors
    /// Returns an error if there is no row or no feature, if `indptr` does
    /// not start at 0, decreases, or does not end at the common length of
    /// `indices` and `data`, if the rows of a feature are not strictly
    /// increasing (unsorted or duplicate entries) or reach `n_rows`, or for a
    /// non-finite value.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::Features;
    ///
    /// // The matrix [[1, 0], [0, 0], [2, 3]].
    /// let sample = Features::from_csc(3, &[0, 2, 3], &[0, 2, 2], &[1.0, 2.0, 3.0]).unwrap();
    /// assert_eq!(sample.shape(), (3, 2));
    /// assert!(sample["feature_0"].is_sparse());
    /// assert_eq!(sample["feature_0"][2], 2.0);
    /// assert_eq!(sample["feature_1"][0], 0.0);
    ///
    /// // Rows must be strictly increasing within a feature.
    /// assert!(Features::from_csc(3, &[0, 2], &[2, 0], &[1.0, 2.0]).is_err());
    /// ```
    pub fn from_csc(
        n_rows: usize,
        indptr: &[usize],
        indices: &[usize],
        data: &[f64],
    ) -> Result<Self, String> {
        let n_feature = indptr.len().saturating_sub(1);
        if n_rows == 0 || n_feature == 0 {
            return Err("sparse data must contain at least one row and one feature".into());
        }
        if indices.len() != data.len() {
            return Err("indices and data must have the same length".into());
        }
        if indptr[0] != 0 || indptr[n_feature] != data.len() {
            return Err("indptr must start at 0 and end at the number of entries".into());
        }
        let mut columns = Vec::with_capacity(n_feature);
        for (column, bounds) in indptr.windows(2).enumerate() {
            let (start, end) = (bounds[0], bounds[1]);
            // `end <= data.len()` holds once every pair is ordered, since
            // the last bound is `data.len()`; check it here to slice safely.
            if start > end || end > data.len() {
                return Err(format!("indptr decreases at feature {column}"));
            }
            let (rows, values) = (&indices[start..end], &data[start..end]);
            if rows.windows(2).any(|pair| pair[0] >= pair[1]) {
                return Err(format!(
                    "feature {column} has unsorted or duplicate row indices"
                ));
            }
            if rows.last().is_some_and(|&row| row >= n_rows) {
                return Err(format!("feature {column} has a row index out of range"));
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err(format!("feature {column} contains a non-finite value"));
            }
            columns.push(
                rows.iter()
                    .zip(values)
                    .filter(|&(_, &value)| value != 0.0)
                    .map(|(&row, &value)| (row, value))
                    .collect(),
            );
        }
        Self::from_sparse_columns(columns, n_rows)
    }

    /// Constructs owned data with sparse features from a matrix in compressed
    /// sparse row (CSR) form, the layout of `scipy.sparse.csr_matrix`:
    /// example `i` has the entries `indptr[i]..indptr[i + 1]`, whose features
    /// are `indices[k]` and whose values are `data[k]`. The number of rows is
    /// `indptr.len() - 1`; CSR does not record the number of features, so it
    /// is given as `n_features`. The result is the same as that of
    /// [`Features::from_csc`] on the same matrix: the entries are regrouped by
    /// feature in one pass, in time proportional to their number.
    ///
    /// # Errors
    /// Returns an error if there is no row or no feature, if `indptr` does
    /// not start at 0, decreases, or does not end at the common length of
    /// `indices` and `data`, if the features of a row are not strictly
    /// increasing (unsorted or duplicate entries) or reach `n_features`, or
    /// for a non-finite value.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::Features;
    ///
    /// // The matrix [[1, 0], [0, 0], [2, 3]].
    /// let sample = Features::from_csr(2, &[0, 1, 1, 3], &[0, 0, 1], &[1.0, 2.0, 3.0]).unwrap();
    /// assert_eq!(sample.shape(), (3, 2));
    /// assert!(sample["feature_0"].is_sparse());
    /// assert_eq!(sample["feature_0"][2], 2.0);
    /// assert_eq!(sample["feature_1"][0], 0.0);
    ///
    /// // Features must be strictly increasing within a row.
    /// assert!(Features::from_csr(2, &[0, 2], &[1, 0], &[1.0, 2.0]).is_err());
    /// ```
    pub fn from_csr(
        n_features: usize,
        indptr: &[usize],
        indices: &[usize],
        data: &[f64],
    ) -> Result<Self, String> {
        let n_rows = indptr.len().saturating_sub(1);
        if n_rows == 0 || n_features == 0 {
            return Err("sparse data must contain at least one row and one feature".into());
        }
        if indices.len() != data.len() {
            return Err("indices and data must have the same length".into());
        }
        if indptr[0] != 0 || indptr[n_rows] != data.len() {
            return Err("indptr must start at 0 and end at the number of entries".into());
        }
        // Rows are visited in increasing order, so the entries of every
        // feature come out in increasing row order.
        let mut columns = vec![Vec::new(); n_features];
        for (row, bounds) in indptr.windows(2).enumerate() {
            let (start, end) = (bounds[0], bounds[1]);
            if start > end || end > data.len() {
                return Err(format!("indptr decreases at row {row}"));
            }
            let (features, values) = (&indices[start..end], &data[start..end]);
            if features.windows(2).any(|pair| pair[0] >= pair[1]) {
                return Err(format!(
                    "row {row} has unsorted or duplicate feature indices"
                ));
            }
            if features
                .last()
                .is_some_and(|&feature| feature >= n_features)
            {
                return Err(format!("row {row} has a feature index out of range"));
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err(format!("row {row} contains a non-finite value"));
            }
            for (&feature, &value) in features.iter().zip(values) {
                if value != 0.0 {
                    columns[feature].push((row, value));
                }
            }
        }
        Self::from_sparse_columns(columns, n_rows)
    }

    /// Builds the features of [`Features::from_csc`] and
    /// [`Features::from_csr`] from the validated `(row, value)` entries of
    /// each feature.
    fn from_sparse_columns(columns: Vec<Vec<(usize, f64)>>, n_rows: usize) -> Result<Self, String> {
        let n_feature = columns.len();
        let features = columns
            .into_iter()
            .enumerate()
            .map(|(column, vals)| Feature::Sparse {
                name: format!("feature_{column}"),
                vals,
                size: n_rows,
            })
            .collect::<Vec<_>>();
        let name_to_index = features
            .iter()
            .enumerate()
            .map(|(index, feature)| (feature.name().to_owned(), index))
            .collect();
        Ok(Self {
            name_to_index: Arc::new(name_to_index),
            features: Arc::new(features),
            n_sample: n_rows,
            n_feature,
            names: OnceLock::new(),
        })
    }

    /// Constructs placeholder features with `n_sample` examples and a single
    /// all-zero feature named `dummy`, for hypotheses that ignore the
    /// features. [`Sample::dummy`] adds labels.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::Features;
    ///
    /// let features = Features::dummy(5);
    /// assert_eq!(features.shape(), (5, 1));
    /// assert_eq!(features["dummy"][3], 0.0);
    /// ```
    pub fn dummy(n_sample: usize) -> Self {
        let features = vec![Feature::sparse("dummy", 0)];
        Self {
            name_to_index: Arc::new(HashMap::from([("dummy".to_string(), 0)])),
            features: Arc::new(features),
            n_sample,
            n_feature: 1usize,
            names: OnceLock::new(),
        }
    }

    /// Reads a CSV file into [`Features`]; see [`Features::from_reader`].
    /// Returns `Err` if the file cannot be opened or read.
    ///
    /// If the CSV file has no header row,
    /// this method assigns a default name to each column:
    /// `Feat. [1]`, `Feat. [2]`, ..., `Feat. [n]`.
    ///
    /// **Do not forget** to call [`Features::set_target`] to
    /// assign the class label.
    pub(crate) fn from_csv<P>(file: P, has_header: bool) -> io::Result<Self>
    where
        P: AsRef<Path>,
    {
        // Open the given `file`.
        let file = File::open(file)?;
        let reader = BufReader::new(file);
        Self::from_reader(reader, has_header)
    }

    /// Reads CSV text from `reader`. The result has no labels yet: call
    /// [`Features::set_target`] to turn one column into the target.
    ///
    /// If `has_header` is `true`, the first line gives the column names
    /// (split on `,` and used verbatim, so spaces after commas become part
    /// of the names). Otherwise columns are named
    /// `Feat. [1]`, ..., `Feat. [n]`. Each value is trimmed and parsed as
    /// `f64`; all columns are stored densely.
    ///
    /// # Errors
    /// Returns `Err` if reading a line fails (I/O error or invalid UTF-8).
    ///
    /// # Panics
    /// - if `has_header` is `true` and the input is empty;
    /// - if a value cannot be parsed as `f64` (including empty fields and
    ///   blank lines);
    /// - if a row has more columns than the header (or the first row).
    ///
    /// Rows with fewer columns are not rejected and leave columns with
    /// different lengths; callers must supply rectangular data.
    ///
    /// # Examples
    /// With a header row, the column names come from the first line.
    /// `&[u8]` implements [`Read`], so in-memory text works as well as a
    /// [`File`].
    /// ```
    /// use std::io::BufReader;
    /// use miniboosts::{Features, Sample};
    ///
    /// let csv = b"x,y,class\n-2,0,-1\n1,0.5,1\n";
    /// let sample: Sample = Features::from_reader(BufReader::new(&csv[..]), true)
    ///     .unwrap()
    ///     .set_target("class")
    ///     .unwrap();
    /// assert_eq!(sample.shape(), (2, 2));
    /// assert_eq!(sample["y"][1], 0.5);
    /// ```
    ///
    /// Without a header, columns are named `Feat. [1]`, `Feat. [2]`, ...
    /// (1-based), so the label column is selected by such a name.
    /// ```
    /// use std::io::BufReader;
    /// use miniboosts::{Features, Sample};
    ///
    /// let csv = b"-2,0,-1\n1,0.5,1\n";
    /// let sample: Sample = Features::from_reader(BufReader::new(&csv[..]), false)
    ///     .unwrap()
    ///     .set_target("Feat. [3]")
    ///     .unwrap();
    /// assert_eq!(sample.shape(), (2, 2));
    /// assert_eq!(sample.target(), &[-1.0, 1.0]);
    /// assert_eq!(sample["Feat. [1]"][0], -2.0);
    /// ```
    pub fn from_reader<R>(reader: BufReader<R>, mut has_header: bool) -> io::Result<Self>
    where
        R: Read,
    {
        let mut lines = reader.lines();

        let mut features = Vec::new();
        if has_header {
            let line = lines.next().unwrap();
            features = line?.split(',').map(Feature::dense).collect::<Vec<_>>();
        }
        let mut n_sample = 0_usize;

        // For each line of the file
        for (i, line) in lines.enumerate() {
            // Split the line by white spaces
            let line = line?;

            // if the headeer does not exists,
            // construct a dummy header.
            if !has_header {
                let xs = line
                    .split(',')
                    .map(|x| {
                        x.trim().parse::<f64>().unwrap_or_else(|_| {
                            panic!(
                                "The file contains non-numerical value. \
                                    Got {x} in Line {i}"
                            )
                        })
                    })
                    .collect::<Vec<_>>();

                let n_feature = xs.len();
                features = (1..=n_feature)
                    .map(|i| {
                        let name = format!("Feat. [{i}]");
                        Feature::dense(name)
                    })
                    .collect::<Vec<_>>();

                for (feat, x) in features.iter_mut().zip(xs) {
                    feat.append((0, x));
                }

                has_header = true;
                n_sample += 1;
                continue;
            }

            line.split(',')
                .map(|x| x.trim().parse::<f64>().unwrap())
                .enumerate()
                .for_each(|(i, x)| {
                    features[i].append((0, x));
                });

            n_sample += 1;
        }

        let n_feature = features.len();

        let name_to_index = features
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name().to_string(), i))
            .collect::<HashMap<_, _>>();

        let sample = Self {
            name_to_index: Arc::new(name_to_index),
            features: Arc::new(features),
            n_sample,
            n_feature,
            names: OnceLock::new(),
        };

        Ok(sample)
    }

    /// Returns the shared handle of the features. Two samples hold the same
    /// handle (`Arc::ptr_eq`) if one is a clone of the other or was made from
    /// it by [`Sample::with_target`], with no change to the features since;
    /// their features are then identical.
    pub(crate) fn shared_features(&self) -> &Arc<Vec<Feature>> {
        &self.features
    }

    /// Returns `true` if `self` and `other` share their feature columns: one
    /// is a clone of the other, or was made from it by
    /// [`Sample::with_target`] or [`Features::with_labels`], with no change
    /// to the features since. Their features are then identical, so a cache
    /// computed from one (e.g. a decision tree's bins) applies to the other.
    /// Equal columns stored separately are not shared.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::{Features, Real, Sample};
    ///
    /// let rows = vec![vec![0.0], vec![1.0]];
    /// let sample: Sample = Sample::from_dense(&rows, &[-1.0, 1.0]).unwrap();
    /// let residuals = sample.with_target::<Real>(vec![0.5, -0.5]);
    /// assert!(residuals.same_features(&sample));
    /// assert!(!Features::from_dense(&rows).unwrap().same_features(&sample));
    /// ```
    pub fn same_features(&self, other: &Features) -> bool {
        Arc::ptr_eq(&self.features, &other.features)
    }

    /// Returns the features called `names`, in that order, so that a caller
    /// reading many rows looks each name up once.
    ///
    /// # Panics
    /// Panics if the sample has no feature with one of the names.
    /// Returns the feature names in column order, as one allocation shared
    /// by every caller: a hypothesis that records the names of its features
    /// holds this handle instead of its own copy of the strings.
    pub(crate) fn shared_names(&self) -> Arc<[String]> {
        Arc::clone(self.names.get_or_init(|| {
            self.features
                .iter()
                .map(|feature| feature.name().to_string())
                .collect()
        }))
    }

    pub(crate) fn columns<'a, S>(&'a self, names: &[S]) -> Vec<&'a Feature>
    where
        S: AsRef<str>,
    {
        names.iter().map(|name| &self[name]).collect()
    }

    /// Returns the feature columns, in column order (the label column is not
    /// included).
    pub fn features(&self) -> &[Feature] {
        &self.features[..]
    }

    /// Moves the column named `column` out of the features and makes it the
    /// target of a [`Sample<L>`]. The number of features decreases by one.
    ///
    /// # Errors
    /// Returns an error if no column is named `column` or its values are not
    /// valid labels of type `L` (see [`Label::from_values`]); for binary
    /// labels other than `±1`, see [`Features::set_binary_target`].
    ///
    /// # Examples
    /// ```
    /// use std::io::BufReader;
    /// use miniboosts::{Binary, Features, Sample};
    ///
    /// let csv = b"class,x,y\n-1,-2,0\n1,1,0.5\n";
    /// let features = Features::from_reader(BufReader::new(&csv[..]), true).unwrap();
    /// // Before `set_target`, every column is a feature.
    /// assert_eq!(features.shape(), (2, 3));
    ///
    /// // The label column may be anywhere; it is removed from the features.
    /// let sample: Sample<Binary> = features.set_target("class").unwrap();
    /// assert_eq!(sample.shape(), (2, 2));
    /// assert_eq!(sample.target(), &[-1.0, 1.0]);
    /// assert_eq!(sample.at(0), (vec![-2.0, 0.0], -1.0));
    /// ```
    pub fn set_target<L: Label>(self, column: &str) -> Result<Sample<L>, String> {
        let (features, values) = self.take_column(column)?;
        features.with_labels(values)
    }

    /// Moves the column named `column` out of the features and encodes it
    /// with `encoding` as the labels of a [`Sample<Binary>`].
    ///
    /// # Errors
    /// Returns an error if no column is named `column` or it holds a value
    /// that `encoding` does not map.
    ///
    /// # Examples
    /// ```
    /// use std::io::BufReader;
    /// use miniboosts::{BinaryEncoding, Features};
    ///
    /// let csv = b"x,class\n0,0\n1,1\n";
    /// let encoding = BinaryEncoding::new(0.0, 1.0).unwrap();
    /// let sample = Features::from_reader(BufReader::new(&csv[..]), true)
    ///     .unwrap()
    ///     .set_binary_target("class", &encoding)
    ///     .unwrap();
    /// assert_eq!(sample.target(), &[-1.0, 1.0]);
    /// ```
    pub fn set_binary_target(
        self,
        column: &str,
        encoding: &BinaryEncoding,
    ) -> Result<Sample<Binary>, String> {
        let (features, values) = self.take_column(column)?;
        features.with_labels(encoding.encode(&values)?)
    }

    /// Moves the column named `column` out of the features and encodes it
    /// with `encoding` as the labels of a [`Sample<Multiclass>`]. The number
    /// of classes is that of `encoding`, even if the column lacks some class.
    ///
    /// # Errors
    /// Returns an error if no column is named `column` or it holds a value
    /// that `encoding` does not map.
    ///
    /// # Examples
    /// ```
    /// use std::io::BufReader;
    /// use miniboosts::{Features, MulticlassEncoding};
    ///
    /// let csv = b"x,class\n0,1\n1,3\n";
    /// let encoding = MulticlassEncoding::new(vec![1.0, 2.0, 3.0]).unwrap();
    /// let sample = Features::from_reader(BufReader::new(&csv[..]), true)
    ///     .unwrap()
    ///     .set_multiclass_target("class", &encoding)
    ///     .unwrap();
    /// assert_eq!(sample.target().labels(), &[0, 2]);
    /// assert_eq!(sample.target().n_class(), 3);
    /// ```
    pub fn set_multiclass_target(
        self,
        column: &str,
        encoding: &MulticlassEncoding,
    ) -> Result<Sample<Multiclass>, String> {
        let (features, values) = self.take_column(column)?;
        features.with_multiclass_labels(&values, encoding)
    }

    /// Removes the column named `column` and returns the remaining features
    /// and the column's values.
    fn take_column(mut self, column: &str) -> Result<(Self, Vec<f64>), String> {
        let pos = self
            .features
            .iter()
            .position(|feat| feat.name() == column)
            .ok_or_else(|| format!("The target class \"{column}\" does not exist"))?;

        self.names = OnceLock::new();
        let values = Arc::make_mut(&mut self.features).remove(pos).into_vals();
        self.n_feature -= 1;

        self.name_to_index = Arc::new(
            self.features
                .iter()
                .enumerate()
                .map(|(i, f)| (f.name().to_string(), i))
                .collect::<HashMap<_, _>>(),
        );

        Ok((self, values))
    }

    /// Makes a [`Sample<L>`] of `self` and the labels `values` (one per
    /// example), sharing the features.
    ///
    /// # Errors
    /// Returns an error if `values` does not have one value per example or
    /// its values are not valid labels of type `L`
    /// (see [`Label::from_values`]).
    ///
    /// # Examples
    /// ```
    /// use miniboosts::{Binary, Features, Real};
    ///
    /// let features = Features::from_dense(&[vec![0.0], vec![1.0]]).unwrap();
    /// assert!(features.clone().with_labels::<Binary>(vec![-1.0, 1.0]).is_ok());
    /// assert!(features.clone().with_labels::<Binary>(vec![0.0, 1.0]).is_err());
    /// assert!(features.with_labels::<Real>(vec![0.0, 1.5]).is_ok());
    /// ```
    pub fn with_labels<L: Label>(self, values: Vec<f64>) -> Result<Sample<L>, String> {
        if values.len() != self.n_sample {
            return Err("target must be finite and have one value per row".into());
        }
        let target = L::from_values(values)?;
        Ok(Sample {
            features: self,
            target,
        })
    }

    /// Makes a [`Sample<Multiclass>`] of `self` and the labels `values` (one
    /// per example), encoded with `encoding`, which also fixes the number of
    /// classes.
    ///
    /// # Errors
    /// Returns an error if `values` does not have one value per example or
    /// holds a value that `encoding` does not map.
    ///
    /// # Examples
    /// See [`MulticlassEncoding`].
    pub fn with_multiclass_labels(
        self,
        values: &[f64],
        encoding: &MulticlassEncoding,
    ) -> Result<Sample<Multiclass>, String> {
        if values.len() != self.n_sample {
            return Err("the target needs one label per row".into());
        }
        Ok(Sample {
            target: encoding.encode(values)?,
            features: self,
        })
    }

    /// Reads an SVMlight file into sparse [`Features`] and the raw labels.
    ///
    /// Each line of an SVMlight file has the following form:
    /// ```txt
    /// y index:value index:value
    /// ```
    /// where `y` is the target label of type `f64`,
    /// `index` is the feature index, and `value` is the value
    /// at the feature. Index `k` becomes a feature named `Feat. [k+1]`;
    /// all-zero features are removed afterwards. Blank lines, text after
    /// `#`, and `qid:` fields are ignored.
    ///
    /// **Note**
    /// The SVMLight format file is basically 1-indexed,
    /// while the `sklearn.datasets.dump_svmlight_file` outputs
    /// a svmlight format file with 0-indexed, by default.
    pub(super) fn from_svmlight<P: AsRef<Path>>(file: P) -> io::Result<(Self, Vec<f64>)> {
        let mut features = Vec::new();
        let mut target = Vec::new();
        let mut n_sample = 0_usize;

        // Open the given `file`.
        let file = File::open(file)?;
        let lines = BufReader::new(file).lines();

        // For each line of the file
        for line in lines {
            let line = line?;
            // Drop a trailing comment, then skip blank lines.
            let line = line.split('#').next().unwrap_or("");
            let mut words = line.split_whitespace();
            // The first word corresponds to the target value.
            let Some(y) = words.next() else {
                continue;
            };
            let y = y.parse::<f64>().expect("Failed to parse the target value.");
            target.push(y);

            for word in words {
                // Query ids of ranking data are not features.
                if word.starts_with("qid:") {
                    continue;
                }
                let (i, x) = index_and_feature(word);

                while features.len() <= i {
                    let k = features.len() + 1;
                    let name = format!("Feat. [{k}]");
                    features.push(Feature::sparse(name, 0));
                }

                features[i].append((n_sample, x));
            }
            n_sample += 1;
        }

        let n_feature = features.len();

        features.iter_mut().for_each(|feat| {
            feat.set_size(n_sample);
        });

        let name_to_index = features
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name().to_string(), i))
            .collect::<HashMap<_, _>>();

        let mut sample = Self {
            name_to_index: Arc::new(name_to_index),
            features: Arc::new(features),
            n_sample,
            n_feature,
            names: OnceLock::new(),
        };

        sample.remove_allzero_features();

        Ok((sample, target))
    }

    /// Removes the empty features in `self.features`.
    fn remove_allzero_features(&mut self) {
        self.names = OnceLock::new();
        let features = mem::take(Arc::make_mut(&mut self.features));
        let features: Vec<Feature> = features
            .into_iter()
            .filter(|feat| !feat.is_empty())
            .collect();
        self.name_to_index = Arc::new(
            features
                .iter()
                .enumerate()
                .map(|(i, feat)| (feat.name().to_string(), i))
                .collect(),
        );
        self.n_feature = features.len();
        self.features = Arc::new(features);
    }

    /// Returns the features of the rows `rows`, in that order. A row may
    /// appear several times (e.g. when drawing with replacement) or not at
    /// all. Feature names and storage (dense or sparse) are kept;
    /// [`Sample::select_rows`] also keeps the target.
    ///
    /// Time complexity: `O(n k)` for `n = rows.len()` and `k` features, with
    /// an extra `O(log m)` factor for sparse features.
    ///
    /// # Panics
    /// Panics if a row is out of range.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::Features;
    ///
    /// let rows = vec![vec![0.0], vec![1.0], vec![2.0]];
    /// let features = Features::from_dense(&rows).unwrap();
    /// let sub = features.select_rows(&[2, 0, 2]);
    /// assert_eq!(sub.shape(), (3, 1));
    /// assert_eq!(sub["feature_0"][0], 2.0);
    /// ```
    #[must_use]
    pub fn select_rows(&self, rows: &[usize]) -> Self {
        assert!(
            rows.iter().all(|&i| i < self.n_sample),
            "row index out of range for a sample of {} rows",
            self.n_sample
        );
        let features = self
            .features
            .iter()
            .map(|feature| match feature {
                Feature::Dense { name, vals } => Feature::Dense {
                    name: name.clone(),
                    vals: rows.iter().map(|&i| vals[i]).collect(),
                },
                Feature::Sparse { name, .. } => Feature::Sparse {
                    name: name.clone(),
                    vals: rows
                        .iter()
                        .enumerate()
                        .map(|(new, &i)| (new, feature[i]))
                        .filter(|&(_, v)| v != 0.0)
                        .collect(),
                    size: rows.len(),
                },
            })
            .collect();
        Self {
            name_to_index: self.name_to_index.clone(),
            features: Arc::new(features),
            n_sample: rows.len(),
            n_feature: self.n_feature,
            names: OnceLock::new(),
        }
    }

    /// Returns `(number of examples, number of features)`.
    /// The label column is not counted as a feature.
    ///
    /// # Examples
    /// ```
    /// use std::io::BufReader;
    /// use miniboosts::{Features, Sample};
    ///
    /// let csv = b"x,y,class\n-2,0,-1\n1,0.5,1\n3,1,1\n";
    /// let sample: Sample = Features::from_reader(BufReader::new(&csv[..]), true)
    ///     .unwrap()
    ///     .set_target("class")
    ///     .unwrap();
    /// let (n_sample, n_feature) = sample.shape();
    /// assert_eq!((n_sample, n_feature), (3, 2));
    /// // A probability vector over the examples, as passed to weak learners.
    /// let uniform = vec![1.0 / n_sample as f64; n_sample];
    /// assert_eq!(uniform.len(), sample.target().len());
    /// ```
    pub fn shape(&self) -> (usize, usize) {
        (self.n_sample, self.n_feature)
    }

    /// Renames all feature columns, in column order, and returns the old names.
    ///
    /// # Panics
    /// Panics if `names.len()` differs from the number of features.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::Features;
    ///
    /// let rows = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    /// let mut sample = Features::from_dense(&rows).unwrap();
    /// let old = sample.replace_names(["height", "weight"]);
    /// assert_eq!(old, ["feature_0", "feature_1"]);
    /// assert_eq!(sample["weight"][1], 4.0);
    /// ```
    pub fn replace_names<S, T>(&mut self, names: T) -> Vec<String>
    where
        S: ToString + std::fmt::Display,
        T: AsRef<[S]>,
    {
        let names = names.as_ref();
        self.names = OnceLock::new();

        let n_features = self.shape().1;
        let n_names = names.len();
        assert_eq!(
            n_names, n_features,
            "The number of names is \
            not equal to the one of `self.features.`"
        );

        let old_names = names
            .iter()
            .zip(&mut Arc::make_mut(&mut self.features)[..])
            .map(|(name, feature)| feature.replace_name(name))
            .collect();

        self.name_to_index = Arc::new(
            self.features
                .iter()
                .map(|feature| feature.name().to_string())
                .enumerate()
                .map(|(i, name)| (name, i))
                .collect(),
        );
        old_names
    }

    /// Returns `(Σ_i w_i x_ij, Σ_i w_i (x_ij - mean_j)^2)` for each feature
    /// `j`; see [`Feature::weighted_mean_and_variance`].
    ///
    /// These are the weighted mean and variance only if `weight` is a
    /// probability vector (nonnegative entries summing to one) with one
    /// entry per example; this is not checked.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::Features;
    ///
    /// let rows = vec![vec![0.0], vec![2.0], vec![4.0]];
    /// let sample = Features::from_dense(&rows).unwrap();
    /// let stats = sample.weighted_mean_and_variance([0.5, 0.0, 0.5]);
    /// // Mean 0.5 * 0 + 0.5 * 4 = 2; variance 0.5 * 4 + 0.5 * 4 = 4.
    /// // Both are exact in binary floating point.
    /// assert_eq!(stats, vec![(2.0, 4.0)]);
    /// ```
    pub fn weighted_mean_and_variance<T>(&self, weight: T) -> Vec<(f64, f64)>
    where
        T: AsRef<[f64]>,
    {
        let weight = weight.as_ref();
        self.features()
            .par_iter()
            .map(|feat| feat.weighted_mean_and_variance(weight))
            .collect()
    }

    /// Returns `Σ_i w_i x_ij` for each feature `j`;
    /// see [`Feature::weighted_mean`].
    ///
    /// This is the weighted mean only if `weight` is a probability vector
    /// (nonnegative entries summing to one) with one entry per example;
    /// this is not checked.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::Features;
    ///
    /// let rows = vec![vec![0.0, 1.0], vec![2.0, 1.0], vec![4.0, 1.0]];
    /// let sample = Features::from_dense(&rows).unwrap();
    /// // Exact: every product and partial sum is a dyadic rational.
    /// assert_eq!(sample.weighted_mean([0.25, 0.25, 0.5]), vec![2.5, 1.0]);
    /// ```
    pub fn weighted_mean<T>(&self, weight: T) -> Vec<f64>
    where
        T: AsRef<[f64]>,
    {
        let weight = weight.as_ref();
        self.features()
            .par_iter()
            .map(|feat| feat.weighted_mean(weight))
            .collect()
    }
}

impl<L: Label> Sample<L> {
    /// Makes a sample from a dense row-major matrix `rows` and the labels
    /// `target`; the same as [`Features::from_dense`] followed by
    /// [`Features::with_labels`].
    ///
    /// # Errors
    /// Returns the errors of [`Features::from_dense`] and
    /// [`Features::with_labels`].
    ///
    /// # Examples
    /// ```
    /// use miniboosts::{Real, Sample};
    ///
    /// let rows = vec![vec![-1.0, 0.5], vec![2.0, 0.0], vec![3.0, -0.5]];
    /// let sample: Sample = Sample::from_dense(&rows, &[-1.0, 1.0, 1.0]).unwrap();
    /// assert_eq!(sample.shape(), (3, 2));
    /// assert_eq!(sample.target(), &[-1.0, 1.0, 1.0]);
    ///
    /// // Binary labels must be ±1; real targets may be any finite value.
    /// assert!(Sample::<Real>::from_dense(&rows, &[0.0, 0.5, 2.0]).is_ok());
    /// assert!(Sample::<miniboosts::Binary>::from_dense(&rows, &[0.0, 1.0, 1.0]).is_err());
    /// ```
    pub fn from_dense(rows: &[Vec<f64>], target: &[f64]) -> Result<Self, String> {
        Features::from_dense(rows)?.with_labels(target.to_vec())
    }

    /// Makes a sample from dense columns and the labels `target`; see
    /// [`Features::from_columns`] and [`Features::with_labels`].
    ///
    /// # Errors
    /// Returns the errors of [`Features::from_columns`] and
    /// [`Features::with_labels`].
    pub fn from_columns(columns: Vec<Vec<f64>>, target: &[f64]) -> Result<Self, String> {
        Features::from_columns(columns)?.with_labels(target.to_vec())
    }

    /// Makes a sample from a CSC matrix and the labels `target`; see
    /// [`Features::from_csc`] and [`Features::with_labels`].
    ///
    /// # Errors
    /// Returns the errors of [`Features::from_csc`] and
    /// [`Features::with_labels`].
    pub fn from_csc(
        n_rows: usize,
        indptr: &[usize],
        indices: &[usize],
        data: &[f64],
        target: &[f64],
    ) -> Result<Self, String> {
        Features::from_csc(n_rows, indptr, indices, data)?.with_labels(target.to_vec())
    }

    /// Makes a sample from a CSR matrix and the labels `target`; see
    /// [`Features::from_csr`] and [`Features::with_labels`].
    ///
    /// # Errors
    /// Returns the errors of [`Features::from_csr`] and
    /// [`Features::with_labels`].
    pub fn from_csr(
        n_features: usize,
        indptr: &[usize],
        indices: &[usize],
        data: &[f64],
        target: &[f64],
    ) -> Result<Self, String> {
        Features::from_csr(n_features, indptr, indices, data)?.with_labels(target.to_vec())
    }

    /// Returns the target, one entry per example.
    pub fn target(&self) -> &L::Target {
        &self.target
    }

    /// Returns the features without the target. A sample also derefs to
    /// them, so this is needed only to name the type explicitly.
    pub fn features_only(&self) -> &Features {
        &self.features
    }

    /// Returns a sample with the same features (shared, not copied) and the
    /// target `values` of label type `M`.
    ///
    /// Boosters that fit real-valued working responses (for example
    /// gradient boosting's pseudo-residuals) use it to pass them to a
    /// regression weak learner as a [`Sample<Real>`](crate::Real). Since the
    /// features are shared, a weak learner recognizes the sample it was built
    /// for ([`Features::same_features`]).
    ///
    /// # Panics
    /// Panics if `values` does not have one value per example or is not a
    /// valid target of type `M` (see [`Label::from_values`]).
    ///
    /// # Examples
    /// ```
    /// use miniboosts::{Real, Sample};
    ///
    /// let rows = vec![vec![0.0], vec![1.0]];
    /// let sample: Sample = Sample::from_dense(&rows, &[-1.0, 1.0]).unwrap();
    /// let residuals = sample.with_target::<Real>(vec![0.25, -0.5]);
    /// assert_eq!(residuals.target(), &[0.25, -0.5]);
    /// assert_eq!(residuals["feature_0"][1], 1.0);
    /// ```
    #[must_use]
    pub fn with_target<M: Label>(&self, values: Vec<f64>) -> Sample<M> {
        assert_eq!(
            values.len(),
            self.n_sample,
            "the target needs one value per example"
        );
        let target = M::from_values(values).unwrap_or_else(|e| panic!("{e}"));
        let features = Features {
            name_to_index: Arc::clone(&self.name_to_index),
            features: Arc::clone(&self.features.features),
            n_sample: self.n_sample,
            n_feature: self.n_feature,
            // Shared too, so that the hypotheses fitted on the copies of every
            // round hold one list of names.
            names: OnceLock::from(self.shared_names()),
        };
        Sample { features, target }
    }

    /// Returns the sample made of the rows `rows`, in that order; see
    /// [`Features::select_rows`]. The target is selected alike.
    ///
    /// # Panics
    /// Panics if a row is out of range.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::Sample;
    ///
    /// let rows = vec![vec![0.0], vec![1.0], vec![2.0]];
    /// let sample: Sample = Sample::from_dense(&rows, &[-1.0, 1.0, 1.0]).unwrap();
    /// let sub = sample.select_rows(&[2, 0, 2]);
    /// assert_eq!(sub.shape(), (3, 1));
    /// assert_eq!(sub.target(), &[1.0, -1.0, 1.0]);
    /// ```
    #[must_use]
    pub fn select_rows(&self, rows: &[usize]) -> Self {
        Self {
            features: self.features.select_rows(rows),
            target: L::select(&self.target, rows),
        }
    }

    /// Splits `self` into `(training, test)`, preserving the order in `ix`.
    /// `ix` must be a permutation of all row indices. The half-open interval
    /// `ix[start..end]` selects test rows; the remainder selects training rows.
    /// Empty partitions are valid. Feature names and storage (dense/sparse)
    /// are kept. Useful for cross-validation folds.
    ///
    /// # Panics
    /// Panics for an invalid permutation or interval.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::Sample;
    ///
    /// let rows = (0..6).map(|i| vec![i as f64]).collect::<Vec<_>>();
    /// let y = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
    /// let sample: Sample = Sample::from_dense(&rows, &y).unwrap();
    ///
    /// // `ix` must contain every row index exactly once (a permutation).
    /// // Here the test set is the half-open interval `ix[2..4]`, i.e. rows
    /// // 1 and 4; the training set is rows 5, 0, 2, 3 in this order.
    /// let ix = [5, 0, 1, 4, 2, 3];
    /// let (train, test) = sample.split(ix, 2, 4);
    /// assert_eq!(test.shape(), (2, 1));
    /// assert_eq!(test.at(0), (vec![1.0], -1.0));
    /// assert_eq!(test.at(1), (vec![4.0], 1.0));
    /// assert_eq!(train.shape(), (4, 1));
    /// assert_eq!(train["feature_0"][0], 5.0);
    /// assert_eq!(train.target(), &[1.0, -1.0, -1.0, 1.0]);
    ///
    /// // k-fold cross-validation: fold `k` tests on `ix[k * size..(k + 1) * size]`.
    /// let (n_fold, size) = (3, 2);
    /// for k in 0..n_fold {
    ///     let (train, test) = sample.split(ix, k * size, (k + 1) * size);
    ///     assert_eq!((train.shape().0, test.shape().0), (4, 2));
    /// }
    ///
    /// // `start == end` gives an empty test set.
    /// let (train, test) = sample.split(ix, 0, 0);
    /// assert_eq!((train.shape().0, test.shape().0), (6, 0));
    /// ```
    pub fn split<T>(&self, ix: T, start: usize, end: usize) -> (Self, Self)
    where
        T: AsRef<[usize]>,
    {
        let ix = ix.as_ref();
        assert!(
            start <= end && end <= self.n_sample,
            "invalid split interval"
        );
        assert_eq!(ix.len(), self.n_sample, "split requires all row indices");
        let mut seen = vec![false; self.n_sample];
        for &i in ix {
            assert!(
                i < self.n_sample && !seen[i],
                "split requires a permutation"
            );
            seen[i] = true;
        }
        let train_rows = ix[..start]
            .iter()
            .chain(&ix[end..])
            .copied()
            .collect::<Vec<_>>();
        let train = self.select_rows(&train_rows);
        let test = self.select_rows(&ix[start..end]);

        (train, test)
    }
}

impl<L: Label<Target = Vec<f64>>> Sample<L> {
    /// Returns the distinct target values in ascending order.
    ///
    /// # Panics
    /// Panics if a value is NaN.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::Sample;
    ///
    /// let rows = vec![vec![0.0]; 4];
    /// let sample: Sample = Sample::from_dense(&rows, &[1.0, -1.0, 1.0, -1.0]).unwrap();
    /// assert_eq!(sample.unique_target(), vec![-1.0, 1.0]);
    /// ```
    pub fn unique_target(&self) -> Vec<f64> {
        let mut target = self.target.clone();
        target.sort_by(|a, b| a.partial_cmp(b).unwrap());

        target.dedup();
        target
    }

    /// Returns the `idx`-th example as `(x, y)`, where `x` holds its feature
    /// values in column order and `y` is its target.
    ///
    /// # Panics
    /// Panics if `idx` is out of bounds.
    pub fn at(&self, idx: usize) -> (Vec<f64>, f64) {
        let x = self
            .features()
            .iter()
            .map(|feat| feat[idx])
            .collect::<Vec<f64>>();
        let y = self.target[idx];

        (x, y)
    }

    /// Returns, for each feature, the weighted mean over the examples whose
    /// label equals `y`, normalized by those examples' total weight;
    /// see [`Feature::weighted_mean_for_label`].
    ///
    /// # Panics
    /// Panics if `weight` has the wrong length, contains a negative or
    /// non-finite entry, or the examples labeled `y` have zero total weight.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::Sample;
    ///
    /// let rows = vec![vec![0.0], vec![2.0], vec![4.0]];
    /// let sample: Sample = Sample::from_dense(&rows, &[-1.0, 1.0, 1.0]).unwrap();
    /// // Positive examples have weights 1 and 3: (1 * 2 + 3 * 4) / 4 = 3.5.
    /// // The weights need not sum to one.
    /// assert_eq!(sample.weighted_mean_for_label(1.0, [5.0, 1.0, 3.0]), vec![3.5]);
    /// assert_eq!(sample.weighted_mean_for_label(-1.0, [5.0, 1.0, 3.0]), vec![0.0]);
    /// ```
    pub fn weighted_mean_for_label<T>(&self, y: f64, weight: T) -> Vec<f64>
    where
        T: AsRef<[f64]>,
    {
        let weight = weight.as_ref();
        let target: &[f64] = self.target();
        self.features()
            .par_iter()
            .map(|feat| feat.weighted_mean_for_label(y, target, weight))
            .collect()
    }

    /// Returns, for each feature, the weighted mean and population variance
    /// over the examples whose label equals `y`, normalized by those
    /// examples' total weight;
    /// see [`Feature::weighted_mean_and_variance_for_label`].
    ///
    /// # Panics
    /// Same conditions as [`Sample::weighted_mean_for_label`].
    ///
    /// # Examples
    /// ```
    /// use miniboosts::Sample;
    ///
    /// let rows = vec![vec![0.0], vec![2.0], vec![4.0]];
    /// let sample: Sample = Sample::from_dense(&rows, &[-1.0, 1.0, 1.0]).unwrap();
    /// // Positive examples 2 and 4 with equal weight: mean 3, variance 1.
    /// let stats = sample.weighted_mean_and_variance_for_label(1.0, [1.0, 1.0, 1.0]);
    /// assert_eq!(stats, vec![(3.0, 1.0)]);
    /// ```
    pub fn weighted_mean_and_variance_for_label<T>(&self, y: f64, weight: T) -> Vec<(f64, f64)>
    where
        T: AsRef<[f64]>,
    {
        let weight = weight.as_ref();
        let target: &[f64] = self.target();
        self.features()
            .par_iter()
            .map(|feat| feat.weighted_mean_and_variance_for_label(y, target, weight))
            .collect()
    }
}

#[cfg(test)]
impl Features {
    /// The label [`Sample::dummy`] gives row `row` of features of its shape:
    /// `+1` for the first half, `-1` for the rest. Test doubles that compute
    /// margins `y_i h(x_i)` from the features use it.
    ///
    /// # Panics
    /// Panics unless `self` has the single `dummy` feature of
    /// [`Features::dummy`].
    pub(crate) fn dummy_label(&self, row: usize) -> f64 {
        assert!(
            self.n_feature == 1 && self.features[0].name() == "dummy",
            "dummy_label needs the features of `Sample::dummy`"
        );
        if row < self.n_sample / 2 { 1.0 } else { -1.0 }
    }
}

impl Sample<Multiclass> {
    /// Checks that the sample can train a multi-class booster: at least two
    /// different classes occur.
    ///
    /// # Panics
    /// Panics if fewer than two classes occur.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::{Multiclass, Sample};
    ///
    /// let rows = [vec![0.0], vec![1.0]];
    /// let sample = Sample::<Multiclass>::from_dense(&rows, &[0.0, 1.0]).unwrap();
    /// sample.assert_multiple_classes();
    /// ```
    pub fn assert_multiple_classes(&self) {
        let labels = self.target.labels();
        assert!(
            labels.iter().any(|y| *y != labels[0]),
            "the training sample needs examples of at least two classes"
        );
    }
}

impl Sample<Binary> {
    /// Constructs a placeholder sample with `n_sample` examples and a single
    /// all-zero feature named `dummy` (see [`Features::dummy`]), intended for
    /// tests of boosters and solvers whose hypotheses ignore the features.
    /// The first `n_sample / 2` (rounded down) labels are `+1` and the rest
    /// are `-1`, so `dummy(1)` has the single label `-1`.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::Sample;
    ///
    /// let sample = Sample::dummy(5);
    /// assert_eq!(sample.shape(), (5, 1));
    /// assert_eq!(sample.target(), &[1.0, 1.0, -1.0, -1.0, -1.0]);
    /// assert_eq!(sample["dummy"][3], 0.0);
    /// ```
    pub fn dummy(n_sample: usize) -> Self {
        let half = n_sample / 2;
        let mut target = vec![1f64; n_sample];
        target[half..].iter_mut().for_each(|y| {
            *y = -1f64;
        });
        Self {
            features: Features::dummy(n_sample),
            target,
        }
    }

    /// Checks that both classes occur, as binary boosters require of the
    /// training sample; they call this in [`crate::Booster::preprocess`].
    /// The labels themselves are `±1` by construction.
    ///
    /// # Panics
    /// Panics if the sample has fewer than two distinct labels.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::Sample;
    ///
    /// let rows = vec![vec![0.0]; 3];
    /// let sample: Sample = Sample::from_dense(&rows, &[-1.0, 1.0, 1.0]).unwrap();
    /// sample.assert_both_classes();
    ///
    /// let one_class: Sample = Sample::from_dense(&rows, &[1.0, 1.0, 1.0]).unwrap();
    /// assert!(std::panic::catch_unwind(|| one_class.assert_both_classes()).is_err());
    /// ```
    pub fn assert_both_classes(&self) {
        let n_label = self
            .target
            .iter()
            .map(|&y| y as i32)
            .collect::<HashSet<_>>()
            .len();
        assert!(
            n_label >= 2,
            "The target values take less than 2 kinds. \
             Expected 2 kinds, got {n_label} kinds."
        );
    }
}

/// Parse the following type of `str` to the pair of `(usize, f64)`.
/// `index:value`, where `index: usize` and `value: f64`.
fn index_and_feature(word: &str) -> (usize, f64) {
    let mut i_x = word.split(':');
    let i = i_x
        .next()
        .unwrap()
        .trim()
        .parse::<usize>()
        .expect("Failed to parse an index.");
    let x = i_x
        .next()
        .unwrap()
        .trim()
        .parse::<f64>()
        .expect("Failed to parse a feature value.");

    (i, x)
}

/// `sample[name]` returns the feature column named `name`.
///
/// # Panics
/// Panics if no feature column is named `name`.
///
/// # Examples
/// ```
/// use miniboosts::Features;
///
/// let features = Features::from_dense(&[vec![1.0, 2.0]]).unwrap();
/// let column = &features["feature_1"];
/// assert!(column.is_dense());
/// assert_eq!(column[0], 2.0);
/// ```
impl<S> Index<S> for Features
where
    S: AsRef<str>,
{
    type Output = Feature;

    fn index(&self, name: S) -> &Self::Output {
        let name: &str = name.as_ref();
        let k = *self.name_to_index.get(name).unwrap();
        &self.features[k]
    }
}

#[cfg(test)]
mod tests {
    use crate::core::label::Real;
    #[test]
    fn from_columns_agrees_with_from_dense() {
        let rows = vec![vec![1.0, -2.0], vec![0.0, 4.5], vec![3.0, 0.25]];
        let columns = vec![vec![1.0, 0.0, 3.0], vec![-2.0, 4.5, 0.25]];
        let y = [1.0, -1.0, 1.0];
        let by_row: Sample = Sample::from_dense(&rows, &y).unwrap();
        let by_column: Sample = Sample::from_columns(columns.clone(), &y).unwrap();
        assert_eq!(by_column.shape(), by_row.shape());
        assert_eq!(by_column.target(), by_row.target());
        for (c, r) in by_column.features().iter().zip(by_row.features()) {
            assert!(c.is_dense());
            assert_eq!(c.name(), r.name());
            assert_eq!(c.clone().into_vals(), r.clone().into_vals());
        }

        let ok = |columns: Vec<Vec<f64>>, y: Option<&[f64]>| match y {
            Some(y) => Sample::<Real>::from_columns(columns, y).is_ok(),
            None => Features::from_columns(columns).is_ok(),
        };
        assert!(!ok(vec![], None));
        assert!(!ok(vec![vec![]], None));
        assert!(!ok(vec![vec![1.0], vec![1.0, 2.0]], None));
        assert!(!ok(vec![vec![1.0, f64::NAN]], None));
        assert!(!ok(columns.clone(), Some(&[1.0, -1.0])));
        assert!(!ok(columns, Some(&[1.0, -1.0, f64::INFINITY])));
    }

    #[test]
    fn from_csc_agrees_with_from_dense() {
        // Column 1 is all zero and column 2 stores an explicit zero.
        let rows = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 0.0, -4.0],
            vec![2.0, 0.0, 0.0],
        ];
        let y = [1.0, -1.0, 1.0];
        let dense: Sample = Sample::from_dense(&rows, &y).unwrap();
        let sparse: Sample =
            Sample::from_csc(3, &[0, 2, 2, 4], &[0, 2, 0, 1], &[1.0, 2.0, 0.0, -4.0], &y).unwrap();
        assert_eq!(sparse.shape(), dense.shape());
        assert_eq!(sparse.target(), dense.target());
        for (s, d) in sparse.features().iter().zip(dense.features()) {
            assert!(s.is_sparse());
            assert_eq!(s.name(), d.name());
            for row in 0..3 {
                assert_eq!(s[row], d[row]);
            }
        }
        // The explicit zero is not stored.
        let Feature::Sparse { vals, .. } = &sparse.features()[2] else {
            unreachable!()
        };
        assert_eq!(vals, &[(1, -4.0)]);
    }

    #[test]
    fn from_csr_agrees_with_from_csc() {
        // [[1, 0, 0], [0, 0, -4], [2, 0, 0]] with an explicit zero at (0, 2).
        let y = [1.0, -1.0, 1.0];
        let csc: Sample =
            Sample::from_csc(3, &[0, 2, 2, 4], &[0, 2, 0, 1], &[1.0, 2.0, 0.0, -4.0], &y).unwrap();
        let csr: Sample =
            Sample::from_csr(3, &[0, 2, 3, 4], &[0, 2, 2, 0], &[1.0, 0.0, -4.0, 2.0], &y).unwrap();
        assert_eq!(csr.shape(), csc.shape());
        assert_eq!(csr.target(), csc.target());
        for (r, c) in csr.features().iter().zip(csc.features()) {
            let (
                Feature::Sparse {
                    vals: a, size: m, ..
                },
                Feature::Sparse {
                    vals: b, size: n, ..
                },
            ) = (r, c)
            else {
                unreachable!()
            };
            assert_eq!((r.name(), a, m), (c.name(), b, n));
        }
        assert_eq!(csr["feature_0"][2], 2.0);
    }

    #[test]
    fn from_csr_rejects_malformed_input() {
        let ok = |d, indptr: &[usize], indices: &[usize], data: &[f64], y: Option<&[f64]>| match y {
            Some(y) => Sample::<Real>::from_csr(d, indptr, indices, data, y).is_ok(),
            None => Features::from_csr(d, indptr, indices, data).is_ok(),
        };
        assert!(ok(2, &[0, 1, 1], &[1], &[1.0], Some(&[1.0, -1.0])));
        assert!(!ok(2, &[0], &[], &[], None)); // no row
        assert!(!ok(2, &[], &[], &[], None));
        assert!(!ok(0, &[0, 0], &[], &[], None)); // no feature
        assert!(!ok(2, &[0, 1], &[1], &[1.0, 2.0], None)); // lengths differ
        assert!(!ok(2, &[1, 1], &[1], &[1.0], None)); // does not start at 0
        assert!(!ok(2, &[0, 2], &[1], &[1.0], None)); // does not end at nnz
        assert!(!ok(2, &[0, 2, 1, 2], &[0, 1], &[1.0, 1.0], None)); // decreases
        assert!(!ok(2, &[0, 3, 2], &[0, 1], &[1.0, 1.0], None)); // exceeds nnz
        assert!(!ok(2, &[0, 2], &[1, 0], &[1.0, 1.0], None)); // unsorted
        assert!(!ok(2, &[0, 2], &[1, 1], &[1.0, 1.0], None)); // duplicate
        assert!(!ok(2, &[0, 1], &[2], &[1.0], None)); // feature out of range
        assert!(!ok(2, &[0, 1], &[0], &[f64::NAN], None));
        assert!(!ok(2, &[0, 1], &[0], &[1.0], Some(&[1.0, -1.0]))); // target length
        assert!(!ok(2, &[0, 1], &[0], &[1.0], Some(&[f64::INFINITY])));
    }

    #[test]
    fn from_csc_rejects_malformed_input() {
        let ok = |n, indptr: &[usize], indices: &[usize], data: &[f64], y: Option<&[f64]>| match y {
            Some(y) => Sample::<Real>::from_csc(n, indptr, indices, data, y).is_ok(),
            None => Features::from_csc(n, indptr, indices, data).is_ok(),
        };
        assert!(ok(2, &[0, 1], &[1], &[1.0], Some(&[1.0, -1.0])));
        assert!(!ok(0, &[0, 0], &[], &[], None)); // no row
        assert!(!ok(2, &[0], &[], &[], None)); // no feature
        assert!(!ok(2, &[], &[], &[], None));
        assert!(!ok(2, &[0, 1], &[1], &[1.0, 2.0], None)); // lengths differ
        assert!(!ok(2, &[1, 1], &[1], &[1.0], None)); // does not start at 0
        assert!(!ok(2, &[0, 2], &[1], &[1.0], None)); // does not end at nnz
        assert!(!ok(2, &[0, 2, 1, 2], &[0, 1], &[1.0, 1.0], None)); // decreases
        assert!(!ok(2, &[0, 3, 2], &[0, 1], &[1.0, 1.0], None)); // exceeds nnz
        assert!(!ok(2, &[0, 2], &[1, 0], &[1.0, 1.0], None)); // unsorted
        assert!(!ok(2, &[0, 2], &[1, 1], &[1.0, 1.0], None)); // duplicate
        assert!(!ok(2, &[0, 1], &[2], &[1.0], None)); // row out of range
        assert!(!ok(2, &[0, 1], &[0], &[f64::NAN], None));
        assert!(!ok(2, &[0, 1], &[0], &[1.0], Some(&[1.0]))); // target length
        assert!(!ok(2, &[0, 1], &[0], &[1.0], Some(&[1.0, f64::INFINITY])));
    }

    #[test]
    fn with_target_shares_features_until_one_side_changes() {
        let rows = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let sample: Sample = Sample::from_dense(&rows, &[1.0, -1.0]).unwrap();
        let mut copy = sample.with_target::<Real>(vec![0.5, 0.25]);
        assert!(Arc::ptr_eq(
            sample.shared_features(),
            copy.shared_features()
        ));
        assert!(Arc::ptr_eq(
            sample.shared_features(),
            sample.clone().shared_features()
        ));
        assert_eq!(copy.target(), &[0.5, 0.25]);
        assert_eq!(sample.target(), &[1.0, -1.0]);

        // Renaming the copy's features leaves the original untouched.
        copy.replace_names(["a", "b"]);
        assert!(!Arc::ptr_eq(
            sample.shared_features(),
            copy.shared_features()
        ));
        assert_eq!(copy["b"][1], 4.0);
        assert_eq!(sample["feature_1"][1], 4.0);
        assert_eq!(sample.features()[0].name(), "feature_0");

        // So does taking one of the copy's features as its target.
        let copy = sample
            .features_only()
            .clone()
            .set_target::<Real>("feature_0")
            .unwrap();
        assert_eq!(
            (copy.shape(), copy.target().as_slice()),
            ((2, 1), &[1.0, 3.0][..])
        );
        assert_eq!((sample.shape(), sample["feature_0"][1]), ((2, 2), 3.0));
    }

    #[test]
    fn select_rows_keeps_sparse_features_sparse() {
        let mut sparse = Feature::sparse("s", 4);
        sparse.append((1, 2.0));
        sparse.append((3, -1.0));
        let mut dense = Feature::dense("d");
        for v in [0.5, 1.5, 2.5, 3.5] {
            dense.append((0, v));
        }
        let sample: Sample = Sample {
            features: Features {
                name_to_index: Arc::new(HashMap::from([
                    ("s".to_string(), 0),
                    ("d".to_string(), 1),
                ])),
                features: Arc::new(vec![sparse, dense]),
                n_sample: 4,
                n_feature: 2,
                names: OnceLock::new(),
            },
            target: vec![1.0, -1.0, 1.0, -1.0],
        };
        let sub = sample.select_rows(&[3, 3, 0, 1]);
        assert!(sub["s"].is_sparse() && sub["d"].is_dense());
        assert_eq!(
            (0..4).map(|i| sub["s"][i]).collect::<Vec<_>>(),
            vec![-1.0, -1.0, 0.0, 2.0]
        );
        assert_eq!(
            (0..4).map(|i| sub["d"][i]).collect::<Vec<_>>(),
            vec![3.5, 3.5, 0.5, 1.5]
        );
        assert_eq!(sub.target(), &[-1.0, -1.0, 1.0, -1.0]);
        assert_eq!(sub.shape(), (4, 2));
        let result = std::panic::catch_unwind(|| sample.select_rows(&[4]));
        assert!(result.is_err());
    }

    use super::*;

    fn training_examples(bytes: &[u8], has_header: bool) -> Sample {
        use std::io::BufReader;
        let reader = BufReader::new(bytes);
        Features::from_reader(reader, has_header)
            .unwrap()
            .set_target("class")
            .unwrap()
    }

    #[test]
    fn split_reindexes_sparse_rows_and_preserves_labels() {
        let dense = training_examples(b"x,class\n1,1\n0,-1\n3,1\n4,-1", true);
        let mut sparse = dense.clone();
        sparse.features.features = Arc::new(
            dense
                .features()
                .iter()
                .map(|f| {
                    let mut result = Feature::sparse(f.name(), dense.n_sample);
                    for i in 0..dense.n_sample {
                        result.append((i, f[i]));
                    }
                    result
                })
                .collect(),
        );
        for sample in [dense, sparse] {
            let indices = [3, 0, 2, 1];
            for (start, end) in [(1, 3), (0, 0), (0, 4), (2, 4)] {
                let (train, test) = sample.split(indices, start, end);
                let train_ix = indices[..start]
                    .iter()
                    .chain(&indices[end..])
                    .copied()
                    .collect::<Vec<_>>();
                for (part, expected) in
                    [(&train, train_ix.as_slice()), (&test, &indices[start..end])]
                {
                    assert_eq!(part.n_sample, expected.len());
                    for (i, &source) in expected.iter().enumerate() {
                        assert_eq!(part.at(i), sample.at(source));
                    }
                    for feature in part.features().iter() {
                        assert_eq!(feature.clone().into_vals().len(), expected.len());
                    }
                }
            }
            assert!(std::panic::catch_unwind(|| sample.split([0, 0, 2, 3], 1, 2)).is_err());
        }
    }

    #[test]
    fn svmlight_skips_blank_lines_comments_and_query_ids() {
        let path = std::env::temp_dir().join(format!(
            "miniboosts_test_svmlight_lenient_{}.svm",
            std::process::id()
        ));
        std::fs::write(
            &path,
            "# header comment\n1 0:1.5 1:2 # trailing\n\n-1 qid:3 1:4\n",
        )
        .unwrap();
        let (features, target) = Features::from_svmlight(&path).unwrap();
        let sample: Sample = features.with_labels(target).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(sample.shape(), (2, 2));
        assert_eq!(sample.target(), &[1.0, -1.0]);
        assert_eq!(sample.at(0), (vec![1.5, 2.0], 1.0));
        assert_eq!(sample.at(1), (vec![0.0, 4.0], -1.0));
    }

    #[test]
    fn test_from_reader_01() {
        let bytes = b"\
            test,dummy,class\n\
            0.1,0.2,1.0\n\
            -8.0,2.0,-1.0\n\
            3.0,-9.0,1.0\n\
            -0.001,0.0,-1.0";
        let sample = training_examples(bytes, true);
        println!("{sample:?}");
    }
}
