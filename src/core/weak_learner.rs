//! The [`WeakLearner`] trait: the weak learner's side of the boosting protocol.
use crate::core::Sample;
use crate::core::label::Binary;
use crate::core::problem::{Problem, Weighted};

/// The weak learner's side of the boosting protocol.
///
/// Given a sample and the feedback of a problem `P` posed by a
/// [`crate::Booster`] (for the default problem
/// [`Weighted<Binary>`](crate::Weighted), a `±1`-labeled sample and a
/// distribution over its examples), a weak learner returns a hypothesis of
/// type [`WeakLearner::Hypothesis`]. For classification this is a type
/// implementing [`crate::Classifier`] whose confidence values lie in
/// `[-1, 1]`.
///
/// A weak learner implements `WeakLearner<P>` for each problem it solves:
/// [`crate::DecisionTree`] implements `WeakLearner<Weighted<Binary>>`
/// (written `WeakLearner`), [`crate::RegressionTree`]
/// `WeakLearner<Weighted<Real>>`. A booster accepts a weak learner only for
/// the problem it poses ([`crate::Booster::Problem`]), which the compiler
/// checks.
///
/// Boosting guarantees are typically stated under a *weak-learning
/// assumption*, e.g., that the returned hypothesis has edge
/// `Σ_i d_i y_i h(x_i) >= γ > 0` for **every** distribution `d` the booster
/// requests. Nothing in this trait enforces or checks that assumption; for
/// example, a depth-limited [`crate::DecisionTree`] need not satisfy it.
///
/// # Writing a weak learner
/// Implement exactly these items, for the problem `P` it solves (omitted for
/// the default `Weighted<Binary>`):
/// - [`WeakLearner::Hypothesis`];
/// - [`WeakLearner::produce`].
///
/// Provided, and overridden only if wanted: [`WeakLearner::name`] (the type
/// name by default) and [`WeakLearner::info`] (`None` by default), shown by
/// [`Logger`](crate::Logger).
///
/// # Examples
/// A custom weak learner: decision stumps `h(x) = s * sign(x_f - t)` that
/// maximize the edge over every feature `f`, every observed value `t`, and
/// both signs `s`.
/// ```
/// use std::io::BufReader;
/// use miniboosts::prelude::*;
/// use miniboosts::Sample;
/// use miniboosts::core::helpers;
///
/// #[derive(Clone, Debug)]
/// struct Stump {
///     feature: String,
///     threshold: f64,
///     sign: f64,
/// }
///
/// impl Classifier for Stump {
///     fn confidence(&self, sample: &Features, row: usize) -> f64 {
///         let x = sample[&self.feature][row];
///         if x >= self.threshold { self.sign } else { -self.sign }
///     }
/// }
///
/// struct StumpLearner;
///
/// impl WeakLearner for StumpLearner {
///     type Hypothesis = Stump;
///
///     fn name(&self) -> &str {
///         "Decision stump"
///     }
///
///     fn produce(&self, sample: &Sample, dist: &[f64]) -> Stump {
///         let n_sample = sample.shape().0;
///         let mut best: Option<(f64, Stump)> = None;
///         for feature in sample.features() {
///             for row in 0..n_sample {
///                 let mut h = Stump {
///                     feature: feature.name().to_string(),
///                     threshold: feature[row],
///                     sign: 1.0,
///                 };
///                 // Flipping the sign negates the edge.
///                 let mut edge = helpers::edge(sample, dist, &h);
///                 if edge < 0.0 {
///                     h.sign = -1.0;
///                     edge = -edge;
///                 }
///                 if best.as_ref().is_none_or(|(e, _)| edge > *e) {
///                     best = Some((edge, h));
///                 }
///             }
///         }
///         best.expect("the sample has no examples or no features").1
///     }
/// }
///
/// let csv = b"x,y,class\n-2,0,-1\n-1,1,-1\n-1,-1,-1\n1,0,1\n2,1,1\n1,-1,1\n";
/// let sample: Sample = Features::from_reader(BufReader::new(&csv[..]), true)
///     .unwrap()
///     .set_target("class")
///     .unwrap();
///
/// // Called directly with a distribution ...
/// let n_sample = sample.shape().0;
/// let uniform = vec![1.0 / n_sample as f64; n_sample];
/// let h = StumpLearner.produce(&sample, &uniform);
/// // `x >= 1` separates the classes, so the best stump has edge 1.
/// assert_eq!((h.feature.as_str(), h.threshold, h.sign), ("x", 1.0, 1.0));
/// // Tolerance: the edge sums six terms of 1/6, so it is 1 up to rounding.
/// assert!((helpers::edge(&sample, &uniform, &h) - 1.0).abs() < 1e-12);
///
/// // ... or plugged into any booster posing `Weighted<Binary>`.
/// let f = AdaBoost::init(&sample).run(&StumpLearner);
/// assert_eq!(f.predict_all(&sample), vec![-1, -1, -1, 1, 1, 1]);
/// ```
pub trait WeakLearner<P: Problem = Weighted<Binary>> {
    /// The hypothesis type returned by [`WeakLearner::produce`].
    type Hypothesis;

    /// Returns the name of the weak learning algorithm, used in logs.
    /// Defaults to the type name.
    fn name(&self) -> &str {
        std::any::type_name::<Self>()
    }

    /// Returns human-readable `(label, value)` pairs describing the weak
    /// learner's configuration, used in logs. Returns `None` by default.
    fn info(&self) -> Option<Vec<(&str, String)>> {
        None
    }

    /// Returns a hypothesis trained on `sample` with the feedback `feedback`
    /// of the problem `P`.
    ///
    /// For [`Weighted`] problems, `feedback[i]` is the weight of the `i`-th
    /// example of `sample`; binary boosters pass a probability vector
    /// (nonnegative entries summing to one) whose length equals the number of
    /// examples. For binary classification, the hypothesis should achieve a
    /// large weighted edge `Σ_i dist[i] y_i h(x_i)` (equivalently, small
    /// weighted error); for real targets, a small weighted squared error.
    /// Implementations may panic on malformed input; see each implementation.
    fn produce(&self, sample: &Sample<P::Label>, feedback: &P::Feedback) -> Self::Hypothesis;
}

/// A borrowed weak learner whose concrete type is erased; only its
/// hypothesis type `H` is known.
///
/// [`Booster::boost`](crate::Booster::boost) is generic over the weak
/// learner, so a booster that stores a closure cannot name the weak
/// learner's type in the closure's signature. Boosters that hand their weak
/// learner to a closure ([`MajorityOfFive`](crate::MajorityOfFive),
/// [`LarsenRitzert`](crate::LarsenRitzert)) pass it as `&DynWeakLearner<H>`,
/// which is a [`WeakLearner`] itself and forwards every call.
///
/// # Examples
/// ```
/// use miniboosts::{DynWeakLearner, Sample, prelude::*};
///
/// let rows = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
/// let sample = Sample::from_dense(&rows, &[-1.0, -1.0, 1.0, 1.0]).unwrap();
/// let stump = DecisionTreeBuilder::new(&sample).max_depth(1).build();
///
/// let erased = DynWeakLearner::new(&stump);
/// assert_eq!(erased.name(), stump.name());
/// let f = AdaBoost::init(&sample).run(&erased);
/// assert_eq!(f.predict_all(&sample), vec![-1, -1, 1, 1]);
/// ```
pub struct DynWeakLearner<'a, H, P: Problem = Weighted<Binary>>(
    &'a dyn WeakLearner<P, Hypothesis = H>,
);

impl<'a, H, P: Problem> DynWeakLearner<'a, H, P> {
    /// Wraps a reference to `weak_learner`.
    ///
    /// Time complexity: `O(1)`.
    ///
    /// # Examples
    /// See [`DynWeakLearner`].
    pub fn new<W>(weak_learner: &'a W) -> Self
    where
        W: WeakLearner<P, Hypothesis = H>,
    {
        Self(weak_learner)
    }
}

/// Shows the name of the wrapped weak learner.
impl<H, P: Problem> std::fmt::Debug for DynWeakLearner<'_, H, P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("DynWeakLearner")
            .field(&self.0.name())
            .finish()
    }
}

impl<H, P: Problem> WeakLearner<P> for DynWeakLearner<'_, H, P> {
    type Hypothesis = H;

    fn name(&self) -> &str {
        self.0.name()
    }

    fn info(&self) -> Option<Vec<(&str, String)>> {
        self.0.info()
    }

    fn produce(&self, sample: &Sample<P::Label>, feedback: &P::Feedback) -> H {
        self.0.produce(sample, feedback)
    }
}
