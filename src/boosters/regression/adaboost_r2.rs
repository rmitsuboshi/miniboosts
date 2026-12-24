//! AdaBoost.R2 (Drucker, 1997) as [`AdaBoostR2`].
use crate::core::{Booster, CurrentHypothesis, Real, Regressor, Sample, WeakLearner, Weighted};
use crate::hypotheses::WeightedMedian;
use crate::optimization::sparsification::SplitMix64;

use std::ops::ControlFlow;

/// How [`AdaBoostR2`] turns an absolute error `|e|` into a loss in `[0, 1]`,
/// relative to the round's largest error `D` (Drucker, 1997, step 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum R2Loss {
    /// `|e| / D`.
    Linear,
    /// `(e / D)²`.
    Square,
    /// `1 - exp(-|e| / D)`.
    Exponential,
}

impl R2Loss {
    fn value(self, error: f64, max_error: f64) -> f64 {
        let ratio = error / max_error;
        match self {
            Self::Linear => ratio,
            Self::Square => ratio * ratio,
            Self::Exponential => -(-ratio).exp_m1(),
        }
    }
}

/// AdaBoost.R2: AdaBoost for regression by reweighting with bounded losses.
///
/// # Algorithm
/// Drucker (1997). Starting from the uniform distribution `p`, round `t`
/// 1. draws `m` examples with replacement according to `p` (a bootstrap
///    sample) and obtains a regressor `h_t` from the weak learner on it;
/// 2. computes, on the whole training sample, the largest error
///    `D = max_i |h_t(x_i) - y_i|` and the losses
///    `L_i ∈ [0, 1]` of the [`R2Loss`];
/// 3. computes the average loss `L̄ = Σ_i p_i L_i`, and stops if `L̄ ≥ 1/2`;
/// 4. sets `β_t = L̄ / (1 - L̄)` and `p_i ∝ p_i β_t^{1 - L_i}`, so examples
///    with small loss lose weight.
///
/// The output is the [`WeightedMedian`] of the `h_t` with weights
/// `ln(1/β_t)`.
///
/// The bootstrap sample is passed to the weak learner as weights
/// `c_i / m`, where `c_i` counts the draws of example `i` (zero for examples
/// not drawn); for a weighted least-squares learner such as the regression
/// tree this equals training on the drawn copies. The draws are what make
/// the rounds differ: a deterministic weighted fit changes little from round
/// to round.
///
/// Implementation choices (not part of the original method):
/// - If `h_t` fits the sample exactly (`D = 0`) or has zero average loss,
///   `β_t = 0` and its weight is infinite: the output is `h_t` alone and
///   training stops.
/// - If the first round already has `L̄ ≥ 1/2`, no hypothesis would remain;
///   `h_1` is kept with weight `1` and training stops.
///
/// Both cases, and a stop at `L̄ ≥ 1/2` in a later round, are reported by
/// [`stop_reason`](Self::stop_reason).
///
/// # Theoretical guarantee
/// None is proved in the paper; it is an empirical adaptation of AdaBoost.M1
/// (Freund and Schapire, 1997) to regression. The rule `L̄ < 1/2` mirrors
/// AdaBoost's weak-learning condition.
///
/// # Limitations
/// - The losses are relative to the round's largest error, so a single
///   outlier scales every loss down.
/// - The weighted median is a step function of the weak predictions; it
///   does not average them.
///
/// # Parameters
/// | Builder method | Default | Meaning |
/// | --- | --- | --- |
/// | [`loss`](Self::loss) | [`R2Loss::Linear`] | How errors become losses. |
/// | [`force_quit_at`](Self::force_quit_at) | `100` | Maximum number of rounds. |
/// | [`seed`](Self::seed) | `0` | Seed of the bootstrap draws. |
///
/// # Reference
/// Harris Drucker.
/// *Improving Regressors using Boosting Techniques.*
/// Proceedings of the 14th International Conference on Machine Learning
/// (ICML), 1997.
///
/// # Examples
/// ```
/// use miniboosts::prelude::*;
/// use miniboosts::{Regressor, Sample};
///
/// let rows: Vec<Vec<f64>> = (0..30).map(|i| vec![i as f64 / 5.0]).collect();
/// let y: Vec<f64> = rows.iter().map(|r| r[0].sin()).collect();
/// let sample = Sample::<Real>::from_dense(&rows, &y).unwrap();
/// let tree = RegressionTreeBuilder::new(&sample).max_depth(2).build();
///
/// let f = AdaBoostR2::init(&sample).force_quit_at(30).run(&tree);
/// let mse = f.predict_all(&sample).iter().zip(&y)
///     .map(|(p, y)| (p - y).powi(2)).sum::<f64>() / y.len() as f64;
/// assert!(mse < 0.1, "{mse}");
/// ```
#[derive(Debug)]
pub struct AdaBoostR2<'a, H> {
    sample: &'a Sample<Real>,
    loss: R2Loss,
    force_quit_at: usize,
    seed: u64,
    rng: SplitMix64,
    dist: Vec<f64>,
    model: WeightedMedian<H>,
    stop_reason: Option<&'static str>,
}

impl<'a, H> AdaBoostR2<'a, H> {
    /// Constructs AdaBoost.R2 for `sample` with the linear loss and at most
    /// 100 rounds.
    ///
    /// # Examples
    /// See [`AdaBoostR2`].
    pub fn init(sample: &'a Sample<Real>) -> Self {
        Self {
            sample,
            loss: R2Loss::Linear,
            force_quit_at: 100,
            seed: 0,
            rng: SplitMix64::new(0),
            dist: Vec::new(),
            model: WeightedMedian::new(),
            stop_reason: None,
        }
    }

    /// Sets the loss.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::prelude::*;
    /// use miniboosts::Sample;
    ///
    /// let rows: Vec<Vec<f64>> = (0..8).map(|i| vec![i as f64]).collect();
    /// let sample = Sample::<Real>::from_dense(&rows, &[0., 1., 4., 9., 16., 25., 36., 49.]).unwrap();
    /// let tree = RegressionTreeBuilder::new(&sample).max_depth(1).build();
    /// let f = AdaBoostR2::init(&sample).loss(R2Loss::Square).force_quit_at(5).run(&tree);
    /// assert!(!f.hypotheses.is_empty());
    /// ```
    #[must_use]
    pub fn loss(mut self, loss: R2Loss) -> Self {
        self.loss = loss;
        self
    }

    /// Sets the maximum number of rounds.
    ///
    /// # Examples
    /// See [`AdaBoostR2`].
    #[must_use]
    pub fn force_quit_at(mut self, iteration: usize) -> Self {
        self.force_quit_at = iteration;
        self
    }

    /// Sets the seed of the bootstrap draws.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::prelude::*;
    /// use miniboosts::{Regressor, Sample};
    ///
    /// let rows: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64]).collect();
    /// let y: Vec<f64> = rows.iter().map(|r| (r[0] / 3.0).sin()).collect();
    /// let sample = Sample::<Real>::from_dense(&rows, &y).unwrap();
    /// let tree = RegressionTreeBuilder::new(&sample).max_depth(2).build();
    /// let fit = |seed| AdaBoostR2::init(&sample).seed(seed).force_quit_at(10).run(&tree);
    /// assert_eq!(fit(4).predict_all(&sample), fit(4).predict_all(&sample));
    /// ```
    #[must_use]
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// The bootstrap weights `c_i / m`: `m` draws with replacement from
    /// `dist`, by inverting its cumulative sum.
    fn bootstrap(&mut self) -> Vec<f64> {
        let m = self.dist.len();
        let mut cumulative = Vec::with_capacity(m);
        let mut total = 0.0;
        for p in &self.dist {
            total += p;
            cumulative.push(total);
        }
        let mut weights = vec![0.0; m];
        let unit = 1.0 / m as f64;
        for _ in 0..m {
            let u = self.rng.uniform() * total;
            let i = cumulative.partition_point(|c| *c < u).min(m - 1);
            weights[i] += unit;
        }
        weights
    }

    /// Returns why training stopped before the round limit, if it did.
    /// Reset by [`Booster::preprocess`].
    ///
    /// # Examples
    /// ```
    /// use miniboosts::prelude::*;
    /// use miniboosts::Sample;
    ///
    /// // A stump fits a step exactly, so the first round ends training.
    /// let rows: Vec<Vec<f64>> = (0..6).map(|i| vec![i as f64]).collect();
    /// let sample = Sample::<Real>::from_dense(&rows, &[1., 1., 1., 4., 4., 4.]).unwrap();
    /// let stump = RegressionTreeBuilder::new(&sample).max_depth(1).build();
    /// let mut booster = AdaBoostR2::init(&sample);
    /// let f = booster.run(&stump);
    /// assert_eq!(f.hypotheses.len(), 1);
    /// assert!(booster.stop_reason().is_some());
    /// ```
    pub fn stop_reason(&self) -> Option<&str> {
        self.stop_reason
    }

    /// The current distribution over the examples.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::prelude::*;
    /// use miniboosts::Sample;
    ///
    /// let rows: Vec<Vec<f64>> = (0..4).map(|i| vec![i as f64]).collect();
    /// let sample = Sample::<Real>::from_dense(&rows, &[0., 1., 2., 3.]).unwrap();
    /// let stump = RegressionTreeBuilder::new(&sample).max_depth(1).build();
    /// let mut booster = AdaBoostR2::init(&sample).force_quit_at(2);
    /// let _ = booster.run(&stump);
    /// assert!((booster.distribution().iter().sum::<f64>() - 1.0).abs() < 1e-12);
    /// ```
    pub fn distribution(&self) -> &[f64] {
        &self.dist
    }
}

impl<H> Booster<H> for AdaBoostR2<'_, H>
where
    H: Regressor + Clone,
{
    type Problem = Weighted<Real>;
    type Output = WeightedMedian<H>;

    fn name(&self) -> &str {
        "AdaBoost.R2"
    }

    fn info(&self) -> Option<Vec<(&str, String)>> {
        let (n_examples, n_feature) = self.sample.shape();
        Some(vec![
            ("# of examples", n_examples.to_string()),
            ("# of features", n_feature.to_string()),
            ("Loss", format!("{:?}", self.loss)),
            ("Max rounds", self.force_quit_at.to_string()),
        ])
    }

    fn preprocess(&mut self) {
        let m = self.sample.shape().0;
        assert!(m > 0, "the sample has no examples");
        self.dist = vec![1.0 / m as f64; m];
        self.rng = SplitMix64::new(self.seed);
        self.model = WeightedMedian::new();
        self.stop_reason = None;
    }

    fn boost<W>(&mut self, weak_learner: &W, iteration: usize) -> ControlFlow<usize>
    where
        W: WeakLearner<Weighted<Real>, Hypothesis = H>,
    {
        if iteration > self.force_quit_at || self.stop_reason.is_some() {
            return ControlFlow::Break(iteration - 1);
        }
        let weights = self.bootstrap();
        let h = weak_learner.produce(self.sample, &weights);
        let errors: Vec<f64> = h
            .predict_all(self.sample)
            .iter()
            .zip(self.sample.target())
            .map(|(p, y)| (p - y).abs())
            .collect();
        assert!(
            errors.iter().all(|e| e.is_finite()),
            "AdaBoost.R2 needs finite weak-hypothesis predictions"
        );
        let max_error = errors.iter().copied().fold(0.0, f64::max);
        let losses: Vec<f64> = if max_error == 0.0 {
            vec![0.0; errors.len()]
        } else {
            errors
                .iter()
                .map(|e| self.loss.value(*e, max_error))
                .collect()
        };
        let average: f64 = self.dist.iter().zip(&losses).map(|(p, l)| p * l).sum();

        if average == 0.0 {
            self.model = WeightedMedian::new();
            self.model.push(1.0, h);
            self.stop_reason = Some("the weak hypothesis has zero loss: it is the whole model");
            return ControlFlow::Break(iteration);
        }
        if average >= 0.5 {
            if self.model.hypotheses.is_empty() {
                self.model.push(1.0, h);
                self.stop_reason =
                    Some("the first weak hypothesis has average loss ≥ 1/2: kept alone");
                return ControlFlow::Break(iteration);
            }
            self.stop_reason = Some("the average loss reached 1/2");
            return ControlFlow::Break(iteration - 1);
        }

        let beta = average / (1.0 - average);
        self.dist
            .iter_mut()
            .zip(&losses)
            .for_each(|(p, l)| *p *= beta.powf(1.0 - l));
        let total: f64 = self.dist.iter().sum();
        assert!(
            total > 0.0 && total.is_finite(),
            "AdaBoost.R2's distribution lost its mass"
        );
        self.dist.iter_mut().for_each(|p| *p /= total);
        self.model.push((1.0 / beta).ln(), h);
        ControlFlow::Continue(())
    }

    fn postprocess(&mut self) -> Self::Output {
        self.model.clone()
    }
}

impl<H> CurrentHypothesis for AdaBoostR2<'_, H>
where
    H: Regressor + Clone,
{
    type Output = WeightedMedian<H>;
    fn current_hypothesis(&self) -> Self::Output {
        self.model.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Features;
    use crate::weak_learners::tree::regression_tree::RegressionTreeBuilder;
    use std::cell::RefCell;

    fn line(y: &[f64]) -> Sample<Real> {
        let rows: Vec<Vec<f64>> = (0..y.len()).map(|i| vec![i as f64]).collect();
        Sample::<Real>::from_dense(&rows, y).unwrap()
    }

    #[derive(Clone, Debug, PartialEq)]
    struct Constant(f64);
    impl Regressor for Constant {
        fn predict(&self, _: &Features, _: usize) -> f64 {
            self.0
        }
    }

    /// Returns the given constants in turn and records the distributions.
    struct Script {
        constants: Vec<f64>,
        seen: RefCell<Vec<Vec<f64>>>,
    }
    impl Script {
        fn new(constants: &[f64]) -> Self {
            Self {
                constants: constants.to_vec(),
                seen: RefCell::new(Vec::new()),
            }
        }
    }
    impl WeakLearner<Weighted<Real>> for Script {
        type Hypothesis = Constant;
        fn produce(&self, _: &Sample<Real>, dist: &[f64]) -> Constant {
            let mut seen = self.seen.borrow_mut();
            let c = self.constants[seen.len()];
            seen.push(dist.to_vec());
            Constant(c)
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn one_round_by_hand() {
        // h = 1 on y = (0, 1, 1, 1): errors (1, 0, 0, 0), D = 1, L̄ = 1/4,
        // β = 1/3; p ∝ (1/4, 1/12, 1/12, 1/12) = (1/2, 1/6, 1/6, 1/6).
        let sample = line(&[0.0, 1.0, 1.0, 1.0]);
        let mut booster = AdaBoostR2::init(&sample).force_quit_at(1);
        let f = booster.run(&Script::new(&[1.0]));
        let expected = [0.5, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0];
        let p = booster.distribution();
        assert!(p.iter().zip(expected).all(|(a, b)| close(*a, b)), "{p:?}");
        assert!(close(f.weights[0], 3f64.ln()));
    }

    #[test]
    fn the_weak_learner_gets_bootstrap_counts() {
        let sample = line(&[0.0, 1.0, 1.0, 1.0, 2.0, 5.0, 3.0, 1.0]);
        let script = Script::new(&[1.0; 3]);
        let _ = AdaBoostR2::init(&sample)
            .seed(11)
            .force_quit_at(3)
            .run(&script);
        for weights in script.seen.borrow().iter() {
            assert!(close(weights.iter().sum(), 1.0));
            // Each weight is a whole number of draws out of m = 8.
            assert!(
                weights.iter().all(|w| close((w * 8.0).round(), w * 8.0)),
                "{weights:?}"
            );
        }
    }

    #[test]
    fn bootstrap_follows_the_distribution() {
        let sample = line(&[0.0; 4]);
        let mut booster: AdaBoostR2<'_, Constant> = AdaBoostR2::init(&sample);
        booster.preprocess();
        booster.dist = vec![0.0, 1.0, 0.0, 0.0];
        assert_eq!(booster.bootstrap(), vec![0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn loss_variants_by_hand() {
        // h = 1 on y = (-1, 0, 1, 1): errors (2, 1, 0, 0), D = 2.
        let sample = line(&[-1.0, 0.0, 1.0, 1.0]);
        let weight = |loss| {
            AdaBoostR2::init(&sample)
                .loss(loss)
                .force_quit_at(1)
                .run(&Script::new(&[1.0]))
                .weights[0]
        };
        let expected = |average: f64| ((1.0 - average) / average).ln();
        assert!(close(weight(R2Loss::Linear), expected(1.5 / 4.0)));
        assert!(close(weight(R2Loss::Square), expected(1.25 / 4.0)));
        let exponential = (2.0 - (-1f64).exp() - (-0.5f64).exp()) / 4.0;
        assert!(close(weight(R2Loss::Exponential), expected(exponential)));
    }

    #[test]
    fn stops_when_average_loss_reaches_half() {
        // Round 2: h = 0 has losses (0, 1, 1, 1) under p = (1/2, 1/6, 1/6, 1/6),
        // so L̄ = 1/2.
        let sample = line(&[0.0, 1.0, 1.0, 1.0]);
        let mut booster = AdaBoostR2::init(&sample).force_quit_at(5);
        let f = booster.run(&Script::new(&[1.0, 0.0]));
        assert_eq!(f.hypotheses, vec![Constant(1.0)]);
        assert_eq!(booster.stop_reason(), Some("the average loss reached 1/2"));
    }

    #[test]
    fn first_round_bad_learner_keeps_it_with_weight_one() {
        // h = 1 on y = (0, 1, 2): L̄ = 2/3.
        let sample = line(&[0.0, 1.0, 2.0]);
        let mut booster = AdaBoostR2::init(&sample).force_quit_at(5);
        let f = booster.run(&Script::new(&[1.0]));
        assert_eq!(f.weights, vec![1.0]);
        assert_eq!(f.hypotheses, vec![Constant(1.0)]);
        assert!(booster.stop_reason().is_some());
    }

    #[test]
    fn perfect_fit_returns_that_hypothesis() {
        let sample = line(&[2.0; 4]);
        let mut booster = AdaBoostR2::init(&sample).force_quit_at(5);
        let f = booster.run(&Script::new(&[2.0]));
        assert_eq!(f.weights, vec![1.0]);
        assert_eq!(f.predict_all(&sample), vec![2.0; 4]);
        assert!(booster.stop_reason().is_some());
    }

    #[test]
    fn weighted_median_ties_and_single() {
        let sample = line(&[0.0]);
        let single = WeightedMedian {
            weights: vec![0.3],
            hypotheses: vec![Constant(-2.0)],
        };
        assert_eq!(single.predict(&sample, 0), -2.0);
        // Equal weights on 1 and 2: half is reached at the smaller one.
        let tie = WeightedMedian {
            weights: vec![1.0, 1.0],
            hypotheses: vec![Constant(2.0), Constant(1.0)],
        };
        assert_eq!(tie.predict(&sample, 0), 1.0);
    }

    #[test]
    fn boosting_trees_beats_the_first_tree() {
        let y: Vec<f64> = (0..40).map(|i| ((i as f64) / 5.0).sin()).collect();
        let sample = line(&y);
        let tree = RegressionTreeBuilder::new(&sample).max_depth(2).build();
        let mse = |f: &WeightedMedian<_>| {
            f.predict_all(&sample)
                .iter()
                .zip(&y)
                .map(|(p, y)| (p - y).powi(2))
                .sum::<f64>()
        };
        let one = AdaBoostR2::init(&sample).force_quit_at(1).run(&tree);
        let many = AdaBoostR2::init(&sample).force_quit_at(40).run(&tree);
        assert!(
            mse(&many) < 0.75 * mse(&one),
            "{} vs {}",
            mse(&many),
            mse(&one)
        );
    }
}
