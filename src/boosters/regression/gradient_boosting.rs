//! Gradient boosting for regression (Friedman, 2001), with the stochastic
//! variant (Friedman, 2002), as [`GradientBoostingRegression`].
use crate::boosters::line_search::{bisect, weighted_median};
use crate::core::{Booster, CurrentHypothesis, Real, Regressor, Sample, WeakLearner, Weighted};
use crate::hypotheses::{AdditiveModel, ScoreLink};
use crate::optimization::sparsification::SplitMix64;

use std::ops::ControlFlow;

/// The loss `L(y, F)` minimized by [`GradientBoostingRegression`]
/// (Friedman, 2001, Section 4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RegressionLoss {
    /// Squared error `(y - F)² / 2` (`LS_Boost`). The initial score is the
    /// mean of the targets and the pseudo-residuals are `y - F`.
    Squared,
    /// Absolute error `|y - F|` (`LAD_TreeBoost`). The initial score is the
    /// median of the targets and the pseudo-residuals are `sign(y - F)`.
    Absolute,
    /// Huber loss (`M_TreeBoost`): `(y - F)² / 2` if `|y - F| ≤ δ`, else
    /// `δ (|y - F| - δ / 2)`, where each round sets `δ` to the
    /// `alpha`-quantile of the current `|y - F|` on the rows used in that
    /// round. The initial score is the median and the pseudo-residuals are
    /// `y - F` clipped to `[-δ, δ]`. Friedman's experiments use
    /// `alpha = 0.9`; it must lie in `(0, 1]`.
    Huber {
        /// The quantile of the absolute residuals used as `δ`.
        alpha: f64,
    },
}

/// Gradient boosting for regression (Friedman's `Gradient_Boost`), with
/// optional row subsampling (stochastic gradient boosting).
///
/// # Algorithm
/// Algorithm 1 of Friedman (2001) with shrinkage (Section 5) and, with
/// [`subsample`](Self::subsample) `f < 1`, the subsampling of Friedman
/// (2002). Starting from the constant `F_0` of the [`RegressionLoss`], round
/// `t`
/// 1. draws `n = max(1, round(f m))` of the `m` rows without replacement (all
///    rows when `f = 1`);
/// 2. computes the pseudo-residuals `ỹ_i = -∂L(y_i, F)/∂F` at
///    `F = F_{t-1}(x_i)` on the drawn rows;
/// 3. calls the weak learner with targets `ỹ` and the weights `1/n` on the
///    drawn rows and `0` elsewhere, i.e. a least-squares fit `h_t`;
/// 4. finds `ρ_t = argmin_ρ Σ_i L(y_i, F_{t-1}(x_i) + ρ h_t(x_i))` over the
///    drawn rows;
/// 5. sets `F_t = F_{t-1} + ν ρ_t h_t` with the shrinkage `ν ∈ (0, 1]`.
///
/// The line search is exact for the squared loss (`Σ r h / Σ h²`, with
/// `r = y - F`) and the absolute loss (the median of `r_i / h_i` weighted by
/// `|h_i|`), and a bisection on the derivative for the Huber loss, whose `δ`
/// is that of the round.
///
/// The output is an [`AdditiveModel`]; use it as a [`Regressor`]. It is
/// also a [`Classifier`](crate::Classifier) (for the binary boosters), so
/// call `Regressor::predict` explicitly when both traits are in scope.
///
/// Implementation choices (not part of the original method):
/// - The terminal-node updates of `TreeBoost` (one `ρ` per leaf) are not
///   implemented, since boosters here do not depend on a concrete weak
///   learner; with a regression tree this is plain `Gradient_Boost` with a
///   single line search per round.
/// - The subsample is passed as zero weights rather than as a smaller
///   sample, so a weak learner that caches the features (such as the
///   regression tree) keeps using its cache. A weak learner must therefore
///   ignore zero-weight rows, as the regression tree does.
/// - Training stops without adding `h_t` if `h_t` is zero on the drawn rows
///   (for example once the targets are fitted exactly) or the step is not
///   finite; see [`numerical_stop_reason`](Self::numerical_stop_reason).
///
/// # Theoretical guarantee
/// None stated in the papers beyond being a greedy (steepest-descent)
/// method: with `ν = 1` and no subsampling, each round does not increase the
/// training loss `Σ_i L(y_i, F_t(x_i))`.
///
/// # Limitations
/// - The number of rounds is not set by a stopping rule: set
///   [`force_quit_at`](Self::force_quit_at) (training panics otherwise).
/// - The weak learner must fit real-valued targets under weights.
/// - The Huber `δ` is recomputed each round; if at least an `alpha` fraction
///   of the residuals is zero, `δ = 0`, the pseudo-residuals vanish and
///   training stops.
///
/// # Parameters
/// | Builder method | Default | Meaning |
/// | --- | --- | --- |
/// | [`loss`](Self::loss) | [`RegressionLoss::Squared`] | The loss `L`. |
/// | [`shrinkage`](Self::shrinkage) | `1.0` | `ν`; Friedman recommends small values such as `0.1`. |
/// | [`force_quit_at`](Self::force_quit_at) | required | Number of rounds. |
/// | [`subsample`](Self::subsample) | `1.0` | Fraction `f` of rows drawn each round; Friedman (2002) suggests `0.5`. |
/// | [`seed`](Self::seed) | `0` | Seed of the row draws (unused when `f = 1`). |
///
/// # References
/// - Jerome H. Friedman.
///   *Greedy Function Approximation: A Gradient Boosting Machine.*
///   The Annals of Statistics, 29(5):1189–1232, 2001.
///   <https://doi.org/10.1214/aos/1013203451>
/// - Jerome H. Friedman.
///   *Stochastic Gradient Boosting.*
///   Computational Statistics & Data Analysis, 38(4):367–378, 2002.
///   <https://doi.org/10.1016/S0167-9473(01)00065-2>
///
/// # Examples
/// ```
/// use miniboosts::prelude::*;
/// use miniboosts::{Regressor, Sample};
///
/// // y = x² on a grid.
/// let rows: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64 / 10.0]).collect();
/// let y: Vec<f64> = rows.iter().map(|r| r[0] * r[0]).collect();
/// let sample = Sample::<Real>::from_dense(&rows, &y).unwrap();
/// let tree = RegressionTreeBuilder::new(&sample).max_depth(2).build();
///
/// let f = GradientBoostingRegression::init(&sample)
///     .loss(RegressionLoss::Huber { alpha: 0.9 })
///     .shrinkage(0.5)
///     .force_quit_at(50)
///     .run(&tree);
/// // `AdditiveModel` is also a `Classifier` (for the binary GBM), so name
/// // the trait when both are in scope.
/// let mse = Regressor::predict_all(&f, &sample).iter().zip(&y)
///     .map(|(p, y)| (p - y).powi(2)).sum::<f64>() / y.len() as f64;
/// assert!(mse < 1e-3, "{mse}");
/// ```
#[derive(Debug)]
pub struct GradientBoostingRegression<'a, H> {
    sample: &'a Sample<Real>,
    loss: RegressionLoss,
    shrinkage: f64,
    force_quit_at: Option<usize>,
    subsample: f64,
    seed: u64,
    rng: SplitMix64,
    // Scores F_{t-1}(x_i) on the training sample.
    scores: Vec<f64>,
    model: Option<AdditiveModel<H>>,
    numerical_stop_reason: Option<&'static str>,
}

impl<'a, H> GradientBoostingRegression<'a, H> {
    /// Constructs gradient boosting for `sample` with the squared loss, no
    /// shrinkage and no subsampling. Set the number of rounds with
    /// [`force_quit_at`](Self::force_quit_at) before training.
    ///
    /// # Examples
    /// See [`GradientBoostingRegression`].
    pub fn init(sample: &'a Sample<Real>) -> Self {
        Self {
            sample,
            loss: RegressionLoss::Squared,
            shrinkage: 1.0,
            force_quit_at: None,
            subsample: 1.0,
            seed: 0,
            rng: SplitMix64::new(0),
            scores: Vec::new(),
            model: None,
            numerical_stop_reason: None,
        }
    }

    /// Sets the loss.
    ///
    /// # Panics
    /// Panics if the loss is [`RegressionLoss::Huber`] with `alpha` outside
    /// `(0, 1]`.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::prelude::*;
    /// use miniboosts::{Regressor, Sample};
    ///
    /// // An outlier at x = 3 barely moves the absolute-loss fit.
    /// let rows: Vec<Vec<f64>> = (0..7).map(|i| vec![i as f64]).collect();
    /// let y = [0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0];
    /// let sample = Sample::<Real>::from_dense(&rows, &y).unwrap();
    /// let stump = RegressionTreeBuilder::new(&sample).max_depth(1).build();
    /// let f = GradientBoostingRegression::init(&sample)
    ///     .loss(RegressionLoss::Absolute)
    ///     .force_quit_at(1)
    ///     .run(&stump);
    /// assert_eq!(Regressor::predict(&f, &sample, 0), 0.0);
    /// ```
    #[must_use]
    pub fn loss(mut self, loss: RegressionLoss) -> Self {
        if let RegressionLoss::Huber { alpha } = loss {
            assert!(
                alpha > 0.0 && alpha <= 1.0,
                "the Huber quantile alpha must lie in (0, 1]"
            );
        }
        self.loss = loss;
        self
    }

    /// Sets the shrinkage `ν`, the factor applied to each step.
    ///
    /// # Panics
    /// Panics unless `0 < shrinkage ≤ 1`.
    ///
    /// # Examples
    /// See [`GradientBoostingRegression`].
    #[must_use]
    pub fn shrinkage(mut self, shrinkage: f64) -> Self {
        assert!(
            shrinkage > 0.0 && shrinkage <= 1.0,
            "shrinkage must lie in (0, 1]"
        );
        self.shrinkage = shrinkage;
        self
    }

    /// Sets the number of rounds. Required.
    ///
    /// # Examples
    /// See [`GradientBoostingRegression`].
    #[must_use]
    pub fn force_quit_at(mut self, iteration: usize) -> Self {
        self.force_quit_at = Some(iteration);
        self
    }

    /// Sets the fraction `f` of rows drawn (without replacement) in each
    /// round: `max(1, round(f m))` of the `m` rows.
    ///
    /// # Panics
    /// Panics unless `0 < f ≤ 1`.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::prelude::*;
    /// use miniboosts::{Regressor, Sample};
    ///
    /// let rows: Vec<Vec<f64>> = (0..40).map(|i| vec![i as f64]).collect();
    /// let y: Vec<f64> = rows.iter().map(|r| (r[0] / 6.0).sin()).collect();
    /// let sample = Sample::<Real>::from_dense(&rows, &y).unwrap();
    /// let tree = RegressionTreeBuilder::new(&sample).max_depth(2).build();
    /// let fit = |seed| {
    ///     GradientBoostingRegression::init(&sample)
    ///         .subsample(0.5)
    ///         .seed(seed)
    ///         .shrinkage(0.3)
    ///         .force_quit_at(30)
    ///         .run(&tree)
    /// };
    /// let predict = |f| Regressor::predict_all(&f, &sample);
    /// // The draws depend only on the seed.
    /// assert_eq!(predict(fit(7)), predict(fit(7)));
    /// ```
    #[must_use]
    pub fn subsample(mut self, fraction: f64) -> Self {
        assert!(
            fraction > 0.0 && fraction <= 1.0,
            "the subsample fraction must lie in (0, 1]"
        );
        self.subsample = fraction;
        self
    }

    /// Sets the seed of the row draws. Has no effect when the
    /// [`subsample`](Self::subsample) fraction is `1`.
    ///
    /// # Examples
    /// See [`GradientBoostingRegression::subsample`].
    #[must_use]
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Returns why training stopped before the round limit, if it did: a
    /// weak hypothesis that is zero on the drawn rows, or a non-finite step.
    /// Reset by [`Booster::preprocess`].
    ///
    /// # Examples
    /// ```
    /// use miniboosts::prelude::*;
    /// use miniboosts::Sample;
    ///
    /// // Constant targets: F_0 fits them, so the first fit is zero.
    /// let rows: Vec<Vec<f64>> = (0..4).map(|i| vec![i as f64]).collect();
    /// let sample = Sample::<Real>::from_dense(&rows, &[2.0; 4]).unwrap();
    /// let tree = RegressionTreeBuilder::new(&sample).max_depth(1).build();
    /// let mut gbm = GradientBoostingRegression::init(&sample).force_quit_at(5);
    /// let f = gbm.run(&tree);
    /// assert!(f.hypotheses.is_empty());
    /// assert!(gbm.numerical_stop_reason().is_some());
    /// ```
    pub fn numerical_stop_reason(&self) -> Option<&str> {
        self.numerical_stop_reason
    }

    /// The rows used this round, in increasing order.
    fn draw_rows(&mut self) -> Vec<usize> {
        let m = self.sample.shape().0;
        if self.subsample >= 1.0 {
            return (0..m).collect();
        }
        let n = ((self.subsample * m as f64).round() as usize).clamp(1, m);
        // Partial Fisher–Yates shuffle.
        let mut rows: Vec<usize> = (0..m).collect();
        for i in 0..n {
            let j = i + (self.rng.next_u64() % (m - i) as u64) as usize;
            rows.swap(i, j);
        }
        rows.truncate(n);
        rows.sort_unstable();
        rows
    }

    /// The Huber `δ`: the `alpha`-quantile of `|r|` with linear
    /// interpolation between order statistics.
    fn huber_delta(alpha: f64, residuals: &[f64]) -> f64 {
        let mut abs: Vec<f64> = residuals.iter().map(|r| r.abs()).collect();
        abs.sort_by(f64::total_cmp);
        let position = alpha * (abs.len() - 1) as f64;
        let lo = position.floor() as usize;
        let hi = position.ceil() as usize;
        abs[lo] + (position - lo as f64) * (abs[hi] - abs[lo])
    }

    /// `argmin_ρ Σ_i L(r_i - ρ h_i)` over the drawn rows, where `r = y - F`.
    fn line_search(&self, residuals: &[f64], h: &[f64], delta: f64) -> Result<f64, &'static str> {
        if h.iter().all(|v| *v == 0.0) {
            return Err("the weak hypothesis is zero on the drawn rows");
        }
        let rho = match self.loss {
            RegressionLoss::Squared => {
                let num: f64 = residuals.iter().zip(h).map(|(r, h)| r * h).sum();
                let den: f64 = h.iter().map(|h| h * h).sum();
                num / den
            }
            RegressionLoss::Absolute => {
                let (ratios, weights): (Vec<f64>, Vec<f64>) = residuals
                    .iter()
                    .zip(h)
                    .filter(|(_, h)| **h != 0.0)
                    .map(|(r, h)| (r / h, h.abs()))
                    .unzip();
                weighted_median(&ratios, &weights)
            }
            RegressionLoss::Huber { .. } => {
                // d/dρ Σ huber(r - ρ h) = -Σ h ψ(r - ρ h), ψ = clip to [-δ, δ].
                let derivative = |rho: f64| -> f64 {
                    -residuals
                        .iter()
                        .zip(h)
                        .map(|(r, h)| h * (r - rho * h).clamp(-delta, delta))
                        .sum::<f64>()
                };
                let at_zero = derivative(0.0);
                if at_zero == 0.0 {
                    0.0
                } else {
                    let direction = if at_zero < 0.0 { 1.0 } else { -1.0 };
                    bisect(derivative, direction)?
                }
            }
        };
        if rho.is_finite() {
            Ok(rho)
        } else {
            Err("the line search step is not finite")
        }
    }
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The lower median (the smaller middle value for an even count).
fn median(values: &[f64]) -> f64 {
    weighted_median(values, &vec![1.0; values.len()])
}

impl<H> Booster<H> for GradientBoostingRegression<'_, H>
where
    H: Regressor + Clone,
{
    type Problem = Weighted<Real>;
    type Output = AdditiveModel<H>;

    fn name(&self) -> &str {
        "Gradient boosting (regression)"
    }

    fn info(&self) -> Option<Vec<(&str, String)>> {
        let (n_examples, n_feature) = self.sample.shape();
        let quit = self
            .force_quit_at
            .map_or("-".to_string(), |it| it.to_string());
        Some(vec![
            ("# of examples", n_examples.to_string()),
            ("# of features", n_feature.to_string()),
            ("Loss", format!("{:?}", self.loss)),
            ("Shrinkage", self.shrinkage.to_string()),
            ("Subsample", self.subsample.to_string()),
            ("Rounds", quit),
        ])
    }

    fn preprocess(&mut self) {
        assert!(
            self.force_quit_at.is_some(),
            "gradient boosting needs a number of rounds; set it with `force_quit_at`"
        );
        let target = self.sample.target();
        assert!(!target.is_empty(), "the sample has no examples");
        let intercept = match self.loss {
            RegressionLoss::Squared => mean(target),
            RegressionLoss::Absolute | RegressionLoss::Huber { .. } => median(target),
        };
        self.scores = vec![intercept; target.len()];
        // The link only matters if the model is used as a classifier.
        self.model = Some(AdditiveModel::new(intercept, ScoreLink::Clamp));
        self.rng = SplitMix64::new(self.seed);
        self.numerical_stop_reason = None;
    }

    fn boost<W>(&mut self, weak_learner: &W, iteration: usize) -> ControlFlow<usize>
    where
        W: WeakLearner<Weighted<Real>, Hypothesis = H>,
    {
        let limit = self.force_quit_at.expect("call preprocess before boost");
        if iteration > limit || self.numerical_stop_reason.is_some() {
            return ControlFlow::Break(iteration - 1);
        }
        let rows = self.draw_rows();
        let target = self.sample.target();
        let m = target.len();
        let residuals: Vec<f64> = rows.iter().map(|&i| target[i] - self.scores[i]).collect();
        let delta = match self.loss {
            RegressionLoss::Huber { alpha } => Self::huber_delta(alpha, &residuals),
            _ => f64::INFINITY,
        };
        let mut pseudo = vec![0.0; m];
        let mut weights = vec![0.0; m];
        let weight = 1.0 / rows.len() as f64;
        for (&i, &r) in rows.iter().zip(&residuals) {
            pseudo[i] = match self.loss {
                RegressionLoss::Squared => r,
                RegressionLoss::Absolute => {
                    if r > 0.0 {
                        1.0
                    } else if r < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }
                }
                RegressionLoss::Huber { .. } => r.clamp(-delta, delta),
            };
            weights[i] = weight;
        }
        let h = weak_learner.produce(&self.sample.with_target::<Real>(pseudo), &weights);
        let values = h.predict_all(self.sample);
        assert!(
            values.iter().all(|v| v.is_finite()),
            "gradient boosting needs finite weak-hypothesis predictions"
        );
        let drawn: Vec<f64> = rows.iter().map(|&i| values[i]).collect();
        let rho = match self.line_search(&residuals, &drawn, delta) {
            Ok(rho) => rho,
            Err(reason) => {
                self.numerical_stop_reason = Some(reason);
                return ControlFlow::Break(iteration - 1);
            }
        };
        let step = self.shrinkage * rho;
        self.scores
            .iter_mut()
            .zip(&values)
            .for_each(|(f, v)| *f += step * v);
        self.model
            .as_mut()
            .expect("call preprocess before boost")
            .push(step, h);
        ControlFlow::Continue(())
    }

    fn postprocess(&mut self) -> Self::Output {
        self.model
            .clone()
            .expect("call preprocess before postprocess")
    }
}

impl<H> CurrentHypothesis for GradientBoostingRegression<'_, H>
where
    H: Regressor + Clone,
{
    type Output = AdditiveModel<H>;
    fn current_hypothesis(&self) -> Self::Output {
        self.model
            .clone()
            .unwrap_or_else(|| AdditiveModel::new(0.0, ScoreLink::Clamp))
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

    /// `h(x) = x`, the single feature.
    #[derive(Clone, Debug)]
    struct Identity;
    impl Regressor for Identity {
        fn predict(&self, sample: &Features, row: usize) -> f64 {
            sample["feature_0"][row]
        }
    }

    /// Returns [`Identity`] and records the targets and weights it was given.
    #[derive(Default)]
    struct Recorder(RefCell<Vec<(Vec<f64>, Vec<f64>)>>);
    impl WeakLearner<Weighted<Real>> for Recorder {
        type Hypothesis = Identity;
        fn produce(&self, sample: &Sample<Real>, dist: &[f64]) -> Identity {
            self.0
                .borrow_mut()
                .push((sample.target().to_vec(), dist.to_vec()));
            Identity
        }
    }

    fn mse(f: &impl Regressor, sample: &Sample<Real>) -> f64 {
        f.predict_all(sample)
            .iter()
            .zip(sample.target())
            .map(|(p, y)| (p - y).powi(2))
            .sum::<f64>()
            / sample.shape().0 as f64
    }

    #[test]
    fn squared_stump_fits_a_step_in_one_round() {
        let sample = line(&[1.0, 1.0, 1.0, 4.0, 4.0, 4.0]);
        let stump = RegressionTreeBuilder::new(&sample).max_depth(1).build();
        let f = GradientBoostingRegression::init(&sample)
            .force_quit_at(1)
            .run(&stump);
        assert_eq!(f.predict_all(&sample), sample.target().to_vec());
    }

    #[test]
    fn initial_scores_are_mean_or_median() {
        let sample = line(&[0.0, 1.0, 10.0]);
        let intercept = |loss| {
            let mut gbm: GradientBoostingRegression<'_, Identity> =
                GradientBoostingRegression::init(&sample)
                    .loss(loss)
                    .force_quit_at(1);
            gbm.preprocess();
            gbm.current_hypothesis().intercept
        };
        assert!((intercept(RegressionLoss::Squared) - 11.0 / 3.0).abs() < 1e-15);
        assert_eq!(intercept(RegressionLoss::Absolute), 1.0);
        assert_eq!(intercept(RegressionLoss::Huber { alpha: 0.9 }), 1.0);
    }

    #[test]
    fn squared_training_loss_never_increases() {
        let y: Vec<f64> = (0..30).map(|i| ((i as f64) / 4.0).sin() * 3.0).collect();
        let sample = line(&y);
        let tree = RegressionTreeBuilder::new(&sample).max_depth(2).build();
        let mut last = f64::INFINITY;
        for rounds in 0..20 {
            let f = GradientBoostingRegression::init(&sample)
                .force_quit_at(rounds)
                .run(&tree);
            let loss = mse(&f, &sample);
            assert!(loss <= last + 1e-12, "round {rounds}: {loss} > {last}");
            last = loss;
        }
    }

    #[test]
    fn absolute_line_search_matches_brute_force() {
        let y = [0.0, 3.0, -1.0, 8.0, 2.0, 2.5, -4.0];
        let sample = line(&y);
        let f = GradientBoostingRegression::init(&sample)
            .loss(RegressionLoss::Absolute)
            .force_quit_at(1)
            .run(&Recorder::default());
        let rho = f.coefficients[0];
        // r_i = y_i - median(y) and h_i = i; ρ minimizes Σ |r_i - ρ i|.
        let objective = |rho: f64| {
            y.iter()
                .enumerate()
                .map(|(i, y)| (y - 2.0 - rho * i as f64).abs())
                .sum::<f64>()
        };
        let best = (-10_000..=10_000)
            .map(|k| objective(k as f64 * 1e-3))
            .fold(f64::INFINITY, f64::min);
        assert!(objective(rho) <= best + 1e-12, "{rho}");
    }

    #[test]
    fn huber_alpha_one_uses_the_largest_residual_as_delta() {
        // Median 2; residuals -2, -1, 0, 1, 8. With alpha = 1, δ = 8 and
        // nothing is clipped; with alpha = 0.5, δ = 1.
        let sample = line(&[0.0, 1.0, 2.0, 3.0, 10.0]);
        let targets = |alpha| {
            let recorder = Recorder::default();
            let _ = GradientBoostingRegression::init(&sample)
                .loss(RegressionLoss::Huber { alpha })
                .force_quit_at(1)
                .run(&recorder);
            recorder.0.borrow()[0].0.clone()
        };
        assert_eq!(targets(1.0), vec![-2.0, -1.0, 0.0, 1.0, 8.0]);
        assert_eq!(targets(0.5), vec![-1.0, -1.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn huber_step_zeroes_the_derivative() {
        let y = [0.0, 3.0, -1.0, 8.0, 2.0, 2.5, -4.0];
        let sample = line(&y);
        let f = GradientBoostingRegression::init(&sample)
            .loss(RegressionLoss::Huber { alpha: 0.8 })
            .force_quit_at(1)
            .run(&Recorder::default());
        let rho = f.coefficients[0];
        let r: Vec<f64> = y.iter().map(|y| y - 2.0).collect();
        let delta = GradientBoostingRegression::<Identity>::huber_delta(0.8, &r);
        let derivative: f64 = r
            .iter()
            .enumerate()
            .map(|(i, r)| -(i as f64) * (r - rho * i as f64).clamp(-delta, delta))
            .sum();
        assert!(derivative.abs() < 1e-9, "{derivative}");
    }

    #[test]
    fn robust_losses_resist_an_outlier() {
        // y = x with one outlier; the weak hypothesis h(x) = x cannot
        // isolate it, so the squared loss drags the fit towards it.
        let mut y: Vec<f64> = (0..11).map(|i| i as f64).collect();
        y[5] = 1000.0;
        let sample = line(&y);
        let clean_error = |loss| {
            let f = GradientBoostingRegression::init(&sample)
                .loss(loss)
                .force_quit_at(1)
                .run(&Recorder::default());
            let p = f.predict_all(&sample);
            (0..11)
                .filter(|&i| i != 5)
                .map(|i| (p[i] - i as f64).abs())
                .sum::<f64>()
                / 10.0
        };
        for loss in [
            RegressionLoss::Absolute,
            RegressionLoss::Huber { alpha: 0.9 },
        ] {
            let error = clean_error(loss);
            assert!(error < 10.0, "{loss:?}: {error}");
        }
        let error = clean_error(RegressionLoss::Squared);
        assert!(error > 50.0, "{error}");
    }

    #[test]
    fn constant_targets_stop_without_nan() {
        let sample = line(&[3.0; 5]);
        let tree = RegressionTreeBuilder::new(&sample).max_depth(1).build();
        for loss in [
            RegressionLoss::Squared,
            RegressionLoss::Absolute,
            RegressionLoss::Huber { alpha: 0.9 },
        ] {
            let mut gbm = GradientBoostingRegression::init(&sample)
                .loss(loss)
                .force_quit_at(5);
            let f = gbm.run(&tree);
            assert!(f.hypotheses.is_empty(), "{loss:?}");
            assert!(gbm.numerical_stop_reason().is_some(), "{loss:?}");
            assert_eq!(f.predict_all(&sample), vec![3.0; 5]);
        }
    }

    #[test]
    #[should_panic(expected = "force_quit_at")]
    fn rounds_are_required() {
        let sample = line(&[0.0, 1.0]);
        let _ = GradientBoostingRegression::init(&sample).run(&Recorder::default());
    }

    #[test]
    #[should_panic(expected = "shrinkage")]
    fn zero_shrinkage_is_rejected() {
        let sample = line(&[0.0, 1.0]);
        let _ = GradientBoostingRegression::<Identity>::init(&sample).shrinkage(0.0);
    }

    #[test]
    #[should_panic(expected = "alpha")]
    fn huber_alpha_must_be_positive() {
        let sample = line(&[0.0, 1.0]);
        let _ = GradientBoostingRegression::<Identity>::init(&sample)
            .loss(RegressionLoss::Huber { alpha: 0.0 });
    }

    #[test]
    #[should_panic(expected = "alpha")]
    fn huber_alpha_at_most_one() {
        let sample = line(&[0.0, 1.0]);
        let _ = GradientBoostingRegression::<Identity>::init(&sample)
            .loss(RegressionLoss::Huber { alpha: 1.5 });
    }

    #[test]
    fn subsample_one_is_bitwise_identical() {
        let y: Vec<f64> = (0..25).map(|i| ((i as f64) / 3.0).cos()).collect();
        let sample = line(&y);
        let tree = RegressionTreeBuilder::new(&sample).max_depth(2).build();
        let fit = |gbm: GradientBoostingRegression<'_, _>| {
            gbm.loss(RegressionLoss::Huber { alpha: 0.9 })
                .shrinkage(0.3)
                .force_quit_at(10)
                .run(&tree)
                .predict_all(&sample)
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            fit(GradientBoostingRegression::init(&sample)),
            fit(GradientBoostingRegression::init(&sample)
                .subsample(1.0)
                .seed(9))
        );
    }

    #[test]
    fn seeds_decide_the_draws() {
        let y: Vec<f64> = (0..40).map(|i| ((i as f64) / 5.0).sin()).collect();
        let sample = line(&y);
        let tree = RegressionTreeBuilder::new(&sample).max_depth(2).build();
        let fit = |seed| {
            GradientBoostingRegression::init(&sample)
                .subsample(0.5)
                .seed(seed)
                .shrinkage(0.3)
                .force_quit_at(15)
                .run(&tree)
                .predict_all(&sample)
        };
        assert_eq!(fit(1), fit(1));
        assert_ne!(fit(1), fit(2));
    }

    #[test]
    fn tiny_fraction_draws_one_row() {
        let sample = line(&[0.0, 1.0, 2.0, 3.0]);
        let recorder = Recorder::default();
        let _ = GradientBoostingRegression::init(&sample)
            .subsample(0.01)
            .force_quit_at(1)
            .run(&recorder);
        let weights = &recorder.0.borrow()[0].1;
        assert_eq!(weights.iter().filter(|w| **w > 0.0).count(), 1);
        assert_eq!(weights.iter().sum::<f64>(), 1.0);
    }

    #[test]
    fn undrawn_rows_get_zero_weight_and_target() {
        let y: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let sample = line(&y);
        let recorder = Recorder::default();
        let _ = GradientBoostingRegression::init(&sample)
            .subsample(0.5)
            .seed(3)
            .force_quit_at(1)
            .run(&recorder);
        let (targets, weights) = &recorder.0.borrow()[0];
        assert_eq!(weights.iter().filter(|w| **w > 0.0).count(), 5);
        for (t, w) in targets.iter().zip(weights) {
            if *w == 0.0 {
                assert_eq!(*t, 0.0);
            } else {
                assert_eq!(*w, 0.2);
            }
        }
    }
}
