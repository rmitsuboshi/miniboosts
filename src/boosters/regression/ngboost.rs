//! NGBoost with a Normal distribution (Duan et al., 2020), as [`NgBoost`].
use crate::core::{Booster, CurrentHypothesis, Real, Regressor, Sample, WeakLearner, Weighted};
use crate::hypotheses::NormalModel;
use crate::hypotheses::normal_model::normal_nll;

use std::ops::ControlFlow;

/// Halvings of the line search before a round gives up (`ρ = 2^-60`).
const MAX_HALVINGS: i32 = 60;

/// NGBoost (natural gradient boosting) for probabilistic regression with a
/// Normal predictive distribution `N(μ(x), σ(x)²)`.
///
/// # Overview
/// The model has two parameters per example, `θ = (μ, log σ)` (Duan et
/// al., 2020, Sections 3.4–3.5), and minimizes the log score
/// `S(θ, y) = −log N(y; μ, σ²)` (Eq. 2) by Algorithm 1:
///
/// 1. `θ^(0) = argmin_θ Σ_i S(θ, y_i)`: the mean and the maximum-likelihood
///    standard deviation (divisor `m`) of the targets, for every example.
/// 2. Each round computes, for every example, the natural gradient
///    `g_i = I(θ_i)^{-1} ∇_θ S(θ_i, y_i)` (Eq. 8), with the Fisher
///    information `I = diag(1/σ², 2)` (Eq. 9):
///    `g_i = (μ_i − y_i, (1 − (y_i − μ_i)²/σ_i²) / 2)`.
///    With [`natural_gradient(false)`](Self::natural_gradient) it uses the
///    ordinary gradient `((μ_i − y_i)/σ_i², 1 − (y_i − μ_i)²/σ_i²)`.
/// 3. It calls the weak learner once per parameter, with uniform weights
///    and the gradient component as the target, giving `f = (f_μ, f_logσ)`.
/// 4. It chooses the step `ρ` by line search and updates
///    `θ_i ← θ_i − η ρ f(x_i)` with the learning rate `η`
///    ([`shrinkage`](Self::shrinkage)).
///
/// The output is a [`NormalModel`]: as a [`Regressor`] it predicts `μ(x)`,
/// and [`NormalModel::std_dev`] gives `σ(x)`.
///
/// # Line search (approximation)
/// Algorithm 1 sets `ρ = argmin_ρ Σ_i S(θ_i − ρ f(x_i), y_i)`. As the paper
/// does in practice (Section 3.4), `ρ` is found by successive halving from
/// `ρ = 1` until the total score is lower than before the round. (The
/// authors' code first doubles `ρ`, up to 256, before halving.) If no
/// `ρ ≥ 2^-60` lowers the score, the round adds nothing and training stops;
/// see [`numerical_stop_reason`](Self::numerical_stop_reason).
///
/// # Theoretical guarantee
/// None beyond descent: the accepted step `ρ` lowers the total score. The
/// update uses `η ρ`; with `η < 1` the score usually, but not provably,
/// decreases, since it is not convex in `(μ, log σ)`.
///
/// # Limitations
/// - Only the Normal distribution and the log score (no CRPS); no
///   minibatches, column sampling or early stopping.
/// - The number of rounds is not set by a stopping rule: set
///   [`force_quit_at`](Self::force_quit_at) (training panics otherwise).
/// - Each round calls the weak learner twice.
/// - Training panics if the targets are constant (the marginal `σ` is 0).
///
/// # Parameters
/// | Builder method | Default | Meaning |
/// | --- | --- | --- |
/// | [`shrinkage`](Self::shrinkage) | `0.1` | Learning rate `η`; the paper uses 0.1 or 0.01. |
/// | [`force_quit_at`](Self::force_quit_at) | required | Number of rounds. |
/// | [`natural_gradient`](Self::natural_gradient) | `true` | Natural rather than ordinary gradients. |
///
/// # References
/// - Tony Duan, Anand Avati, Daisy Yi Ding, Khanh K. Thai, Sanjay Basu,
///   Andrew Y. Ng, and Alejandro Schuler.
///   *NGBoost: Natural Gradient Boosting for Probabilistic Prediction.*
///   ICML 2020 (PMLR 119). <https://arxiv.org/abs/1910.03225>
///
/// # Examples
/// ```
/// use miniboosts::prelude::*;
/// use miniboosts::{Regressor, Sample};
///
/// // Noise of standard deviation 0.05 for x < 1 and 0.5 for x ≥ 1.
/// let rows: Vec<Vec<f64>> = (0..40).map(|i| vec![i as f64 / 20.0]).collect();
/// let y: Vec<f64> = (0..40)
///     .map(|i| {
///         let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
///         sign * if i < 20 { 0.05 } else { 0.5 }
///     })
///     .collect();
/// let sample = Sample::<Real>::from_dense(&rows, &y).unwrap();
/// let stump = RegressionTreeBuilder::new(&sample).max_depth(1).build();
///
/// let f = NgBoost::init(&sample).force_quit_at(100).run(&stump);
/// let sigma = f.std_dev_all(&sample);
/// assert!(sigma[35] > 5.0 * sigma[5], "{} {}", sigma[5], sigma[35]);
/// assert!(Regressor::predict(&f, &sample, 0).abs() < 0.1);
/// ```
#[derive(Debug)]
pub struct NgBoost<'a, H> {
    sample: &'a Sample<Real>,
    shrinkage: f64,
    force_quit_at: Option<usize>,
    natural_gradient: bool,
    // θ_i = (μ_i, log σ_i) on the training sample.
    mu: Vec<f64>,
    log_sigma: Vec<f64>,
    model: Option<NormalModel<H>>,
    numerical_stop_reason: Option<&'static str>,
}

impl<'a, H> NgBoost<'a, H> {
    /// Constructs NGBoost for `sample` with `η = 0.1` and natural gradients.
    /// Set the number of rounds with [`force_quit_at`](Self::force_quit_at)
    /// before training.
    ///
    /// # Examples
    /// See [`NgBoost`].
    pub fn init(sample: &'a Sample<Real>) -> Self {
        Self {
            sample,
            shrinkage: 0.1,
            force_quit_at: None,
            natural_gradient: true,
            mu: Vec::new(),
            log_sigma: Vec::new(),
            model: None,
            numerical_stop_reason: None,
        }
    }

    /// Sets the learning rate `η` in `(0, 1]`.
    ///
    /// # Panics
    /// Panics if `η` is not in `(0, 1]`.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::prelude::*;
    /// use miniboosts::{RegressionTreeRegressor, Sample};
    ///
    /// let sample = Sample::<Real>::from_dense(&[vec![0.0], vec![1.0]], &[0.0, 1.0]).unwrap();
    /// let booster = NgBoost::<RegressionTreeRegressor>::init(&sample).shrinkage(0.01);
    /// # let _ = booster;
    /// ```
    pub fn shrinkage(mut self, shrinkage: f64) -> Self {
        assert!(
            shrinkage > 0.0 && shrinkage <= 1.0,
            "the learning rate must lie in (0, 1]"
        );
        self.shrinkage = shrinkage;
        self
    }

    /// Sets the number of rounds.
    ///
    /// # Examples
    /// See [`NgBoost`].
    pub fn force_quit_at(mut self, iteration: usize) -> Self {
        self.force_quit_at = Some(iteration);
        self
    }

    /// Uses the natural gradient (`true`, the default, as in NGBoost) or the
    /// ordinary gradient of the log score (`false`, for comparison; the
    /// paper, Figure 3, contrasts the two).
    ///
    /// # Examples
    /// ```
    /// use miniboosts::prelude::*;
    /// use miniboosts::{RegressionTreeRegressor, Sample};
    ///
    /// let sample = Sample::<Real>::from_dense(&[vec![0.0], vec![1.0]], &[0.0, 1.0]).unwrap();
    /// let booster = NgBoost::<RegressionTreeRegressor>::init(&sample).natural_gradient(false);
    /// # let _ = booster;
    /// ```
    pub fn natural_gradient(mut self, natural: bool) -> Self {
        self.natural_gradient = natural;
        self
    }

    /// Why training stopped before the round limit, if it did: no step
    /// along the weak hypotheses lowered the score.
    ///
    /// # Examples
    /// ```
    /// use miniboosts::prelude::*;
    /// use miniboosts::{RegressionTreeRegressor, Sample};
    ///
    /// let sample = Sample::<Real>::from_dense(&[vec![0.0], vec![1.0]], &[0.0, 1.0]).unwrap();
    /// let booster = NgBoost::<RegressionTreeRegressor>::init(&sample);
    /// assert_eq!(booster.numerical_stop_reason(), None);
    /// ```
    pub fn numerical_stop_reason(&self) -> Option<&str> {
        self.numerical_stop_reason
    }

    /// The gradient (natural or ordinary) of the log score at every example,
    /// as the targets for `μ` and `log σ`.
    fn gradients(&self) -> (Vec<f64>, Vec<f64>) {
        let target = self.sample.target();
        target
            .iter()
            .zip(self.mu.iter().zip(&self.log_sigma))
            .map(|(&y, (&mu, &log_sigma))| {
                let inv_var = (-2.0 * log_sigma).exp();
                let r = y - mu;
                // ∇S = ((μ − y)/σ², 1 − (y − μ)²/σ²); I^{-1} = diag(σ², 1/2).
                let d_mu = -r * inv_var;
                let d_log_sigma = 1.0 - r * r * inv_var;
                if self.natural_gradient {
                    (-r, 0.5 * d_log_sigma)
                } else {
                    (d_mu, d_log_sigma)
                }
            })
            .unzip()
    }

    /// `Σ_i S(θ_i − ρ f(x_i), y_i)`.
    fn total_score(&self, rho: f64, f_mu: &[f64], f_log_sigma: &[f64]) -> f64 {
        let target = self.sample.target();
        (0..target.len())
            .map(|i| {
                normal_nll(
                    target[i],
                    self.mu[i] - rho * f_mu[i],
                    self.log_sigma[i] - rho * f_log_sigma[i],
                )
            })
            .sum()
    }
}

impl<H> Booster<H> for NgBoost<'_, H>
where
    H: Regressor + Clone,
{
    type Problem = Weighted<Real>;
    type Output = NormalModel<H>;

    fn name(&self) -> &str {
        "NGBoost"
    }

    fn info(&self) -> Option<Vec<(&str, String)>> {
        let (n_examples, n_feature) = self.sample.shape();
        let quit = self
            .force_quit_at
            .map_or("-".to_string(), |it| it.to_string());
        Some(vec![
            ("# of examples", n_examples.to_string()),
            ("# of features", n_feature.to_string()),
            ("Learning rate", self.shrinkage.to_string()),
            ("Natural gradient", self.natural_gradient.to_string()),
            ("Rounds", quit),
        ])
    }

    fn preprocess(&mut self) {
        assert!(
            self.force_quit_at.is_some(),
            "NGBoost needs a number of rounds; set it with `force_quit_at`"
        );
        let target = self.sample.target();
        assert!(!target.is_empty(), "the sample has no examples");
        let m = target.len() as f64;
        let mean = target.iter().sum::<f64>() / m;
        let var = target.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / m;
        assert!(
            var > 0.0,
            "NGBoost needs non-constant targets (the marginal σ is 0)"
        );
        let log_sigma = 0.5 * var.ln();
        self.mu = vec![mean; target.len()];
        self.log_sigma = vec![log_sigma; target.len()];
        self.model = Some(NormalModel::constant(mean, log_sigma));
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
        let m = self.mu.len();
        let weights = vec![1.0 / m as f64; m];
        let (g_mu, g_log_sigma) = self.gradients();
        let h_mu = weak_learner.produce(&self.sample.with_target::<Real>(g_mu), &weights);
        let h_log_sigma =
            weak_learner.produce(&self.sample.with_target::<Real>(g_log_sigma), &weights);
        let f_mu = h_mu.predict_all(self.sample);
        let f_log_sigma = h_log_sigma.predict_all(self.sample);
        assert!(
            f_mu.iter().chain(&f_log_sigma).all(|v| v.is_finite()),
            "NGBoost needs finite weak-hypothesis predictions"
        );

        // Successive halving from ρ = 1 (Section 3.4).
        let before = self.total_score(0.0, &f_mu, &f_log_sigma);
        let rho = (0..=MAX_HALVINGS).map(|k| 0.5f64.powi(k)).find(|&rho| {
            let after = self.total_score(rho, &f_mu, &f_log_sigma);
            after.is_finite() && after < before
        });
        let Some(rho) = rho else {
            self.numerical_stop_reason = Some("no step along the weak hypotheses lowers the score");
            return ControlFlow::Break(iteration - 1);
        };

        let step = self.shrinkage * rho;
        for i in 0..m {
            self.mu[i] -= step * f_mu[i];
            self.log_sigma[i] -= step * f_log_sigma[i];
        }
        let model = self.model.as_mut().expect("call preprocess before boost");
        model.location.push(-step, h_mu);
        model.log_scale.push(-step, h_log_sigma);
        ControlFlow::Continue(())
    }

    fn postprocess(&mut self) -> Self::Output {
        self.model
            .clone()
            .expect("call preprocess before postprocess")
    }
}

impl<H> CurrentHypothesis for NgBoost<'_, H>
where
    H: Regressor + Clone,
{
    type Output = NormalModel<H>;
    fn current_hypothesis(&self) -> Self::Output {
        self.model
            .clone()
            .unwrap_or_else(|| NormalModel::constant(0.0, 0.0))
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

    /// Predicts a stored value per training row.
    #[derive(Clone, Debug, PartialEq)]
    struct Rows(Vec<f64>);
    impl Regressor for Rows {
        fn predict(&self, _: &Features, row: usize) -> f64 {
            self.0[row]
        }
    }

    /// Fits its target exactly on the training rows (`f = g`) and records
    /// the targets and weights.
    #[derive(Default)]
    struct Oracle {
        calls: RefCell<Vec<(Vec<f64>, Vec<f64>)>>,
        scale: f64,
    }
    impl WeakLearner<Weighted<Real>> for Oracle {
        type Hypothesis = Rows;
        fn produce(&self, sample: &Sample<Real>, dist: &[f64]) -> Rows {
            let target = sample.target().to_vec();
            self.calls
                .borrow_mut()
                .push((target.clone(), dist.to_vec()));
            Rows(target.iter().map(|g| self.scale * g).collect())
        }
    }

    fn oracle(scale: f64) -> Oracle {
        Oracle {
            scale,
            ..Oracle::default()
        }
    }

    fn total_nll(f: &NormalModel<impl Regressor>, s: &Sample<Real>) -> f64 {
        let mu = Regressor::predict_all(f, s);
        let log_sigma = Regressor::predict_all(&f.log_scale, s);
        s.target()
            .iter()
            .zip(mu.iter().zip(&log_sigma))
            .map(|(&y, (&m, &l))| normal_nll(y, m, l))
            .sum()
    }

    #[test]
    fn marginal_initialization() {
        // Mean 3, MLE variance ((-2)² + (-1)² + 0 + 3²) / 4 = 3.5.
        let s = line(&[1.0, 2.0, 3.0, 6.0]);
        let mut b = NgBoost::<Rows>::init(&s).force_quit_at(0);
        b.preprocess();
        let f = b.postprocess();
        assert_eq!(f.location.intercept, 3.0);
        assert!((f.log_scale.intercept - 0.5 * 3.5f64.ln()).abs() < 1e-15);
    }

    #[test]
    fn natural_and_ordinary_gradients_by_hand() {
        // μ = 3, σ² = 3.5; residual r = y − μ.
        let y = [1.0, 2.0, 3.0, 6.0];
        let s = line(&y);
        for natural in [true, false] {
            let learner = oracle(0.0);
            let _ = NgBoost::init(&s)
                .force_quit_at(1)
                .natural_gradient(natural)
                .run(&learner);
            let calls = learner.calls.borrow();
            assert_eq!(calls.len(), 2);
            for i in 0..4 {
                let r = y[i] - 3.0;
                let (mu, log_sigma) = if natural {
                    (-r, 0.5 * (1.0 - r * r / 3.5))
                } else {
                    (-r / 3.5, 1.0 - r * r / 3.5)
                };
                assert!((calls[0].0[i] - mu).abs() < 1e-14, "{natural} {i}");
                assert!((calls[1].0[i] - log_sigma).abs() < 1e-14, "{natural} {i}");
                assert_eq!(calls[0].1[i], 0.25);
            }
        }
    }

    // With f = g (natural gradient), ρ = 1 moves μ onto y and lowers every
    // term of the score by 1/2, so the first trial step is accepted:
    // θ ← θ − η g.
    #[test]
    fn one_round_by_hand() {
        let y = [1.0, 2.0, 3.0, 6.0];
        let s = line(&y);
        let eta = 0.3;
        let f = NgBoost::init(&s)
            .shrinkage(eta)
            .force_quit_at(1)
            .run(&oracle(1.0));
        assert_eq!(f.location.coefficients, vec![-eta]);
        assert_eq!(f.log_scale.coefficients, vec![-eta]);
        let mu = Regressor::predict_all(&f, &s);
        let log_sigma = Regressor::predict_all(&f.log_scale, &s);
        let l0 = 0.5 * 3.5f64.ln();
        for i in 0..4 {
            let r = y[i] - 3.0;
            assert!((mu[i] - (3.0 - eta * -r)).abs() < 1e-14);
            assert!((log_sigma[i] - (l0 - eta * 0.5 * (1.0 - r * r / 3.5))).abs() < 1e-14);
        }
    }

    // f = 1000 g overshoots: the score rises at ρ = 1, ..., and first falls
    // at ρ = 2^-k with k ≥ 1; the coefficient is −η ρ with ρ a power of 2.
    #[test]
    fn line_search_halves_an_overshooting_step() {
        let s = line(&[1.0, 2.0, 3.0, 6.0]);
        let f = NgBoost::init(&s)
            .shrinkage(1.0)
            .force_quit_at(1)
            .run(&oracle(1000.0));
        let rho = -f.location.coefficients[0];
        assert!(rho < 1.0 && rho > 0.0);
        assert_eq!(rho.log2().fract(), 0.0);
    }

    #[test]
    fn zero_weak_hypotheses_stop_without_adding() {
        let s = line(&[1.0, 2.0, 3.0, 6.0]);
        let mut b = NgBoost::init(&s).force_quit_at(5);
        let f = b.run(&oracle(0.0));
        assert!(f.location.hypotheses.is_empty());
        assert_eq!(
            b.numerical_stop_reason(),
            Some("no step along the weak hypotheses lowers the score")
        );
    }

    /// `sin(6x)` plus noise uniform on `±(0.05 + 0.5 x)` (a hash of the
    /// index, so trees cannot carve a pattern), on `n` points of `[0, 1)`.
    /// The noise standard deviation is `(0.05 + 0.5 x) / √3`: about 0.065
    /// on the first quarter and 0.28 on the last.
    fn noisy_sine(n: usize) -> Sample<Real> {
        let hash = |i: u64| {
            let mut z = i.wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) as f64 / u64::MAX as f64) * 2.0 - 1.0
        };
        let rows: Vec<Vec<f64>> = (0..n).map(|i| vec![i as f64 / n as f64]).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let x = i as f64 / n as f64;
                (6.0 * x).sin() + hash(i as u64) * (0.05 + 0.5 * x)
            })
            .collect();
        Sample::<Real>::from_dense(&rows, &y).unwrap()
    }

    #[test]
    fn training_score_decreases_and_sigma_tracks_the_noise() {
        let s = noisy_sine(200);
        let stump = RegressionTreeBuilder::new(&s).max_depth(1).build();
        let mut previous = f64::INFINITY;
        for rounds in [0, 10, 50, 100] {
            let f = NgBoost::init(&s).force_quit_at(rounds).run(&stump);
            let nll = total_nll(&f, &s);
            assert!(nll < previous, "{rounds}: {nll} vs {previous}");
            previous = nll;
        }
        // Measured: 0.11 and 0.27 (true 0.065 and 0.28); the bounds leave
        // room for the stumps' coarse fit of the mean.
        let f = NgBoost::init(&s).force_quit_at(100).run(&stump);
        let sigma = f.std_dev_all(&s);
        let left = sigma[..50].iter().sum::<f64>() / 50.0;
        let right = sigma[150..].iter().sum::<f64>() / 50.0;
        assert!(
            left < 0.15 && (0.2..0.35).contains(&right),
            "{left} {right}"
        );
    }

    #[test]
    #[should_panic(expected = "non-constant targets")]
    fn constant_targets_panic() {
        let s = line(&[2.0, 2.0, 2.0]);
        let _ = NgBoost::init(&s).force_quit_at(1).run(&oracle(1.0));
    }

    #[test]
    #[should_panic(expected = "set it with `force_quit_at`")]
    fn rounds_are_required() {
        let s = line(&[1.0, 2.0]);
        let _ = NgBoost::init(&s).run(&oracle(1.0));
    }

    #[test]
    #[should_panic(expected = "(0, 1]")]
    fn shrinkage_out_of_range_panics() {
        let s = line(&[1.0, 2.0]);
        let _ = NgBoost::<Rows>::init(&s).shrinkage(0.0);
    }
}
