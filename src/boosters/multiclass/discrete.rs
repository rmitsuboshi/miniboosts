//! The rounds shared by AdaBoost.M1 and SAMME, which differ in one constant.
//!
//! With `ε` the weighted error of `h_t` under the distribution `p`, both use
//! the vote `α = ln((1 - ε)/ε) + c` and the update
//! `p_i ∝ p_i exp(α [h_t(x_i) ≠ y_i])`, with `c = 0` for AdaBoost.M1 (after
//! normalization, its update `p_i ∝ p_i β^{1 - [h_t(x_i) ≠ y_i]}` is this one,
//! as `α = ln(1/β)`) and `c = ln(K - 1)` for SAMME.

use crate::core::{Multiclass, MulticlassClassifier, Sample, WeakLearner, Weighted, helpers};
use crate::hypotheses::WeightedPlurality;
use std::ops::ControlFlow;

pub(super) const PERFECT: &str = "the weak hypothesis makes no error: it is the whole model";

/// A vote up to this counts as zero. If the weak learner returns the same
/// hypothesis twice, the second vote is zero in exact arithmetic, but rounding
/// makes it about `±1e-16`; without the slack, training could then go on forever
/// without changing anything. A numerical fix, not part of the papers.
pub(super) const ZERO_VOTE: f64 = 1e-12;

/// The state of a run.
#[derive(Debug)]
pub(super) struct Discrete<'a, H> {
    pub(super) sample: &'a Sample<Multiclass>,
    /// The constant `c` of the vote.
    constant: f64,
    pub(super) force_quit_at: usize,
    /// `ln p_i`, so that a tiny weight does not become zero.
    log_dist: Vec<f64>,
    pub(super) dist: Vec<f64>,
    model: WeightedPlurality<H>,
    pub(super) stop_reason: Option<&'static str>,
    /// The stop reasons when the first and when a later vote is not positive.
    weak: [&'static str; 2],
}

impl<'a, H> Discrete<'a, H> {
    pub(super) fn new(
        sample: &'a Sample<Multiclass>,
        constant: f64,
        weak: [&'static str; 2],
    ) -> Self {
        Self {
            sample,
            constant,
            force_quit_at: 100,
            log_dist: Vec::new(),
            dist: Vec::new(),
            model: WeightedPlurality::new(sample.target().n_class()),
            stop_reason: None,
            weak,
        }
    }

    pub(super) fn preprocess(&mut self) {
        self.sample.assert_multiple_classes();
        let m = self.sample.shape().0;
        self.log_dist = vec![0.0; m];
        self.dist = helpers::normalize_log_weights(&mut self.log_dist);
        self.model = WeightedPlurality::new(self.sample.target().n_class());
        self.stop_reason = None;
    }

    fn keep_alone(&mut self, h: H, reason: &'static str) {
        self.model = WeightedPlurality::new(self.model.n_class);
        self.model.push(1.0, h);
        self.stop_reason = Some(reason);
    }

    pub(super) fn boost<W>(&mut self, weak_learner: &W, iteration: usize) -> ControlFlow<usize>
    where
        H: MulticlassClassifier,
        W: WeakLearner<Weighted<Multiclass>, Hypothesis = H>,
    {
        if iteration > self.force_quit_at || self.stop_reason.is_some() {
            return ControlFlow::Break(iteration - 1);
        }
        let h = weak_learner.produce(self.sample, &self.dist);
        let target = self.sample.target();
        // +1 for a correct prediction and -1 for a wrong one, with edge
        // 1 - 2ε.
        let margins: Vec<f64> = h
            .predict_all(self.sample)
            .into_iter()
            .zip(target.labels())
            .map(|(p, &y)| {
                assert!(
                    p < target.n_class(),
                    "a weak hypothesis predicted the class {p} of {}",
                    target.n_class()
                );
                if p == y { 1.0 } else { -1.0 }
            })
            .collect();
        // ln((1 - ε)/ε) = 2 atanh(1 - 2ε).
        let vote =
            2.0 * helpers::log_weighted_edge_coefficient(&self.log_dist, &margins) + self.constant;
        if vote == f64::INFINITY {
            self.keep_alone(h, PERFECT);
            return ControlFlow::Break(iteration);
        }
        if vote <= ZERO_VOTE {
            if self.model.hypotheses.is_empty() {
                self.keep_alone(h, self.weak[0]);
                return ControlFlow::Break(iteration);
            }
            self.stop_reason = Some(self.weak[1]);
            return ControlFlow::Break(iteration - 1);
        }
        for (log, margin) in self.log_dist.iter_mut().zip(&margins) {
            if *margin < 0.0 {
                *log += vote;
            }
        }
        self.dist = helpers::normalize_log_weights(&mut self.log_dist);
        self.model.push(vote, h);
        ControlFlow::Continue(())
    }

    pub(super) fn model(&self) -> WeightedPlurality<H>
    where
        H: Clone,
    {
        self.model.clone().normalized()
    }

    pub(super) fn info(&self) -> Vec<(&'static str, String)> {
        let (n_examples, n_feature) = self.sample.shape();
        vec![
            ("# of examples", n_examples.to_string()),
            ("# of features", n_feature.to_string()),
            ("# of classes", self.sample.target().n_class().to_string()),
            ("Max rounds", self.force_quit_at.to_string()),
        ]
    }
}
