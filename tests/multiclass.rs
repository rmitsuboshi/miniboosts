//! AdaBoost.M1, SAMME, AdaBoost.M2, and their weak learners.

use miniboosts::core::CurrentHypothesis;
use miniboosts::prelude::*;
use miniboosts::{
    CostMatrix, CostSensitive, LabelScorer, MulticlassClassifier, MulticlassEncoding, Sample,
};
use std::cell::{Cell, RefCell};

type Data = Sample<Multiclass>;

/// A small reproducible generator (SplitMix64) of numbers in `[0, 1)`.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn line(y: &[f64]) -> Data {
    let rows: Vec<Vec<f64>> = (0..y.len()).map(|i| vec![i as f64]).collect();
    Data::from_dense(&rows, y).unwrap()
}

/// `m` points of the unit square in `k` classes by angle, a tenth of them
/// relabeled at random.
fn noisy(m: usize, k: usize, seed: u64) -> Data {
    let mut rng = Rng(seed);
    let (mut rows, mut y) = (Vec::new(), Vec::new());
    for i in 0..m {
        let x = vec![rng.next(), rng.next()];
        let angle = (x[1] - 0.5).atan2(x[0] - 0.5) / std::f64::consts::TAU + 0.5;
        let u = if rng.next() < 0.1 { rng.next() } else { angle };
        // The first examples make sure that every class occurs.
        let label = if i < k {
            i
        } else {
            ((u * k as f64) as usize).min(k - 1)
        };
        rows.push(x);
        y.push(label as f64);
    }
    Data::from_dense(&rows, &y).unwrap()
}

/// Predicts fixed classes for the rows of the training sample.
#[derive(Clone, Debug, PartialEq)]
struct Fixed(Vec<usize>);
impl MulticlassClassifier for Fixed {
    fn predict(&self, _: &Features, row: usize) -> usize {
        self.0[row]
    }
}
impl LabelScorer for Fixed {
    fn score(&self, _: &Features, row: usize, label: usize) -> f64 {
        f64::from(u8::from(self.0[row] == label))
    }
}

/// Returns the given hypotheses in turn and records the feedback.
struct Script<F> {
    hypotheses: Vec<Fixed>,
    round: Cell<usize>,
    seen: RefCell<Vec<F>>,
}
impl<F> Script<F> {
    fn new(hypotheses: &[&[usize]]) -> Self {
        Self {
            hypotheses: hypotheses.iter().map(|h| Fixed(h.to_vec())).collect(),
            round: Cell::new(0),
            seen: RefCell::new(Vec::new()),
        }
    }
    fn next(&self, feedback: F) -> Fixed {
        self.seen.borrow_mut().push(feedback);
        self.round.set(self.round.get() + 1);
        self.hypotheses[self.round.get() - 1].clone()
    }
}
impl WeakLearner<Weighted<Multiclass>> for Script<Vec<f64>> {
    type Hypothesis = Fixed;
    fn produce(&self, _: &Data, dist: &[f64]) -> Fixed {
        self.next(dist.to_vec())
    }
}
impl WeakLearner<CostSensitive> for Script<CostMatrix> {
    type Hypothesis = Fixed;
    fn produce(&self, _: &Data, costs: &CostMatrix) -> Fixed {
        self.next(costs.clone())
    }
}

#[track_caller]
fn assert_close(a: &[f64], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tolerance, "{a:?} != {b:?}");
    }
}

fn training_error<H: MulticlassClassifier>(sample: &Data, h: &H) -> f64 {
    let wrong = h
        .predict_all(sample)
        .iter()
        .zip(sample.target().labels())
        .filter(|(p, y)| p != y)
        .count();
    wrong as f64 / sample.shape().0 as f64
}

// A few operations on numbers of order one: 1e-12 is thousands of ulps.
const EPS: f64 = 1e-12;

#[test]
fn m1_matches_two_rounds_by_hand() {
    let sample = line(&[0., 0., 1., 1., 2.]);
    // Round 1 errs on the last example: ε = 1/5, 1/β = 4. The weights become
    // (1, 1, 1, 1, 4)/8. Round 2 errs on the first two: ε = 1/4, 1/β = 3.
    let script = Script::new(&[&[0, 0, 1, 1, 1], &[1, 1, 1, 1, 2]]);
    let mut booster = AdaBoostM1::init(&sample).force_quit_at(2);
    let f = booster.run(&script);
    let seen = script.seen.borrow();
    assert_close(&seen[0], &[0.2; 5], EPS);
    assert_close(&seen[1], &[0.125, 0.125, 0.125, 0.125, 0.5], EPS);
    let (a, b) = (4f64.ln(), 3f64.ln());
    assert_close(&f.weights, &[a / (a + b), b / (a + b)], EPS);
    // (1/3, 1/3, 1, 1, 4) / (8 · ...): weights (3, 3, 1, 1, 4)/12.
    let d = [0.25, 0.25, 1. / 12., 1. / 12., 1. / 3.];
    assert_close(booster.distribution(), &d, EPS);
    assert_eq!(f.predict_all(&sample), vec![0, 0, 1, 1, 1]);
    assert_eq!(booster.stop_reason(), None);
}

#[test]
fn samme_matches_two_rounds_by_hand() {
    let sample = line(&[0., 0., 1., 1., 2.]);
    // Round 1: ε = 1/5, e^α = 4 · 2 = 8, weights (1, 1, 1, 1, 8)/12.
    // Round 2 errs on the first two: ε = 1/6, e^α = 5 · 2 = 10, weights
    // (10, 10, 1, 1, 8)/30.
    let script = Script::new(&[&[0, 0, 1, 1, 1], &[1, 1, 1, 1, 2]]);
    let mut booster = Samme::init(&sample).force_quit_at(2);
    let f = booster.run(&script);
    let t = 1. / 12.;
    assert_close(&script.seen.borrow()[1], &[t, t, t, t, 8. * t], EPS);
    let (a, b) = (8f64.ln(), 10f64.ln());
    assert_close(&f.weights, &[a / (a + b), b / (a + b)], EPS);
    let d = [10. / 30., 10. / 30., 1. / 30., 1. / 30., 8. / 30.];
    assert_close(booster.distribution(), &d, EPS);
    assert_eq!(f.predict_all(&sample), vec![1, 1, 1, 1, 2]);
    assert_close(
        &f.scores_all(&sample, 3)[..3],
        &[f.weights[0], f.weights[1], 0.],
        0.0,
    );
}

#[test]
fn m2_matches_one_round_by_hand() {
    let sample = line(&[0., 1., 2.]);
    // Uniform d = 1/6 on the six wrong pairs. h errs on example 0 (says 1).
    // Margins h(x,y) - h(x,l): example 0: l = 1: -1, l = 2: 0; the others 1.
    // Edge = (4 - 1)/6 = 1/2, ε = 1/4, 1/β = 3, factors 3^{-margin/2}.
    let script = Script::new(&[&[1, 1, 2]]);
    let mut booster = AdaBoostM2::init(&sample).force_quit_at(1);
    let f = booster.run(&script);
    let u = 1. / 6.;
    assert_close(script.seen.borrow()[0].row(1), &[u, -2. * u, u], EPS);
    let r = 3f64.sqrt();
    let z = r + 1.0 + 4.0 / r;
    let s = 1.0 / r / z;
    let d = [0., r / z, 1. / z, s, 0., s, s, s, 0.];
    assert_close(booster.distribution(), &d, EPS);
    assert_eq!(f.weights, vec![1.0]);
}

#[test]
fn two_classes_reduce_to_discrete_adaboost() {
    let multi = noisy(80, 2, 5);
    let y: Vec<f64> = multi
        .target()
        .labels()
        .iter()
        .map(|&y| 2. * y as f64 - 1.)
        .collect();
    let binary = multi.with_target::<Binary>(y);
    let rounds = 25;

    let tree = DecisionTreeBuilder::new(&binary)
        .max_depth(1)
        .split_by(SplitBy::Edge)
        .leaf_confidence(LeafConfidence::Sign)
        .build();
    let f = AdaBoost::init(&binary).force_quit_at(rounds).run(&tree);
    let tree = MulticlassTreeBuilder::new(&multi)
        .max_depth(1)
        .split_by(SplitBy::Edge)
        .build();
    let m1 = AdaBoostM1::init(&multi).force_quit_at(rounds).run(&tree);
    let samme = Samme::init(&multi).force_quit_at(rounds).run(&tree);
    let tree = CostSensitiveTreeBuilder::new(&multi).max_depth(1).build();
    let m2 = AdaBoostM2::init(&multi).force_quit_at(rounds).run(&tree);

    assert_eq!(m1, samme);
    assert_eq!(m1.hypotheses.len(), rounds);
    // The same coefficients after normalization; errors of rounding grow over
    // the rounds, but stay far below this.
    assert_close(&m1.weights, &f.weights, 1e-9);
    assert_close(&m1.weights, &m2.weights, 1e-9);
    let confidence: Vec<f64> = m1
        .scores_all(&multi, 2)
        .chunks(2)
        .map(|s| s[1] - s[0])
        .collect();
    assert_close(&confidence, &f.confidence_all(&binary), 1e-9);
    assert_close(&m1.scores_all(&multi, 2), &m2.scores_all(&multi, 2), 1e-9);
}

#[test]
fn the_last_hypothesis_is_no_better_than_the_threshold_after_the_update() {
    let sample = noisy(90, 3, 1);
    let tree = MulticlassTreeBuilder::new(&sample).max_depth(4).build();
    let error = |h: &dyn MulticlassClassifier, d: &[f64]| -> f64 {
        let y = sample.target().labels();
        (0..y.len())
            .filter(|&i| h.predict(&sample, i) != y[i])
            .map(|i| d[i])
            .sum()
    };
    let mut m1 = AdaBoostM1::init(&sample);
    let mut samme = Samme::init(&sample);
    m1.preprocess();
    samme.preprocess();
    for t in 1..=20 {
        assert!(m1.boost(&tree, t).is_continue());
        let f = m1.current_hypothesis();
        assert!((error(f.hypotheses.last().unwrap(), m1.distribution()) - 0.5).abs() < 1e-10);
        assert!(samme.boost(&tree, t).is_continue());
        let f = samme.current_hypothesis();
        let e = error(f.hypotheses.last().unwrap(), samme.distribution());
        assert!((e - 2. / 3.).abs() < 1e-10);
    }
}

#[test]
fn training_errors_respect_theorems_10_and_11() {
    let sample = noisy(120, 4, 2);
    let labels = sample.target().labels();
    let tree = MulticlassTreeBuilder::new(&sample).max_depth(5).build();
    let mut booster = AdaBoostM1::init(&sample);
    booster.preprocess();
    let mut bound = 1.0;
    for t in 1..=150 {
        let d = booster.distribution().to_vec();
        if booster.boost(&tree, t).is_break() {
            break;
        }
        let f = booster.current_hypothesis();
        let p = f.hypotheses.last().unwrap().predict_all(&sample);
        let e: f64 = (0..120).filter(|&i| p[i] != labels[i]).map(|i| d[i]).sum();
        bound *= 2. * (e * (1. - e)).sqrt();
        assert!(training_error(&sample, &f) <= bound + EPS, "round {t}");
    }
    assert!(
        bound < 0.5,
        "the test should reach a useful bound, got {bound}"
    );

    let stump = CostSensitiveTreeBuilder::new(&sample).max_depth(3).build();
    let mut booster = AdaBoostM2::init(&sample);
    booster.preprocess();
    let mut bound = 3.0;
    for t in 1..=150 {
        let costs = CostMatrix::from_wrong_labels(sample.target(), booster.distribution());
        if booster.boost(&stump, t).is_break() {
            break;
        }
        let f = booster.current_hypothesis();
        let h = f.hypotheses.last().unwrap();
        let cost: f64 = (0..120).map(|i| costs.row(i)[h.predict(&sample, i)]).sum();
        let e = 0.5 * (1. + cost);
        bound *= 2. * (e * (1. - e)).sqrt();
        assert!(training_error(&sample, &f) <= bound + EPS, "round {t}");
    }
    assert!(
        bound < 0.5,
        "the test should reach a useful bound, got {bound}"
    );
}

#[test]
fn every_stopping_rule() {
    let sample = line(&[0., 1., 2., 0.]);
    let right: &[usize] = &[0, 1, 2, 0];
    let one_wrong: &[usize] = &[1, 1, 2, 0];
    let half: &[usize] = &[1, 1, 0, 0];
    // Only the last example is right: error 3/4 > 2/3.
    let bad: &[usize] = &[1, 2, 0, 0];

    // (script, rounds kept, a stop reason is given) for M1.
    for (script, kept, reason) in [
        (vec![right], 1, true),
        (vec![one_wrong, right], 1, true),
        (vec![half], 1, true),
        (vec![bad], 1, true),
        // After round 1 the weights are (3, 1, 1, 1)/6: the same hypothesis
        // has error 1/2.
        (vec![one_wrong, one_wrong], 1, true),
        (vec![one_wrong, &[0, 1, 2, 1], &[0, 2, 2, 0]], 3, false),
    ] {
        let learner = Script::new(&script);
        let mut booster = AdaBoostM1::init(&sample).force_quit_at(script.len());
        let f = booster.run(&learner);
        assert_eq!(f.hypotheses.len(), kept, "{script:?}");
        assert_eq!(booster.stop_reason().is_some(), reason, "{script:?}");
        assert!((f.weights.iter().sum::<f64>() - 1.).abs() < EPS);
    }
    // A perfect hypothesis replaces the earlier ones.
    let f = AdaBoostM1::init(&sample).run(&Script::new(&[one_wrong, right]));
    assert_eq!(f.hypotheses, vec![Fixed(right.to_vec())]);
    // A weak one in a later round is discarded.
    let f = AdaBoostM1::init(&sample).run(&Script::new(&[one_wrong, bad]));
    assert_eq!(f.hypotheses, vec![Fixed(one_wrong.to_vec())]);

    // SAMME accepts error 1/2 at K = 3, but not 3/4.
    let mut booster = Samme::init(&sample).force_quit_at(1);
    booster.run(&Script::new(&[half]));
    assert_eq!(booster.stop_reason(), None);
    booster.run(&Script::new(&[bad]));
    assert!(booster.stop_reason().unwrap().contains("1 - 1/K"));

    let mut booster = AdaBoostM2::init(&sample);
    let f = booster.run(&Script::new(&[one_wrong, right]));
    assert_eq!(f.hypotheses, vec![Fixed(right.to_vec())]);
    // Always the wrong label: edge below zero.
    let f = booster.run(&Script::new(&[bad]));
    assert_eq!(f.hypotheses.len(), 1);
    assert!(booster.stop_reason().unwrap().contains("kept alone"));
    let f = booster.run(&Script::new(&[one_wrong, bad]));
    assert_eq!(f.hypotheses, vec![Fixed(one_wrong.to_vec())]);
}

#[test]
fn a_stump_fails_m1_but_not_samme_or_m2_on_four_balanced_classes() {
    let sample = line(&[0., 0., 1., 1., 2., 2., 3., 3.]);
    let stump = MulticlassTreeBuilder::new(&sample)
        .max_depth(1)
        .split_by(SplitBy::Edge)
        .build();
    let mut m1 = AdaBoostM1::init(&sample);
    assert_eq!(m1.run(&stump).hypotheses.len(), 1);
    assert!(m1.stop_reason().is_some());
    let mut samme = Samme::init(&sample).force_quit_at(10);
    assert!(samme.run(&stump).hypotheses.len() > 1);
    let stump = CostSensitiveTreeBuilder::new(&sample).max_depth(1).build();
    let f = AdaBoostM2::init(&sample).run(&stump);
    assert_eq!(training_error(&sample, &f), 0.0);
}

/// All stumps on the sample's distinct thresholds as sums per class of the
/// two sides, `add(i, sums)` adding the example `i`.
fn stumps(sample: &Data, add: impl Fn(usize, &mut [f64])) -> Vec<(Vec<f64>, Vec<f64>)> {
    let (m, k) = (sample.shape().0, sample.target().n_class());
    let mut out = Vec::new();
    for feature in sample.features() {
        for j in 0..m {
            let (mut l, mut r) = (vec![0.; k], vec![0.; k]);
            for i in 0..m {
                add(
                    i,
                    if feature[i] < feature[j] {
                        &mut l
                    } else {
                        &mut r
                    },
                );
            }
            out.push((l, r));
        }
    }
    out
}

#[test]
fn a_stump_is_optimal_for_every_criterion() {
    for seed in 0..5 {
        let sample = noisy(40, 4, 10 + seed);
        let mut rng = Rng(seed);
        let mut d: Vec<f64> = (0..40).map(|_| rng.next()).collect();
        let total: f64 = d.iter().sum();
        d.iter_mut().for_each(|x| *x /= total);
        let y = sample.target().labels();
        // Impurities as defined in the documentation of `SplitBy`.
        let share = |w: &[f64], f: fn(f64) -> f64| -> f64 {
            let total: f64 = w.iter().sum();
            if total == 0. {
                0.
            } else {
                total * w.iter().map(|x| f(x / total)).sum::<f64>()
            }
        };
        let loss = |split_by: SplitBy, l: &[f64], r: &[f64]| -> f64 {
            let entropy = |p: f64| if p > 0. { -p * p.ln() } else { 0. };
            let max = |w: &[f64]| w.iter().copied().fold(0., f64::max);
            let (wl, wr): (f64, f64) = (l.iter().sum(), r.iter().sum());
            match split_by {
                SplitBy::Entropy => share(l, entropy) + share(r, entropy),
                SplitBy::Gini => share(l, |p| p * (1. - p)) + share(r, |p| p * (1. - p)),
                SplitBy::Edge => -max(l) - max(r),
                SplitBy::Twoing if wl == 0. || wr == 0. => 0.,
                SplitBy::Twoing => {
                    let s: f64 = l.iter().zip(r).map(|(a, b)| (a / wl - b / wr).abs()).sum();
                    -wl * wr / (4. * (wl + wr).powi(2)) * s * s
                }
            }
        };
        for split_by in [
            SplitBy::Entropy,
            SplitBy::Gini,
            SplitBy::Edge,
            SplitBy::Twoing,
        ] {
            let h = MulticlassTreeBuilder::new(&sample)
                .max_depth(1)
                .split_by(split_by)
                .build()
                .produce(&sample, &d);
            let miniboosts::ClassNode::Branch { rule, .. } = &h.root else {
                // Both sides may have the same majority class.
                continue;
            };
            let (mut l, mut r) = (vec![0.; 4], vec![0.; 4]);
            for i in 0..40 {
                let left = sample[&rule.feature][i] < rule.threshold;
                (if left { &mut l } else { &mut r })[y[i]] += d[i];
            }
            let best = stumps(&sample, |i, w| w[y[i]] += d[i])
                .iter()
                .map(|(l, r)| loss(split_by, l, r))
                .fold(f64::INFINITY, f64::min);
            assert!((loss(split_by, &l, &r) - best).abs() < EPS, "{split_by}");
        }

        // Costs of any sign.
        let costs: Vec<f64> = (0..160).map(|_| rng.next() - 0.5).collect();
        let costs = CostMatrix::new(costs, 4).unwrap();
        let h = CostSensitiveTreeBuilder::new(&sample)
            .max_depth(1)
            .build()
            .produce(&sample, &costs);
        let cost: f64 = (0..40).map(|i| costs.row(i)[h.predict(&sample, i)]).sum();
        let min = |w: &[f64]| w.iter().copied().fold(f64::INFINITY, f64::min);
        let best = stumps(&sample, |i, w| {
            w.iter_mut().zip(costs.row(i)).for_each(|(w, c)| *w += c);
        })
        .iter()
        .map(|(l, r)| min(l) + min(r))
        .fold(f64::INFINITY, f64::min);
        assert!((cost - best).abs() < EPS);
    }
}

#[test]
fn example_costs_give_the_stump_split_by_edge() {
    let sample = noisy(60, 3, 3);
    let mut rng = Rng(9);
    let mut d: Vec<f64> = (0..60).map(|_| rng.next()).collect();
    let total: f64 = d.iter().sum();
    d.iter_mut().for_each(|x| *x /= total);
    let by_edge = MulticlassTreeBuilder::new(&sample)
        .max_depth(1)
        .split_by(SplitBy::Edge)
        .build();
    let by_cost = CostSensitiveTreeBuilder::new(&sample).max_depth(1).build();
    let costs = CostMatrix::from_examples(sample.target(), &d);
    // Splits may tie, so the trees may differ, but not their errors.
    let cost = |h: &dyn MulticlassClassifier| -> f64 {
        (0..60).map(|i| costs.row(i)[h.predict(&sample, i)]).sum()
    };
    let (a, b) = (
        by_edge.produce(&sample, &d),
        by_cost.produce(&sample, &costs),
    );
    assert!((cost(&a) - cost(&b)).abs() < EPS);
}

#[test]
fn per_class_is_optimal_over_classes_and_stumps() {
    let sample = noisy(40, 3, 4);
    let mut rng = Rng(4);
    let costs: Vec<f64> = (0..120).map(|_| rng.next() - 0.5).collect();
    let costs = CostMatrix::new(costs, 3).unwrap();
    // An exact edge maximizer over stumps with values ±1.
    let stump = DecisionTreeBuilder::new(&sample)
        .max_depth(1)
        .split_by(SplitBy::Edge)
        .exact_splits()
        .leaf_confidence(LeafConfidence::Sign)
        .build();
    let h = PerClass::new(stump).produce(&sample, &costs);
    let scores = h.scores_all(&sample, 3);
    let cost: f64 = (0..40)
        .flat_map(|i| (0..3).map(move |l| (i, l)))
        .map(|(i, l)| costs.row(i)[l] * scores[i * 3 + l])
        .sum();
    let best = stumps(&sample, |i, w| {
        w.iter_mut().zip(costs.row(i)).for_each(|(w, c)| *w += c);
    })
    .iter()
    .flat_map(|(l, r)| (0..3).map(move |k| -(l[k] - r[k]).abs().max((l[k] + r[k]).abs())))
    .fold(f64::INFINITY, f64::min);
    assert!((cost - best).abs() < EPS, "{cost} {best}");
}

#[test]
fn sparse_and_dense_features_give_the_same_model_and_runs_repeat() {
    let mut rng = Rng(7);
    let (m, k) = (90, 5);
    let columns: Vec<Vec<f64>> = (0..4)
        .map(|_| {
            (0..m)
                .map(|_| {
                    if rng.next() < 0.6 {
                        0.
                    } else {
                        rng.next() - 0.5
                    }
                })
                .collect()
        })
        .collect();
    let y: Vec<f64> = (0..m).map(|i| (i % k) as f64).collect();
    let (mut indptr, mut indices, mut data) = (vec![0], vec![], vec![]);
    for column in &columns {
        for (i, &x) in column.iter().enumerate().filter(|(_, x)| **x != 0.) {
            indices.push(i);
            data.push(x);
        }
        indptr.push(indices.len());
    }
    let dense = Data::from_columns(columns, &y).unwrap();
    let sparse = Data::from_csc(m, &indptr, &indices, &data, &y).unwrap();
    let m1 = |s: &Data| {
        let tree = MulticlassTreeBuilder::new(s).max_depth(4).build();
        Samme::init(s).force_quit_at(15).run(&tree)
    };
    let m2 = |s: &Data| {
        let tree = CostSensitiveTreeBuilder::new(s).max_depth(3).build();
        AdaBoostM2::init(s).force_quit_at(15).run(&tree)
    };
    assert_eq!(m1(&dense), m1(&sparse));
    assert_eq!(m2(&dense), m2(&sparse));
    assert_eq!(m1(&dense), m1(&dense));
    // The bins of another sample object are found by the feature values.
    let copy = dense.select_rows(&(0..m).collect::<Vec<_>>());
    let tree = MulticlassTreeBuilder::new(&dense).build();
    let d = vec![1. / m as f64; m];
    assert_eq!(tree.produce(&dense, &d), tree.produce(&copy, &d));
}

#[test]
fn a_declared_class_that_never_occurs_counts_in_k() {
    let encoding = MulticlassEncoding::new(vec![1., 2., 3.]).unwrap();
    let rows: Vec<Vec<f64>> = (0..4).map(|i| vec![f64::from(i)]).collect();
    let sample = Features::from_dense(&rows)
        .unwrap()
        .with_multiclass_labels(&[1., 2., 1., 2.], &encoding)
        .unwrap();
    // e^α = 3 (K - 1) = 6 with K = 3 (it would be 3 with K = 2).
    let mut booster = Samme::init(&sample).force_quit_at(1);
    booster.run(&Script::new(&[&[1, 1, 0, 1]]));
    assert_close(
        booster.distribution(),
        &[6. / 9., 1. / 9., 1. / 9., 1. / 9.],
        EPS,
    );

    let stump = DecisionTreeBuilder::new(&sample).max_depth(2).build();
    let f = AdaBoostM2::init(&sample).run(&PerClass::new(stump));
    assert_eq!(training_error(&sample, &f), 0.);
}

#[test]
#[should_panic(expected = "at least two classes")]
fn one_class_is_rejected() {
    let sample = line(&[0., 0.]);
    let tree = MulticlassTreeBuilder::new(&sample).build();
    let _ = Samme::init(&sample).run(&tree);
}

#[test]
#[should_panic(expected = "AdaBoost.M2 needs scores")]
fn m2_rejects_scores_out_of_range() {
    #[derive(Clone)]
    struct Large;
    impl LabelScorer for Large {
        fn score(&self, _: &Features, _: usize, label: usize) -> f64 {
            2.0 * label as f64
        }
    }
    struct Learner;
    impl WeakLearner<CostSensitive> for Learner {
        type Hypothesis = Large;
        fn produce(&self, _: &Data, _: &CostMatrix) -> Large {
            Large
        }
    }
    let _ = AdaBoostM2::init(&line(&[0., 1.])).run(&Learner);
}

#[test]
fn a_split_keeps_k_and_models_can_be_saved() {
    let sample = line(&[0., 1., 2., 0.]);
    let (train, test) = sample.split([0, 1, 2, 3], 2, 4);
    assert_eq!((train.target().n_class(), test.target().n_class()), (3, 3));
    let tree = MulticlassTreeBuilder::new(&sample).max_depth(1).build();
    let f = Samme::init(&sample).force_quit_at(3).run(&tree);
    let json = serde_json::to_string(&f).unwrap();
    let g: miniboosts::WeightedPlurality<miniboosts::MulticlassTreeClassifier> =
        serde_json::from_str(&json).unwrap();
    assert_eq!(f.predict_all(&sample), g.predict_all(&sample));
}

/// The least cost of any hypothesis `[l = r] (±h_j)` for given confidences.
fn least_cost(costs: &CostMatrix, columns: &[Vec<f64>], k: usize) -> f64 {
    let mut best = f64::INFINITY;
    for column in columns {
        for r in 0..k {
            let cost: f64 = column
                .iter()
                .enumerate()
                .map(|(i, h)| costs.row(i)[r] * h)
                .sum();
            best = best.min(-cost.abs());
        }
    }
    best
}

#[test]
fn rbf_bumps_work_per_class_and_are_optimal() {
    let sample = noisy(40, 3, 4);
    // The labels the bumps are built with do not matter.
    let labels = (0..40).map(|i| if i % 3 == 0 { 1. } else { -1. }).collect();
    let binary = sample.with_target::<Binary>(labels);
    let bumps = RbfClassBuilder::new(&binary).bandwidth(0.3).build();
    let columns: Vec<Vec<f64>> = bumps
        .hypotheses()
        .iter()
        .map(|h| h.confidence_all(&sample))
        .collect();
    let mut rng = Rng(9);
    let costs = (0..120).map(|_| rng.next() - 0.5).collect();
    let costs = CostMatrix::new(costs, 3).unwrap();
    let learner = PerClass::new(bumps);
    let scores = learner.produce(&sample, &costs).scores_all(&sample, 3);
    let cost: f64 = (0..40)
        .flat_map(|i| (0..3).map(move |l| (i, l)))
        .map(|(i, l)| costs.row(i)[l] * scores[i * 3 + l])
        .sum();
    let best = least_cost(&costs, &columns, 3);
    // Sums of 40 terms of size at most 1/2.
    assert!((cost - best).abs() < 1e-12, "{cost} {best}");
}

#[test]
fn every_binary_learner_works_per_class() {
    // Three separate groups of points in the plane.
    let mut rng = Rng(21);
    let centers = [[0., 0.], [3., 0.], [0., 3.]];
    let rows: Vec<Vec<f64>> = (0..45)
        .map(|i| centers[i % 3].map(|c| c + rng.next() - 0.5).to_vec())
        .collect();
    let y: Vec<f64> = (0..45).map(|i| (i % 3) as f64).collect();
    let sample = Data::from_dense(&rows, &y).unwrap();
    let binary = sample.with_target::<Binary>(vec![1.; 45]);

    fn error<W>(sample: &Data, learner: W) -> f64
    where
        W: WeakLearner<Weighted<Binary>>,
        W::Hypothesis: Classifier + Clone,
    {
        let f = AdaBoostM2::init(sample)
            .force_quit_at(30)
            .run(&PerClass::new(learner));
        training_error(sample, &f)
    }
    let bumps = || RbfClassBuilder::new(&binary).bandwidth(1.).build();
    assert_eq!(error(&sample, bumps()), 0.);
    assert_eq!(error(&sample, NaiveBayes::new()), 0.);
    assert_eq!(error(&sample, LogisticRegression::new()), 0.);
    assert_eq!(error(&sample, BoundedLinear::new()), 0.);
}

#[test]
fn naive_bayes_with_two_classes_equals_the_binary_one() {
    let mut rng = Rng(5);
    let rows: Vec<Vec<f64>> = (0..50)
        .map(|_| vec![rng.next(), rng.next() - 0.5])
        .collect();
    let y: Vec<f64> = (0..50).map(|i| f64::from(i % 5 < 2)).collect();
    let mut d: Vec<f64> = (0..50).map(|_| rng.next()).collect();
    d[7] = 0.;
    let sample = Data::from_dense(&rows, &y).unwrap();
    let binary = sample.with_target::<Binary>(y.iter().map(|y| 2. * y - 1.).collect());
    let h = MulticlassNaiveBayes::new().produce(&sample, &d);
    let g = NaiveBayes::new().produce(&binary, &d);
    let expected: Vec<usize> = g
        .confidence_all(&binary)
        .iter()
        .map(|&c| usize::from(c > 0.))
        .collect();
    assert_eq!(h.predict_all(&sample), expected);
    assert!(expected.contains(&0) && expected.contains(&1));
}

#[test]
fn naive_bayes_boundaries_by_hand() {
    // Weighted means 0, 4, 10 and variances 1, 1, 1 (weights ±1 around each).
    let rows: Vec<Vec<f64>> = [-1., 1., 3., 5., 9., 11.].map(|x| vec![x]).to_vec();
    let sample = Data::from_dense(&rows, &[0., 0., 1., 1., 2., 2.]).unwrap();
    let points = |xs: &[f64]| {
        Features::from_dense(&xs.iter().map(|&x| vec![x]).collect::<Vec<_>>()).unwrap()
    };
    // Equal priors: the boundaries are the midpoints 2 and 7.
    let learner = MulticlassNaiveBayes::new();
    let h = learner.produce(&sample, &[1. / 6.; 6]);
    assert_eq!(
        h.predict_all(&points(&[1.99, 2.01, 6.99, 7.01])),
        [0, 1, 1, 2]
    );
    // Priors 0.6 and 0.2 for classes 0 and 1 move the first boundary to
    // 2 + ln(3) / 4 = 2.2747.
    let h = learner.produce(&sample, &[0.3, 0.3, 0.1, 0.1, 0.1, 0.1]);
    assert_eq!(h.predict_all(&points(&[2.27, 2.28])), [0, 1]);
    // A class without weight is never predicted.
    let h = learner.produce(&sample, &[0.25, 0.25, 0., 0., 0.25, 0.25]);
    assert_eq!(h.predict_all(&points(&[4., 4.9, 5.1])), [0, 0, 2]);
    // A single class with weight.
    let h = learner.produce(&sample, &[0., 0., 1., 0., 0., 0.]);
    assert_eq!(h.predict_all(&points(&[-50., 50.])), [1, 1]);
}

#[test]
fn naive_bayes_reads_sparse_features_and_can_be_saved() {
    let columns = vec![vec![0., 0., 0., 2., 0., 3.], vec![1., 0., 2., 0., 0., 0.]];
    let y = [0., 1., 0., 2., 1., 2.];
    let dense = Data::from_columns(columns, &y).unwrap();
    let sparse = Data::from_csc(6, &[0, 2, 4], &[3, 5, 0, 2], &[2., 3., 1., 2.], &y).unwrap();
    let learner = MulticlassNaiveBayes::new().var_smoothing(0.1);
    let d = [0.1, 0.2, 0.1, 0.3, 0.2, 0.1];
    let h = learner.produce(&sparse, &d);
    assert_eq!(h.predict_all(&sparse), vec![0, 1, 0, 2, 1, 2]);
    for s in [&dense, &sparse] {
        let rows: Vec<usize> = (0..6).map(|i| h.predict(s, i)).collect();
        assert_eq!(h.predict_all(s), rows);
        assert_eq!(learner.produce(s, &d).predict_all(s), rows);
    }
    let json = serde_json::to_string(&h).unwrap();
    let back: miniboosts::MulticlassNaiveBayesClassifier = serde_json::from_str(&json).unwrap();
    assert_eq!(h, back);
}

#[test]
fn naive_bayes_rejects_invalid_distributions() {
    let sample = line(&[0., 1.]);
    let learner = MulticlassNaiveBayes::new();
    for d in [vec![0., 0.], vec![-1., 2.], vec![f64::NAN, 1.], vec![1.]] {
        assert!(std::panic::catch_unwind(|| learner.produce(&sample, &d)).is_err());
    }
}
