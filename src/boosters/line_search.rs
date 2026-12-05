//! One-dimensional searches shared by the gradient-boosting boosters.

/// Reason returned by [`bisect`] when the objective decreases for every step
/// along the descent direction.
pub(crate) const NO_MINIMIZER: &str =
    "the line search has no minimizer: the loss decreases for every step size along h";

/// The root of a nondecreasing `derivative` on the side `direction`
/// (`+1` or `-1`) of `0`, where `derivative(0) · direction < 0`.
///
/// Doubles the step until the derivative changes sign, then bisects for at
/// most 200 steps or until the bracket cannot shrink.
///
/// # Errors
/// [`NO_MINIMIZER`] if the bracket does not close within 1100 doublings or
/// the step overflows.
pub(crate) fn bisect(derivative: impl Fn(f64) -> f64, direction: f64) -> Result<f64, &'static str> {
    let (mut lo, mut hi) = (0.0, direction);
    let mut steps = 0;
    while derivative(hi) * direction < 0.0 {
        lo = hi;
        hi *= 2.0;
        steps += 1;
        if steps > 1100 || !hi.is_finite() {
            return Err(NO_MINIMIZER);
        }
    }
    for _ in 0..200 {
        let mid = f64::midpoint(lo, hi);
        if mid == lo || mid == hi {
            break;
        }
        if derivative(mid) * direction < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(f64::midpoint(lo, hi))
}

/// The weighted median: the smallest of `values` whose cumulative weight,
/// in ascending order of value, reaches half the total weight.
///
/// # Panics
/// If `values` is empty, the lengths differ, a weight is negative or not
/// finite, or the total weight is not positive.
pub(crate) fn weighted_median(values: &[f64], weights: &[f64]) -> f64 {
    assert!(!values.is_empty(), "the weighted median needs a value");
    assert_eq!(values.len(), weights.len(), "one weight per value");
    assert!(
        weights.iter().all(|w| w.is_finite() && *w >= 0.0),
        "weights must be finite and nonnegative"
    );
    let total: f64 = weights.iter().sum();
    assert!(total > 0.0, "the weights must have positive total mass");
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    let half = 0.5 * total;
    let mut cumulative = 0.0;
    for &i in &order {
        cumulative += weights[i];
        if cumulative >= half {
            return values[i];
        }
    }
    // Rounding can leave the running sum just below `half`.
    values[*order.last().expect("nonempty")]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_of_three_equal_weights() {
        assert_eq!(weighted_median(&[3.0, 1.0, 2.0], &[1.0, 1.0, 1.0]), 2.0);
    }

    #[test]
    fn median_takes_the_value_where_half_is_reached() {
        assert_eq!(weighted_median(&[1.0, 2.0], &[1.0, 1.0]), 1.0);
    }

    #[test]
    fn median_follows_the_weights() {
        assert_eq!(weighted_median(&[1.0, 5.0], &[1.0, 3.0]), 5.0);
    }

    #[test]
    fn median_of_one_value() {
        assert_eq!(weighted_median(&[-4.0], &[0.25]), -4.0);
    }

    #[test]
    fn median_skips_zero_weights() {
        assert_eq!(weighted_median(&[0.0, 7.0, 9.0], &[0.0, 1.0, 0.0]), 7.0);
    }

    #[test]
    #[should_panic(expected = "positive")]
    fn median_needs_positive_mass() {
        let _ = weighted_median(&[1.0, 2.0], &[0.0, 0.0]);
    }

    #[test]
    fn bisect_finds_a_positive_root() {
        let rho = bisect(|r| r - 2.5, 1.0).unwrap();
        assert!((rho - 2.5).abs() < 1e-12, "{rho}");
    }

    #[test]
    fn bisect_finds_a_negative_root() {
        let rho = bisect(|r| r + 0.75, -1.0).unwrap();
        assert!((rho + 0.75).abs() < 1e-12, "{rho}");
    }

    #[test]
    fn bisect_reports_a_missing_minimizer() {
        assert_eq!(bisect(|_| -1.0, 1.0), Err(NO_MINIMIZER));
    }
}
