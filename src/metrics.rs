//! Scoring functions.

/// Mean absolute error over (prediction, actual) pairs.
pub fn mae(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    let (sum, n) = pairs.fold((0.0, 0usize), |(s, n), (p, a)| (s + (p - a).abs(), n + 1));
    sum / n as f64
}

/// Percentage of (prediction, actual) class pairs that match.
pub fn accuracy(pairs: impl Iterator<Item = (u32, u32)>) -> f64 {
    let (hits, n) = pairs.fold((0usize, 0usize), |(h, n), (p, a)| (h + (p == a) as usize, n + 1));
    100.0 * hits as f64 / n as f64
}