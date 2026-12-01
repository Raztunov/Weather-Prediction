//! Hyperparameter selection using expanding-window (time-ordered) folds.
//! Plain shuffled K-fold would leak future information, so it isn't used.

use crate::config::{N_SEARCH, SEARCH_TREES};
use crate::features::{xs, y_anom, y_cloud, Split};
use crate::metrics::{accuracy, mae};
use crate::models::forest::{forest_cls, forest_reg, ForestParams};
use crate::models::ridge::Ridge;
use anyhow::{Context, Result};

/// Tiny xorshift RNG, so there's no extra dependency. Seed must be non-zero.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[(self.next_u64() % xs.len() as u64) as usize]
    }
}

fn random_params(rng: &mut Rng, n_feat: usize) -> ForestParams {
    ForestParams {
        n_trees: SEARCH_TREES,
        max_depth: rng.pick(&[3, 5, 8, 12]),
        min_leaf: rng.pick(&[1, 3, 5, 10, 20, 40]),
        m: rng.pick(&[3, 5, 8, 12]).min(n_feat),
    }
}

fn random_search<F>(rng: &mut Rng, n_feat: usize, mut loss: F) -> Result<(ForestParams, f64)>
where
    F: FnMut(&ForestParams) -> Result<f64>,
{
    let mut best: Option<(ForestParams, f64)> = None;
    for _ in 0..N_SEARCH {
        let cand = random_params(rng, n_feat);
        let l = loss(&cand)?;
        if best.map_or(true, |(_, b)| l < b) {
            best = Some((cand, l));
        }
    }
    best.context("random search produced no candidates")
}

// ---- losses, averaged over the folds (lower is better) ----

fn cv_ridge(folds: &[Split], lambda: f64) -> Result<f64> {
    let mut total = 0.0;
    for (train, val) in folds {
        let r = Ridge::fit(&xs(train), &y_anom(train), lambda)?;
        let pred = r.predict(&xs(val))?;
        total += mae(pred.iter().zip(val).map(|(p, s)| (*p, s.y_temp - s.clim)));
    }
    Ok(total / folds.len() as f64)
}

fn cv_forest_reg(folds: &[Split], p: &ForestParams) -> Result<f64> {
    let mut total = 0.0;
    for (train, val) in folds {
        let pred = forest_reg(&xs(train), &y_anom(train), &xs(val), p)?;
        total += mae(pred.iter().zip(val).map(|(a, s)| (*a, s.y_temp - s.clim)));
    }
    Ok(total / folds.len() as f64)
}

/// Loss is the error rate in %, so lower is better like the MAE above.
fn cv_forest_cls(folds: &[Split], p: &ForestParams) -> Result<f64> {
    let mut total = 0.0;
    for (train, val) in folds {
        let pred = forest_cls(&xs(train), &y_cloud(train), &xs(val), p)?;
        total += 100.0 - accuracy(pred.iter().zip(val).map(|(a, s)| (*a, s.y_cloud)));
    }
    Ok(total / folds.len() as f64)
}

// ---- public entry points: each returns (best setting, its CV loss) ----

pub fn tune_ridge(folds: &[Split]) -> Result<(f64, f64)> {
    let mut best = (1.0, f64::MAX);
    for &lambda in &[0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0] {
        let loss = cv_ridge(folds, lambda)?;
        if loss < best.1 {
            best = (lambda, loss);
        }
    }
    Ok(best)
}

pub fn tune_forest_reg(
    rng: &mut Rng,
    folds: &[Split],
    n_feat: usize,
) -> Result<(ForestParams, f64)> {
    random_search(rng, n_feat, |p| cv_forest_reg(folds, p))
}

pub fn tune_forest_cls(
    rng: &mut Rng,
    folds: &[Split],
    n_feat: usize,
) -> Result<(ForestParams, f64)> {
    random_search(rng, n_feat, |p| cv_forest_cls(folds, p))
}