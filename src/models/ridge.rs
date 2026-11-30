use anyhow::{Context, Result};
use nalgebra::{DMatrix, DVector};

/// Ridge regression on standardised features, solved via the normal equations.
pub struct Ridge {
    mean: Vec<f64>,
    std: Vec<f64>,
    w: DVector<f64>,
}

impl Ridge {
    pub fn fit(x: &[Vec<f64>], y: &[f64], lambda: f64) -> Result<Self> {
        let n = x.len();
        let p = x[0].len();
        let mean: Vec<f64> = (0..p)
            .map(|c| x.iter().map(|r| r[c]).sum::<f64>() / n as f64)
            .collect();
        let std: Vec<f64> = (0..p)
            .map(|c| {
                let var = x.iter().map(|r| (r[c] - mean[c]).powi(2)).sum::<f64>() / n as f64;
                var.sqrt().max(1e-9)
            })
            .collect();

        // Column 0 is the intercept; the rest are standardised features.
        let a = DMatrix::from_fn(n, p + 1, |r, c| {
            if c == 0 {
                1.0
            } else {
                (x[r][c - 1] - mean[c - 1]) / std[c - 1]
            }
        });
        let yv = DVector::from_column_slice(y);
        let at = a.transpose();
        let mut gram = &at * &a;
        for k in 1..=p {
            gram[(k, k)] += lambda; // don't penalise the intercept
        }
        let w = gram
            .lu()
            .solve(&(&at * &yv))
            .context("singular matrix in ridge fit")?;
        Ok(Self { mean, std, w })
    }

    pub fn predict(&self, row: &[f64]) -> f64 {
        self.w[0]
            + row
                .iter()
                .enumerate()
                .map(|(c, v)| self.w[c + 1] * (v - self.mean[c]) / self.std[c])
                .sum::<f64>()
    }
}