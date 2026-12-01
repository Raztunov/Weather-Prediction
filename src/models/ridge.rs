use anyhow::Result;
use smartcore::linalg::basic::matrix::DenseMatrix;
use smartcore::linear::ridge_regression::{RidgeRegression, RidgeRegressionParameters};

/// Thin wrapper around smartcore's ridge regression, so the rest of the code
/// deals in plain `Vec<Vec<f64>>` rows and never touches `DenseMatrix`.
///
/// `lambda` is smartcore's `alpha`. Features are standardised internally
/// (`normalize = true`) and the intercept is not penalised.
pub struct Ridge {
    model: RidgeRegression<f64, f64, DenseMatrix<f64>, Vec<f64>>,
}

impl Ridge {
    pub fn fit(x: &Vec<Vec<f64>>, y: &Vec<f64>, lambda: f64) -> Result<Self> {
        let xm = DenseMatrix::from_2d_vec(x)?;
        let model = RidgeRegression::fit(
            &xm,
            y,
            RidgeRegressionParameters::default()
                .with_alpha(lambda)
                .with_normalize(true),
        )?;
        Ok(Self { model })
    }

    /// Predict for a batch of rows.
    pub fn predict(&self, x: &Vec<Vec<f64>>) -> Result<Vec<f64>> {
        let xm = DenseMatrix::from_2d_vec(x)?;
        Ok(self.model.predict(&xm)?)
    }
}