use anyhow::Result;
use smartcore::ensemble::random_forest_classifier::{
    RandomForestClassifier, RandomForestClassifierParameters,
};
use smartcore::ensemble::random_forest_regressor::{
    RandomForestRegressor, RandomForestRegressorParameters,
};
use smartcore::linalg::basic::matrix::DenseMatrix;

#[derive(Clone, Copy, Debug)]
pub struct ForestParams {
    pub n_trees: usize,
    pub max_depth: u16,
    pub min_leaf: usize,
    pub m: usize, // features tried per split
}

/// Fit a random-forest regressor on (xtr, ytr) and predict for xte.
pub fn forest_reg(
    xtr: &Vec<Vec<f64>>,
    ytr: &Vec<f64>,
    xte: &Vec<Vec<f64>>,
    p: &ForestParams,
) -> Result<Vec<f64>> {
    let m_train = DenseMatrix::from_2d_vec(xtr)?;
    let m_test = DenseMatrix::from_2d_vec(xte)?;
    let model = RandomForestRegressor::fit(
        &m_train,
        ytr,
        RandomForestRegressorParameters::default()
            .with_n_trees(p.n_trees)
            .with_max_depth(p.max_depth)
            .with_min_samples_leaf(p.min_leaf)
            .with_m(p.m),
    )?;
    Ok(model.predict(&m_test)?)
}

/// Fit a random-forest classifier on (xtr, ytr) and predict classes for xte.
pub fn forest_cls(
    xtr: &Vec<Vec<f64>>,
    ytr: &Vec<u32>,
    xte: &Vec<Vec<f64>>,
    p: &ForestParams,
) -> Result<Vec<u32>> {
    let m_train = DenseMatrix::from_2d_vec(xtr)?;
    let m_test = DenseMatrix::from_2d_vec(xte)?;
    let model = RandomForestClassifier::fit(
        &m_train,
        ytr,
        RandomForestClassifierParameters::default()
            .with_n_trees(p.n_trees.try_into().unwrap())
            .with_max_depth(p.max_depth)
            .with_min_samples_leaf(p.min_leaf)
            .with_m(p.m),
    )?;
    Ok(model.predict(&m_test)?)
}
