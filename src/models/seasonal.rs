use crate::data::Day;
use crate::models::ridge::Ridge;
use anyhow::Result;
use chrono::{Datelike, NaiveDate};
use std::f64::consts::TAU;

/// Smooth yearly cycle of daily max temperature (two harmonics).
/// This is the "what's normal for this date" curve the other models
/// predict departures from.
pub struct Seasonal(Ridge);

fn harmonics(doy: u32) -> Vec<f64> {
    let a = TAU * doy as f64 / 365.25;
    vec![a.sin(), a.cos(), (2.0 * a).sin(), (2.0 * a).cos()]
}

impl Seasonal {
    /// Fit using only days strictly before `before`, so nothing leaks from
    /// validation or test periods.
    pub fn fit(days: &[Day], before: NaiveDate) -> Result<Self> {
        let (x, y): (Vec<Vec<f64>>, Vec<f64>) = days
            .iter()
            .filter(|d| d.date < before)
            .map(|d| (harmonics(d.date.ordinal()), d.tmax))
            .unzip();
        Ok(Self(Ridge::fit(&x, &y, 1e-6)?))
    }

    pub fn at(&self, date: NaiveDate) -> f64 {
        self.0.predict(&harmonics(date.ordinal()))
    }
}