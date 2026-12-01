use crate::data::Day;
use crate::models::ridge::Ridge;
use anyhow::Result;
use chrono::{Datelike, NaiveDate};
use std::f64::consts::TAU;

/// Smooth yearly cycle of daily max temperature (two harmonics).
/// This is the "what's normal for this date" curve the other models
/// predict departures from.
///
/// The ridge model is evaluated once for every possible day of the year at
/// fit time, so `at()` is just a table lookup (it's called a lot while
/// building samples).
pub struct Seasonal {
    by_doy: Vec<f64>, // index = day of year (1..=366); index 0 is unused
}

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
        let ridge = Ridge::fit(&x, &y, 1e-6)?;

        let grid: Vec<Vec<f64>> = (1..=366).map(harmonics).collect();
        let mut by_doy = vec![0.0];
        by_doy.extend(ridge.predict(&grid)?);
        Ok(Self { by_doy })
    }

    pub fn at(&self, date: NaiveDate) -> f64 {
        self.by_doy[date.ordinal() as usize]
    }
}