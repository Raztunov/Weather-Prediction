//! Turning aligned daily data into (features, target) samples, and splitting
//! them in time. Anything that could leak the future into training lives or
//! is guarded here.

use crate::data::Day;
use crate::models::seasonal::Seasonal;
use anyhow::Result;
use chrono::{Datelike, NaiveDate};
use std::f64::consts::TAU;

/// 0 = clear, 1 = partly cloudy, 2 = overcast
fn cloud_class(pct: f64) -> u32 {
    if pct < 30.0 {
        0
    } else if pct < 70.0 {
        1
    } else {
        2
    }
}

pub struct Sample {
    pub date: NaiveDate, // the day being predicted
    pub month: usize,    // 0..=11, of the day being predicted
    pub x: Vec<f64>,
    pub clim: f64,   // seasonal expectation for the target day
    pub y_temp: f64, // raw target; models predict (y_temp - clim)
    pub y_cloud: u32,
    pub base_temp: f64, // persistence baselines
    pub base_cloud: u32,
}

/// (train samples, evaluation samples)
pub type Split = (Vec<Sample>, Vec<Sample>);

/// Use everything known on day `d` to predict day `d + h`.
/// `stations[0]` is the target location; the rest are upwind stations.
fn build_sample(stations: &[Vec<Day>], d: usize, h: usize, clim: &Seasonal) -> Option<Sample> {
    let slc = &stations[0];
    if d < 7 || d + h >= slc.len() {
        return None;
    }
    // No calendar gaps across the window we use (stations are aligned).
    if (slc[d + h].date - slc[d - 7].date).num_days() != (h + 7) as i64 {
        return None;
    }
    let (today, target) = (&slc[d], &slc[d + h]);
    let anom = |i: usize| slc[i].tmax - clim.at(slc[i].date);
    let angle = TAU * target.date.ordinal() as f64 / 365.25;
    let mean7 = (d - 6..=d).map(|i| anom(i)).sum::<f64>() / 7.0;

    let mut x = vec![
        angle.sin(),
        angle.cos(),
        anom(d),     // today's max temp vs. normal for the date
        anom(d - 1), // yesterday's
        anom(d - 2),
        mean7,
        today.tmin,
        today.pressure,
        today.pressure - slc[d - 1].pressure, // 24 h pressure tendency
        today.pressure - slc[d - 2].pressure, // 48 h pressure tendency
        today.humidity,
        today.wind,
        today.cloud,
        today.precip,
    ];
    // Upwind stations, expressed relative to the target so offsets cancel out.
    for up in &stations[1..] {
        let u = &up[d];
        x.extend_from_slice(&[
            u.pressure - today.pressure,     // west-east pressure gradient
            u.pressure - up[d - 1].pressure, // upwind 24 h tendency
            u.tmax - today.tmax,
            u.humidity,
            u.cloud,
            u.wind,
        ]);
    }

    Some(Sample {
        date: target.date,
        month: target.date.month0() as usize,
        x,
        clim: clim.at(target.date),
        y_temp: target.tmax,
        y_cloud: cloud_class(target.cloud),
        base_temp: today.tmax,
        base_cloud: cloud_class(today.cloud),
    })
}

/// Train on targets before `train_end`; evaluate on `train_end..eval_end`.
/// The seasonal curve is fit on the training period only.
pub fn make_split(
    stations: &[Vec<Day>],
    h: usize,
    train_end: NaiveDate,
    eval_end: NaiveDate,
) -> Result<Split> {
    let clim = Seasonal::fit(&stations[0], train_end)?;
    let (mut train, mut eval) = (Vec::new(), Vec::new());
    for d in 0..stations[0].len() {
        if let Some(s) = build_sample(stations, d, h, &clim) {
            if s.date < train_end {
                train.push(s);
            } else if s.date < eval_end {
                eval.push(s);
            }
        }
    }
    Ok((train, eval))
}

pub fn xs(s: &[Sample]) -> Vec<Vec<f64>> {
    s.iter().map(|r| r.x.clone()).collect()
}
pub fn y_anom(s: &[Sample]) -> Vec<f64> {
    s.iter().map(|r| r.y_temp - r.clim).collect()
}
pub fn y_cloud(s: &[Sample]) -> Vec<u32> {
    s.iter().map(|r| r.y_cloud).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::ymd;

    fn fake_days(n: usize, bump_after: Option<usize>) -> Vec<Day> {
        (0..n)
            .map(|i| {
                let mut v = (i as f64 * 0.37).sin() * 10.0 + 15.0;
                if bump_after.map_or(false, |b| i > b) {
                    v += 100.0; // wildly different "future"
                }
                Day {
                    date: ymd(2020, 1, 1) + chrono::Days::new(i as u64),
                    tmax: v,
                    tmin: v - 8.0,
                    pressure: 1015.0 + v * 0.1,
                    humidity: 50.0 + v,
                    wind: 5.0 + v * 0.1,
                    cloud: (v * 3.0).rem_euclid(100.0),
                    precip: v.max(0.0) * 0.01,
                }
            })
            .collect()
    }

    /// Features for day `d` must not change if anything after day `d` changes.
    #[test]
    fn features_ignore_the_future() {
        let d = 400;
        let a = vec![fake_days(500, None), fake_days(500, None)];
        let b = vec![fake_days(500, Some(d)), fake_days(500, Some(d))];
        let clim = Seasonal::fit(&a[0], a[0][300].date).unwrap();

        for h in [1usize, 3, 7] {
            let sa = build_sample(&a, d, h, &clim).unwrap();
            let sb = build_sample(&b, d, h, &clim).unwrap();
            assert_ne!(sa.y_temp, sb.y_temp, "the perturbation should change the target");
            assert_eq!(sa.x, sb.x, "features changed when future data changed (h={h})");
        }
    }
}