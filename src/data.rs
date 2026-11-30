//! Turning raw hourly API data into clean daily records.

use crate::api::{GfsRaw, Hourly};
use chrono::NaiveDate;
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub fn ymd(y: i32, m: u32, d: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(y, m, d).unwrap()
}

#[derive(Clone, Copy)]
enum Agg {
    Mean,
    Max,
    Min,
    Sum,
}

/// Collapse hourly values into one value per calendar day.
fn aggregate(times: &[String], vals: &[Option<f64>], agg: Agg) -> BTreeMap<NaiveDate, f64> {
    let mut groups: BTreeMap<NaiveDate, Vec<f64>> = BTreeMap::new();
    for (t, v) in times.iter().zip(vals) {
        if let (Ok(d), Some(v)) = (NaiveDate::parse_from_str(&t[..10], "%Y-%m-%d"), v) {
            groups.entry(d).or_default().push(*v);
        }
    }
    groups
        .into_iter()
        .filter(|(_, v)| v.len() >= 20) // skip days with lots of missing hours
        .map(|(d, v)| {
            let x = match agg {
                Agg::Mean => v.iter().sum::<f64>() / v.len() as f64,
                Agg::Max => v.iter().cloned().fold(f64::MIN, f64::max),
                Agg::Min => v.iter().cloned().fold(f64::MAX, f64::min),
                Agg::Sum => v.iter().sum(),
            };
            (d, x)
        })
        .collect()
}

/// One day of weather at one location.
pub struct Day {
    pub date: NaiveDate,
    pub tmax: f64,
    pub tmin: f64,
    pub pressure: f64,
    pub humidity: f64,
    pub wind: f64,
    pub cloud: f64, // mean cloud cover, %
    pub precip: f64,
}

pub fn build_days(h: &Hourly) -> Vec<Day> {
    let max_t = aggregate(&h.time, &h.temperature_2m, Agg::Max);
    let min_t = aggregate(&h.time, &h.temperature_2m, Agg::Min);
    let pres = aggregate(&h.time, &h.pressure_msl, Agg::Mean);
    let hum = aggregate(&h.time, &h.relative_humidity_2m, Agg::Mean);
    let wind = aggregate(&h.time, &h.wind_speed_10m, Agg::Mean);
    let cloud = aggregate(&h.time, &h.cloud_cover, Agg::Mean);
    let rain = aggregate(&h.time, &h.precipitation, Agg::Sum);

    max_t
        .iter()
        .filter_map(|(&date, &tmax)| {
            Some(Day {
                date,
                tmax,
                tmin: *min_t.get(&date)?,
                pressure: *pres.get(&date)?,
                humidity: *hum.get(&date)?,
                wind: *wind.get(&date)?,
                cloud: *cloud.get(&date)?,
                precip: *rain.get(&date)?,
            })
        })
        .collect()
}

/// Keep only the dates present at every station, so index `i` means the same
/// day in all of them.
pub fn align(stations: Vec<Vec<Day>>) -> Vec<Vec<Day>> {
    let mut common: BTreeSet<NaiveDate> = stations[0].iter().map(|d| d.date).collect();
    for s in &stations[1..] {
        let dates: BTreeSet<NaiveDate> = s.iter().map(|d| d.date).collect();
        common = common.intersection(&dates).cloned().collect();
    }
    stations
        .into_iter()
        .map(|s| s.into_iter().filter(|d| common.contains(&d.date)).collect())
        .collect()
}

/// Daily max of what GFS predicted, per horizon, keyed by the day it was valid.
pub type GfsDaily = HashMap<usize, BTreeMap<NaiveDate, f64>>;

pub fn gfs_daily_max(raw: &GfsRaw) -> GfsDaily {
    raw.columns
        .iter()
        .map(|(h, vals)| (*h, aggregate(&raw.times, vals, Agg::Max)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregate_takes_daily_max_and_skips_sparse_days() {
        let mut times = Vec::new();
        let mut vals = Vec::new();
        for h in 0..24 {
            times.push(format!("2024-03-01T{h:02}:00"));
            vals.push(Some(h as f64));
        }
        for h in 0..5 {
            times.push(format!("2024-03-02T{h:02}:00")); // only 5 hours: too sparse
            vals.push(Some(1.0));
        }
        let out = aggregate(&times, &vals, Agg::Max);
        assert_eq!(out.get(&ymd(2024, 3, 1)), Some(&23.0));
        assert!(!out.contains_key(&ymd(2024, 3, 2)));
    }
}