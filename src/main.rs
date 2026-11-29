// Cargo.toml dependencies:
// anyhow = "1"
// chrono = "0.4"
// nalgebra = "0.33"
// reqwest = { version = "0.12", features = ["json"] }
// serde = { version = "1", features = ["derive"] }
// tokio = { version = "1", features = ["full"] }

use anyhow::{bail, Context, Result};
use chrono::{Datelike, NaiveDate};
use nalgebra::{DMatrix, DVector};
use serde::Deserialize;
use std::collections::HashMap;
use std::f64::consts::TAU;

#[derive(Debug, Deserialize)]
struct ArchiveResponse {
    daily: DailyWeather,
}

#[derive(Debug, Deserialize)]
struct DailyWeather {
    time: Vec<String>,
    temperature_2m_max: Vec<Option<f64>>,
}

/// One training example: predict `target` (day i's max temp) from earlier days.
struct Sample {
    date: NaiveDate,
    features: Vec<f64>,
    target: f64,
    yesterday: f64, // for the persistence baseline
}

async fn fetch(start: &str, end: &str) -> Result<(Vec<NaiveDate>, Vec<Option<f64>>)> {
    let resp: ArchiveResponse = reqwest::Client::new()
        .get("https://archive-api.open-meteo.com/v1/archive")
        .query(&[
            ("latitude", "40.76"),
            ("longitude", "-111.89"),
            ("start_date", start),
            ("end_date", end),
            ("daily", "temperature_2m_max"),
            ("timezone", "America/Denver"),
        ])
        .send()
        .await?
        .error_for_status()?
        .json()
        .await
        .context("Failed to parse historical weather response")?;

    let dates = resp
        .daily
        .time
        .iter()
        .map(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").context("bad date"))
        .collect::<Result<Vec<_>>>()?;
    Ok((dates, resp.daily.temperature_2m_max))
}

/// Build the feature vector for day `i`, using only information from days before `i`.
fn build_sample(dates: &[NaiveDate], temps: &[Option<f64>], i: usize) -> Option<Sample> {
    if i < 7 {
        return None;
    }
    let target = temps[i]?;
    let lag = |k: usize| temps[i - k];
    let (t1, t2, t3) = (lag(1)?, lag(2)?, lag(3)?);
    let mut sum7 = 0.0;
    for k in 1..=7 {
        sum7 += lag(k)?;
    }

    // Seasonality as a smooth yearly cycle
    let doy = dates[i].ordinal() as f64;
    let angle = TAU * doy / 365.25;

    Some(Sample {
        date: dates[i],
        features: vec![1.0, angle.sin(), angle.cos(), t1, t2, t3, sum7 / 7.0],
        target,
        yesterday: t1,
    })
}

/// Ridge-regularised least squares: solve (XᵀX + λI) w = Xᵀy
fn fit(train: &[Sample], lambda: f64) -> Result<DVector<f64>> {
    let n = train.len();
    let p = train[0].features.len();
    let x = DMatrix::from_fn(n, p, |r, c| train[r].features[c]);
    let y = DVector::from_fn(n, |r, _| train[r].target);

    let xt = x.transpose();
    let a = &xt * &x + DMatrix::identity(p, p) * lambda;
    let b = &xt * &y;
    match a.lu().solve(&b) {
        Some(w) => Ok(w),
        None => bail!("could not solve normal equations"),
    }
}

fn mae(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    let (sum, n) = pairs.fold((0.0, 0usize), |(s, n), (p, a)| (s + (p - a).abs(), n + 1));
    sum / n as f64
}

#[tokio::main]
async fn main() -> Result<()> {
    // Several years of history, not just one.
    let (dates, temps) = fetch("2015-01-01", "2024-12-31").await?;

    let samples: Vec<Sample> = (0..dates.len())
        .filter_map(|i| build_sample(&dates, &temps, i))
        .collect();

    // Time-based split: never shuffle time series data.
    let cutoff = NaiveDate::from_ymd_opt(2023, 1, 1).unwrap();
    let (train, test): (Vec<_>, Vec<_>) = samples.into_iter().partition(|s| s.date < cutoff);
    println!("train: {} days, test: {} days", train.len(), test.len());

    // Baseline 1: persistence (tomorrow = today)
    let persistence = mae(test.iter().map(|s| (s.yesterday, s.target)));

    // Baseline 2: climatology (average temp for that day of year in training years)
    let mut clim: HashMap<u32, (f64, usize)> = HashMap::new();
    for s in &train {
        let e = clim.entry(s.date.ordinal()).or_insert((0.0, 0));
        e.0 += s.target;
        e.1 += 1;
    }
    let climatology = mae(test.iter().filter_map(|s| {
        let (sum, n) = clim.get(&s.date.ordinal())?;
        Some((sum / *n as f64, s.target))
    }));

    // Model: seasonal terms + recent temperatures
    let w = fit(&train, 1e-3)?;
    let model = mae(test.iter().map(|s| {
        let pred: f64 = s.features.iter().zip(w.iter()).map(|(f, c)| f * c).sum();
        (pred, s.target)
    }));

    println!("MAE persistence: {persistence:.2} °C");
    println!("MAE climatology: {climatology:.2} °C");
    println!("MAE regression:  {model:.2} °C");
    println!("weights: {:?}", w.as_slice());

    Ok(())
}