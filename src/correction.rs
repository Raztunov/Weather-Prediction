//! Learning to correct GFS ("model output statistics").
//!
//! Instead of predicting temperature from scratch, we take GFS's forecast for
//! the target day and learn its mistakes:
//!
//!     target     = observed max temp  -  GFS forecast
//!     prediction = GFS forecast  +  model(features)
//!
//! Variants compared (all scored on the same test days as everything else):
//!   * gfs             the raw forecast
//!   * gfs+bias        raw forecast plus the average past error
//!   * gfs-only ridge  learns bias, seasonal bias, and how much to shrink GFS
//!                     toward normal (features: season + GFS anomaly)
//!   * gfs+local ridge the same, plus every local/upwind feature
//!
//! Protocol: walk-forward by year. For each test year, train on all GFS days
//! before it (GFS history only starts in 2021, so that's ~2 years for 2023 and
//! ~3 for 2024), and tune lambda on the last year before it. Note the plain
//! models in `eval.rs` train on everything before 2023 for both test years, so
//! this setup gives the correction models slightly more data in 2024.
//!
//! GFS forecasts for a target day are issued before our feature cut-off
//! (midnight at the end of the issue day), so using them leaks nothing.

use crate::config::{DATA_END_YEAR, TEST_START_YEAR};
use crate::data::{ymd, Day};
use crate::features::{make_split, Sample};
use crate::metrics::mae;
use crate::models::ridge::Ridge;
use anyhow::{ensure, Result};
use chrono::{Datelike, NaiveDate};
use std::collections::BTreeMap;
use std::time::Instant;

const LAMBDAS: [f64; 6] = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0];
const DEFAULT_LAMBDA: f64 = 100.0;
const MIN_TRAIN_DAYS: usize = 60;

/// One day that has a GFS forecast.
struct Row {
    date: NaiveDate,
    gfs: f64,
    y: f64,         // observed (ERA5) max temperature
    slim: Vec<f64>, // season + GFS anomaly
    full: Vec<f64>, // all local features + GFS anomaly
}

/// Attach GFS forecasts to samples; days without a forecast are dropped.
fn rows(samples: &[Sample], gfs: &BTreeMap<NaiveDate, f64>) -> Vec<Row> {
    samples
        .iter()
        .filter_map(|s| {
            let g = *gfs.get(&s.date)?;
            let gfs_anom = g - s.clim; // GFS forecast vs. normal for the date
            let mut full = s.x.clone();
            full.push(gfs_anom);
            Some(Row {
                date: s.date,
                gfs: g,
                y: s.y_temp,
                // x[0], x[1] are the sin/cos season terms (see features.rs)
                slim: vec![s.x[0], s.x[1], gfs_anom],
                full,
            })
        })
        .collect()
}

fn features(rows: &[Row], slim: bool) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|r| if slim { r.slim.clone() } else { r.full.clone() })
        .collect()
}

fn residuals(rows: &[Row]) -> Vec<f64> {
    rows.iter().map(|r| r.y - r.gfs).collect()
}

/// Pick lambda by fitting on `train` and scoring on `val` (time-ordered).
fn best_lambda(train: &[Row], val: &[Row], slim: bool) -> Result<f64> {
    let n_feat = if slim { 3 } else { train.first().map_or(0, |r| r.full.len()) };
    if train.len() <= n_feat + 1 || val.is_empty() {
        return Ok(DEFAULT_LAMBDA);
    }
    let (xtr, ytr, xva) = (features(train, slim), residuals(train), features(val, slim));
    let mut best = (DEFAULT_LAMBDA, f64::MAX);
    for &lambda in &LAMBDAS {
        let pred = Ridge::fit(&xtr, &ytr, lambda)?.predict(&xva)?;
        let loss = mae(pred.iter().zip(val).map(|(p, r)| (*p, r.y - r.gfs)));
        if loss < best.1 {
            best = (lambda, loss);
        }
    }
    Ok(best.0)
}

pub fn evaluate_correction(
    stations: &[Vec<Day>],
    h: usize,
    gfs: &BTreeMap<NaiveDate, f64>,
    t0: &Instant,
) -> Result<()> {
    println!("\n=== GFS correction, horizon {h}d (elapsed {:.0}s) ===", t0.elapsed().as_secs_f64());

    // Test-period results, pooled over the walk-forward years.
    let (mut y, mut g) = (Vec::new(), Vec::new());
    let (mut p_bias, mut p_slim, mut p_full) = (Vec::new(), Vec::new(), Vec::new());
    // (year, GFS absolute error) for every day with a forecast, to spot drift.
    let mut history: Vec<(i32, f64)> = Vec::new();
    let mut lambda_notes = Vec::new();

    for year in TEST_START_YEAR..=DATA_END_YEAR {
        let (train, test) = make_split(stations, h, ymd(year, 1, 1), ymd(year + 1, 1, 1))?;
        let (train, test) = (rows(&train, gfs), rows(&test, gfs));
        if test.is_empty() {
            continue;
        }
        ensure!(
            train.len() >= MIN_TRAIN_DAYS,
            "only {} days of GFS history before {year}; need at least {MIN_TRAIN_DAYS}",
            train.len()
        );
        if year == TEST_START_YEAR {
            history.extend(train.iter().map(|r| (r.date.year(), (r.y - r.gfs).abs())));
        }
        history.extend(test.iter().map(|r| (r.date.year(), (r.y - r.gfs).abs())));

        // Tune lambda on the year before the test year.
        let (inner_train, inner_val) =
            make_split(stations, h, ymd(year - 1, 1, 1), ymd(year, 1, 1))?;
        let (inner_train, inner_val) = (rows(&inner_train, gfs), rows(&inner_val, gfs));
        let lam_slim = best_lambda(&inner_train, &inner_val, true)?;
        let lam_full = best_lambda(&inner_train, &inner_val, false)?;

        // Fit on everything before the test year, predict the test year.
        let resid = residuals(&train);
        let bias = resid.iter().sum::<f64>() / resid.len() as f64;
        let slim = Ridge::fit(&features(&train, true), &resid, lam_slim)?
            .predict(&features(&test, true))?;
        let full = Ridge::fit(&features(&train, false), &resid, lam_full)?
            .predict(&features(&test, false))?;

        for (i, r) in test.iter().enumerate() {
            y.push(r.y);
            g.push(r.gfs);
            p_bias.push(r.gfs + bias);
            p_slim.push(r.gfs + slim[i]);
            p_full.push(r.gfs + full[i]);
        }
        lambda_notes.push(format!("{year}: {lam_slim}/{lam_full}"));
    }

    let n = y.len();
    if n == 0 {
        println!("  no GFS forecasts available for the test period");
        return Ok(());
    }

    let score = |pred: &[f64]| mae(pred.iter().zip(&y).map(|(p, a)| (*p, *a)));
    let gfs_bias = y.iter().zip(&g).map(|(a, b)| a - b).sum::<f64>() / n as f64;

    let mut by_year: BTreeMap<i32, (f64, usize)> = BTreeMap::new();
    for (yr, err) in &history {
        let e = by_year.entry(*yr).or_insert((0.0, 0));
        e.0 += err;
        e.1 += 1;
    }
    let by_year_txt = by_year
        .iter()
        .map(|(yr, (sum, cnt))| format!("{yr} {:.2}", sum / *cnt as f64))
        .collect::<Vec<_>>()
        .join(" | ");

    println!("  GFS MAE by year: {by_year_txt}");
    println!(
        "  temp MAE (test, n={n}): gfs {:.2} | gfs+bias {:.2} | gfs-only ridge {:.2} | gfs+local ridge {:.2}",
        score(&g),
        score(&p_bias),
        score(&p_slim),
        score(&p_full)
    );
    println!(
        "  GFS bias in test (observed - GFS): {gfs_bias:+.2} C | tuned lambda (gfs-only/gfs+local): {}",
        lambda_notes.join(", ")
    );
    Ok(())
}