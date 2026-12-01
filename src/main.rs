//! Temperature and cloud-cover forecasting experiments on Open-Meteo data.
//!
//! Module map (dependencies point downwards):
//!   config    constants you might tweak
//!   api       HTTP + cache, raw hourly data
//!   data      hourly -> daily, alignment across stations
//!   models    ridge, seasonal curve, random forests
//!   features  samples and time-based splits (leakage guard lives here)
//!   metrics   MAE, accuracy
//!   tuning    time-ordered CV and random search
//!   eval      one horizon: tune, refit, score, print
//!   correction  learn GFS's mistakes from local data (walk-forward)

mod api;
mod config;
mod correction;
mod data;
mod eval;
mod features;
mod metrics;
mod models;
mod tuning;

use anyhow::Result;
use std::time::Instant;

#[tokio::main]
async fn main() -> Result<()> {
    let t0 = Instant::now();

    let mut raw = Vec::new();
    for &(name, lat, lon) in config::STATIONS.iter() {
        println!("fetching {name}...");
        raw.push(data::build_days(&api::fetch_station(lat, lon).await?));
    }
    let stations = data::align(raw);
    println!("{} usable days per station", stations[0].len());

    let gfs = match api::fetch_gfs(config::HORIZONS).await {
        Ok(raw) => Some(data::gfs_daily_max(&raw)),
        Err(e) => {
            eprintln!("note: GFS benchmark unavailable ({e:#}); continuing without it");
            None
        }
    };

    let mut rng = tuning::Rng::new(0x9E37_79B9_7F4A_7C15);
    for &h in config::HORIZONS.iter() {
        let bench = gfs.as_ref().and_then(|g| g.get(&h));
        eval::evaluate(&stations, h, bench, &mut rng, &t0)?;
    }

    // Learn to correct GFS using local data (temperature only).
    if let Some(gfs) = &gfs {
        println!("\n######## GFS correction ########");
        for &h in config::HORIZONS.iter() {
            if let Some(forecasts) = gfs.get(&h) {
                correction::evaluate_correction(&stations, h, forecasts, &t0)?;
            }
        }
    }
    Ok(())
}