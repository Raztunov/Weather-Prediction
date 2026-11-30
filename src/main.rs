mod api;
mod config;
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
    Ok(())
}