//! HTTP access to Open-Meteo, with an on-disk cache so re-runs don't refetch.
//! This module returns raw hourly data; turning it into daily values is
//! `data.rs`'s job.

use crate::config::{DATA_END, DATA_START, GFS_MODEL, GFS_START, HOURLY_VARS, STATIONS, TIMEZONE};
use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;

/// GET with an on-disk cache (the `cache/` folder). Delete it to force a refetch.
async fn cached_get(url: &str, params: &[(&str, &str)]) -> Result<String> {
    let mut hasher = DefaultHasher::new();
    url.hash(&mut hasher);
    for (k, v) in params {
        k.hash(&mut hasher);
        v.hash(&mut hasher);
    }
    let path = format!("cache/{:016x}.json", hasher.finish());
    if Path::new(&path).exists() {
        return std::fs::read_to_string(&path).context("reading cache file");
    }

    let resp = reqwest::Client::new().get(url).query(params).send().await?;
    let status = resp.status();
    let body = resp.text().await?;
    if !status.is_success() {
        bail!("HTTP {status} from {url}: {body}");
    }
    std::fs::create_dir_all("cache")?;
    std::fs::write(&path, &body)?;
    Ok(body)
}

// ------------------------------------------------------- ERA5 archive ----

#[derive(Deserialize)]
struct ArchiveResponse {
    hourly: Hourly,
}

#[derive(Deserialize)]
pub struct Hourly {
    pub time: Vec<String>,
    pub temperature_2m: Vec<Option<f64>>,
    pub relative_humidity_2m: Vec<Option<f64>>,
    pub precipitation: Vec<Option<f64>>,
    pub pressure_msl: Vec<Option<f64>>,
    pub cloud_cover: Vec<Option<f64>>,
    pub wind_speed_10m: Vec<Option<f64>>,
}

pub async fn fetch_station(lat: f64, lon: f64) -> Result<Hourly> {
    let (lat, lon) = (lat.to_string(), lon.to_string());
    let body = cached_get(
        "https://archive-api.open-meteo.com/v1/archive",
        &[
            ("latitude", lat.as_str()),
            ("longitude", lon.as_str()),
            ("start_date", DATA_START),
            ("end_date", DATA_END),
            ("hourly", HOURLY_VARS),
            ("timezone", TIMEZONE),
        ],
    )
    .await?;
    let r: ArchiveResponse = serde_json::from_str(&body).context("parsing archive response")?;
    Ok(r.hourly)
}

// --------------------------------------------- GFS benchmark (prev. runs) ----

pub struct GfsRaw {
    pub times: Vec<String>,
    /// (horizon in days, hourly forecast values valid at `times`)
    pub columns: Vec<(usize, Vec<Option<f64>>)>,
}

/// What GFS predicted `h` days ahead for the target location's temperature,
/// from Open-Meteo's Previous Runs API (model chosen by `GFS_MODEL`). Only GFS
/// 2 m temperature goes back to 2021, which is why the benchmark and the
/// correction model cover temperature only.
pub async fn fetch_gfs(horizons: &[usize]) -> Result<GfsRaw> {
    let vars: Vec<String> = horizons
        .iter()
        .map(|h| format!("temperature_2m_previous_day{h}"))
        .collect();
    let hourly_param = vars.join(",");
    let (lat, lon) = (STATIONS[0].1.to_string(), STATIONS[0].2.to_string());

    let body = cached_get(
        "https://previous-runs-api.open-meteo.com/v1/forecast",
        &[
            ("latitude", lat.as_str()),
            ("longitude", lon.as_str()),
            ("start_date", GFS_START),
            ("end_date", DATA_END),
            ("hourly", hourly_param.as_str()),
            ("models", GFS_MODEL),
            ("timezone", TIMEZONE),
        ],
    )
    .await?;

    // Parsed loosely: column names may carry a model suffix.
    let v: serde_json::Value = serde_json::from_str(&body)?;
    let obj = v
        .get("hourly")
        .and_then(|x| x.as_object())
        .context("no hourly block in response")?;
    let times: Vec<String> = obj
        .get("time")
        .and_then(|t| t.as_array())
        .context("no time column")?
        .iter()
        .filter_map(|t| t.as_str().map(String::from))
        .collect();

    let mut columns = Vec::new();
    for (h, name) in horizons.iter().zip(&vars) {
        let key = obj
            .keys()
            .find(|k| k.starts_with(name.as_str()))
            .with_context(|| format!("missing column {name}"))?;
        let vals: Vec<Option<f64>> = obj
            .get(key)
            .and_then(|c| c.as_array())
            .context("column is not an array")?
            .iter()
            .map(|x| x.as_f64())
            .collect();
        columns.push((*h, vals));
    }
    Ok(GfsRaw { times, columns })
}