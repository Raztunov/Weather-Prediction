// Cargo.toml dependencies:
// anyhow = "1"
// chrono = "0.4"
// nalgebra = "0.33"
// reqwest = { version = "0.12", features = ["json"] }
// serde = { version = "1", features = ["derive"] }
// serde_json = "1"
// smartcore = "0.7"
// tokio = { version = "1", features = ["full"] }
//
// Run with: cargo run --release
//
// Protocol
//   * Hyperparameters are chosen with two expanding-window folds:
//       fold A: train 2015-2018 -> validate 2019-2020
//       fold B: train 2015-2020 -> validate 2021-2022
//   * The 2023-2024 test set is touched exactly once, at the end, by models
//     refit on everything before 2023. Don't re-tune after looking at it.
//   * The seasonal curve is re-fit inside every split using only the
//     training period, so nothing leaks from validation/test.

use anyhow::{bail, Context, Result};
use chrono::{Datelike, NaiveDate};
use nalgebra::{DMatrix, DVector};
use serde::Deserialize;
use smartcore::ensemble::random_forest_classifier::{
    RandomForestClassifier, RandomForestClassifierParameters,
};
use smartcore::ensemble::random_forest_regressor::{
    RandomForestRegressor, RandomForestRegressorParameters,
};
use smartcore::linalg::basic::matrix::DenseMatrix;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::f64::consts::TAU;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;
use std::time::Instant;

// ------------------------------------------------------------- settings ----

/// SLC first (the place we predict), then two stations upwind (west).
const STATIONS: [(&str, f64, f64); 3] = [
    ("Salt Lake City", 40.76, -111.89),
    ("Elko NV", 40.83, -115.76),
    ("Reno NV", 39.53, -119.81),
];
const HORIZONS: [usize; 5] = [1, 2, 3, 5, 7];
const FOLD_YEARS: [(i32, i32); 2] = [(2019, 2021), (2021, 2023)]; // (train_end, val_end)

// Runtime knobs. Forest fitting is the slow part: lower these first if it
// takes too long.
const N_SEARCH: usize = 10; // random-search candidates per task per horizon
const SEARCH_TREES: usize = 60; // trees per forest while searching
const FINAL_TREES: usize = 300; // trees in the final forests

const HOURLY_VARS: &str =
    "temperature_2m,relative_humidity_2m,precipitation,pressure_msl,cloud_cover,wind_speed_10m";

fn ymd(y: i32, m: u32, d: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(y, m, d).unwrap()
}

// ----------------------------------------------------------------- data ----

/// GET with an on-disk cache so re-runs don't hammer the API.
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

#[derive(Deserialize)]
struct ArchiveResponse {
    hourly: Hourly,
}

#[derive(Deserialize)]
struct Hourly {
    time: Vec<String>,
    temperature_2m: Vec<Option<f64>>,
    relative_humidity_2m: Vec<Option<f64>>,
    precipitation: Vec<Option<f64>>,
    pressure_msl: Vec<Option<f64>>,
    cloud_cover: Vec<Option<f64>>,
    wind_speed_10m: Vec<Option<f64>>,
}

async fn fetch_station(lat: f64, lon: f64) -> Result<Hourly> {
    let (lat, lon) = (lat.to_string(), lon.to_string());
    let body = cached_get(
        "https://archive-api.open-meteo.com/v1/archive",
        &[
            ("latitude", lat.as_str()),
            ("longitude", lon.as_str()),
            ("start_date", "2015-01-01"),
            ("end_date", "2024-12-31"),
            ("hourly", HOURLY_VARS),
            ("timezone", "America/Denver"),
        ],
    )
    .await?;
    let r: ArchiveResponse = serde_json::from_str(&body).context("parsing archive response")?;
    Ok(r.hourly)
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

struct Day {
    date: NaiveDate,
    tmax: f64,
    tmin: f64,
    pressure: f64,
    humidity: f64,
    wind: f64,
    cloud: f64, // mean cloud cover, %
    precip: f64,
}

fn build_days(h: &Hourly) -> Vec<Day> {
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
fn align(stations: Vec<Vec<Day>>) -> Vec<Vec<Day>> {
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

/// Benchmark: what GFS predicted `h` days ahead for SLC's daily max temperature.
/// Uses Open-Meteo's Previous Runs API. Only GFS 2 m temperature goes back to
/// 2021, which is why the benchmark covers temperature only.
async fn fetch_gfs(horizons: &[usize]) -> Result<HashMap<usize, BTreeMap<NaiveDate, f64>>> {
    let vars: Vec<String> = horizons
        .iter()
        .map(|h| format!("temperature_2m_previous_day{h}"))
        .collect();
    let hourly_param = vars.join(",");
    let body = cached_get(
        "https://previous-runs-api.open-meteo.com/v1/forecast",
        &[
            ("latitude", "40.76"),
            ("longitude", "-111.89"),
            ("start_date", "2023-01-01"),
            ("end_date", "2024-12-31"),
            ("hourly", hourly_param.as_str()),
            ("models", "gfs_seamless"),
            ("timezone", "America/Denver"),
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

    let mut out = HashMap::new();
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
        out.insert(*h, aggregate(&times, &vals, Agg::Max));
    }
    Ok(out)
}

// ---------------------------------------------------------- linear models ----

/// Ridge regression on standardised features.
struct Ridge {
    mean: Vec<f64>,
    std: Vec<f64>,
    w: DVector<f64>,
}

impl Ridge {
    fn fit(x: &[Vec<f64>], y: &[f64], lambda: f64) -> Result<Self> {
        let n = x.len();
        let p = x[0].len();
        let mean: Vec<f64> = (0..p)
            .map(|c| x.iter().map(|r| r[c]).sum::<f64>() / n as f64)
            .collect();
        let std: Vec<f64> = (0..p)
            .map(|c| {
                let var = x.iter().map(|r| (r[c] - mean[c]).powi(2)).sum::<f64>() / n as f64;
                var.sqrt().max(1e-9)
            })
            .collect();

        // Column 0 is the intercept; the rest are standardised features.
        let a = DMatrix::from_fn(n, p + 1, |r, c| {
            if c == 0 {
                1.0
            } else {
                (x[r][c - 1] - mean[c - 1]) / std[c - 1]
            }
        });
        let yv = DVector::from_column_slice(y);
        let at = a.transpose();
        let mut gram = &at * &a;
        for k in 1..=p {
            gram[(k, k)] += lambda; // don't penalise the intercept
        }
        let w = gram
            .lu()
            .solve(&(&at * &yv))
            .context("singular matrix in ridge fit")?;
        Ok(Self { mean, std, w })
    }

    fn predict(&self, row: &[f64]) -> f64 {
        self.w[0]
            + row
                .iter()
                .enumerate()
                .map(|(c, v)| self.w[c + 1] * (v - self.mean[c]) / self.std[c])
                .sum::<f64>()
    }
}

/// Smooth yearly cycle of daily max temperature (two harmonics).
struct Seasonal(Ridge);

fn harmonics(doy: u32) -> Vec<f64> {
    let a = TAU * doy as f64 / 365.25;
    vec![a.sin(), a.cos(), (2.0 * a).sin(), (2.0 * a).cos()]
}

impl Seasonal {
    fn fit(days: &[Day], before: NaiveDate) -> Result<Self> {
        let (x, y): (Vec<Vec<f64>>, Vec<f64>) = days
            .iter()
            .filter(|d| d.date < before)
            .map(|d| (harmonics(d.date.ordinal()), d.tmax))
            .unzip();
        Ok(Self(Ridge::fit(&x, &y, 1e-6)?))
    }

    fn at(&self, date: NaiveDate) -> f64 {
        self.0.predict(&harmonics(date.ordinal()))
    }
}

// ---------------------------------------------------------------- samples ----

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

struct Sample {
    date: NaiveDate, // the day being predicted
    month: usize,    // 0..=11, of the day being predicted
    x: Vec<f64>,
    clim: f64,   // seasonal expectation for the target day
    y_temp: f64, // raw target; models predict (y_temp - clim)
    y_cloud: u32,
    base_temp: f64, // persistence baselines
    base_cloud: u32,
}

type Split = (Vec<Sample>, Vec<Sample>);

/// Use everything known on day `d` to predict day `d + h`.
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
    // Upwind stations, expressed relative to SLC so offsets cancel out.
    for up in &stations[1..] {
        let u = &up[d];
        x.extend_from_slice(&[
            u.pressure - today.pressure, // west-east pressure gradient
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
fn make_split(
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

fn xs(s: &[Sample]) -> Vec<Vec<f64>> {
    s.iter().map(|r| r.x.clone()).collect()
}
fn y_anom(s: &[Sample]) -> Vec<f64> {
    s.iter().map(|r| r.y_temp - r.clim).collect()
}
fn y_cloud(s: &[Sample]) -> Vec<u32> {
    s.iter().map(|r| r.y_cloud).collect()
}

// ----------------------------------------------------------------- forests ----

#[derive(Clone, Copy, Debug)]
struct ForestParams {
    n_trees: usize,
    max_depth: u16,
    min_leaf: usize,
    m: usize, // features tried per split
}

fn forest_reg(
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

fn forest_cls(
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

// Tiny xorshift RNG, so there's no extra dependency.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[(self.next_u64() % xs.len() as u64) as usize]
    }
}

fn random_params(rng: &mut Rng, n_feat: usize) -> ForestParams {
    ForestParams {
        n_trees: SEARCH_TREES,
        max_depth: rng.pick(&[3, 5, 8, 12]),
        min_leaf: rng.pick(&[1, 3, 5, 10, 20, 40]),
        m: rng.pick(&[3, 5, 8, 12]).min(n_feat),
    }
}

fn random_search<F>(rng: &mut Rng, n_feat: usize, mut loss: F) -> Result<(ForestParams, f64)>
where
    F: FnMut(&ForestParams) -> Result<f64>,
{
    let mut best: Option<(ForestParams, f64)> = None;
    for _ in 0..N_SEARCH {
        let cand = random_params(rng, n_feat);
        let l = loss(&cand)?;
        if best.map_or(true, |(_, b)| l < b) {
            best = Some((cand, l));
        }
    }
    best.context("random search produced no candidates")
}

// ---------------------------------------------------------------- metrics ----

fn mae(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    let (sum, n) = pairs.fold((0.0, 0usize), |(s, n), (p, a)| (s + (p - a).abs(), n + 1));
    sum / n as f64
}

fn accuracy(pairs: impl Iterator<Item = (u32, u32)>) -> f64 {
    let (hits, n) = pairs.fold((0usize, 0usize), |(h, n), (p, a)| (h + (p == a) as usize, n + 1));
    100.0 * hits as f64 / n as f64
}

// Cross-validation losses (averaged over the expanding-window folds).

fn cv_ridge(folds: &[Split], lambda: f64) -> Result<f64> {
    let mut total = 0.0;
    for (train, val) in folds {
        let r = Ridge::fit(&xs(train), &y_anom(train), lambda)?;
        total += mae(val.iter().map(|s| (r.predict(&s.x), s.y_temp - s.clim)));
    }
    Ok(total / folds.len() as f64)
}

fn cv_forest_reg(folds: &[Split], p: &ForestParams) -> Result<f64> {
    let mut total = 0.0;
    for (train, val) in folds {
        let pred = forest_reg(&xs(train), &y_anom(train), &xs(val), p)?;
        total += mae(pred.iter().zip(val).map(|(a, s)| (*a, s.y_temp - s.clim)));
    }
    Ok(total / folds.len() as f64)
}

/// Returns the error rate in %, so lower is better like the MAE above.
fn cv_forest_cls(folds: &[Split], p: &ForestParams) -> Result<f64> {
    let mut total = 0.0;
    for (train, val) in folds {
        let pred = forest_cls(&xs(train), &y_cloud(train), &xs(val), p)?;
        total += 100.0 - accuracy(pred.iter().zip(val).map(|(a, s)| (*a, s.y_cloud)));
    }
    Ok(total / folds.len() as f64)
}

// ------------------------------------------------------------- evaluation ----

fn evaluate(
    stations: &[Vec<Day>],
    h: usize,
    bench: Option<&BTreeMap<NaiveDate, f64>>,
    rng: &mut Rng,
    t0: &Instant,
) -> Result<()> {
    println!("\n=== horizon {h}d (elapsed {:.0}s) ===", t0.elapsed().as_secs_f64());

    // ---- tuning on the validation folds (2019-2022) ----
    let folds: Vec<Split> = FOLD_YEARS
        .iter()
        .map(|&(a, b)| make_split(stations, h, ymd(a, 1, 1), ymd(b, 1, 1)))
        .collect::<Result<_>>()?;
    let n_feat = folds[0].0[0].x.len();

    let mut best_ridge = (1.0, f64::MAX);
    for &lambda in &[0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0] {
        let loss = cv_ridge(&folds, lambda)?;
        if loss < best_ridge.1 {
            best_ridge = (lambda, loss);
        }
    }
    println!("  tuning temperature forest...");
    let (p_reg, cv_reg) = random_search(rng, n_feat, |p| cv_forest_reg(&folds, p))?;
    println!("  tuning cloud forest...");
    let (p_cls, cv_cls) = random_search(rng, n_feat, |p| cv_forest_cls(&folds, p))?;

    // ---- final fit on everything before 2023, score on 2023-2024 ----
    let (train, test) = make_split(stations, h, ymd(2023, 1, 1), ymd(2100, 1, 1))?;
    let (xtr, xte) = (xs(&train), xs(&test));
    let ytr = y_anom(&train);
    let final_reg = ForestParams { n_trees: FINAL_TREES, ..p_reg };
    let final_cls = ForestParams { n_trees: FINAL_TREES, ..p_cls };

    // Temperature
    let persist = mae(test.iter().map(|s| (s.base_temp, s.y_temp)));
    let seasonal = mae(test.iter().map(|s| (s.clim, s.y_temp)));

    let ridge = Ridge::fit(&xtr, &ytr, best_ridge.0)?;
    let ridge_mae = mae(test.iter().map(|s| (ridge.predict(&s.x) + s.clim, s.y_temp)));

    let pred = forest_reg(&xtr, &ytr, &xte, &final_reg)?;
    let forest_mae = mae(pred.iter().zip(&test).map(|(p, s)| (p + s.clim, s.y_temp)));

    let gfs_txt = match bench {
        Some(map) => {
            let pairs: Vec<(f64, f64)> = test
                .iter()
                .filter_map(|s| map.get(&s.date).map(|g| (*g, s.y_temp)))
                .collect();
            if pairs.is_empty() {
                "n/a".to_string()
            } else {
                let n = pairs.len();
                format!("{:.2} (n={n})", mae(pairs.into_iter()))
            }
        }
        None => "n/a".to_string(),
    };

    // Cloud category
    let mut by_month = [[0usize; 3]; 12];
    for s in &train {
        by_month[s.month][s.y_cloud as usize] += 1;
    }
    let month_pred = |m: usize| (0..3).max_by_key(|&c| by_month[m][c]).unwrap() as u32;
    let month_acc = accuracy(test.iter().map(|s| (month_pred(s.month), s.y_cloud)));
    let persist_acc = accuracy(test.iter().map(|s| (s.base_cloud, s.y_cloud)));

    let pred_c = forest_cls(&xtr, &y_cloud(&train), &xte, &final_cls)?;
    let forest_acc = accuracy(pred_c.iter().zip(&test).map(|(p, s)| (*p, s.y_cloud)));

    println!(
        "  temp MAE  gfs {gfs_txt} | persist {persist:.2} | seasonal {seasonal:.2} | ridge {ridge_mae:.2} | forest {forest_mae:.2}"
    );
    println!(
        "  cloud acc month-majority {month_acc:.1}% | persist {persist_acc:.1}% | forest {forest_acc:.1}%"
    );
    println!(
        "  tuned: ridge lambda={} (cv MAE {:.2}) | temp forest {:?} (cv MAE {:.2}) | cloud forest {:?} (cv err {:.1}%)",
        best_ridge.0, best_ridge.1, p_reg, cv_reg, p_cls, cv_cls
    );
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let t0 = Instant::now();

    let mut raw = Vec::new();
    for &(name, lat, lon) in STATIONS.iter() {
        println!("fetching {name}...");
        raw.push(build_days(&fetch_station(lat, lon).await?));
    }
    let stations = align(raw);
    println!("{} usable days per station", stations[0].len());

    let gfs = match fetch_gfs(&HORIZONS).await {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("note: GFS benchmark unavailable ({e:#}); continuing without it");
            None
        }
    };

    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for &h in HORIZONS.iter() {
        let bench = gfs.as_ref().and_then(|g| g.get(&h));
        evaluate(&stations, h, bench, &mut rng, &t0)?;
    }
    Ok(())
}