//! Everything you're likely to tweak lives here.

/// SLC first (the place we predict), then stations upwind (west).
/// Add or remove entries freely; the first one is always the target location.
pub const STATIONS: &[(&str, f64, f64)] = &[
    ("Salt Lake City", 40.76, -111.89),
    ("Elko NV", 40.83, -115.76),
    ("Reno NV", 39.53, -119.81),
];

/// Forecast horizons, in days.
pub const HORIZONS: &[usize] = &[1, 2, 3, 5, 7];

// ---- data ----
pub const DATA_START: &str = "2015-01-01";
pub const DATA_END: &str = "2024-12-31";
/// Year of the last day above. Keep in sync with DATA_END.
pub const DATA_END_YEAR: i32 = 2024;
pub const TIMEZONE: &str = "America/Denver";
pub const HOURLY_VARS: &str =
    "temperature_2m,relative_humidity_2m,precipitation,pressure_msl,cloud_cover,wind_speed_10m";

// ---- GFS benchmark and correction ----
/// How far back to fetch past GFS forecasts. Previous Runs data for GFS
/// temperature starts around March 2021; days without a forecast are skipped.
pub const GFS_START: &str = "2021-03-01";
/// Which Open-Meteo model to use. "gfs_seamless" blends the 3 km HRRR model
/// (US only) into the first ~2 days of lead time, so 1-2 day numbers are
/// partly HRRR. "gfs_global" is pure GFS at every lead time, and is the safer
/// choice if you want one consistent model across all of 2021-2024.
pub const GFS_MODEL: &str = "gfs_seamless";

// ---- evaluation protocol ----
/// First year of the held-out test set. Touched once, at the end.
pub const TEST_START_YEAR: i32 = 2023;
/// Expanding-window validation folds, as (train_end_year, val_end_year):
///   fold A: train 2015-2018 -> validate 2019-2020
///   fold B: train 2015-2020 -> validate 2021-2022
pub const FOLD_YEARS: &[(i32, i32)] = &[(2019, 2021), (2021, TEST_START_YEAR)];

// ---- runtime knobs (forest fitting is the slow part) ----
/// Random-search candidates per task per horizon.
pub const N_SEARCH: usize = 10;
/// Trees per forest while searching.
pub const SEARCH_TREES: usize = 60;
/// Trees in the final forests.
pub const FINAL_TREES: usize = 300;