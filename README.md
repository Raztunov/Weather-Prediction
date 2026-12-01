# Weather forecasting experiments (Rust + Open-Meteo)

A small research project that forecasts **daily maximum temperature** and a **cloud-cover category** (clear / partly cloudy / overcast) for Salt Lake City, 1 to 7 days ahead. It compares simple baselines with ridge regression and random forests, benchmarks them against the GFS weather model, and tests whether GFS can be improved with local data.

Everything is downloaded from public APIs at run time. There are no API keys, databases or other languages involved. The only dependencies are Rust and the crates listed in `Cargo.toml`.

## What it does

1. Downloads about 10 years of hourly reanalysis (ERA5) data for Salt Lake City and two stations upwind of it (Elko NV and Reno NV), and turns it into daily features.
2. For each horizon (1, 2, 3, 5 and 7 days) it trains and scores:
   - **Baselines:** persistence ("tomorrow = today") and a seasonal curve.
   - **Ridge regression** and **random forests**, with hyperparameters tuned on time-ordered validation folds.
3. Scores everything on a held-out test period (2023-2024) that is only used once, at the end.
4. Compares against past **GFS** forecasts and trains a **correction model** that learns GFS's local mistakes (temperature only).

## Requirements

- [Rust](https://rustup.rs) 1.76 or newer (stable)
- An internet connection (first run only; responses are cached afterwards)

## Setup and run

```bash
cargo build --release     # downloads and compiles the crates in Cargo.toml
cargo run --release       # runs the full experiment
cargo test                # optional: runs the unit tests
```

Use `--release`. The random forests are much slower in debug builds.

The first run fetches data from the APIs and saves the raw responses in a `cache/` folder, so later runs start immediately. Delete `cache/` to force a fresh download. If you use git, add `cache/` and `target/` to `.gitignore`.

## Reading the output

For each horizon you get a block like this (example numbers):

```
=== horizon 1d ===
  temp MAE  gfs 1.55 (n=709) | persist 2.64 | seasonal 3.83 | ridge 1.96 | forest 1.92
  cloud acc month-majority 48.7% | persist 56.0% | forest 61.7%
```

- **MAE** is the mean absolute error in °C on the test days (lower is better).
- **persist** is yesterday's value, **seasonal** is the typical value for the date, **gfs** is the GFS forecast.
- **cloud acc** is accuracy on the three-way cloud category (higher is better). **month-majority** guesses the most common category for the month, which is the baseline to beat.
- A `tuned:` line shows the hyperparameters that were chosen and their validation scores.

After the main table, a **GFS correction** section compares the raw GFS forecast with corrected versions of it.

## Configuration

Everything you might want to change is in `src/config.rs`: the stations, forecast horizons, date ranges, test period, GFS model, and how much time to spend tuning (`N_SEARCH`, `SEARCH_TREES`, `FINAL_TREES`).

## Project layout

```
src/
  main.rs         entry point: fetch, build, evaluate, print
  config.rs       settings
  api.rs          HTTP requests and the on-disk cache
  data.rs         hourly data -> daily records
  features.rs     feature building and time-based splits
  models/         ridge, seasonal curve, random forests
  tuning.rs       time-ordered cross-validation and random search
  eval.rs         per-horizon training, scoring and printing
  correction.rs   GFS correction model
  metrics.rs      MAE and accuracy
```

## Data sources

- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5 reanalysis): inputs and "truth".
- [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api): what GFS forecast 1 to 7 days ahead. GFS temperature history starts around March 2021.

Open-Meteo is free for non-commercial use; see their terms for attribution and usage limits.

## Limitations

- One location and one climate; results may not carry over elsewhere.
- Inputs and targets are reanalysis output, not station measurements.
- With about 700 test days, small differences between models are within the noise.
- The GFS benchmark covers temperature only, and the GFS model choice matters (see `GFS_MODEL` in `src/config.rs`).
