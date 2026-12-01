//! For one forecast horizon: tune on the validation folds, refit on everything
//! before the test period, score on the test period, and print the results.

use crate::config::{FINAL_TREES, FOLD_YEARS, TEST_START_YEAR};
use crate::data::{ymd, Day};
use crate::features::{make_split, xs, y_anom, y_cloud, Split};
use crate::metrics::{accuracy, mae};
use crate::models::forest::{forest_cls, forest_reg, ForestParams};
use crate::models::ridge::Ridge;
use crate::tuning::{tune_forest_cls, tune_forest_reg, tune_ridge, Rng};
use anyhow::Result;
use chrono::NaiveDate;
use std::collections::BTreeMap;
use std::time::Instant;

pub fn evaluate(
    stations: &[Vec<Day>],
    h: usize,
    bench: Option<&BTreeMap<NaiveDate, f64>>,
    rng: &mut Rng,
    t0: &Instant,
) -> Result<()> {
    println!("\n=== horizon {h}d (elapsed {:.0}s) ===", t0.elapsed().as_secs_f64());

    // ---- tuning on the validation folds ----
    let folds: Vec<Split> = FOLD_YEARS
        .iter()
        .map(|&(a, b)| make_split(stations, h, ymd(a, 1, 1), ymd(b, 1, 1)))
        .collect::<Result<_>>()?;
    let n_feat = folds[0].0[0].x.len();

    let (lambda, cv_ridge_mae) = tune_ridge(&folds)?;
    println!("  tuning temperature forest...");
    let (p_reg, cv_reg) = tune_forest_reg(rng, &folds, n_feat)?;
    println!("  tuning cloud forest...");
    let (p_cls, cv_cls) = tune_forest_cls(rng, &folds, n_feat)?;

    // ---- final fit on everything before the test period, score on the test period ----
    let (train, test) = make_split(stations, h, ymd(TEST_START_YEAR, 1, 1), ymd(2100, 1, 1))?;
    let (xtr, xte) = (xs(&train), xs(&test));
    let ytr = y_anom(&train);
    let final_reg = ForestParams { n_trees: FINAL_TREES, ..p_reg };
    let final_cls = ForestParams { n_trees: FINAL_TREES, ..p_cls };

    // Temperature
    let persist = mae(test.iter().map(|s| (s.base_temp, s.y_temp)));
    let seasonal = mae(test.iter().map(|s| (s.clim, s.y_temp)));

    let ridge = Ridge::fit(&xtr, &ytr, lambda)?;
    let ridge_pred = ridge.predict(&xte)?;
    let ridge_mae = mae(ridge_pred.iter().zip(&test).map(|(p, s)| (p + s.clim, s.y_temp)));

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
        lambda, cv_ridge_mae, p_reg, cv_reg, p_cls, cv_cls
    );
    Ok(())
}