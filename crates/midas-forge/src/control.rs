//! Laboratory markets with a known answer.
//!
//! A learner that cannot find a planted edge is broken, and an evaluator that
//! finds an edge in noise is worse than broken. Both markets share the same
//! volatility and correlation; only predictability differs.

use crate::evolve::stream;
use anyhow::Result;
use chrono::{Datelike, Days, NaiveDate, Weekday};
use midas_core::{
    AssetId,
    market::{MarketBar, MarketDataset},
};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};

/// Assets drift apart for months at a time: past relative strength predicts.
pub fn trending(assets: usize, days: usize, seed: u64) -> Result<MarketDataset> {
    market(assets, days, seed, 0.0016)
}

/// Every asset has the same constant drift: nothing predicts anything.
pub fn noise(assets: usize, days: usize, seed: u64) -> Result<MarketDataset> {
    market(assets, days, seed, 0.0)
}

fn market(assets: usize, days: usize, seed: u64, edge: f64) -> Result<MarketDataset> {
    let mut rng = stream(seed, 3_000_000, 0);
    let mut date = NaiveDate::from_ymd_opt(2010, 1, 4).expect("valid date");
    let mut price = vec![100.0_f64; assets];
    let mut drift = vec![0.0_f64; assets];
    let scale = (0..assets)
        .map(|a| 0.008 * 2.5_f64.powf(a as f64 / assets.max(2) as f64))
        .collect::<Vec<_>>();
    let mut bars = Vec::with_capacity(assets * days);
    for _ in 0..days {
        let market = 0.0003 + 0.006 * normal(&mut rng);
        for a in 0..assets {
            // A slowly mean-reverting latent drift with unit variance.
            drift[a] = 0.985 * drift[a] + (1.0 - 0.985_f64.powi(2)).sqrt() * normal(&mut rng);
            let own = scale[a] / 0.012 * edge * drift[a];
            let gap = 0.3 * market + 0.3 * own + 0.4 * scale[a] * normal(&mut rng);
            let session = 0.7 * market + 0.7 * own + 0.9 * scale[a] * normal(&mut rng);
            let open = price[a] * gap.exp();
            let close = open * session.exp();
            let reach = 1.0 + 0.3 * scale[a] * normal(&mut rng).abs() + 1e-5;
            bars.push(MarketBar {
                date,
                asset_id: AssetId(a as u64),
                open,
                high: open.max(close) * reach,
                low: open.min(close) / reach,
                close,
                adjusted_close: close,
                volume: 1e6 * (0.2 * normal(&mut rng)).exp(),
                tradable: true,
            });
            price[a] = close;
        }
        date = date + Days::new(1);
        while matches!(date.weekday(), Weekday::Sat | Weekday::Sun) {
            date = date + Days::new(1);
        }
    }
    let names = (0..assets).map(|a| format!("LAB{a:02}")).collect();
    Ok(MarketDataset::new(names, bars)?)
}

fn normal(rng: &mut ChaCha8Rng) -> f64 {
    StandardNormal.sample(rng)
}
