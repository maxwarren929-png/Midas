//! Dense, point-in-time market panel shared by every forge component.
//!
//! Row `t` describes the world at the close of `dates[t]`. The two gross
//! returns attached to row `t` describe what happens *after* a decision made at
//! that close: `overnight` runs from this close to the next open (where the
//! canonical engine executes) and `intraday` from that open to the next close
//! (where it values the portfolio).

use anyhow::{Result, bail};
use chrono::NaiveDate;
use midas_core::{
    AssetId,
    config::DateRange,
    market::{CorporateAction, FeaturePriceSeries, MarketDataset, PointInTimeFeaturePriceSeries},
};
use serde::{Deserialize, Serialize};

/// A bar run this long with open == high == low == close is not a market.
const FABRICATED_RUN: usize = 20;

/// A span of bars that were filled in rather than traded.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FabricatedSpan {
    pub asset: String,
    pub first: NaiveDate,
    pub last: NaiveDate,
    pub bars: usize,
}

#[derive(Clone, Debug)]
pub struct Panel {
    pub assets: Vec<String>,
    pub dates: Vec<NaiveDate>,
    /// Split-adjusted, point-in-time closes; zero before the first real bar.
    pub close: Vec<f64>,
    pub open: Vec<f64>,
    pub volume: Vec<f64>,
    /// Number of genuine bars observed up to and including row `t`.
    pub history: Vec<usize>,
    /// Whether an asset may be held from the close of row `t`.
    pub live: Vec<bool>,
    pub overnight: Vec<f64>,
    pub intraday: Vec<f64>,
    pub fabricated: Vec<FabricatedSpan>,
}

impl Panel {
    /// Build the panel. An asset becomes live after `warmup` genuine bars.
    pub fn new(data: &MarketDataset, warmup: usize) -> Result<Self> {
        let (rows, width) = (data.dates.len(), data.assets.len());
        if rows < 2 || width == 0 {
            bail!("the forge needs at least two dates and one asset");
        }
        let real = genuine_bars(data);
        let fabricated = fabricated_spans(data, &real);
        let prices = PointInTimeFeaturePriceSeries::new(data);
        let cells = rows * width;
        let mut panel = Self {
            assets: data.assets.clone(),
            dates: data.dates.clone(),
            close: vec![0.0; cells],
            open: vec![0.0; cells],
            volume: vec![0.0; cells],
            history: vec![0; cells],
            live: vec![false; cells],
            overnight: vec![1.0; cells],
            intraday: vec![1.0; cells],
            fabricated,
        };
        for t in 0..rows {
            for a in 0..width {
                let cell = t * width + a;
                let carried = if t > 0 {
                    (panel.close[cell - width], panel.history[cell - width])
                } else {
                    (0.0, 0)
                };
                let bar = data.bar(data.dates[t], AssetId(a as u64));
                match bar.filter(|_| real[cell]) {
                    Some(bar) => {
                        let close = prices
                            .price(AssetId(a as u64), data.dates[t])?
                            .unwrap_or(bar.close);
                        panel.close[cell] = close;
                        panel.open[cell] = bar.open * close / bar.close;
                        panel.volume[cell] = bar.volume;
                        panel.history[cell] = carried.1 + 1;
                        panel.live[cell] = bar.tradable && panel.history[cell] >= warmup;
                    }
                    None => {
                        panel.close[cell] = carried.0;
                        panel.open[cell] = carried.0;
                        panel.history[cell] = carried.1;
                    }
                }
            }
        }
        for t in 0..rows - 1 {
            for a in 0..width {
                let (now, next) = (t * width + a, (t + 1) * width + a);
                if panel.close[now] <= 0.0 || panel.open[next] <= 0.0 {
                    continue;
                }
                let mut overnight = panel.open[next] / panel.close[now];
                for action in data.corporate_actions_on(data.dates[t + 1]) {
                    if let CorporateAction::CashDividend {
                        asset_id,
                        amount_per_share,
                        ..
                    } = action
                        && asset_id.0 as usize == a
                        && let Some(bar) = data.bar(data.dates[t], AssetId(a as u64))
                    {
                        overnight += amount_per_share / bar.close;
                    }
                }
                panel.overnight[now] = overnight;
                panel.intraday[now] = panel.close[next] / panel.open[next];
            }
        }
        Ok(panel)
    }

    pub fn width(&self) -> usize {
        self.assets.len()
    }

    pub fn rows(&self) -> usize {
        self.dates.len()
    }

    /// Row indices covering `range`, end exclusive.
    pub fn span(&self, range: &DateRange) -> std::ops::Range<usize> {
        self.dates.partition_point(|date| *date < range.start)
            ..self.dates.partition_point(|date| *date <= range.end)
    }

    pub fn row_at(&self, date: NaiveDate) -> usize {
        self.dates.partition_point(|candidate| *candidate < date)
    }

    /// Log growth of a daily-rebalanced equal-weight basket of the assets
    /// flagged in `held`, before costs. This is the basket every claim of
    /// skill has to beat.
    pub fn basket_log_growth(&self, t: usize, held: &[bool]) -> f64 {
        let width = self.width();
        let (mut total, mut count) = (0.0, 0.0);
        for (a, held) in held.iter().enumerate() {
            if *held {
                total += self.overnight[t * width + a] * self.intraday[t * width + a];
                count += 1.0;
            }
        }
        if count > 0.0 {
            (total / count).ln()
        } else {
            0.0
        }
    }

    pub fn live_row(&self, t: usize) -> &[bool] {
        &self.live[t * self.width()..(t + 1) * self.width()]
    }
}

/// True where a bar exists and is not part of a long run of flat bars.
fn genuine_bars(data: &MarketDataset) -> Vec<bool> {
    let (rows, width) = (data.dates.len(), data.assets.len());
    let mut real = vec![false; rows * width];
    for a in 0..width {
        let mut flat = Vec::new();
        for t in 0..rows {
            let Some(bar) = data.bar(data.dates[t], AssetId(a as u64)) else {
                continue;
            };
            real[t * width + a] = true;
            if bar.high == bar.low {
                flat.push(t);
                continue;
            }
            reject_run(&mut real, &mut flat, width, a);
        }
        reject_run(&mut real, &mut flat, width, a);
    }
    real
}

fn reject_run(real: &mut [bool], flat: &mut Vec<usize>, width: usize, a: usize) {
    if flat.len() >= FABRICATED_RUN {
        for t in flat.iter() {
            real[t * width + a] = false;
        }
    }
    flat.clear();
}

fn fabricated_spans(data: &MarketDataset, real: &[bool]) -> Vec<FabricatedSpan> {
    let width = data.assets.len();
    let mut spans = Vec::new();
    for (a, asset) in data.assets.iter().enumerate() {
        let mut open: Option<FabricatedSpan> = None;
        for (t, date) in data.dates.iter().enumerate() {
            if data.bar(*date, AssetId(a as u64)).is_none() {
                continue;
            }
            if real[t * width + a] {
                spans.extend(open.take());
            } else {
                let span = open.get_or_insert(FabricatedSpan {
                    asset: asset.clone(),
                    first: *date,
                    last: *date,
                    bars: 0,
                });
                span.last = *date;
                span.bars += 1;
            }
        }
        spans.extend(open);
    }
    spans
}
