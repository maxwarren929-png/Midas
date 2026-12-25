//! Past-only, volatility-scaled senses.
//!
//! Every column is dimensionless and roughly unit scale for every asset, so one
//! brain can look at a bond fund and a 3x semiconductor fund with the same eyes.

use crate::panel::Panel;

const WINDOWS: [usize; 6] = [5, 10, 21, 63, 126, 252];
const YEAR: f64 = 252.0;

pub const NAMES: [&str; 24] = [
    "momentum_5",
    "momentum_10",
    "momentum_21",
    "momentum_63",
    "momentum_126",
    "momentum_252",
    "momentum_252_skip_21",
    "price_to_sma_50",
    "price_to_sma_200",
    "drawdown_252",
    "volatility_trend",
    "volatility_level",
    "volume_surprise",
    "intraday_drift_21",
    "rank_momentum_21",
    "rank_momentum_126",
    "rank_volatility",
    "basket_correlation_63",
    "basket_momentum_21",
    "basket_momentum_126",
    "basket_volatility_trend",
    "breadth_63",
    "dispersion_21",
    "crowding_63",
];
pub const COUNT: usize = NAMES.len();

/// `rows x assets x COUNT` feature tensor. Cells that are not live are zero.
#[derive(Clone, Debug)]
pub struct Features {
    pub values: Vec<f32>,
    pub width: usize,
}

impl Features {
    pub fn new(panel: &Panel) -> Self {
        let (rows, width) = (panel.rows(), panel.width());
        let mut values = vec![0.0_f32; rows * width * COUNT];
        // Daily log returns; None where the asset has no genuine pair of bars.
        let returns = daily_returns(panel);
        let basket = (0..rows)
            .map(|t| {
                mean((0..width).filter_map(|a| {
                    panel.live[t * width + a]
                        .then(|| returns[t * width + a])
                        .flatten()
                }))
            })
            .collect::<Vec<_>>();
        for t in 0..rows {
            let live = (0..width)
                .filter(|a| panel.live[t * width + a])
                .collect::<Vec<_>>();
            if live.is_empty() {
                continue;
            }
            let mut table = live
                .iter()
                .map(|a| asset_senses(panel, &returns, &basket, t, *a))
                .collect::<Vec<_>>();
            for (source, target) in [(2, 14), (4, 15), (11, 16)] {
                let ranks = ranks(&table.iter().map(|row| row[source]).collect::<Vec<_>>());
                for (row, rank) in table.iter_mut().zip(ranks) {
                    row[target] = rank;
                }
            }
            let shared = basket_senses(&returns, &basket, &table, &live, t, width);
            for (a, mut row) in live.iter().zip(table) {
                row[18..].copy_from_slice(&shared);
                let start = (t * width + a) * COUNT;
                for (slot, value) in values[start..start + COUNT].iter_mut().zip(row) {
                    *slot = if value.is_finite() {
                        value.clamp(-3.0, 3.0) as f32
                    } else {
                        0.0
                    };
                }
            }
        }
        Self { values, width }
    }

    pub fn rows(&self, range: std::ops::Range<usize>) -> &[f32] {
        &self.values[range.start * self.width * COUNT..range.end * self.width * COUNT]
    }
}

fn daily_returns(panel: &Panel) -> Vec<Option<f64>> {
    let width = panel.width();
    (0..panel.rows() * width)
        .map(|cell| {
            if cell < width || panel.history[cell] < 2 {
                return None;
            }
            (panel.history[cell] > panel.history[cell - width])
                .then(|| (panel.close[cell] / panel.close[cell - width]).ln())
        })
        .collect()
}

/// The most recent `window` returns ending at row `t`, oldest first.
fn tail(returns: &[Option<f64>], width: usize, t: usize, a: usize, window: usize) -> Vec<f64> {
    let first = (t + 1).saturating_sub(window);
    (first..=t)
        .filter_map(|row| returns[row * width + a])
        .collect()
}

fn asset_senses(
    panel: &Panel,
    returns: &[Option<f64>],
    basket: &[f64],
    t: usize,
    a: usize,
) -> [f64; COUNT] {
    let width = panel.width();
    let year = tail(returns, width, t, a, 252);
    let last = |window: usize| &year[year.len().saturating_sub(window)..];
    let sigma = deviation(last(63)).max(1e-4);
    let scaled = |slice: &[f64]| {
        slice.iter().sum::<f64>() / (sigma * (slice.len().max(1) as f64).sqrt()) / 1.5
    };
    let mut row = [0.0; COUNT];
    for (slot, window) in row.iter_mut().zip(WINDOWS) {
        *slot = scaled(last(window));
    }
    row[6] = scaled(&year[..year.len().saturating_sub(21)]);
    // Prices relative to today, rebuilt from returns so that gaps stay harmless.
    let mut level = 0.0;
    let mut path = Vec::with_capacity(year.len() + 1);
    path.push(1.0_f64);
    for value in year.iter().rev() {
        level -= value;
        path.push(level.exp());
    }
    let average = |window: usize| {
        path[..window.min(path.len())].iter().sum::<f64>() / window.min(path.len()) as f64
    };
    row[7] = -average(50).ln() / (sigma * 50_f64.sqrt());
    row[8] = -average(200).ln() / (sigma * 200_f64.sqrt());
    row[9] = -path.iter().copied().fold(0.0, f64::max).ln() / (sigma * YEAR.sqrt()) + 0.5;
    row[10] = (deviation(last(21)).max(1e-5) / deviation(last(126)).max(1e-5)).ln() / 0.35;
    row[11] = ((sigma * YEAR.sqrt()).ln() - 0.3_f64.ln()) / 0.7;
    let volume = |window: usize| {
        mean(((t + 1).saturating_sub(window)..=t).map(|row| panel.volume[row * width + a]))
    };
    row[12] = ((volume(5) + 1.0) / (volume(63) + 1.0)).ln() / 0.35;
    let drift = ((t + 1).saturating_sub(21)..=t).filter_map(|row| {
        let cell = row * width + a;
        (panel.open[cell] > 0.0).then(|| (panel.close[cell] / panel.open[cell]).ln())
    });
    row[13] = drift.sum::<f64>() / (sigma * 21_f64.sqrt());
    row[17] = correlation_with_basket(returns, basket, width, t, a);
    row
}

fn basket_senses(
    returns: &[Option<f64>],
    basket: &[f64],
    table: &[[f64; COUNT]],
    live: &[usize],
    t: usize,
    width: usize,
) -> [f64; 6] {
    let last = |window: usize| &basket[(t + 1).saturating_sub(window)..=t];
    let sigma = deviation(last(63)).max(1e-5);
    let scaled =
        |slice: &[f64]| slice.iter().sum::<f64>() / (sigma * (slice.len() as f64).sqrt()) / 1.5;
    let month = live
        .iter()
        .map(|a| tail(returns, width, t, *a, 21).iter().sum::<f64>())
        .collect::<Vec<_>>();
    let rising = table.iter().filter(|row| row[3] > 0.0).count() as f64;
    let own = mean(
        live.iter()
            .map(|a| deviation(&tail(returns, width, t, *a, 63))),
    );
    [
        scaled(last(21)),
        scaled(last(126)),
        (deviation(last(21)).max(1e-5) / deviation(last(126)).max(1e-5)).ln() / 0.35,
        2.0 * rising / table.len() as f64 - 1.0,
        (deviation(&month).max(1e-4) / 0.08).ln() / 0.7,
        3.0 * sigma / own.max(1e-5) - 1.5,
    ]
}

fn correlation_with_basket(
    returns: &[Option<f64>],
    basket: &[f64],
    width: usize,
    t: usize,
    a: usize,
) -> f64 {
    let pairs = ((t + 1).saturating_sub(63)..=t)
        .filter_map(|row| returns[row * width + a].map(|value| (value, basket[row])))
        .collect::<Vec<_>>();
    let (left, right) = (
        mean(pairs.iter().map(|pair| pair.0)),
        mean(pairs.iter().map(|pair| pair.1)),
    );
    let (mut cross, mut x, mut y) = (0.0, 0.0, 0.0);
    for (value, base) in &pairs {
        cross += (value - left) * (base - right);
        x += (value - left).powi(2);
        y += (base - right).powi(2);
    }
    if x > 0.0 && y > 0.0 {
        cross / (x * y).sqrt()
    } else {
        0.0
    }
}

/// Cross-sectional rank mapped to [-1, 1]; ties share their mean rank.
fn ranks(values: &[f64]) -> Vec<f64> {
    if values.len() < 2 {
        return vec![0.0; values.len()];
    }
    let scale = (values.len() - 1) as f64;
    values
        .iter()
        .map(|value| {
            let below = values.iter().filter(|other| *other < value).count() as f64;
            let above = values.iter().filter(|other| *other > value).count() as f64;
            (below - above) / scale
        })
        .collect()
}

fn mean(values: impl IntoIterator<Item = f64>) -> f64 {
    let (total, count) = values
        .into_iter()
        .fold((0.0, 0.0), |(total, count), value| {
            (total + value, count + 1.0)
        });
    if count > 0.0 { total / count } else { 0.0 }
}

fn deviation(values: &[f64]) -> f64 {
    let center = mean(values.iter().copied());
    mean(values.iter().map(|value| (value - center).powi(2))).sqrt()
}
