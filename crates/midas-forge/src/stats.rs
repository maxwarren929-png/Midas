//! Statistics that make it hard to fool yourself.

use crate::{evolve::stream, learn::YEAR};
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Performance {
    pub total_return: f64,
    pub annual_return: f64,
    pub volatility: f64,
    pub sharpe: f64,
    pub maximum_drawdown: f64,
}

/// Summarise daily log growth.
pub fn performance(growth: &[f64]) -> Performance {
    let years = growth.len() as f64 / YEAR;
    let total = growth.iter().sum::<f64>();
    let (mut level, mut peak, mut deepest) = (0.0_f64, 0.0_f64, 0.0_f64);
    for step in growth {
        level += step;
        peak = peak.max(level);
        deepest = deepest.max(1.0 - (level - peak).exp());
    }
    let simple = growth.iter().map(|g| g.exp_m1()).collect::<Vec<_>>();
    Performance {
        total_return: total.exp_m1(),
        annual_return: (total / years.max(1e-9)).exp_m1(),
        volatility: moments(&simple).1 * YEAR.sqrt(),
        sharpe: ratio(&simple) * YEAR.sqrt(),
        maximum_drawdown: deepest,
    }
}

/// Evidence that one stream of daily log growth beats another.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Evidence {
    /// Annualised mean log growth above the yardstick.
    pub excess: f64,
    /// 95% stationary-bootstrap interval of `excess`.
    pub interval: (f64, f64),
    /// One-sided bootstrap probability of an excess this large by luck alone.
    pub p_value: f64,
    pub information_ratio: f64,
    /// Annualised intercept and slope of a regression on the yardstick.
    pub alpha: f64,
    pub alpha_t: f64,
    pub beta: f64,
    /// Probability that the information ratio is positive after allowing for
    /// the best of `trials` attempts, skew, and fat tails.
    pub deflated: f64,
    pub trials: usize,
}

pub fn evidence(growth: &[f64], yardstick: &[f64], trials: usize, seed: u64) -> Evidence {
    assert_eq!(growth.len(), yardstick.len());
    let excess = growth
        .iter()
        .zip(yardstick)
        .map(|(growth, yardstick)| growth - yardstick)
        .collect::<Vec<_>>();
    let mean = moments(&excess).0;
    let mut resampled = bootstrap_means(&excess, 4_000, 20.0, seed);
    resampled.sort_by(f64::total_cmp);
    let at = |share: f64| resampled[((resampled.len() - 1) as f64 * share).round() as usize];
    let by_luck = resampled
        .iter()
        .filter(|value| **value - mean >= mean)
        .count();
    let (alpha, alpha_t, beta) = regression(growth, yardstick);
    Evidence {
        excess: mean * YEAR,
        interval: (at(0.025) * YEAR, at(0.975) * YEAR),
        p_value: (by_luck + 1) as f64 / (resampled.len() + 1) as f64,
        information_ratio: ratio(&excess) * YEAR.sqrt(),
        alpha: alpha * YEAR,
        alpha_t,
        beta,
        deflated: deflated_ratio(&excess, trials),
        trials,
    }
}

/// How far to trust a hive whose daily lead over the basket was `lead`.
///
/// Positive-part James-Stein shrinkage. A lead no larger than its own standard
/// error earns nothing. There is no constant to tune.
pub fn conviction(lead: &[f64]) -> f64 {
    let t = ratio(lead) * (lead.len() as f64).sqrt();
    if t <= 1.0 { 0.0 } else { 1.0 - 1.0 / (t * t) }
}

/// Politis-Romano stationary bootstrap of the mean.
fn bootstrap_means(values: &[f64], draws: usize, block: f64, seed: u64) -> Vec<f64> {
    let mut rng = stream(seed, 4_000_000, 0);
    (0..draws)
        .map(|_| {
            let mut index = 0;
            let mut total = 0.0;
            for step in 0..values.len() {
                index = if step == 0 || rng.gen_range(0.0..1.0_f64) < 1.0 / block {
                    rng.gen_range(0..values.len())
                } else {
                    (index + 1) % values.len()
                };
                total += values[index];
            }
            total / values.len() as f64
        })
        .collect()
}

/// Bailey and Lopez de Prado's deflated Sharpe ratio applied to excess growth.
/// The variance across attempts is taken as its value under no skill.
pub fn deflated_ratio(values: &[f64], trials: usize) -> f64 {
    let days = values.len() as f64;
    let (mean, deviation) = moments(values);
    if deviation <= 0.0 || days < 3.0 {
        return 0.5;
    }
    let standard = |power: i32| {
        values
            .iter()
            .map(|value| ((value - mean) / deviation).powi(power))
            .sum::<f64>()
            / days
    };
    let ratio = mean / deviation;
    let hurdle = if trials > 1 {
        let trials = trials as f64;
        ((1.0 - std::f64::consts::EULER_GAMMA) * quantile(1.0 - 1.0 / trials)
            + std::f64::consts::EULER_GAMMA * quantile(1.0 - 1.0 / (trials * std::f64::consts::E)))
            / (days - 1.0).sqrt()
    } else {
        0.0
    };
    let spread = 1.0 - standard(3) * ratio + (standard(4) - 1.0) / 4.0 * ratio * ratio;
    cumulative((ratio - hurdle) * (days - 1.0).sqrt() / spread.max(1e-9).sqrt())
}

/// Ordinary least squares with Newey-West errors: intercept, its t, slope.
fn regression(y: &[f64], x: &[f64]) -> (f64, f64, f64) {
    let days = y.len() as f64;
    let ((mean_x, deviation_x), (mean_y, _)) = (moments(x), moments(y));
    let variance = deviation_x * deviation_x;
    let slope = if variance > 0.0 {
        x.iter()
            .zip(y)
            .map(|(x, y)| (x - mean_x) * (y - mean_y))
            .sum::<f64>()
            / days
            / variance
    } else {
        0.0
    };
    let intercept = mean_y - slope * mean_x;
    // Influence of each day on the intercept.
    let influence = x
        .iter()
        .zip(y)
        .map(|(x, y)| {
            let weight = if variance > 0.0 {
                1.0 - mean_x * (x - mean_x) / variance
            } else {
                1.0
            };
            weight * (y - intercept - slope * x)
        })
        .collect::<Vec<_>>();
    let lags = (4.0 * (days / 100.0).powf(2.0 / 9.0)).floor() as usize;
    let mut long_run = influence.iter().map(|u| u * u).sum::<f64>();
    for lag in 1..=lags.min(influence.len().saturating_sub(1)) {
        let weight = 1.0 - lag as f64 / (lags + 1) as f64;
        long_run += 2.0
            * weight
            * influence[lag..]
                .iter()
                .zip(&influence)
                .map(|(now, then)| now * then)
                .sum::<f64>();
    }
    let error = long_run.max(0.0).sqrt() / days;
    let t = if error > 0.0 { intercept / error } else { 0.0 };
    (intercept, t, slope)
}

pub fn moments(values: &[f64]) -> (f64, f64) {
    let count = values.len().max(1) as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / count;
    (mean, variance.sqrt())
}

fn ratio(values: &[f64]) -> f64 {
    let (mean, deviation) = moments(values);
    if deviation > 1e-12 {
        mean / deviation
    } else {
        0.0
    }
}

/// Share of `field` strictly below `value`.
pub fn percentile(value: f64, field: &[f64]) -> f64 {
    field.iter().filter(|other| **other < value).count() as f64 / field.len().max(1) as f64
}

fn cumulative(z: f64) -> f64 {
    0.5 * libm::erfc(-z / std::f64::consts::SQRT_2)
}

fn quantile(probability: f64) -> f64 {
    let (mut low, mut high) = (-9.0, 9.0);
    for _ in 0..80 {
        let middle = 0.5 * (low + high);
        if cumulative(middle) < probability {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_distr::{Distribution, StandardNormal};

    fn draws(count: usize, mean: f64, seed: u64) -> Vec<f64> {
        let mut rng = stream(seed, 1, 1);
        (0..count)
            .map(|_| {
                let z: f64 = StandardNormal.sample(&mut rng);
                mean + 0.01 * z
            })
            .collect()
    }

    #[test]
    fn conviction_grows_only_with_evidence() {
        let lead = |mean: f64| conviction(&[mean - 0.01, mean + 0.01].repeat(50));
        assert_eq!(lead(-0.01), 0.0);
        assert_eq!(lead(0.0005), 0.0);
        assert!((lead(0.002) - 0.75).abs() < 1e-9);
        assert!(lead(0.005) > 0.95);
    }

    #[test]
    fn normal_functions_agree_with_known_values() {
        assert!((cumulative(1.959_964) - 0.975).abs() < 1e-6);
        assert!((quantile(0.95) - 1.644_854).abs() < 1e-5);
    }

    #[test]
    fn regression_recovers_planted_alpha_and_beta() {
        let market = draws(20_000, 0.0004, 1);
        let own = draws(20_000, 0.0, 2);
        let mixed = market
            .iter()
            .zip(&own)
            .map(|(m, e)| 0.0006 + 1.5 * m + 0.2 * e)
            .collect::<Vec<_>>();
        let (alpha, t, beta) = regression(&mixed, &market);
        assert!((alpha - 0.0006).abs() < 6e-5 && (beta - 1.5).abs() < 0.01 && t > 10.0);
    }

    #[test]
    fn p_values_are_calibrated_when_there_is_no_edge() {
        let trials = 200;
        let rejected = (0..trials)
            .filter(|seed| {
                let values = draws(300, 0.0, 100 + seed);
                evidence(&values, &vec![0.0; 300], 1, *seed).p_value < 0.05
            })
            .count();
        // Expected 10 of 200; the bounds are roughly four standard errors.
        assert!((1..=23).contains(&rejected), "rejected {rejected}");
    }

    #[test]
    fn more_attempts_demand_more_evidence() {
        let values = draws(500, 0.0012, 3);
        let confidence = [1, 10, 100, 1000].map(|trials| deflated_ratio(&values, trials));
        assert!(confidence.windows(2).all(|pair| pair[0] > pair[1]));
        assert!(confidence[0] > 0.95);
    }

    #[test]
    fn performance_matches_hand_calculation() {
        let growth = [1.1_f64.ln(), 0.5_f64.ln(), 1.2_f64.ln()];
        let summary = performance(&growth);
        assert!((summary.total_return - (1.1 * 0.5 * 1.2 - 1.0)).abs() < 1e-12);
        assert!((summary.maximum_drawdown - 0.5).abs() < 1e-12);
    }
}
