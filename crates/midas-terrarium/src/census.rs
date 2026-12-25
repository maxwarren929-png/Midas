//! Facts about a stretch of prices, measured the way they are for real markets.

/// The usual fingerprints of a market's daily returns.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fingerprint {
    /// Standard deviation of daily log returns.
    pub volatility: f64,
    /// Three for a bell curve. Real markets are far above.
    pub kurtosis: f64,
    /// Correlation of a day's return with the next day's.
    pub echo: f64,
    /// Correlation of the size of a day's move with that of the days after it,
    /// averaged over the following week. Calm and wild days come in spells.
    pub clustering: f64,
    /// Deepest fall from a peak.
    pub drawdown: f64,
}

pub fn fingerprint(prices: &[f64]) -> Fingerprint {
    if prices.len() < 10 {
        return Fingerprint::default();
    }
    let returns = prices
        .windows(2)
        .map(|pair| libm::log(pair[1] / pair[0]))
        .collect::<Vec<_>>();
    let sizes = returns.iter().map(|value| value.abs()).collect::<Vec<_>>();
    let (mean, variance) = spread(&returns);
    let fourth = returns
        .iter()
        .map(|value| (value - mean) * (value - mean) * (value - mean) * (value - mean))
        .sum::<f64>()
        / returns.len() as f64;
    let (mut peak, mut drawdown) = (0.0_f64, 0.0_f64);
    for price in prices {
        peak = peak.max(*price);
        drawdown = drawdown.max(1.0 - price / peak);
    }
    Fingerprint {
        volatility: libm::sqrt(variance),
        kurtosis: fourth / (variance * variance).max(1e-300),
        echo: correlation(&returns, 1),
        clustering: (1..=5).map(|lag| correlation(&sizes, lag)).sum::<f64>() / 5.0,
        drawdown,
    }
}

fn spread(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / count;
    (mean, variance)
}

fn correlation(values: &[f64], lag: usize) -> f64 {
    let (mean, variance) = spread(values);
    let shared = values[lag..]
        .iter()
        .zip(values)
        .map(|(now, then)| (now - mean) * (then - mean))
        .sum::<f64>()
        / values.len() as f64;
    shared / variance.max(1e-300)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chance::Chance;

    #[test]
    fn a_random_walk_has_no_fingerprint() {
        let mut chance = Chance::new(2);
        let mut level = 0.0;
        let prices = (0..40_000)
            .map(|_| {
                level += 0.01 * chance.normal();
                libm::exp(level)
            })
            .collect::<Vec<_>>();
        let found = fingerprint(&prices);
        assert!((found.volatility - 0.01).abs() < 2e-4);
        assert!((found.kurtosis - 3.0).abs() < 0.15);
        assert!(found.echo.abs() < 0.02 && found.clustering.abs() < 0.02);
    }

    #[test]
    fn drawdown_is_measured_from_the_last_peak() {
        let prices = [1.0, 2.0, 1.5, 1.0, 1.8, 3.0, 2.4, 2.9, 3.1, 3.0];
        assert_eq!(fingerprint(&prices).drawdown, 0.5);
    }
}
