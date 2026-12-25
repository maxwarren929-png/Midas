//! Lets a trained hive loose in a market that notices.
//!
//! Everywhere else the forge replays recorded prices, which do not react to it.
//! A Terrarium world does react. A hive learns from a world's recorded history,
//! stops learning, and then trades in that same world's future with a chosen
//! share of all its wealth. The same future is replayed for every share.

use crate::{
    arena::{self, Order},
    evolve::{self, Brain, EvolutionConfig},
    features::Features,
    learn,
    panel::Panel,
};
use anyhow::{Context, Result, ensure};
use chrono::{Datelike, Days, NaiveDate, Weekday};
use midas_core::{
    AssetId,
    config::CorporateActionConfig,
    market::{MarketBar, MarketDataset},
};
use midas_terrarium::{
    brain::{MOST_INVESTED, PLANTS},
    world::{CALLS_PER_DAY, Climate, DAYS_PER_YEAR, Guest, World},
};
use serde::Serialize;

/// A share too small to move any price.
pub const UNNOTICED: f64 = 1e-6;
const WARMUP: usize = 63;
/// The longest sense looks back 252 days, so this much history is all of it.
const HINDSIGHT: usize = 600;

#[derive(Clone, Debug)]
pub struct ReleaseConfig {
    pub settlers: usize,
    /// Years a world lives before the hive starts to watch it.
    pub age: usize,
    pub learning_days: usize,
    pub trading_days: usize,
    /// Shares of the world's wealth to trade with, one replay each.
    pub shares: Vec<f64>,
    pub untrained: usize,
    pub evolution: EvolutionConfig,
}

impl Default for ReleaseConfig {
    fn default() -> Self {
        Self {
            settlers: 250,
            age: 100,
            learning_days: 2_000,
            trading_days: 504,
            shares: vec![UNNOTICED, 0.01, 0.03, 0.1, 0.3],
            untrained: 50,
            evolution: EvolutionConfig::default(),
        }
    }
}

/// One share's replay, in yearly log growth.
#[derive(Clone, Debug, Serialize)]
pub struct Outing {
    pub share: f64,
    pub hive: f64,
    /// An unnoticed equal-weight basket at the prices of the same replay.
    pub basket: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Release {
    pub seed: u64,
    pub conviction: f64,
    pub outings: Vec<Outing>,
    /// Yearly leads of brains that never learned, over the unnoticed replay.
    pub untrained: Vec<f64>,
}

/// Everything an outsider could have written down.
#[derive(Clone)]
struct Diary {
    dates: Vec<NaiveDate>,
    bars: Vec<MarketBar>,
    /// Paid on each share during each day.
    fruit: Vec<[f64; PLANTS]>,
}

impl Diary {
    fn new() -> Self {
        Self {
            dates: Vec::new(),
            bars: Vec::new(),
            fruit: Vec::new(),
        }
    }

    /// Live through a day: a morning call, an evening call, and what they left.
    /// `after_call` runs after each.
    fn day(&mut self, world: &mut World, mut after_call: impl FnMut(&World)) {
        let mut date = self.dates.last().map_or_else(
            || NaiveDate::from_ymd_opt(2010, 1, 4).expect("a valid date"),
            |last| *last + Days::new(1),
        );
        while matches!(date.weekday(), Weekday::Sat | Weekday::Sun) {
            date = date + Days::new(1);
        }
        let (mut open, mut fruit, mut volume) = ([0.0; PLANTS], [0.0; PLANTS], [0.0; PLANTS]);
        for call in 0..CALLS_PER_DAY {
            world.step();
            let prices = world.prices();
            if call == 0 {
                open = prices;
            }
            for plant in 0..PLANTS {
                fruit[plant] += world.fruit()[plant];
                volume[plant] += world.traded[plant] / prices[plant];
            }
            after_call(world);
        }
        let close = world.prices();
        for plant in 0..PLANTS {
            self.bars.push(MarketBar {
                date,
                asset_id: AssetId(plant as u64),
                open: open[plant],
                high: open[plant].max(close[plant]),
                low: open[plant].min(close[plant]),
                close: close[plant],
                adjusted_close: close[plant],
                volume: volume[plant],
                tradable: true,
            });
        }
        self.fruit.push(fruit);
        self.dates.push(date);
    }

    /// The last `days` of the diary, as the forge reads any other market.
    fn panel(&self, days: usize) -> Result<Panel> {
        let from = self.dates.len().saturating_sub(days);
        let data = MarketDataset::new_with_actions(
            (0..PLANTS).map(|plant| format!("PLANT{plant}")).collect(),
            self.bars[from * PLANTS..].to_vec(),
            Vec::new(),
            // Nothing ever splits here, so even a crash is a real price.
            &CorporateActionConfig {
                discontinuity_threshold: f64::MAX,
                ..CorporateActionConfig::default()
            },
        )?;
        let mut panel = Panel::new(&data, WARMUP)?;
        // Dividends enter returns exactly as `Panel::new` would enter them, but
        // declaring thousands of them to `MarketDataset` takes quadratic time.
        for (day, fruit) in self.fruit[from + 1..].iter().enumerate() {
            for (plant, fruit) in fruit.iter().enumerate() {
                let cell = day * PLANTS + plant;
                panel.overnight[cell] += fruit / panel.close[cell];
            }
        }
        Ok(panel)
    }
}

/// Grow one world, learn from it, and trade in its future at every share.
pub fn release(config: &ReleaseConfig, seed: u64) -> Result<Release> {
    ensure!(
        config.shares.first() == Some(&UNNOTICED),
        "the first replay must go unnoticed"
    );
    let climate = Climate::default();
    let cost = climate.fee;
    let mut world = World::new(climate, config.settlers, seed);
    world.run(config.age * DAYS_PER_YEAR * CALLS_PER_DAY);
    let mut diary = Diary::new();
    for _ in 0..config.learning_days {
        diary.day(&mut world, |_| {});
    }
    let panel = diary.panel(config.learning_days)?;
    let features = Features::new(&panel);
    let view = learn::World {
        panel: &panel,
        features: &features,
        cost,
    };
    // The last row's outcome is not known yet.
    let span = WARMUP..panel.rows() - 1;
    let learned = evolve::evolve(&view, span, &config.evolution, seed, |_, _| {})?;

    let years = config.trading_days as f64 / learn::YEAR;
    let (mut outings, mut untrained) = (Vec::new(), Vec::new());
    for share in &config.shares {
        let mut world = world.clone();
        let mut diary = diary.clone();
        world.admit(*share);
        let guest = world.guest.clone().context("the guest was turned away")?;
        let mut basket = guest.clone();
        let before = guest.wealth(&world.prices());
        for _ in 0..config.trading_days {
            let order = decide(&diary, &learned.hive, cost)?;
            let prices = world.prices();
            if let Some(guest) = &mut world.guest {
                guest.plan = Some(plan(guest, &order, &prices));
            }
            basket.plan = Some([MOST_INVESTED / PLANTS as f64; PLANTS]);
            diary.day(&mut world, |world| basket.follow(world));
        }
        let prices = world.prices();
        let guest = world.guest.as_ref().context("the guest left early")?;
        let yearly = |after: f64| (after / before).ln() / years;
        outings.push(Outing {
            share: *share,
            hive: yearly(guest.wealth(&prices)),
            basket: yearly(basket.wealth(&prices)),
        });
        if *share == UNNOTICED {
            let panel = diary.panel(diary.dates.len())?;
            let features = Features::new(&panel);
            let view = learn::World {
                panel: &panel,
                features: &features,
                cost,
            };
            let span = config.learning_days - 1..panel.rows() - 1;
            let even = learn::basket(&view, span.clone()).iter().sum::<f64>();
            untrained = evolve::untrained(config.untrained, seed)
                .iter()
                .map(|parameters| {
                    let grown = learn::act(&view, parameters, span.clone());
                    (grown.iter().sum::<f64>() - even) / years
                })
                .collect();
        }
    }
    Ok(Release {
        seed,
        conviction: crate::stats::conviction(&learned.lead),
        outings,
        untrained,
    })
}

/// What the hive wants after this evening's close, from the diary alone.
fn decide(diary: &Diary, hive: &[Brain], cost: f64) -> Result<Order> {
    let panel = diary.panel(HINDSIGHT)?;
    let features = Features::new(&panel);
    let view = learn::World {
        panel: &panel,
        features: &features,
        cost,
    };
    let tonight = panel.rows() - 1;
    arena::hive_orders(&view, hive, tonight..tonight + 1)
        .remove(0)
        .context("the hive gave no order")
}

fn plan(guest: &Guest, order: &Order, prices: &[f64; PLANTS]) -> [f64; PLANTS] {
    let wealth = guest.wealth(prices);
    let mut plan = [0.0; PLANTS];
    for plant in 0..PLANTS {
        let held = guest.shares[plant] * prices[plant] / wealth;
        plan[plant] = (held + order.pace * (order.target[plant + 1] - held)).max(0.0);
    }
    let total = plan.iter().sum::<f64>();
    if total > MOST_INVESTED {
        plan = plan.map(|share| share * MOST_INVESTED / total);
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> ReleaseConfig {
        ReleaseConfig {
            settlers: 60,
            age: 2,
            learning_days: 700,
            trading_days: 40,
            shares: vec![UNNOTICED, 0.3],
            untrained: 4,
            evolution: EvolutionConfig {
                population: 6,
                generations: 2,
                lessons: 6,
                windows: 2,
                window_days: 60,
                proving_days: 100,
                hive: 2,
                graduation: 3,
                ..EvolutionConfig::default()
            },
        }
    }

    #[test]
    fn a_release_is_reproducible_and_its_basket_feels_the_guest() {
        let one = release(&small(), 5).unwrap();
        let two = release(&small(), 5).unwrap();
        assert_eq!(
            serde_json::to_string(&one).unwrap(),
            serde_json::to_string(&two).unwrap()
        );
        assert_ne!(one.outings[0].basket, one.outings[1].basket);
    }

    /// The hive must decide the same from recent pages as from the whole diary.
    #[test]
    fn older_pages_do_not_change_a_decision() {
        let mut world = World::new(Climate::default(), 60, 3);
        let mut diary = Diary::new();
        for _ in 0..1_000 {
            diary.day(&mut world, |_| {});
        }
        let latest = |days: usize| {
            let panel = diary.panel(days).unwrap();
            let features = Features::new(&panel);
            features.rows(panel.rows() - 1..panel.rows()).to_vec()
        };
        for (one, two) in latest(HINDSIGHT).iter().zip(latest(1_000)) {
            assert!((one - two).abs() < 1e-4, "{one} is not {two}");
        }
    }
}
