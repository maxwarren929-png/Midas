//! Walk-forward campaigns: evolve, step forward, repeat, then judge.

use crate::{
    arena::{self, BASKET, Career, Contender, Order},
    evolve::{self, EvolutionConfig, Fossil},
    features::Features,
    learn::{self, World},
    panel::{FabricatedSpan, Panel},
    stats::{self, Evidence, Performance},
};
use anyhow::{Context, Result, ensure};
use chrono::NaiveDate;
use midas_core::{
    config::Config,
    market::{MarketDataSource, MarketDataset, PolarsDataSource},
};
use serde::{Deserialize, Serialize};
use std::{
    ops::Range,
    path::{Path, PathBuf},
};

pub const HIVE: &str = "The hive";
pub const RECKLESS: &str = "The hive, without doubt";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CampaignConfig {
    /// Canonical Midas configuration supplying data, costs, and capital.
    pub base: PathBuf,
    /// First day of every learning span.
    pub learn_from: NaiveDate,
    /// Start of each blind segment. Learning for a segment ends before it.
    pub blind_from: Vec<NaiveDate>,
    /// Last day of the final blind segment.
    pub blind_until: NaiveDate,
    pub seeds: Vec<u64>,
    /// Genuine bars an asset needs before it may be held.
    #[serde(default = "default_warmup")]
    pub warmup: usize,
    /// Untrained brains used as the no-learning null.
    #[serde(default = "default_untrained")]
    pub untrained: usize,
    /// Earlier attempts on the same blind data, charged against the result.
    #[serde(default)]
    pub prior_attempts: usize,
    /// Hold the basket to the extent that a hive's lead over it on its proving
    /// days could be luck.
    #[serde(default)]
    pub doubt: bool,
    #[serde(default)]
    pub evolution: EvolutionConfig,
}

fn default_warmup() -> usize {
    63
}

fn default_untrained() -> usize {
    400
}

impl CampaignConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }
}

/// The judgement on one contender.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Standing {
    pub name: String,
    pub performance: Performance,
    /// Notional traded per year as a multiple of average capital.
    pub annual_turnover: f64,
    /// Against the daily-rebalanced basket. Absent for the basket itself.
    pub evidence: Option<Evidence>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Verdict {
    /// Every hurdle cleared.
    Skill,
    /// Ahead, but the evidence would not survive scrutiny.
    Unproven,
    /// Not ahead of a basket that needs no brain.
    NoEdge,
}

impl Verdict {
    pub fn headline(self) -> &'static str {
        match self {
            Self::Skill => "SKILL: beat the basket on every test",
            Self::Unproven => "UNPROVEN: ahead of the basket, but luck is not ruled out",
            Self::NoEdge => "NO EDGE: the basket did as well or better",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hurdle {
    pub question: String,
    pub answer: String,
    pub cleared: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Dispatch {
    pub verdict: Verdict,
    pub hurdles: Vec<Hurdle>,
    pub standings: Vec<Standing>,
    /// Annualised excess growth over the basket for each seed's own hive.
    pub seed_excess: Vec<f64>,
    /// The same for every untrained brain.
    pub untrained_excess: Vec<f64>,
    pub fabricated: Vec<FabricatedSpan>,
    pub dataset: String,
    pub dates: Vec<NaiveDate>,
    pub assets: Vec<String>,
    pub careers: Vec<Curve>,
    /// Closing hive weights by day, cash first.
    pub hive_weights: Vec<Vec<f32>>,
    /// Fossils of the first seed's final segment.
    pub fossils: Vec<Fossil>,
    pub brains_judged: usize,
    /// How far each hive was trusted over the basket, by segment and then seed.
    /// Empty when the campaign ran without doubt.
    #[serde(default)]
    pub convictions: Vec<f64>,
    pub segments: Vec<NaiveDate>,
    pub config: CampaignConfig,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Curve {
    pub name: String,
    /// Wealth multiple at each close, starting from one.
    pub wealth: Vec<f32>,
}

pub fn load(campaign: &CampaignConfig) -> Result<(Config, MarketDataset)> {
    let config = Config::load(&campaign.base)
        .with_context(|| format!("loading {}", campaign.base.display()))?;
    let data = PolarsDataSource.load(&config)?;
    Ok((config, data))
}

/// Run a whole campaign.
pub fn run(
    campaign: &CampaignConfig,
    config: &Config,
    data: &MarketDataset,
    mut say: impl FnMut(&str),
) -> Result<Dispatch> {
    ensure!(!campaign.seeds.is_empty(), "a campaign needs a seed");
    ensure!(
        !campaign.blind_from.is_empty() && campaign.blind_from.is_sorted(),
        "blind segments must be listed in order"
    );
    let panel = Panel::new(data, campaign.warmup)?;
    for span in &panel.fabricated {
        say(&format!(
            "data: {} has {} fabricated bars from {} to {}; they are ignored",
            span.asset, span.bars, span.first, span.last
        ));
    }
    let features = Features::new(&panel);
    let costs = &config.execution;
    let world = World {
        panel: &panel,
        features: &features,
        cost: costs.commission_rate + costs.spread_rate / 2.0 + costs.slippage_rate,
    };
    let segments = segments(campaign, &panel)?;
    let blind = segments[0].start..segments[segments.len() - 1].end;
    let learn_from = panel.row_at(campaign.learn_from).max(campaign.warmup);

    let mut seed_orders = vec![Vec::<Option<Order>>::new(); campaign.seeds.len()];
    let mut reckless_orders = seed_orders.clone();
    let (mut fossils, mut brains_judged, mut convictions) = (Vec::new(), 0, Vec::new());
    for segment in &segments {
        for (index, seed) in campaign.seeds.iter().enumerate() {
            // The last row's outcome is the first blind close, so drop it.
            let span = learn_from..segment.start - 1;
            let mut best = 0.0;
            let outcome = evolve::evolve(&world, span, &campaign.evolution, *seed, |_, brains| {
                best = brains[0].fitness;
            })?;
            say(&format!(
                "seed {seed}, blind from {}: {} brains judged, best proving fitness {best:+.3}",
                panel.dates[segment.start], outcome.brains_judged
            ));
            let orders = arena::hive_orders(&world, &outcome.hive, segment.clone());
            if campaign.doubt {
                let conviction = stats::conviction(&outcome.lead);
                say(&format!("  conviction {:.0}%", 100.0 * conviction));
                convictions.push(conviction);
                let basket = arena::basket_orders(&world, segment.clone());
                seed_orders[index].extend(arena::blend(&orders, &basket, conviction));
                reckless_orders[index].extend(orders);
            } else {
                seed_orders[index].extend(orders);
            }
            brains_judged += outcome.brains_judged;
            if index == 0 {
                fossils = outcome.fossils;
            }
        }
    }

    let mut roster = vec![Contender::new(HIVE, arena::pool_orders(&seed_orders))];
    if campaign.doubt {
        roster.push(Contender::new(
            RECKLESS,
            arena::pool_orders(&reckless_orders),
        ));
    }
    roster.extend(arena::yardsticks(
        &world,
        &config.market.benchmark_asset,
        blind.clone(),
    ));
    let named = roster.len();
    roster.extend(
        seed_orders
            .into_iter()
            .zip(&campaign.seeds)
            .map(|(orders, seed)| Contender::new(format!("Hive of seed {seed}"), orders)),
    );
    say("scoring everyone in the canonical engine");
    let careers = arena::compete(config, data, &panel, blind.clone(), roster)?;

    // The null runs on the fast simulator; its basket does too, so the
    // comparison is like for like.
    let fast_basket = learn::basket(&world, blind.clone());
    let untrained_excess = evolve::untrained(campaign.untrained, campaign.seeds[0])
        .iter()
        .map(|parameters| {
            annual_excess(&learn::act(&world, parameters, blind.clone()), &fast_basket)
        })
        .collect::<Vec<_>>();
    judge(
        campaign,
        config.simulation.starting_cash,
        data,
        &panel,
        Season {
            segments: segments.iter().map(|s| panel.dates[s.start]).collect(),
            blind,
            careers,
            named,
            untrained_excess,
            fossils,
            brains_judged,
            convictions,
        },
    )
}

fn annual_excess(growth: &[f64], basket: &[f64]) -> f64 {
    let total = growth.iter().sum::<f64>() - basket.iter().sum::<f64>();
    total / growth.len() as f64 * learn::YEAR
}

/// Decision rows of each blind segment. Consecutive segments tile the span.
fn segments(campaign: &CampaignConfig, panel: &Panel) -> Result<Vec<Range<usize>>> {
    // The final decision needs a following day on which to be valued.
    let end = panel
        .dates
        .partition_point(|date| *date <= campaign.blind_until)
        .saturating_sub(1);
    let mut starts = campaign
        .blind_from
        .iter()
        .map(|date| panel.row_at(*date))
        .collect::<Vec<_>>();
    starts.push(end);
    ensure!(
        starts.windows(2).all(|pair| pair[1] >= pair[0] + 20),
        "every blind segment needs at least 20 trading days inside the data"
    );
    Ok(starts.windows(2).map(|pair| pair[0]..pair[1]).collect())
}

/// Everything a campaign produced, before judgement.
struct Season {
    blind: Range<usize>,
    segments: Vec<NaiveDate>,
    /// The hive, then the yardsticks, then one hive per seed.
    careers: Vec<Career>,
    /// How many careers come before the per-seed hives.
    named: usize,
    untrained_excess: Vec<f64>,
    fossils: Vec<Fossil>,
    brains_judged: usize,
    convictions: Vec<f64>,
}

fn judge(
    campaign: &CampaignConfig,
    starting_cash: f64,
    data: &MarketDataset,
    panel: &Panel,
    season: Season,
) -> Result<Dispatch> {
    let Season {
        blind,
        segments,
        careers,
        named,
        untrained_excess,
        fossils,
        brains_judged,
        convictions,
    } = season;
    let basket = careers
        .iter()
        .find(|career| career.name == BASKET)
        .context("the basket did not compete")?
        .growth
        .clone();
    // Selection already happens inside the learning span, so the blind data is
    // charged only for the campaigns that have looked at it.
    let trials = 1 + campaign.prior_attempts;
    let years = blind.len() as f64 / learn::YEAR;
    let capital = |career: &Career| {
        let mut level = 0.0;
        let total = career
            .growth
            .iter()
            .map(|growth| {
                level += growth;
                f64::exp(level)
            })
            .sum::<f64>();
        total / career.growth.len() as f64
    };
    let standings = careers[..named]
        .iter()
        .map(|career| Standing {
            name: career.name.clone(),
            performance: stats::performance(&career.growth),
            annual_turnover: career.turnover / starting_cash / capital(career) / years,
            evidence: (career.name != BASKET)
                .then(|| stats::evidence(&career.growth, &basket, trials, 17)),
        })
        .collect::<Vec<_>>();
    let seed_excess = careers[named..]
        .iter()
        .map(|career| annual_excess(&career.growth, &basket))
        .collect::<Vec<_>>();
    let hive = standings[0].evidence.clone().context("missing evidence")?;
    let hurdles = hurdles(&hive, &seed_excess, &untrained_excess);
    let verdict = if hive.excess <= 0.0 {
        Verdict::NoEdge
    } else if hurdles.iter().all(|hurdle| hurdle.cleared) {
        Verdict::Skill
    } else {
        Verdict::Unproven
    };
    let curve = |career: &Career| {
        let mut level = 0.0;
        let mut wealth = vec![1.0];
        wealth.extend(career.growth.iter().map(|growth| {
            level += growth;
            f64::exp(level) as f32
        }));
        Curve {
            name: career.name.clone(),
            wealth,
        }
    };
    Ok(Dispatch {
        verdict,
        hurdles,
        standings,
        seed_excess,
        untrained_excess,
        fabricated: panel.fabricated.clone(),
        dataset: data.identity.clone(),
        dates: panel.dates[blind.start..=blind.end].to_vec(),
        assets: panel.assets.clone(),
        careers: careers.iter().map(curve).collect(),
        hive_weights: careers[0]
            .weights
            .iter()
            .map(|day| day.iter().map(|weight| *weight as f32).collect())
            .collect(),
        fossils,
        brains_judged,
        convictions,
        segments,
        config: campaign.clone(),
    })
}

fn hurdles(hive: &Evidence, seeds: &[f64], untrained: &[f64]) -> Vec<Hurdle> {
    let percent = |value: f64| format!("{:+.1}%", 100.0 * value);
    // Rounding must never turn 94.9% into a pass or 99.7% into certainty.
    let share = |value: f64| format!("{:.1}%", (1000.0 * value).floor() / 10.0);
    let ahead = seeds.iter().filter(|excess| **excess > 0.0).count();
    let rank = stats::percentile(hive.excess, untrained);
    vec![
        Hurdle {
            question: "Did it out-grow the basket after costs?".into(),
            answer: format!("{} a year", percent(hive.excess)),
            cleared: hive.excess > 0.0,
        },
        Hurdle {
            question: "Is zero outside the 95% interval?".into(),
            answer: format!(
                "{} to {} a year",
                percent(hive.interval.0),
                percent(hive.interval.1)
            ),
            cleared: hive.interval.0 > 0.0,
        },
        Hurdle {
            question: "Is it more than extra risk?".into(),
            answer: format!(
                "{} a year at beta {:.2}, t = {:.1}",
                percent(hive.alpha),
                hive.beta,
                hive.alpha_t
            ),
            // One-sided 5%: what is left after removing exposure to the basket.
            cleared: hive.alpha_t > 1.645,
        },
        Hurdle {
            question: "Is it still convincing after counting every attempt?".into(),
            answer: format!(
                "{} confidence after {} attempt{}",
                share(hive.deflated),
                hive.trials,
                if hive.trials == 1 { "" } else { "s" }
            ),
            cleared: hive.deflated > 0.95,
        },
        Hurdle {
            question: "Does it beat 95% of brains that never learned?".into(),
            answer: format!("beats {}", share(rank)),
            cleared: rank >= 0.95,
        },
        Hurdle {
            question: "Did most independent seeds beat the basket too?".into(),
            answer: format!("{ahead} of {}", seeds.len()),
            cleared: 4 * ahead >= 3 * seeds.len(),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control;
    use midas_core::market::MarketBar;

    fn verdict_on(data: &MarketDataset) -> Dispatch {
        let mut config = Config::load(Path::new("../../configs/default.toml")).unwrap();
        config.market.assets = data.assets.clone();
        config.market.benchmark_asset = data.assets[0].clone();
        let campaign = CampaignConfig {
            base: PathBuf::new(),
            learn_from: data.dates[0],
            blind_from: vec![data.dates[400], data.dates[460]],
            blind_until: data.dates[559],
            seeds: vec![1, 2],
            warmup: 30,
            untrained: 10,
            prior_attempts: 0,
            doubt: true,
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
        };
        run(&campaign, &config, data, |_| {}).unwrap()
    }

    /// The strongest guard against look-ahead: rewrite the future, and every
    /// contender's past must come out of the engine unchanged.
    #[test]
    fn rewriting_the_future_never_changes_the_past() {
        let original = control::trending(4, 600, 3).unwrap();
        let break_day = 500;
        let bars = original
            .bars
            .iter()
            .map(|bar| {
                let day = original.dates.partition_point(|date| *date < bar.date);
                if day <= break_day {
                    return bar.clone();
                }
                let jolt = 1.0 + 0.1 * ((day + bar.asset_id.0 as usize) % 3) as f64;
                MarketBar {
                    open: bar.open * jolt,
                    high: bar.high * jolt,
                    low: bar.low * jolt,
                    close: bar.close * jolt,
                    adjusted_close: bar.adjusted_close * jolt,
                    volume: bar.volume * jolt,
                    ..bar.clone()
                }
            })
            .collect();
        let rewritten = MarketDataset::new(original.assets.clone(), bars).unwrap();
        let (before, after) = (verdict_on(&original), verdict_on(&rewritten));
        // Wealth is quoted from the close of day 400.
        let known = break_day - 400;
        for (one, two) in before.careers.iter().zip(&after.careers) {
            assert_eq!(one.wealth[..=known], two.wealth[..=known], "{}", one.name);
        }
        assert_ne!(before.careers[0].wealth, after.careers[0].wealth);
    }
}
