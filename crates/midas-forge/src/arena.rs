//! Runs forged and benchmark strategies side by side in the canonical engine.
//!
//! The forge learns on its own fast simulator, but nothing here is scored by
//! it. Every number that is reported comes from `SimulationEngine`, which
//! validates, executes, charges, and values these policies exactly as it does
//! the built-in ones.

use crate::{
    evolve::Brain,
    learn::{self, World},
    net,
    panel::Panel,
};
use anyhow::{Context, Result};
use midas_core::{
    MidasError,
    action::{ProposedAction, ProposedAllocation},
    agent::{
        Agent, AgentBuildContext, AgentFactory, AgentSpawnRequest, AgentState, StandardAgentFactory,
    },
    brain::{Policy, PolicyBlueprint, PolicyContext, PolicySnapshot},
    config::{Config, DateRange, DeathHandling, LearningKind, PolicyKind},
    market::MarketDataset,
    observation::Observation,
    simulation::{DatasetSplit, SimulationEngine, SimulationLifecycle},
};
use std::{ops::Range, sync::Arc};

/// A day's instruction: move `pace` of the way to `target`, or do nothing.
#[derive(Clone, Debug)]
pub struct Order {
    pub target: Vec<f64>,
    pub pace: f64,
}

/// Instructions for consecutive days, decided only from data known each day.
#[derive(Clone, Debug)]
pub struct Contender {
    pub name: String,
    pub orders: Arc<Vec<Option<Order>>>,
}

impl Contender {
    pub fn new(name: impl Into<String>, orders: Vec<Option<Order>>) -> Self {
        Self {
            name: name.into(),
            orders: Arc::new(orders),
        }
    }
}

/// How one contender fared: daily log growth and closing weights.
#[derive(Clone, Debug)]
pub struct Career {
    pub name: String,
    pub growth: Vec<f64>,
    pub weights: Vec<Vec<f64>>,
    pub turnover: f64,
    pub costs: f64,
}

#[derive(Clone)]
struct ScheduledPolicy {
    contender: Contender,
    day: usize,
}

impl Policy for ScheduledPolicy {
    fn propose_action(
        &mut self,
        _: &Observation,
        context: &PolicyContext<'_>,
    ) -> midas_core::Result<ProposedAction> {
        let order = self.contender.orders.get(self.day).ok_or_else(|| {
            MidasError::Policy(format!(
                "{} has no order for day {}",
                self.contender.name, self.day
            ))
        })?;
        self.day += 1;
        let held = context.current_allocations;
        Ok(ProposedAction::Allocation(match order {
            None => ProposedAllocation::hold(held.to_vec()),
            Some(order) => ProposedAllocation::rebalance(
                held.iter()
                    .zip(&order.target)
                    .map(|(held, target)| (held + order.pace * (target - held)).max(0.0))
                    .collect(),
            ),
        }))
    }
    fn snapshot(&self) -> midas_core::Result<PolicySnapshot> {
        Ok(PolicySnapshot::External {
            name: self.contender.name.clone(),
            state: (self.day as u64).to_le_bytes().to_vec(),
        })
    }
    fn reset_episode_state(&mut self) {
        self.day = 0;
    }
    fn policy_blueprint(&self) -> PolicyBlueprint {
        PolicyBlueprint::External {
            name: self.contender.name.clone(),
        }
    }
    fn fork(&self) -> midas_core::Result<Box<dyn Policy>> {
        Ok(Box::new(self.clone()))
    }
}

struct RosterFactory {
    roster: Vec<Contender>,
    standard: StandardAgentFactory,
}

impl AgentFactory for RosterFactory {
    fn spawn(
        &self,
        request: AgentSpawnRequest,
        context: &AgentBuildContext<'_>,
    ) -> midas_core::Result<Agent> {
        let mut agent = self.standard.spawn(request, context)?;
        let contender = self
            .roster
            .get(context.agent_id.0 as usize)
            .ok_or_else(|| MidasError::Policy("the roster has no such contender".into()))?;
        agent.policy = Box::new(ScheduledPolicy {
            contender: contender.clone(),
            day: 0,
        });
        Ok(agent)
    }
    fn restore(
        &self,
        _: AgentState,
        _: PolicySnapshot,
        _: &AgentBuildContext<'_>,
    ) -> midas_core::Result<Agent> {
        Err(MidasError::Checkpoint(
            "roster runs are replayed, not restored".into(),
        ))
    }
}

/// Run every contender over decision rows `span` in the canonical engine.
pub fn compete(
    config: &Config,
    data: &MarketDataset,
    panel: &Panel,
    span: Range<usize>,
    roster: Vec<Contender>,
) -> Result<Vec<Career>> {
    anyhow::ensure!(
        !roster.is_empty() && span.start >= 2 && span.end < panel.rows(),
        "a competition needs contenders and a day after its last decision"
    );
    let mut config = config.clone();
    config.splits.test = DateRange {
        start: panel.dates[span.start],
        end: panel.dates[span.end],
    };
    // The engine insists on ordered, disjoint splits. Only the test split runs
    // here; walk-forward learning was already kept away from it.
    for (split, date) in [
        (&mut config.splits.training, panel.dates[0]),
        (&mut config.splits.validation, panel.dates[1]),
    ] {
        *split = DateRange {
            start: date,
            end: date,
        };
    }
    config.simulation.population_size = roster.len();
    config.simulation.bankruptcy_threshold = 0.0;
    config.simulation.death_handling = DeathHandling::LeaveVacant;
    config.brain.policy = PolicyKind::Cash;
    config.learning.implementation = LearningKind::NoLearning;
    config.turnover_constraint = None;
    config.evolution.enabled = false;
    config.checkpoint.every_steps = 0;
    let names = roster.iter().map(|c| c.name.clone()).collect::<Vec<_>>();
    let mut engine = SimulationEngine::new_with_factory(
        config.clone(),
        data.clone(),
        DatasetSplit::Test,
        Box::new(RosterFactory {
            roster,
            standard: StandardAgentFactory::default(),
        }),
    )
    .context("starting the canonical engine")?;
    let mut weights = vec![Vec::with_capacity(span.len()); names.len()];
    for t in span.clone() {
        engine.run_steps(1)?;
        let prices = (0..panel.width())
            .map(|a| data.last_close(panel.dates[t + 1], midas_core::AssetId(a as u64)))
            .collect::<Vec<_>>();
        for (weights, agent) in weights.iter_mut().zip(engine.agents()) {
            weights.push(agent.portfolio.allocations(&prices)?);
        }
    }
    let report = engine.run()?;
    anyhow::ensure!(
        report.lifecycle == SimulationLifecycle::Completed
            && report.invalid_actions == 0
            && report.steps == span.len(),
        "the canonical engine did not complete cleanly: {:?}, {} invalid actions",
        report.lifecycle,
        report.invalid_actions
    );
    names
        .into_iter()
        .zip(engine.metrics.agents.values())
        .zip(weights)
        .map(|((name, metrics), weights)| {
            anyhow::ensure!(
                metrics.daily_net_worth.len() == span.len(),
                "{name} did not survive the competition"
            );
            let mut previous = config.simulation.starting_cash;
            let growth = metrics
                .daily_net_worth
                .iter()
                .map(|worth| {
                    let step = (worth / previous).ln();
                    previous = *worth;
                    step
                })
                .collect();
            Ok(Career {
                name,
                growth,
                weights,
                turnover: metrics.turnover,
                costs: metrics.commission + metrics.spread_cost + metrics.slippage_cost,
            })
        })
        .collect()
}

/// Average the hive's daily trades: each member moves its own share of the
/// book at its own pace.
pub fn hive_orders(world: &World<'_>, hive: &[Brain], span: Range<usize>) -> Vec<Option<Order>> {
    let members = hive
        .iter()
        .map(|brain| {
            (
                learn::intentions(world, &brain.parameters, span.clone()),
                net::pace(&brain.parameters),
            )
        })
        .collect::<Vec<_>>();
    let slots = world.panel.width() + 1;
    let total = members.iter().map(|(_, pace)| pace).sum::<f64>();
    (0..span.len())
        .map(|day| {
            let mut target = vec![0.0; slots];
            for (intentions, pace) in &members {
                for (slot, value) in target.iter_mut().zip(&intentions[day * slots..]) {
                    *slot += pace / total * value;
                }
            }
            Some(Order {
                target,
                pace: total / members.len() as f64,
            })
        })
        .collect()
}

/// Pool several independent hives into one.
pub fn pool_orders(hives: &[Vec<Option<Order>>]) -> Vec<Option<Order>> {
    let days = hives.first().map_or(0, Vec::len);
    (0..days)
        .map(|day| {
            let orders = hives
                .iter()
                .filter_map(|hive| hive[day].as_ref())
                .collect::<Vec<_>>();
            let total = orders.iter().map(|order| order.pace).sum::<f64>();
            let mut target = vec![0.0; orders.first()?.target.len()];
            for order in &orders {
                for (slot, value) in target.iter_mut().zip(&order.target) {
                    *slot += order.pace / total * value;
                }
            }
            Some(Order {
                target,
                pace: total / orders.len() as f64,
            })
        })
        .collect()
}

/// Split the money: `conviction` follows one plan and the rest the other.
pub fn blend(
    bold: &[Option<Order>],
    safe: &[Option<Order>],
    conviction: f64,
) -> Vec<Option<Order>> {
    let share = |order: &Option<Order>, part: f64| {
        order.as_ref().map(|order| Order {
            target: order.target.clone(),
            pace: 2.0 * part * order.pace,
        })
    };
    if conviction <= 0.0 {
        return safe.to_vec();
    }
    pool_orders(&[
        bold.iter().map(|o| share(o, conviction)).collect(),
        safe.iter().map(|o| share(o, 1.0 - conviction)).collect(),
    ])
}

/// Hold every live asset equally, rebalanced daily.
pub fn basket_orders(world: &World<'_>, span: Range<usize>) -> Vec<Option<Order>> {
    let width = world.panel.width();
    span.map(|t| {
        let live = world.panel.live_row(t);
        let count = live.iter().filter(|live| **live).count();
        let mut target = vec![0.0; width + 1];
        for (weight, live) in target[1..].iter_mut().zip(live) {
            if *live {
                *weight = 1.0 / count as f64;
            }
        }
        if count == 0 {
            target[0] = 1.0;
        }
        Some(Order { target, pace: 1.0 })
    })
    .collect()
}

pub const BASKET: &str = "Equal weight, rebalanced daily";

/// Simple strategies that any claim of skill has to beat.
pub fn yardsticks(world: &World<'_>, benchmark: &str, span: Range<usize>) -> Vec<Contender> {
    let panel = world.panel;
    let width = panel.width();
    let live = |t: usize| {
        (0..width)
            .filter(|a| panel.live[t * width + a])
            .collect::<Vec<_>>()
    };
    let even = |members: &[usize]| {
        let mut target = vec![0.0; width + 1];
        for a in members {
            target[a + 1] = 1.0 / members.len() as f64;
        }
        if members.is_empty() {
            target[0] = 1.0;
        }
        target
    };
    let sense = |t: usize, a: usize, index: usize| {
        world.features.values[(t * width + a) * crate::features::COUNT + index]
    };
    let hold = |target: Vec<f64>| {
        let mut orders = vec![None; span.len()];
        orders[0] = Some(Order { target, pace: 1.0 });
        orders
    };
    let daily = |pace: f64, choose: &dyn Fn(usize) -> Vec<f64>| {
        span.clone()
            .map(|t| {
                Some(Order {
                    target: choose(t),
                    pace,
                })
            })
            .collect::<Vec<_>>()
    };
    let mut roster = vec![
        Contender::new(BASKET, basket_orders(world, span.clone())),
        Contender::new("Equal weight, never touched", hold(even(&live(span.start)))),
        Contender::new(
            "Inverse volatility",
            daily(0.1, &|t| {
                let mut target = vec![0.0; width + 1];
                let members = live(t);
                if members.is_empty() {
                    target[0] = 1.0;
                }
                let calm = |a: usize| f64::from(-0.7 * sense(t, a, 11)).exp();
                let total = members.iter().map(|a| calm(*a)).sum::<f64>();
                for a in members {
                    target[a + 1] = calm(a) / total;
                }
                target
            }),
        ),
        Contender::new(
            "Momentum, top quarter",
            daily(0.05, &|t| {
                let mut members = live(t);
                members.sort_by(|x, y| sense(t, *y, 6).total_cmp(&sense(t, *x, 6)));
                members.truncate(width.div_ceil(4));
                even(&members)
            }),
        ),
        Contender::new("Cash", {
            let mut cash = vec![0.0; width + 1];
            cash[0] = 1.0;
            hold(cash)
        }),
    ];
    if let Some(a) = panel.assets.iter().position(|asset| asset == benchmark) {
        roster.push(Contender::new(
            format!("{benchmark}, buy and hold"),
            hold(even(&[a])),
        ));
    }
    roster
}
