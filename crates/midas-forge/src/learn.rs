//! One lifetime of learning: exact gradients of risk-adjusted log growth.

use crate::{
    features::{self, Features},
    net::{self, PACE, PARAMETERS, WEIGHT_BLOCKS, Workspace},
    panel::Panel,
    portfolio::{self, Course},
};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::ops::Range;

pub const YEAR: f64 = 252.0;

/// Heritable temperament. Weights are learned; these are only inherited,
/// recombined, and mutated.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Genes {
    /// Adam step size.
    pub curiosity: f32,
    /// Penalty on the variance of growth.
    pub fear: f32,
    /// How much growth is judged against the basket instead of against zero.
    pub envy: f32,
    /// Birth value of the daily fraction of the gap to target that is traded.
    pub pace: f32,
    /// Spread of the scores a newborn assigns; higher concentrates sooner.
    pub conviction: f32,
    /// Share of encoder units silenced during each lesson.
    pub forgetting: f32,
    /// Share of the universe hidden during each lesson.
    pub blindness: f32,
    /// Decoupled weight decay.
    pub humility: f32,
}

/// Everything a brain can perceive and everything that can happen to it.
pub struct World<'a> {
    pub panel: &'a Panel,
    pub features: &'a Features,
    /// Cost per unit of traded notional.
    pub cost: f64,
}

/// Risk-adjusted growth, annualised: mean excess minus half `fear` variance.
#[derive(Clone, Copy, Debug)]
pub struct Judgement {
    pub fear: f64,
    pub envy: f64,
}

impl Judgement {
    pub fn score(&self, growth: &[f64], basket: &[f64]) -> f64 {
        self.evaluate(growth, basket).0
    }

    /// The score and its derivative with respect to each day's log growth.
    pub fn evaluate(&self, growth: &[f64], basket: &[f64]) -> (f64, Vec<f64>) {
        let days = growth.len() as f64;
        let excess = growth
            .iter()
            .zip(basket)
            .map(|(growth, basket)| growth - self.envy * basket)
            .collect::<Vec<_>>();
        let mean = excess.iter().sum::<f64>() / days;
        let variance = excess.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / days;
        let slope = excess
            .iter()
            .map(|x| YEAR / days * (1.0 - self.fear * (x - mean)))
            .collect();
        (YEAR * (mean - 0.5 * self.fear * variance), slope)
    }
}

#[derive(Clone, Debug)]
pub struct Adam {
    first: Vec<f32>,
    second: Vec<f32>,
    step: i32,
}

impl Default for Adam {
    fn default() -> Self {
        Self {
            first: vec![0.0; PARAMETERS],
            second: vec![0.0; PARAMETERS],
            step: 0,
        }
    }
}

impl Adam {
    fn ascend(&mut self, parameters: &mut [f32], gradient: &mut [f32], genes: &Genes) {
        let norm = gradient.iter().map(|g| g * g).sum::<f32>().sqrt();
        if !norm.is_finite() {
            return;
        }
        if norm > 1.0 {
            gradient.iter_mut().for_each(|g| *g /= norm);
        }
        self.step += 1;
        let (one, two) = (
            1.0 - 0.9_f32.powi(self.step),
            1.0 - 0.999_f32.powi(self.step),
        );
        for block in WEIGHT_BLOCKS {
            for value in &mut parameters[block] {
                *value -= genes.curiosity * genes.humility * *value;
            }
        }
        for index in 0..parameters.len() {
            let g = gradient[index];
            self.first[index] = 0.9 * self.first[index] + 0.1 * g;
            self.second[index] = 0.999 * self.second[index] + 0.001 * g * g;
            parameters[index] += genes.curiosity * (self.first[index] / one)
                / ((self.second[index] / two).sqrt() + 1e-8);
        }
        parameters[PACE] = parameters[PACE].clamp(-5.0, 2.0);
    }
}

/// One stretch of history to learn from.
pub struct Lesson<'a> {
    pub window: Range<usize>,
    pub judgement: Judgement,
    /// Assets the brain is allowed to see this time.
    pub visible: &'a [bool],
}

/// The objective over one lesson and its exact gradient.
pub fn lesson(
    world: &World<'_>,
    parameters: &[f32],
    Lesson {
        window,
        judgement,
        visible,
    }: Lesson<'_>,
    dropout: Option<(f32, &mut ChaCha8Rng)>,
    workspace: &mut Workspace,
    gradient: &mut [f32],
) -> f64 {
    let width = world.panel.width();
    let senses = world.features.rows(window.clone());
    let live = window
        .clone()
        .flat_map(|t| {
            world
                .panel
                .live_row(t)
                .iter()
                .zip(visible)
                .map(|(live, visible)| *live && *visible)
        })
        .collect::<Vec<_>>();
    workspace.forward(parameters, senses, &live, width, dropout);
    let course = Course::new(world.panel, window.clone(), world.cost);
    let pace = vec![net::pace(parameters); window.len()];
    // Begin fully formed so that the first day is not all entry cost.
    let start = workspace.target[..=width].to_vec();
    let tape = portfolio::follow(&course, &workspace.target, &pace, &start);
    let basket = window
        .clone()
        .zip(live.chunks_exact(width))
        .map(|(t, live)| world.panel.basket_log_growth(t, live))
        .collect::<Vec<_>>();
    let (score, slope) = judgement.evaluate(&tape.log_growth, &basket);
    let (mut target_gradient, pace_gradient, start_gradient) =
        portfolio::reverse(&course, &tape, &workspace.target, &pace, &start, &slope);
    for (slot, slope) in target_gradient.iter_mut().zip(start_gradient) {
        *slot += slope;
    }
    workspace.backward(parameters, senses, &live, &target_gradient, gradient);
    let pace = pace[0];
    gradient[PACE] += (pace_gradient.iter().sum::<f64>() * pace * (1.0 - pace)) as f32;
    score
}

/// Learn from random windows inside `span`.
pub fn live_and_learn(
    world: &World<'_>,
    parameters: &mut [f32],
    adam: &mut Adam,
    genes: &Genes,
    span: Range<usize>,
    (steps, windows, days): (usize, usize, usize),
    rng: &mut ChaCha8Rng,
) {
    let days = days.min(span.len());
    let mut workspace = Workspace::default();
    let judgement = Judgement {
        fear: f64::from(genes.fear),
        envy: f64::from(genes.envy),
    };
    for _ in 0..steps {
        let mut gradient = vec![0.0_f32; PARAMETERS];
        for _ in 0..windows {
            let first = rng.gen_range(span.start..=span.end - days);
            let mut visible = (0..world.panel.width())
                .map(|_| rng.gen_range(0.0..1.0_f32) >= genes.blindness)
                .collect::<Vec<_>>();
            if visible.iter().filter(|visible| **visible).count() < 2 {
                visible.fill(true);
            }
            lesson(
                world,
                parameters,
                Lesson {
                    window: first..first + days,
                    judgement,
                    visible: &visible,
                },
                Some((genes.forgetting, rng)),
                &mut workspace,
                &mut gradient,
            );
        }
        gradient.iter_mut().for_each(|g| *g /= windows as f32);
        adam.ascend(parameters, &mut gradient, genes);
    }
}

/// Target weights a brain names on each day of `span`, cash first.
pub fn intentions(world: &World<'_>, parameters: &[f32], span: Range<usize>) -> Vec<f64> {
    let mut workspace = Workspace::default();
    let width = world.panel.width();
    workspace.forward(
        parameters,
        world.features.rows(span.clone()),
        &world.panel.live[span.start * width..span.end * width],
        width,
        None,
    );
    workspace.target
}

/// Daily log growth of acting on those intentions from an all-cash start.
pub fn act(world: &World<'_>, parameters: &[f32], span: Range<usize>) -> Vec<f64> {
    let target = intentions(world, parameters, span.clone());
    let pace = vec![net::pace(parameters); span.len()];
    let mut start = vec![0.0; world.panel.width() + 1];
    start[0] = 1.0;
    let course = Course::new(world.panel, span, world.cost);
    portfolio::follow(&course, &target, &pace, &start).log_growth
}

pub fn basket(world: &World<'_>, span: Range<usize>) -> Vec<f64> {
    span.map(|t| world.panel.basket_log_growth(t, world.panel.live_row(t)))
        .collect()
}

const _: () = assert!(features::COUNT == features::NAMES.len());

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control;
    use rand::SeedableRng;

    /// The whole claim of this crate: the hand-derived gradient, through the
    /// network, the softmax, trading costs, drift, and the risk penalty, equals
    /// a numerical derivative of the simulated objective.
    #[test]
    fn gradient_matches_finite_differences() {
        let data = control::trending(5, 260, 3).unwrap();
        let panel = Panel::new(&data, 30).unwrap();
        let features = Features::new(&panel);
        let world = World {
            panel: &panel,
            features: &features,
            cost: 0.002,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(9);
        let parameters = net::random_parameters(1.0, 0.3, &mut rng);
        let judgement = Judgement {
            fear: 5.0,
            envy: 0.4,
        };
        let visible = [true, true, false, true, true];
        let mut workspace = Workspace::default();
        let mut score = |parameters: &[f32], gradient: &mut [f32]| {
            lesson(
                &world,
                parameters,
                Lesson {
                    window: 60..190,
                    judgement,
                    visible: &visible,
                },
                None,
                &mut workspace,
                gradient,
            )
        };
        let mut exact = vec![0.0; PARAMETERS];
        score(&parameters, &mut exact);
        // Directional derivatives average out f32 rounding in single entries.
        for block in [
            0..PARAMETERS,
            WEIGHT_BLOCKS[0].clone(),
            WEIGHT_BLOCKS[1].clone(),
            WEIGHT_BLOCKS[2].clone(),
            WEIGHT_BLOCKS[3].clone(),
            WEIGHT_BLOCKS[4].clone(),
            PACE..PARAMETERS,
        ] {
            let norm = exact[block.clone()]
                .iter()
                .map(|g| g * g)
                .sum::<f32>()
                .sqrt();
            assert!(norm > 1e-4, "block {block:?} receives no gradient");
            let shifted = |distance: f32| {
                let mut moved = parameters.clone();
                for index in block.clone() {
                    moved[index] += distance * exact[index] / norm;
                }
                moved
            };
            let step = 5e-3;
            let mut scratch = vec![0.0; PARAMETERS];
            let numeric = (score(&shifted(step), &mut scratch)
                - score(&shifted(-step), &mut scratch))
                / (2.0 * f64::from(step));
            let relative = (numeric - f64::from(norm)).abs() / f64::from(norm);
            assert!(
                relative < 0.01,
                "block {block:?}: exact {norm}, numeric {numeric}"
            );
        }
    }
}
