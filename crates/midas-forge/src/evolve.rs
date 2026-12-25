//! Artificial life: a population that learns within lifetimes and is selected
//! between them.
//!
//! Gradients only ever see the schooling span. Selection only ever sees the
//! proving span that follows it. Neither sees anything later.

use crate::{
    learn::{self, Adam, Genes, Judgement, World},
    net::{self, WEIGHT_BLOCKS},
};
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::ops::Range;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct EvolutionConfig {
    pub population: usize,
    pub generations: usize,
    /// Gradient steps in each generation of a brain's life.
    pub lessons: usize,
    /// Windows averaged in each gradient step.
    pub windows: usize,
    /// Trading days in each window.
    pub window_days: usize,
    /// Trading days held back from gradients and used only for selection.
    pub proving_days: usize,
    /// Share of the population replaced after each generation.
    pub mortality: f64,
    /// Chance that a vacancy goes to an unrelated newborn.
    pub immigration: f64,
    /// Members of the final hive.
    pub hive: usize,
    /// Final lessons over schooling and proving spans together.
    pub graduation: usize,
    /// The world's own taste, applied equally to everyone at selection.
    pub fear: f64,
    pub envy: f64,
}

impl Default for EvolutionConfig {
    fn default() -> Self {
        Self {
            population: 24,
            generations: 8,
            lessons: 40,
            windows: 4,
            window_days: 126,
            proving_days: 378,
            mortality: 0.25,
            immigration: 0.15,
            hive: 8,
            graduation: 40,
            fear: 4.0,
            envy: 0.5,
        }
    }
}

impl EvolutionConfig {
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.population >= 4
                && self.generations > 0
                && self.lessons > 0
                && self.windows > 0
                && self.window_days >= 20
                && self.proving_days >= 60
                && (1..=self.population).contains(&self.hive),
            "evolution sizes are out of range"
        );
        anyhow::ensure!(
            (0.0..=0.5).contains(&self.mortality)
                && (0.0..=1.0).contains(&self.immigration)
                && self.fear >= 0.0
                && (0.0..=1.0).contains(&self.envy),
            "evolution rates are out of range"
        );
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Brain {
    pub id: u64,
    pub lineage: u64,
    pub parents: Vec<u64>,
    pub born: usize,
    pub genes: Genes,
    pub parameters: Vec<f32>,
    pub fitness: f64,
    adam: Adam,
}

/// One brain in one generation, for the fossil record.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Fossil {
    pub generation: usize,
    pub id: u64,
    pub lineage: u64,
    pub parents: Vec<u64>,
    pub fitness: f64,
    pub pace: f64,
    pub genes: Genes,
    pub died: bool,
    pub hive: bool,
}

pub struct Outcome {
    pub hive: Vec<Brain>,
    /// Daily growth of the hive above the basket on the proving days, before
    /// graduation let it learn from them.
    pub lead: Vec<f64>,
    pub fossils: Vec<Fossil>,
    pub brains_judged: usize,
}

struct Nursery<'a> {
    seed: u64,
    next_id: u64,
    rng: &'a mut ChaCha8Rng,
}

impl Nursery<'_> {
    fn founder(&mut self, born: usize) -> Brain {
        let genes = random_genes(self.rng);
        let id = self.claim();
        let mut rng = stream(self.seed, 1, id);
        Brain {
            id,
            lineage: id,
            parents: Vec::new(),
            born,
            genes,
            parameters: net::random_parameters(genes.conviction, genes.pace, &mut rng),
            fitness: f64::NEG_INFINITY,
            adam: Adam::default(),
        }
    }

    /// Temperament is recombined from both parents. Learned weights come from
    /// the fitter one, blended only between kin, because independently trained
    /// networks do not share a coordinate system.
    fn child(&mut self, fitter: &Brain, other: &Brain, born: usize) -> Brain {
        let id = self.claim();
        let mut parameters = fitter.parameters.clone();
        if fitter.lineage == other.lineage && fitter.id != other.id {
            let share = self.rng.gen_range(0.2..0.5_f32);
            for (value, other) in parameters.iter_mut().zip(&other.parameters) {
                *value += share * (other - *value);
            }
        }
        for block in WEIGHT_BLOCKS {
            let scale = rms(&parameters[block.clone()]) * 0.05;
            for value in &mut parameters[block] {
                *value += scale * normal(self.rng);
            }
        }
        Brain {
            id,
            lineage: fitter.lineage,
            parents: vec![fitter.id, other.id],
            born,
            genes: recombine(&fitter.genes, &other.genes, self.rng),
            parameters,
            fitness: f64::NEG_INFINITY,
            adam: Adam::default(),
        }
    }

    fn claim(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id - 1
    }
}

/// Evolve a hive using only rows inside `span`.
pub fn evolve(
    world: &World<'_>,
    span: Range<usize>,
    config: &EvolutionConfig,
    seed: u64,
    mut progress: impl FnMut(usize, &[Brain]),
) -> anyhow::Result<Outcome> {
    config.validate()?;
    let proving = span.end.saturating_sub(config.proving_days)..span.end;
    let schooling = span.start..proving.start;
    anyhow::ensure!(
        schooling.len() >= 2 * config.window_days,
        "only {} days of schooling remain before the proving span; {} are needed",
        schooling.len(),
        2 * config.window_days
    );
    let law = Judgement {
        fear: config.fear,
        envy: config.envy,
    };
    let basket = learn::basket(world, proving.clone());
    let shape = (config.lessons, config.windows, config.window_days);
    let mut rng = stream(seed, 0, 0);
    let mut nursery = Nursery {
        seed,
        next_id: 0,
        rng: &mut rng,
    };
    let mut population = (0..config.population)
        .map(|_| nursery.founder(0))
        .collect::<Vec<_>>();
    let mut fossils = Vec::new();
    for generation in 0..config.generations {
        population.par_iter_mut().for_each(|brain| {
            let mut rng = stream(seed, 2 + generation as u64, brain.id);
            learn::live_and_learn(
                world,
                &mut brain.parameters,
                &mut brain.adam,
                &brain.genes,
                schooling.clone(),
                shape,
                &mut rng,
            );
            brain.fitness = law.score(
                &learn::act(world, &brain.parameters, proving.clone()),
                &basket,
            );
            if !brain.fitness.is_finite() {
                brain.fitness = f64::NEG_INFINITY;
            }
        });
        population.sort_by(|a, b| b.fitness.total_cmp(&a.fitness).then(a.id.cmp(&b.id)));
        progress(generation, &population);
        let last = generation + 1 == config.generations;
        let deaths = if last {
            0
        } else {
            (config.mortality * config.population as f64).round() as usize
        };
        let survivors = population.len() - deaths;
        fossils.extend(population.iter().enumerate().map(|(rank, brain)| Fossil {
            generation,
            id: brain.id,
            lineage: brain.lineage,
            parents: brain.parents.clone(),
            fitness: brain.fitness,
            pace: net::pace(&brain.parameters),
            genes: brain.genes,
            died: rank >= survivors,
            hive: false,
        }));
        population.truncate(survivors);
        let born = generation + 1;
        let children = (0..deaths)
            .map(|_| {
                if nursery.rng.gen_bool(config.immigration) {
                    return nursery.founder(born);
                }
                // The population is sorted, so the lowest index is the fittest.
                let mut pick = || {
                    (0..3)
                        .map(|_| nursery.rng.gen_range(0..survivors))
                        .min()
                        .unwrap_or(0)
                };
                let (one, two) = (pick(), pick());
                nursery.child(&population[one.min(two)], &population[one.max(two)], born)
            })
            .collect::<Vec<_>>();
        population.extend(children);
    }
    let brains_judged = nursery.next_id as usize;
    let mut hive = choose_hive(population, config.hive);
    let lead = daily_lead(world, &hive, proving, &basket);
    for fossil in fossils
        .iter_mut()
        .filter(|fossil| fossil.generation + 1 == config.generations)
    {
        fossil.hive = hive.iter().any(|brain| brain.id == fossil.id);
    }
    hive.par_iter_mut().for_each(|brain| {
        let mut rng = stream(seed, 1_000_000, brain.id);
        learn::live_and_learn(
            world,
            &mut brain.parameters,
            &mut brain.adam,
            &brain.genes,
            span.clone(),
            (config.graduation, config.windows, config.window_days),
            &mut rng,
        );
    });
    Ok(Outcome {
        hive,
        lead,
        fossils,
        brains_judged,
    })
}

/// Average daily growth of `brains` above the basket.
fn daily_lead(world: &World<'_>, brains: &[Brain], span: Range<usize>, basket: &[f64]) -> Vec<f64> {
    let lives = brains
        .par_iter()
        .map(|brain| learn::act(world, &brain.parameters, span.clone()))
        .collect::<Vec<_>>();
    basket
        .iter()
        .enumerate()
        .map(|(day, basket)| {
            lives.iter().map(|life| life[day]).sum::<f64>() / lives.len() as f64 - basket
        })
        .collect()
}

/// The fittest brains, with no lineage holding more than half of the seats
/// while an unrelated candidate remains.
fn choose_hive(population: Vec<Brain>, seats: usize) -> Vec<Brain> {
    let limit = seats.div_ceil(2);
    let (mut hive, mut spare) = (Vec::<Brain>::new(), Vec::new());
    for brain in population {
        let kin = hive.iter().filter(|b| b.lineage == brain.lineage).count();
        if hive.len() < seats && kin < limit {
            hive.push(brain);
        } else {
            spare.push(brain);
        }
    }
    let missing = seats - hive.len();
    hive.extend(spare.into_iter().take(missing));
    hive
}

/// Untrained founders: what the same body plan does with no learning at all.
pub fn untrained(count: usize, seed: u64) -> Vec<Vec<f32>> {
    (0..count as u64)
        .map(|index| {
            let mut rng = stream(seed, 2_000_000, index);
            let genes = random_genes(&mut rng);
            net::random_parameters(genes.conviction, genes.pace, &mut rng)
        })
        .collect()
}

/// (low, high, geometric) range of each gene, in declaration order.
const RANGES: [(f32, f32, bool); 8] = [
    (5e-4, 8e-3, true),
    (1.0, 12.0, true),
    (0.0, 1.0, false),
    (0.02, 0.5, true),
    (0.2, 2.0, true),
    (0.0, 0.4, false),
    (0.0, 0.5, false),
    (0.01, 0.5, true),
];

fn encode(genes: &Genes) -> [f32; 8] {
    [
        genes.curiosity,
        genes.fear,
        genes.envy,
        genes.pace,
        genes.conviction,
        genes.forgetting,
        genes.blindness,
        genes.humility,
    ]
}

fn decode(values: [f32; 8]) -> Genes {
    let [
        curiosity,
        fear,
        envy,
        pace,
        conviction,
        forgetting,
        blindness,
        humility,
    ] = values;
    Genes {
        curiosity,
        fear,
        envy,
        pace,
        conviction,
        forgetting,
        blindness,
        humility,
    }
}

fn random_genes(rng: &mut ChaCha8Rng) -> Genes {
    decode(RANGES.map(|(low, high, geometric)| {
        let draw = rng.gen_range(0.0..1.0_f32);
        if geometric {
            low * (high / low).powf(draw)
        } else {
            low + (high - low) * draw
        }
    }))
}

fn recombine(one: &Genes, two: &Genes, rng: &mut ChaCha8Rng) -> Genes {
    let (one, two) = (encode(one), encode(two));
    let mut values = [0.0; 8];
    for (index, (low, high, geometric)) in RANGES.into_iter().enumerate() {
        let inherited = *[one[index], two[index]].choose(rng).expect("two parents");
        let noise = normal(rng);
        values[index] = if geometric {
            inherited * (0.2 * noise).exp()
        } else {
            inherited + 0.08 * (high - low) * noise
        }
        .clamp(low, high);
    }
    decode(values)
}

fn normal(rng: &mut ChaCha8Rng) -> f32 {
    StandardNormal.sample(rng)
}

fn rms(values: &[f32]) -> f32 {
    (values.iter().map(|v| v * v).sum::<f32>() / values.len() as f32).sqrt()
}

/// Independent stream per purpose and owner, so results do not depend on how
/// work is scheduled across threads.
pub fn stream(seed: u64, purpose: u64, owner: u64) -> ChaCha8Rng {
    let mut hasher = blake3::Hasher::new();
    for part in [seed, purpose, owner] {
        hasher.update(&part.to_le_bytes());
    }
    ChaCha8Rng::from_seed(*hasher.finalize().as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{control, features::Features, panel::Panel};

    fn small() -> EvolutionConfig {
        EvolutionConfig {
            population: 8,
            generations: 3,
            lessons: 8,
            windows: 2,
            window_days: 60,
            proving_days: 120,
            hive: 3,
            graduation: 4,
            ..EvolutionConfig::default()
        }
    }

    #[test]
    fn evolution_is_deterministic_and_never_reads_beyond_its_span() {
        let data = control::trending(5, 600, 11).unwrap();
        let panel = Panel::new(&data, 30).unwrap();
        let run = |panel: &Panel| {
            let features = Features::new(panel);
            let world = World {
                panel,
                features: &features,
                cost: 0.001,
            };
            evolve(&world, 60..450, &small(), 5, |_, _| {}).unwrap()
        };
        let first = run(&panel);
        // Scramble everything that happens after the span ends.
        let mut altered = panel.clone();
        let cells = 450 * panel.width();
        for value in altered.overnight[cells..]
            .iter_mut()
            .chain(&mut altered.intraday[cells..])
        {
            *value = 0.5;
        }
        for value in &mut altered.close[451 * panel.width()..] {
            *value *= 3.0;
        }
        let second = run(&altered);
        assert_eq!(first.hive.len(), 3);
        assert_eq!(first.brains_judged, second.brains_judged);
        for (one, two) in first.hive.iter().zip(&second.hive) {
            assert_eq!(one.id, two.id);
            assert_eq!(one.parameters, two.parameters);
        }
    }

    #[test]
    fn lineages_descend_from_recorded_parents() {
        let data = control::trending(4, 500, 2).unwrap();
        let panel = Panel::new(&data, 30).unwrap();
        let features = Features::new(&panel);
        let world = World {
            panel: &panel,
            features: &features,
            cost: 0.001,
        };
        let outcome = evolve(&world, 60..450, &small(), 8, |_, _| {}).unwrap();
        let lineage = outcome
            .fossils
            .iter()
            .map(|fossil| (fossil.id, fossil.lineage))
            .collect::<std::collections::BTreeMap<_, _>>();
        assert!(outcome.fossils.iter().any(|f| !f.parents.is_empty()));
        for fossil in &outcome.fossils {
            match fossil.parents.first() {
                Some(parent) => assert_eq!(lineage[parent], fossil.lineage),
                None => assert_eq!(fossil.lineage, fossil.id),
            }
        }
    }
}
