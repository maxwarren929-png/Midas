//! The closed economy.
//!
//! Wealth is energy. It enters only as fruit and as interest on stored energy,
//! and leaves only as the cost of living and of trading. Everything else moves
//! it from one creature to another. Shares in the plants are never made or
//! destroyed, and nobody can owe.

use crate::{
    brain::{Brain, MOST_INVESTED, PLANTS, SENSES, Sense, Senses, Temper},
    chance::Chance,
};

/// Market calls in a day: one in the morning and one in the evening.
pub const CALLS_PER_DAY: usize = 2;
pub const DAYS_PER_YEAR: usize = 252;
const CALLS_PER_YEAR: f64 = (CALLS_PER_DAY * DAYS_PER_YEAR) as f64;
const SHARES: f64 = 100.0;
/// Fewest creatures that arrive when a world would otherwise be empty.
const COLONISTS: usize = 12;
/// Calls over which each trend sense averages prices.
const SPANS: [f64; 3] = [10.0, 80.0, 504.0];

#[derive(Clone, Debug, PartialEq)]
pub struct Climate {
    /// Fruit a year from all plants together, in the wealth of one newborn.
    pub fruit: f64,
    /// Daily shock to each plant's crop, as a share.
    pub weather: f64,
    /// Yearly interest on stored wealth.
    pub interest: f64,
    /// Yearly cost of staying alive, in the wealth of one newborn.
    pub living: f64,
    /// Share of every trade that is lost.
    pub fee: f64,
    /// Scales every inherited change. Zero stops evolution.
    pub mutation: f64,
    /// Chance that a child is a stranger with a random brain.
    pub strangers: f64,
}

impl Default for Climate {
    fn default() -> Self {
        Self {
            fruit: 30.0,
            weather: 0.01,
            interest: 0.08,
            living: 0.12,
            fee: 0.001,
            mutation: 1.0,
            strangers: 0.02,
        }
    }
}

/// Wealth at which a creature splits in two, and below which it starves.
pub const SPLITS_AT: f64 = 2.0;
pub const STARVES_AT: f64 = 0.2;

#[derive(Clone, Debug, PartialEq)]
pub struct Creature {
    pub id: u64,
    pub parent: u64,
    /// The first settler this creature descends from.
    pub line: u64,
    /// Splits between that settler and this creature.
    pub generation: u32,
    pub born: u64,
    pub brain: Brain,
    pub temper: Temper,
    pub cash: f64,
    pub shares: [f64; PLANTS],
}

impl Creature {
    pub fn wealth(&self, prices: &[f64; PLANTS]) -> f64 {
        self.cash + dot(&self.shares, prices)
    }
}

/// An outsider. It trades at the same prices and pays the same fees, but does
/// not eat, split, or die.
#[derive(Clone, Debug, PartialEq)]
pub struct Guest {
    pub cash: f64,
    pub shares: [f64; PLANTS],
    /// Share of its wealth to hold in each plant after the next call. Without a
    /// plan it does not trade.
    pub plan: Option<[f64; PLANTS]>,
}

impl Guest {
    pub fn wealth(&self, prices: &[f64; PLANTS]) -> f64 {
        self.cash + dot(&self.shares, prices)
    }

    /// Trade to the plan. Returns the fee.
    fn trade(&mut self, prices: &[f64; PLANTS], fee: f64) -> f64 {
        let Some(plan) = self.plan.take() else {
            return 0.0;
        };
        settle(&mut self.cash, &mut self.shares, &plan, prices, fee).1
    }

    /// Fruit and interest for one call.
    fn earn(&mut self, fruit: &[f64; PLANTS], interest: f64) -> (f64, f64) {
        let earned = (dot(&self.shares, fruit), self.cash * interest);
        self.cash += earned.0 + earned.1;
        earned
    }

    /// Live through one call that has already happened, too small to have
    /// changed anything.
    pub fn follow(&mut self, world: &World) {
        self.trade(&world.prices(), world.climate.fee);
        self.earn(&world.fruit(), world.climate.interest / CALLS_PER_YEAR);
    }
}

/// Everything that ever entered or left. It must explain all the cash there is.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ledger {
    pub founding: f64,
    pub fruit: f64,
    pub interest: f64,
    pub living: f64,
    pub fees: f64,
}

impl Ledger {
    pub fn balance(&self) -> f64 {
        self.founding + self.fruit + self.interest - self.living - self.fees
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Plant {
    price: f64,
    /// Log of this plant's crop relative to normal.
    crop: f64,
    averages: [f64; SPANS.len()],
    jolt: f64,
    calm: f64,
    usual: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct World {
    pub climate: Climate,
    pub creatures: Vec<Creature>,
    pub guest: Option<Guest>,
    pub ledger: Ledger,
    pub births: u64,
    pub deaths: u64,
    /// Times everyone died and strangers had to start again.
    pub extinctions: u64,
    /// Market calls so far.
    pub now: u64,
    /// Notional traded at the last call.
    pub traded: [f64; PLANTS],
    plants: [Plant; PLANTS],
    /// Remains of the dead: sold at the next call, then shared by the living.
    soil: ([f64; PLANTS], f64),
    chance: Chance,
    next_id: u64,
}

impl World {
    pub fn new(climate: Climate, settlers: usize, seed: u64) -> Self {
        let mut chance = Chance::new(seed);
        let settlers = settlers.max(COLONISTS);
        let shares = SHARES / settlers as f64;
        // Settlers arrive with half of their wealth in the plants.
        let (price, cash) = (settlers as f64 / (2.0 * PLANTS as f64 * SHARES), 0.5);
        let creatures = (0..settlers as u64)
            .map(|id| settler(id, 0, cash, [shares; PLANTS], &mut chance))
            .collect::<Vec<_>>();
        let level = libm::log(price);
        Self {
            ledger: Ledger {
                founding: cash * settlers as f64,
                ..Ledger::default()
            },
            births: 0,
            deaths: 0,
            extinctions: 0,
            now: 0,
            traded: [0.0; PLANTS],
            plants: [(); PLANTS].map(|()| Plant {
                price,
                crop: 0.0,
                averages: [level; SPANS.len()],
                jolt: 0.0,
                calm: 0.01,
                usual: 0.01,
            }),
            soil: ([0.0; PLANTS], 0.0),
            chance,
            next_id: settlers as u64,
            climate,
            creatures,
            guest: None,
        }
    }

    pub fn prices(&self) -> [f64; PLANTS] {
        [0, 1, 2, 3].map(|plant| self.plants[plant].price)
    }

    /// Fruit paid on each share at one call.
    pub fn fruit(&self) -> [f64; PLANTS] {
        let usual = self.climate.fruit / CALLS_PER_YEAR / PLANTS as f64 / SHARES;
        self.crops().map(|crop| usual * crop)
    }

    /// Each plant's crop relative to a usual one.
    pub fn crops(&self) -> [f64; PLANTS] {
        [0, 1, 2, 3].map(|plant| libm::exp(self.plants[plant].crop))
    }

    pub fn cash(&self) -> f64 {
        let guest = self.guest.as_ref().map_or(0.0, |guest| guest.cash);
        self.creatures.iter().map(|c| c.cash).sum::<f64>() + self.soil.1 + guest
    }

    pub fn shares(&self) -> [f64; PLANTS] {
        let mut total = self.soil.0;
        for creature in &self.creatures {
            add(&mut total, &creature.shares);
        }
        if let Some(guest) = &self.guest {
            add(&mut total, &guest.shares);
        }
        total
    }

    /// Wealth held in each niche, in the order of [`Niche::ALL`](crate::brain::Niche::ALL).
    pub fn niches(&self) -> [f64; 5] {
        let prices = self.prices();
        let mut held = [0.0; 5];
        for creature in &self.creatures {
            held[creature.temper.niche() as usize] += creature.wealth(&prices);
        }
        held
    }

    fn senses(&self) -> [Senses; PLANTS] {
        let fruit = self.fruit();
        let mut all = [[0.0; SENSES]; PLANTS];
        for ((senses, plant), fruit) in all.iter_mut().zip(&self.plants).zip(fruit) {
            let level = libm::log(plant.price);
            let trend = |span: usize| {
                (level - plant.averages[span]) / (plant.calm * libm::sqrt(SPANS[span]))
            };
            let yearly = fruit * CALLS_PER_YEAR / plant.price;
            senses[Sense::Jolt as usize] = plant.jolt / plant.calm;
            senses[Sense::Week as usize] = trend(0);
            senses[Sense::Season as usize] = trend(1);
            senses[Sense::Year as usize] = trend(2);
            senses[Sense::Yield as usize] = 2.0 * libm::log(yearly / 0.08);
            senses[Sense::Weather as usize] = 2.0 * libm::log(plant.calm / plant.usual);
        }
        let average = all.iter().map(|s| s[Sense::Season as usize]).sum::<f64>() / PLANTS as f64;
        for senses in &mut all {
            senses[Sense::Rivalry as usize] = senses[Sense::Season as usize] - average;
            for sense in senses {
                *sense = sense.clamp(-4.0, 4.0);
            }
        }
        all
    }

    /// One market call, then one meal.
    pub fn step(&mut self) {
        self.now += 1;
        let plans = self.plans();
        let prices = self.clear(&plans);
        self.trade(&plans, &prices);
        self.remember(&prices);
        self.eat();
        self.live_and_die();
    }

    pub fn run(&mut self, calls: usize) {
        for _ in 0..calls {
            self.step();
        }
    }

    /// The share of its wealth each creature commits to each plant, decided
    /// before it knows the price.
    fn plans(&self) -> Vec<[f64; PLANTS]> {
        let (prices, public) = (self.prices(), self.senses());
        self.creatures
            .iter()
            .map(|creature| {
                let wealth = creature.wealth(&prices);
                let mut senses = public;
                let mut plan = [0.0; PLANTS];
                for plant in 0..PLANTS {
                    plan[plant] = creature.shares[plant] * prices[plant] / wealth;
                    senses[plant][Sense::Held as usize] = plan[plant];
                }
                let wants = creature.brain.wants(&senses);
                for (held, want) in plan.iter_mut().zip(wants) {
                    *held += creature.brain.pace * (want - *held);
                }
                let committed = plan.iter().sum::<f64>();
                if committed > MOST_INVESTED {
                    plan.iter_mut()
                        .for_each(|share| *share *= MOST_INVESTED / committed);
                }
                plan
            })
            .collect()
    }

    /// The prices at which every share finds an owner.
    ///
    /// Demand for plant `k` is worth `sum_i plan[i][k] * wealth_i(p)`, and wealth
    /// is linear in prices, so the market clears where a small linear system
    /// holds. Nobody commits all their wealth, so each column's diagonal
    /// outweighs the rest of it: the answer exists, is unique, and is positive.
    fn clear(&self, plans: &[[f64; PLANTS]]) -> [f64; PLANTS] {
        let mut system = [[0.0; PLANTS + 1]; PLANTS];
        let mut traders = self
            .creatures
            .iter()
            .zip(plans)
            .map(|(creature, plan)| (creature.cash, creature.shares, *plan))
            .collect::<Vec<_>>();
        let mut resting = [0.0; PLANTS];
        if let Some(guest) = &self.guest {
            match guest.plan {
                Some(plan) => traders.push((guest.cash, guest.shares, plan)),
                None => resting = guest.shares,
            }
        }
        for (k, row) in system.iter_mut().enumerate() {
            row[k] = SHARES - resting[k];
            for (cash, shares, plan) in &traders {
                for (cell, shares) in row.iter_mut().zip(shares) {
                    *cell -= plan[k] * shares;
                }
                row[PLANTS] += plan[k] * cash;
            }
        }
        solve(system)
    }

    fn trade(&mut self, plans: &[[f64; PLANTS]], prices: &[f64; PLANTS]) {
        self.traded = [0.0; PLANTS];
        for (creature, plan) in self.creatures.iter_mut().zip(plans) {
            let (moved, fee) = settle(
                &mut creature.cash,
                &mut creature.shares,
                plan,
                prices,
                self.climate.fee,
            );
            for (traded, moved) in self.traded.iter_mut().zip(moved) {
                *traded += moved / 2.0;
            }
            self.ledger.fees += fee;
        }
        if let Some(guest) = &mut self.guest {
            self.ledger.fees += guest.trade(prices, self.climate.fee);
        }
        let (shares, cash) = &mut self.soil;
        for plant in 0..PLANTS {
            self.traded[plant] += shares[plant] * prices[plant] / 2.0;
        }
        *cash += dot(shares, prices);
        *shares = [0.0; PLANTS];
        let gift = std::mem::take(cash) / self.creatures.len() as f64;
        for creature in &mut self.creatures {
            creature.cash += gift;
        }
    }

    fn remember(&mut self, prices: &[f64; PLANTS]) {
        for (plant, price) in self.plants.iter_mut().zip(prices) {
            let level = libm::log(*price);
            plant.jolt = level - libm::log(plant.price);
            plant.price = *price;
            for (average, span) in plant.averages.iter_mut().zip(SPANS) {
                *average += (level - *average) / span;
            }
            let shake = |past: f64, span: f64| {
                libm::sqrt(past * past + (plant.jolt * plant.jolt - past * past) / span).max(1e-4)
            };
            plant.calm = shake(plant.calm, 40.0);
            plant.usual = shake(plant.usual, 1_000.0);
        }
    }

    fn eat(&mut self) {
        // Half of each crop's surprise is shared by all plants.
        let common = self.chance.normal();
        let size = self.climate.weather / libm::sqrt(CALLS_PER_DAY as f64);
        for plant in &mut self.plants {
            let own = self.chance.normal();
            let shock = core::f64::consts::FRAC_1_SQRT_2 * (common + own);
            plant.crop += size * shock - plant.crop / (2.0 * CALLS_PER_YEAR);
        }
        let fruit = self.fruit();
        let interest = self.climate.interest / CALLS_PER_YEAR;
        let living = self.climate.living / CALLS_PER_YEAR;
        for creature in &mut self.creatures {
            let harvest = dot(&creature.shares, &fruit);
            let earned = creature.cash * interest;
            let spent = living.min(creature.cash);
            creature.cash += harvest + earned - spent;
            self.ledger.fruit += harvest;
            self.ledger.interest += earned;
            self.ledger.living += spent;
        }
        if let Some(guest) = &mut self.guest {
            let earned = guest.earn(&fruit, interest);
            self.ledger.fruit += earned.0;
            self.ledger.interest += earned.1;
        }
    }

    fn live_and_die(&mut self) {
        let prices = self.prices();
        let soil = &mut self.soil;
        let before = self.creatures.len();
        self.creatures.retain(|creature| {
            let alive = creature.wealth(&prices) >= STARVES_AT;
            if !alive {
                bury(soil, creature);
            }
            alive
        });
        self.deaths += (before - self.creatures.len()) as u64;
        for index in 0..self.creatures.len() {
            if self.creatures[index].wealth(&prices) >= SPLITS_AT {
                self.split(index);
            }
        }
        if self.creatures.is_empty() {
            self.colonise();
        }
    }

    fn split(&mut self, index: usize) {
        let id = self.claim();
        let stranger = self.chance.unit() < self.climate.strangers && self.climate.mutation > 0.0;
        let now = self.now;
        let parent = &mut self.creatures[index];
        parent.cash /= 2.0;
        parent.shares = parent.shares.map(|shares| shares / 2.0);
        let mut child = if stranger {
            settler(id, now, 0.0, [0.0; PLANTS], &mut self.chance)
        } else {
            let brain = parent.brain.child(self.climate.mutation, &mut self.chance);
            Creature {
                id,
                parent: parent.id,
                line: parent.line,
                generation: parent.generation + 1,
                born: now,
                temper: brain.temper(),
                brain,
                cash: 0.0,
                shares: [0.0; PLANTS],
            }
        };
        child.cash = parent.cash;
        child.shares = parent.shares;
        self.creatures.push(child);
        self.births += 1;
    }

    fn claim(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id - 1
    }

    /// Strangers inherit an empty world.
    fn colonise(&mut self) {
        let (shares, cash) = std::mem::take(&mut self.soil);
        let part = 1.0 / COLONISTS as f64;
        for _ in 0..COLONISTS {
            let id = self.claim();
            let portion = shares.map(|shares| shares * part);
            self.creatures.push(settler(
                id,
                self.now,
                cash * part,
                portion,
                &mut self.chance,
            ));
        }
        self.births += COLONISTS as u64;
        self.extinctions += 1;
    }

    /// Kill each creature with this chance. Its remains feed the others.
    pub fn plague(&mut self, chance_of_death: f64) {
        let before = self.creatures.len();
        let (soil, chance) = (&mut self.soil, &mut self.chance);
        self.creatures.retain(|creature| {
            let alive = chance.unit() >= chance_of_death;
            if !alive {
                bury(soil, creature);
            }
            alive
        });
        self.deaths += (before - self.creatures.len()) as u64;
        if self.creatures.is_empty() {
            self.colonise();
        }
    }

    /// Multiply every crop. It drifts back to normal over about two years.
    pub fn blight(&mut self, factor: f64) {
        for plant in &mut self.plants {
            plant.crop += libm::log(factor.max(1e-3));
        }
    }

    /// Take `share` of everything every creature owns.
    fn collect(&mut self, share: f64) -> (f64, [f64; PLANTS]) {
        let share = share.clamp(0.0, 0.95);
        let (mut shares, mut cash) = ([0.0; PLANTS], 0.0);
        for creature in &mut self.creatures {
            cash += share * creature.cash;
            creature.cash *= 1.0 - share;
            for (taken, held) in shares.iter_mut().zip(&mut creature.shares) {
                *taken += share * *held;
                *held *= 1.0 - share;
            }
        }
        (cash, shares)
    }

    /// Let in an outsider that starts with `share` of everything.
    pub fn admit(&mut self, share: f64) {
        assert!(self.guest.is_none(), "there is room for one guest");
        let (cash, shares) = self.collect(share);
        self.guest = Some(Guest {
            cash,
            shares,
            plan: None,
        });
    }

    /// Give `share` of everything everyone owns to newcomers with this brain.
    pub fn invade(&mut self, brain: &Brain, share: f64) -> Vec<u64> {
        let prices = self.prices();
        let (cash, shares) = self.collect(share);
        let count = libm::ceil(cash + dot(&shares, &prices)).max(1.0);
        let temper = brain.temper();
        (0..count as usize)
            .map(|_| {
                let id = self.claim();
                self.creatures.push(Creature {
                    id,
                    parent: id,
                    line: id,
                    generation: 0,
                    born: self.now,
                    temper,
                    brain: brain.clone(),
                    cash: cash / count,
                    shares: shares.map(|shares| shares / count),
                });
                id
            })
            .collect()
    }
}

/// Move an account to `plan` at these prices. Returns what was traded in each
/// plant and the fee.
fn settle(
    cash: &mut f64,
    shares: &mut [f64; PLANTS],
    plan: &[f64; PLANTS],
    prices: &[f64; PLANTS],
    fee: f64,
) -> ([f64; PLANTS], f64) {
    let wealth = *cash + dot(shares, prices);
    let mut moved = [0.0; PLANTS];
    for plant in 0..PLANTS {
        let wanted = plan[plant] * wealth / prices[plant];
        moved[plant] = (wanted - shares[plant]).abs() * prices[plant];
        shares[plant] = wanted;
    }
    let fee = fee * moved.iter().sum::<f64>();
    *cash = wealth * (1.0 - plan.iter().sum::<f64>()) - fee;
    (moved, fee)
}

fn settler(id: u64, born: u64, cash: f64, shares: [f64; PLANTS], chance: &mut Chance) -> Creature {
    let brain = Brain::random(chance);
    Creature {
        id,
        parent: id,
        line: id,
        generation: 0,
        born,
        temper: brain.temper(),
        brain,
        cash,
        shares,
    }
}

fn bury(soil: &mut ([f64; PLANTS], f64), creature: &Creature) {
    add(&mut soil.0, &creature.shares);
    soil.1 += creature.cash;
}

fn add(total: &mut [f64; PLANTS], more: &[f64; PLANTS]) {
    for (total, more) in total.iter_mut().zip(more) {
        *total += more;
    }
}

fn dot(one: &[f64; PLANTS], two: &[f64; PLANTS]) -> f64 {
    one.iter().zip(two).map(|(one, two)| one * two).sum()
}

/// Gaussian elimination. The matrix is diagonally dominant by columns, so no
/// pivoting is needed.
fn solve(mut system: [[f64; PLANTS + 1]; PLANTS]) -> [f64; PLANTS] {
    for pivot in 0..PLANTS {
        for row in pivot + 1..PLANTS {
            let factor = system[row][pivot] / system[pivot][pivot];
            for column in pivot..=PLANTS {
                system[row][column] -= factor * system[pivot][column];
            }
        }
    }
    let mut answer = [0.0; PLANTS];
    for row in (0..PLANTS).rev() {
        let known = (row + 1..PLANTS)
            .map(|column| system[row][column] * answer[column])
            .sum::<f64>();
        answer[row] = (system[row][PLANTS] - known) / system[row][row];
    }
    answer
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(one: f64, two: f64) -> bool {
        (one - two).abs() <= 1e-9 * (1.0 + one.abs().max(two.abs()))
    }

    /// Cash is exactly what the ledger says it should be, and every share still
    /// has an owner, whatever happens to the inhabitants.
    #[test]
    fn nothing_is_created_or_lost() {
        let mut world = World::new(Climate::default(), 80, 7);
        for call in 0..6_000 {
            world.step();
            match call {
                1_000 => world.plague(0.6),
                2_000 => world.blight(0.3),
                3_000 => {
                    let chaser = Brain::single_minded(Sense::Season, 3.0, 0.2);
                    world.invade(&chaser, 0.3);
                }
                4_000 => world.plague(1.0),
                _ => {}
            }
            assert!(close(world.cash(), world.ledger.balance()), "call {call}");
            assert!(world.shares().iter().all(|shares| close(*shares, SHARES)));
            assert!(world.prices().iter().all(|p| p.is_finite() && *p > 0.0));
            assert!(world.creatures.iter().all(|c| c.cash > 0.0));
            assert!(!world.creatures.is_empty());
        }
        assert!(world.births > 0 && world.deaths > 0);
    }

    /// A guest too small to matter ends up as if it had only watched, and a
    /// large one keeps the books balanced while it moves prices.
    #[test]
    fn a_guest_pays_its_way() {
        let mut quiet = World::new(Climate::default(), 80, 9);
        quiet.run(1_000);
        let visit = |share: f64| {
            let mut world = quiet.clone();
            world.admit(share);
            let mut shadow = world.guest.clone().unwrap();
            for call in 0..400 {
                let plan = (call % 2 == 0).then(|| {
                    let mut plan = [0.05; PLANTS];
                    plan[call / 40 % PLANTS] = 0.8;
                    plan
                });
                world.guest.as_mut().unwrap().plan = plan;
                shadow.plan = plan;
                world.step();
                shadow.follow(&world);
                assert!(close(world.cash(), world.ledger.balance()));
                assert!(world.shares().iter().all(|s| close(*s, SHARES)));
            }
            let prices = world.prices();
            let guest = world.guest.unwrap();
            assert!(close(guest.wealth(&prices), shadow.wealth(&prices)));
            prices
        };
        let mut untouched = quiet.clone();
        untouched.run(400);
        let apart = |prices: [f64; PLANTS]| (prices[0] / untouched.prices()[0] - 1.0).abs();
        assert!(apart(visit(1e-9)) < 1e-3);
        assert!(apart(visit(0.4)) > 1e-2);
    }

    #[test]
    fn at_the_clearing_price_demand_equals_supply() {
        let mut world = World::new(Climate::default(), 60, 11);
        world.run(500);
        let plans = world.plans();
        let prices = world.clear(&plans);
        for plant in 0..PLANTS {
            let demand = world
                .creatures
                .iter()
                .zip(&plans)
                .map(|(creature, plan)| plan[plant] * creature.wealth(&prices) / prices[plant])
                .sum::<f64>();
            assert!(close(demand, SHARES), "{demand}");
        }
    }

    #[test]
    fn the_same_seed_grows_the_same_world() {
        let grow = |seed| {
            let mut world = World::new(Climate::default(), 60, seed);
            world.run(2_000);
            world
        };
        assert_eq!(grow(3), grow(3));
        assert_ne!(grow(3).prices(), grow(4).prices());
    }
}
