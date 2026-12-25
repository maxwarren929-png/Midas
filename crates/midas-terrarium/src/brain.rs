//! What a creature inherits: a small network that looks at one plant at a time
//! and says how much it wants it.

use crate::chance::Chance;

pub const PLANTS: usize = 4;
pub const SENSES: usize = 8;
pub const NEURONS: usize = 5;
const WEIGHTS: usize = NEURONS * (SENSES + 2) + 1;

/// No creature may tie up more than this share of its wealth. The rest pays for
/// its living, and guarantees that prices have exactly one solution.
pub const MOST_INVESTED: f64 = 0.98;

/// What a creature can tell about one plant, in the order the network reads it.
#[derive(Clone, Copy, Debug)]
pub enum Sense {
    /// The latest price move.
    Jolt,
    /// Price against its average over about a week, two months, and a year.
    Week,
    Season,
    Year,
    /// How much fruit a share yields for its price.
    Yield,
    /// Whether prices are calmer or wilder than usual.
    Weather,
    /// Its rise over two months against the other plants'.
    Rivalry,
    /// How much of the creature's wealth is already in it.
    Held,
}

pub type Senses = [f64; SENSES];

/// How a brain reacts, measured by showing it one changed plant among neutral
/// ones: the change in the share of wealth it wants there.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Temper {
    /// Positive when it buys what has been rising.
    pub chase: f64,
    /// Positive when it buys what yields a lot for its price.
    pub thrift: f64,
}

/// A way of making a living.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Niche {
    /// Buys what is rising.
    Chaser,
    /// Buys what is falling.
    Fader,
    /// Buys what is cheap for its fruit.
    Forager,
    /// Buys what is dear for its fruit.
    Peacock,
    /// Hardly reacts to anything.
    Sitter,
}

impl Niche {
    pub const ALL: [Self; 5] = [
        Self::Chaser,
        Self::Fader,
        Self::Forager,
        Self::Peacock,
        Self::Sitter,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Chaser => "chaser",
            Self::Fader => "fader",
            Self::Forager => "forager",
            Self::Peacock => "peacock",
            Self::Sitter => "sitter",
        }
    }
}

impl Temper {
    pub fn niche(self) -> Niche {
        let (chase, thrift) = (self.chase.abs(), self.thrift.abs());
        if chase.max(thrift) < 0.05 {
            Niche::Sitter
        } else if chase >= thrift {
            if self.chase > 0.0 {
                Niche::Chaser
            } else {
                Niche::Fader
            }
        } else if self.thrift > 0.0 {
            Niche::Forager
        } else {
            Niche::Peacock
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Brain {
    weights: [f64; WEIGHTS],
    /// Share of the way it moves towards what it wants at each market call.
    pub pace: f64,
    /// Size of the changes in its children. Inherited and changed itself.
    pub mutability: f64,
}

impl Brain {
    pub fn random(chance: &mut Chance) -> Self {
        let mut weights = [0.0; WEIGHTS];
        for (index, weight) in weights.iter_mut().enumerate() {
            let scale = if index < NEURONS * (SENSES + 1) {
                0.5
            } else {
                0.7
            };
            *weight = scale * chance.normal();
        }
        Self {
            weights,
            pace: libm::exp(chance.between(libm::log(0.01), libm::log(0.5))),
            mutability: 0.1,
        }
    }

    /// A brain that reacts to one sense and nothing else.
    pub fn single_minded(sense: Sense, strength: f64, pace: f64) -> Self {
        let mut weights = [0.0; WEIGHTS];
        weights[sense as usize] = 1.0;
        weights[NEURONS * (SENSES + 1)] = strength;
        Self {
            weights,
            pace,
            mutability: 0.1,
        }
    }

    /// A plain member of a niche, for experiments.
    pub fn typical(niche: Niche) -> Self {
        let (sense, strength) = match niche {
            Niche::Chaser => (Sense::Season, 3.0),
            Niche::Fader => (Sense::Season, -3.0),
            Niche::Forager => (Sense::Yield, 3.0),
            Niche::Peacock => (Sense::Yield, -3.0),
            Niche::Sitter => (Sense::Yield, 0.0),
        };
        Self::single_minded(sense, strength, 0.2)
    }

    pub fn child(&self, mutation: f64, chance: &mut Chance) -> Self {
        let mut child = self.clone();
        child.mutability =
            (self.mutability * libm::exp(0.2 * mutation * chance.normal())).clamp(0.01, 0.5);
        let step = mutation * child.mutability;
        for weight in &mut child.weights {
            *weight += step * chance.normal();
        }
        child.pace = (self.pace * libm::exp(2.0 * step * chance.normal())).clamp(0.005, 1.0);
        child
    }

    fn appetite(&self, senses: &Senses) -> f64 {
        let (body, tail) = self.weights.split_at(NEURONS * (SENSES + 1));
        let mut total = tail[NEURONS];
        for (neuron, reach) in body.as_chunks::<{ SENSES + 1 }>().0.iter().zip(tail) {
            let mut signal = neuron[SENSES];
            for (weight, sense) in neuron.iter().zip(senses) {
                signal += weight * sense;
            }
            total += reach * signal / (1.0 + signal.abs());
        }
        libm::exp(total.clamp(-8.0, 8.0))
    }

    /// Share of wealth it wants in each plant. The remainder is cash.
    pub fn wants(&self, senses: &[Senses; PLANTS]) -> [f64; PLANTS] {
        let appetites = [0, 1, 2, 3].map(|plant| self.appetite(&senses[plant]));
        let total = 1.0 + appetites.iter().sum::<f64>();
        appetites.map(|appetite| MOST_INVESTED * appetite / total)
    }

    pub fn temper(&self) -> Temper {
        let shown = |changes: &[(Sense, f64)]| {
            let mut senses = [[0.0; SENSES]; PLANTS];
            for plant in &mut senses {
                plant[Sense::Held as usize] = 0.2;
            }
            for (sense, value) in changes {
                senses[0][*sense as usize] = *value;
            }
            self.wants(&senses)[0]
        };
        let rising =
            |by: f64| shown(&[(Sense::Week, by), (Sense::Season, by), (Sense::Rivalry, by)]);
        Temper {
            chase: rising(1.0) - rising(-1.0),
            thrift: shown(&[(Sense::Yield, 1.0)]) - shown(&[(Sense::Yield, -1.0)]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wants_are_positive_and_leave_cash() {
        let mut chance = Chance::new(1);
        for _ in 0..500 {
            let brain = Brain::random(&mut chance);
            let senses = [(); PLANTS].map(|()| [(); SENSES].map(|()| 6.0 * chance.normal()));
            let wants = brain.wants(&senses);
            assert!(wants.iter().all(|want| *want > 0.0));
            assert!(wants.iter().sum::<f64>() < MOST_INVESTED);
        }
    }

    #[test]
    fn typical_members_belong_to_their_niche() {
        for niche in Niche::ALL {
            assert_eq!(Brain::typical(niche).temper().niche(), niche);
        }
    }

    #[test]
    fn a_child_differs_only_when_mutation_is_on() {
        let mut chance = Chance::new(5);
        let parent = Brain::random(&mut chance);
        assert_eq!(parent.child(0.0, &mut chance), parent);
        assert_ne!(parent.child(1.0, &mut chance), parent);
    }
}
