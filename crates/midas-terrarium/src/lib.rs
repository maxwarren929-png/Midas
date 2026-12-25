//! Midas Terrarium: artificial life that makes its own market.
//!
//! Elsewhere in Midas, agents trade against recorded prices that never react.
//! Here there are no recorded prices. A few hundred creatures own four plants
//! that bear fruit. They live on the fruit, pay to stay alive, trade shares in
//! the plants with one another, split in two when they are rich enough, and die
//! when they are poor. The only prices are the ones at which their trades clear.
//!
//! * [`brain`]: what a creature inherits and how it decides.
//! * [`world`]: the economy, with every unit of wealth accounted for.
//! * [`census`]: what its prices look like beside a real market's.
//! * [`chance`]: a random stream that is the same on every platform.

pub mod brain;
pub mod census;
pub mod chance;
pub mod world;
