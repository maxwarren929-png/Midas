//! Midas Forge.
//!
//! * [`panel`] and [`features`]: a point-in-time view of the market that
//!   refuses fabricated bars.
//! * [`net`] and [`portfolio`]: a small shared brain and a differentiable
//!   portfolio, with exact hand-derived gradients through both.
//! * [`learn`] and [`evolve`]: learning within lifetimes, selection between.
//! * [`arena`]: scoring in the canonical `midas-core` engine.
//! * [`campaign`] and [`stats`]: walk-forward runs and the verdict on them.
//! * [`control`]: laboratory markets whose right answer is known.
//! * [`release`]: a trained hive trading in a market that reacts to it.
//! * [`observatory`]: a self-contained visual replay.

pub mod arena;
pub mod campaign;
pub mod control;
pub mod evolve;
pub mod features;
pub mod learn;
pub mod net;
pub mod observatory;
pub mod panel;
pub mod portfolio;
pub mod release;
pub mod stats;
