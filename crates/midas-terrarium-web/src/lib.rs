//! The Terrarium for browsers: a few plain functions over one world, sharing
//! results through a buffer. The page runs the same code as the experiments.

use midas_terrarium::{
    brain::{Brain, Niche, PLANTS},
    census,
    world::{CALLS_PER_DAY, Climate, World},
};
use std::cell::RefCell;

/// Numbers per creature in the view.
const FIELDS: usize = 10;
/// Days of prices kept for the fingerprint.
const MEMORY: usize = 2_520;

struct Screen {
    world: World,
    prices: Vec<f64>,
    view: Vec<f32>,
}

thread_local! {
    static SCREEN: RefCell<Option<Screen>> = const { RefCell::new(None) };
}

fn with<T: Default>(action: impl FnOnce(&mut Screen) -> T) -> T {
    SCREEN.with_borrow_mut(|screen| screen.as_mut().map(action).unwrap_or_default())
}

#[unsafe(no_mangle)]
pub extern "C" fn found(seed: u32, settlers: u32) {
    SCREEN.set(Some(Screen {
        world: World::new(Climate::default(), settlers as usize, u64::from(seed)),
        prices: Vec::new(),
        view: Vec::new(),
    }));
}

/// Live for some days and remember their closing prices.
#[unsafe(no_mangle)]
pub extern "C" fn live(days: u32) {
    with(|screen| {
        for _ in 0..days {
            screen.world.run(CALLS_PER_DAY);
            if screen.prices.len() >= MEMORY + 252 {
                screen.prices.drain(..252);
            }
            screen.prices.push(screen.world.prices().iter().sum());
        }
    });
}

/// Fill the view with every creature and return how many there are.
#[unsafe(no_mangle)]
pub extern "C" fn look() -> u32 {
    with(|screen| {
        let prices = screen.world.prices();
        screen.view.clear();
        for creature in &screen.world.creatures {
            let wealth = creature.wealth(&prices);
            let (home, held) = (0..PLANTS)
                .map(|plant| (plant, creature.shares[plant] * prices[plant] / wealth))
                .max_by(|one, two| one.1.total_cmp(&two.1))
                .unwrap_or_default();
            screen.view.extend([
                (creature.id % 16_777_216) as f32,
                creature.temper.chase as f32,
                creature.temper.thrift as f32,
                wealth as f32,
                (1.0 - creature.cash / wealth) as f32,
                creature.temper.niche() as u8 as f32,
                (creature.line % 16_777_216) as f32,
                creature.generation as f32,
                home as f32,
                held as f32,
            ]);
        }
        (screen.view.len() / FIELDS) as u32
    })
}

/// Fill the view with the world's vital signs.
#[unsafe(no_mangle)]
pub extern "C" fn vitals() -> u32 {
    with(|screen| {
        let world = &screen.world;
        let prices = world.prices();
        let print = census::fingerprint(&screen.prices);
        screen.view.clear();
        screen.view.extend(prices.map(|price| price as f32));
        screen.view.extend(world.niches().map(|held| held as f32));
        let mut lines = world.creatures.iter().map(|c| c.line).collect::<Vec<_>>();
        lines.sort_unstable();
        lines.dedup();
        let shares = world.shares();
        let held = (0..PLANTS).map(|k| shares[k] * prices[k]).sum::<f64>();
        // Unexplained cash as a share of all of it: the books balance at zero.
        let error = (world.cash() / world.ledger.balance() - 1.0).abs();
        screen.view.extend(
            [
                world.creatures.len() as f64,
                lines.len() as f64,
                world.births as f64,
                world.deaths as f64,
                held / (held + world.cash()),
                print.volatility,
                print.kurtosis,
                print.echo,
                print.clustering,
                print.drawdown,
                error,
                (world.now / CALLS_PER_DAY as u64) as f64,
            ]
            .map(|value| value as f32),
        );
        screen.view.extend(world.crops().map(|crop| crop as f32));
        screen.view.len() as u32
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn view() -> *const f32 {
    with(|screen| screen.view.as_ptr() as usize) as *const f32
}

/// One plant's price in full precision, to compare with a native run.
#[unsafe(no_mangle)]
pub extern "C" fn price(plant: u32) -> f64 {
    with(|screen| screen.world.prices()[plant as usize % PLANTS])
}

#[unsafe(no_mangle)]
pub extern "C" fn mutate(scale: f64) {
    with(|screen| screen.world.climate.mutation = scale.clamp(0.0, 5.0));
}

#[unsafe(no_mangle)]
pub extern "C" fn plague(chance: f64) {
    with(|screen| screen.world.plague(chance.clamp(0.0, 1.0)));
}

#[unsafe(no_mangle)]
pub extern "C" fn blight(factor: f64) {
    with(|screen| screen.world.blight(factor.clamp(0.01, 10.0)));
}

/// Hand `share` of all wealth to newcomers of one niche.
#[unsafe(no_mangle)]
pub extern "C" fn invade(niche: u32, share: f64) {
    let kind = Niche::ALL.get(niche as usize).unwrap_or(&Niche::Sitter);
    let brain = Brain::typical(*kind);
    with(|screen| {
        screen.world.invade(&brain, share);
    });
}
