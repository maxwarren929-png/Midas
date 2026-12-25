//! Experiments on the Terrarium. Each prints or writes plain CSV.

use midas_terrarium::{
    brain::{Brain, Niche, PLANTS},
    census::{Fingerprint, fingerprint},
    world::{CALLS_PER_DAY, Climate, DAYS_PER_YEAR, World},
};
use std::{
    env,
    fmt::Write as _,
    fs, io,
    ops::Range,
    process::ExitCode,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
};

const SETTLERS: usize = 250;
const HELP: &str = "usage:
  midas-terrarium grow --seed N --years N --out FILE [--mutation X]
      Live for some years and write a yearly census.
  midas-terrarium evolution --worlds N --first-seed N --years N --out FILE
      Compare worlds with and without mutation and strangers.
  midas-terrarium invasion --worlds N --first-seed N --years AGE --out FILE
      Hand a quarter of all wealth to each kind of newcomer.
  midas-terrarium digest --seed N --years N
      Print exact final prices, to compare with the browser build.";

fn main() -> ExitCode {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    let text = |name: &str| {
        arguments
            .iter()
            .position(|argument| argument == name)
            .and_then(|at| arguments.get(at + 1))
            .cloned()
    };
    let number = |name: &str, usual: f64| match text(name) {
        Some(value) => value
            .parse::<f64>()
            .map_err(|_| io::Error::other(format!("{name} needs a number, not {value}"))),
        None => Ok(usual),
    };
    let worlds = || -> io::Result<Range<u64>> {
        let first = number("--first-seed", 1.0)? as u64;
        Ok(first..first + number("--worlds", 8.0)? as u64)
    };
    let done = (|| {
        let (seed, years) = (
            number("--seed", 1.0)? as u64,
            number("--years", 300.0)? as usize,
        );
        match arguments.first().map(String::as_str) {
            Some("grow") => grow(seed, years, number("--mutation", 1.0)?, text("--out")),
            Some("evolution") => evolution(worlds()?, years, text("--out")),
            Some("invasion") => invasion(worlds()?, years, text("--out")),
            Some("digest") => {
                let mut world = World::new(Climate::default(), SETTLERS, seed);
                world.run(years * DAYS_PER_YEAR * CALLS_PER_DAY);
                println!(
                    "{}",
                    world
                        .prices()
                        .map(|p| format!("{:016x}", p.to_bits()))
                        .join(" ")
                );
                Ok(())
            }
            _ => Err(io::Error::other(HELP)),
        }
    })();
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn save(out: Option<String>, text: &str) -> io::Result<()> {
    match out {
        Some(path) => fs::write(path, text),
        None => {
            print!("{text}");
            Ok(())
        }
    }
}

/// One year of a world: the fingerprint of its price index, then who is there.
struct Year {
    print: Fingerprint,
    creatures: usize,
    lines: usize,
    index: f64,
    niches: [f64; 5],
}

fn live(world: &mut World) -> Year {
    let index = |world: &World| world.prices().iter().sum::<f64>();
    let mut prices = vec![index(world)];
    for _ in 0..DAYS_PER_YEAR {
        world.run(CALLS_PER_DAY);
        prices.push(index(world));
    }
    let mut lines = world.creatures.iter().map(|c| c.line).collect::<Vec<_>>();
    lines.sort_unstable();
    lines.dedup();
    let niches = world.niches();
    let total = niches.iter().sum::<f64>();
    Year {
        print: fingerprint(&prices),
        creatures: world.creatures.len(),
        lines: lines.len(),
        index: index(world),
        niches: niches.map(|held| held / total),
    }
}

const COLUMNS: &str = "creatures,lines,index,volatility,kurtosis,echo,clustering,drawdown";

fn row(year: &Year) -> String {
    let p = &year.print;
    let mut line = format!(
        "{},{},{:.5},{:.6},{:.3},{:.4},{:.4},{:.4}",
        year.creatures,
        year.lines,
        year.index / PLANTS as f64,
        p.volatility,
        p.kurtosis,
        p.echo,
        p.clustering,
        p.drawdown
    );
    for share in year.niches {
        let _ = write!(line, ",{share:.4}");
    }
    line
}

fn header(first: &str) -> String {
    format!(
        "{first},{COLUMNS},{}\n",
        Niche::ALL.map(Niche::name).join(",")
    )
}

fn grow(seed: u64, years: usize, mutation: f64, out: Option<String>) -> io::Result<()> {
    let climate = Climate {
        mutation,
        ..Climate::default()
    };
    let mut world = World::new(climate, SETTLERS, seed);
    let mut text = header("year");
    for year in 1..=years {
        let _ = writeln!(text, "{year},{}", row(&live(&mut world)));
    }
    save(out, &text)
}

/// Run every job, a few worlds at a time, and join what they wrote in order.
fn spread<Job: Sync>(jobs: &[Job], work: impl Fn(&Job) -> String + Sync) -> io::Result<String> {
    let cores = thread::available_parallelism().map_or(1, usize::from);
    let next = AtomicUsize::new(0);
    let done = Mutex::new(vec![String::new(); jobs.len()]);
    thread::scope(|scope| {
        for _ in 0..cores {
            scope.spawn(|| {
                while let Some((at, job)) = {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    jobs.get(at).map(|job| (at, job))
                } {
                    let text = work(job);
                    if let Ok(mut done) = done.lock() {
                        done[at] = text;
                    }
                }
            });
        }
    });
    done.into_inner()
        .map(|texts| texts.concat())
        .map_err(|_| io::Error::other("a world crashed"))
}

fn evolution(worlds: Range<u64>, years: usize, out: Option<String>) -> io::Result<()> {
    // Children that differ, and strangers now and then; children that differ but
    // no strangers; neither.
    let arms = [
        ("both", 1.0, 0.02),
        ("mutation", 1.0, 0.0),
        ("neither", 0.0, 0.0),
    ];
    let jobs = worlds
        .flat_map(|seed| arms.map(|arm| (seed, arm)))
        .collect::<Vec<_>>();
    let text = spread(&jobs, |(seed, (arm, mutation, strangers))| {
        let climate = Climate {
            mutation: *mutation,
            strangers: *strangers,
            ..Climate::default()
        };
        let mut world = World::new(climate, SETTLERS, *seed);
        (1..=years).fold(String::new(), |mut text, year| {
            let now = row(&live(&mut world));
            let _ = writeln!(text, "{seed},{arm},{year},{},{now}", world.extinctions);
            text
        })
    })?;
    save(out, &(header("seed,arm,year,extinctions") + &text))
}

/// Give a quarter of all wealth to each kind of newcomer in turn, in the same
/// worlds at the same moment, and watch the next two years.
fn invasion(worlds: Range<u64>, age: usize, out: Option<String>) -> io::Result<()> {
    let jobs = worlds.collect::<Vec<_>>();
    let text = spread(&jobs, |seed| {
        let mut world = World::new(Climate::default(), SETTLERS, *seed);
        world.run(age * DAYS_PER_YEAR * CALLS_PER_DAY);
        let mut text = String::new();
        for kind in std::iter::once(None).chain(Niche::ALL.map(Some)) {
            let mut world = world.clone();
            if let Some(niche) = kind {
                world.invade(&Brain::typical(niche), 0.25);
            }
            let index = |world: &World| world.prices().iter().sum::<f64>();
            let mut prices = vec![index(&world)];
            for _ in 0..2 * DAYS_PER_YEAR {
                world.run(CALLS_PER_DAY);
                prices.push(index(&world));
            }
            let print = fingerprint(&prices);
            let _ = writeln!(
                text,
                "{seed},{},{:.6},{:.4}",
                kind.map_or("nobody", Niche::name),
                print.volatility,
                print.drawdown
            );
        }
        text
    })?;
    save(out, &format!("seed,newcomers,volatility,drawdown\n{text}"))
}
