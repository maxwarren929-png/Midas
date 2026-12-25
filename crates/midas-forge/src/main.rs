use anyhow::{Context, Result};
use chrono::NaiveDate;
use clap::{Parser, Subcommand};
use midas_core::{
    config::Config,
    market::{MarketDataSource, PolarsDataSource},
};
use midas_forge::{
    campaign::{self, CampaignConfig, Dispatch, Verdict},
    control,
    evolve::EvolutionConfig,
    observatory,
    panel::Panel,
    release::{self, ReleaseConfig},
};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Parser)]
#[command(
    name = "midas-forge",
    version,
    about = "Evolve exact-gradient brains, then try hard to prove they are lucky"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Evolve, walk forward, judge, and write a dispatch and an observatory.
    Run {
        #[arg(long)]
        campaign: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Check the method on markets where the right answer is known.
    Controls {
        /// Synthetic histories to generate for each kind of market.
        #[arg(long, default_value_t = 4)]
        markets: u64,
        /// Any valid Midas configuration; only its costs and capital are used.
        #[arg(long, default_value = "configs/default.toml")]
        base: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        /// Hold the basket to the extent that a hive's record could be luck.
        #[arg(long)]
        doubt: bool,
    },
    /// Run the forge over every market and validation fold of a Prompt 9 suite.
    Suite {
        /// Midas configuration supplying costs and capital for every market.
        #[arg(long, default_value = "configs/prompt9/conditions/combined-ppo.toml")]
        base: PathBuf,
        #[arg(long, default_value = "data/prompt9/manifests")]
        manifests: PathBuf,
        #[arg(long, value_delimiter = ',', default_value = "41,42,43,44,45")]
        seeds: Vec<u64>,
        #[arg(long)]
        out: PathBuf,
        /// Hold the basket to the extent that a hive's record could be luck.
        #[arg(long)]
        doubt: bool,
    },
    /// Train hives on Terrarium worlds, then let them trade there at growing
    /// size.
    Release {
        #[arg(long, default_value_t = 4)]
        worlds: u64,
        /// Years each world lives before the hive starts to watch it.
        #[arg(long, default_value_t = 100)]
        age: usize,
        #[arg(long, default_value_t = 1)]
        first_seed: u64,
        /// Trade only at a size that moves no price.
        #[arg(long)]
        unnoticed: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// List bars in a dataset that were filled in rather than traded.
    Audit {
        #[arg(long)]
        base: PathBuf,
    },
    /// Redraw the observatory from a saved dispatch.
    Observatory {
        #[arg(long)]
        dispatch: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Run { campaign, out } => run(&campaign, &out),
        Command::Controls {
            markets,
            base,
            out,
            doubt,
        } => controls(markets, &base, out.as_deref(), doubt),
        Command::Suite {
            base,
            manifests,
            seeds,
            out,
            doubt,
        } => suite(&base, &manifests, &seeds, &out, doubt),
        Command::Release {
            worlds,
            age,
            first_seed,
            unnoticed,
            out,
        } => release(
            first_seed..first_seed + worlds,
            age,
            unnoticed,
            out.as_deref(),
        ),
        Command::Audit { base } => audit(&base),
        Command::Observatory { dispatch, out } => {
            let dispatch: Dispatch = serde_json::from_str(&fs::read_to_string(&dispatch)?)
                .with_context(|| format!("reading {}", dispatch.display()))?;
            fs::write(&out, observatory::render(&dispatch)?)?;
            println!("wrote {}", out.display());
            Ok(())
        }
    }
}

fn run(path: &Path, out: &Path) -> Result<()> {
    let settings = CampaignConfig::load(path)?;
    let (config, data) = campaign::load(&settings)?;
    let started = Instant::now();
    let dispatch = campaign::run(&settings, &config, &data, |line| {
        println!("[{:6.1}s] {line}", started.elapsed().as_secs_f64());
    })?;
    fs::create_dir_all(out)?;
    fs::write(out.join("dispatch.json"), serde_json::to_string(&dispatch)?)?;
    fs::write(
        out.join("observatory.html"),
        observatory::render(&dispatch)?,
    )?;
    print_dispatch(&dispatch);
    println!("\nwrote {}", out.display());
    Ok(())
}

fn print_dispatch(dispatch: &Dispatch) {
    println!(
        "\n{:<34} {:>8} {:>8} {:>7} {:>7} {:>7} {:>9} {:>7} {:>6}",
        "", "return", "a year", "sharpe", "max dd", "trades", "excess", "alpha t", "beta"
    );
    for standing in &dispatch.standings {
        let p = &standing.performance;
        // Ratios to next to no risk mean nothing.
        let steady = p.volatility < 0.005;
        print!(
            "{:<34} {:>7.1}% {:>7.1}% {:>7} {:>6.1}% {:>6.1}x",
            standing.name,
            100.0 * p.total_return,
            100.0 * p.annual_return,
            if steady {
                "n/a".into()
            } else {
                format!("{:.2}", p.sharpe)
            },
            100.0 * p.maximum_drawdown,
            standing.annual_turnover,
        );
        match &standing.evidence {
            Some(e) => println!(
                " {:>8.1}% {:>7} {:>6.2}",
                100.0 * e.excess,
                if steady {
                    "n/a".into()
                } else {
                    format!("{:.2}", e.alpha_t)
                },
                e.beta
            ),
            None => println!(),
        }
    }
    println!();
    for hurdle in &dispatch.hurdles {
        let mark = if hurdle.cleared { "pass" } else { "FAIL" };
        println!("[{mark}] {} {}", hurdle.question, hurdle.answer);
    }
    println!("\n{}", dispatch.verdict.headline());
}

fn controls(markets: u64, base: &Path, out: Option<&Path>, doubt: bool) -> Result<()> {
    let base_config = Config::load(base)?;
    let mut lines =
        vec!["market,seed,verdict,excess,p_value,deflated,ahead_of_untrained".to_owned()];
    let mut right = [0, 0];
    for (kind, name) in ["trending", "noise"].into_iter().enumerate() {
        for seed in 0..markets {
            let data = if kind == 0 {
                control::trending(12, 2_000, seed)?
            } else {
                control::noise(12, 2_000, seed)?
            };
            let mut config = base_config.clone();
            config.market.assets = data.assets.clone();
            config.market.benchmark_asset = data.assets[0].clone();
            let settings = CampaignConfig {
                base: base.to_path_buf(),
                learn_from: data.dates[0],
                blind_from: vec![data.dates[1_400]],
                blind_until: data.dates[1_999],
                seeds: vec![1, 2, 3],
                warmup: 63,
                untrained: 200,
                prior_attempts: 0,
                doubt,
                evolution: EvolutionConfig {
                    population: 16,
                    generations: 5,
                    hive: 6,
                    ..EvolutionConfig::default()
                },
            };
            let dispatch = campaign::run(&settings, &config, &data, |_| {})?;
            let evidence = dispatch.standings[0]
                .evidence
                .as_ref()
                .context("the hive has no evidence")?;
            let correct = (kind == 0) == (dispatch.verdict == Verdict::Skill);
            right[kind] += u64::from(correct);
            println!(
                "{name:>9} market {seed}: {:<8} excess {:+6.1}% a year, p = {:.4}",
                format!("{:?}", dispatch.verdict),
                100.0 * evidence.excess,
                evidence.p_value
            );
            lines.push(format!(
                "{name},{seed},{:?},{:.6},{:.6},{:.6},{:.4}",
                dispatch.verdict,
                evidence.excess,
                evidence.p_value,
                evidence.deflated,
                midas_forge::stats::percentile(evidence.excess, &dispatch.untrained_excess),
            ));
        }
    }
    println!(
        "\nfound the planted edge in {} of {markets}; claimed no skill in noise in {} of {markets}",
        right[0], right[1]
    );
    if let Some(out) = out {
        fs::write(out, lines.join("\n") + "\n")?;
    }
    Ok(())
}

/// Rows of a simple comma-separated manifest, keyed by column name.
fn manifest(path: &Path) -> Result<Vec<BTreeMap<String, String>>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut lines = text.lines();
    let names = lines
        .next()
        .context("empty manifest")?
        .split(',')
        .collect::<Vec<_>>();
    Ok(lines
        .map(|line| {
            names
                .iter()
                .map(|name| (*name).to_owned())
                .zip(line.split(',').map(str::to_owned))
                .collect()
        })
        .collect())
}

/// Validation folds only. The suite's test folds and holdout markets are
/// reserved for its own confirmatory protocol.
fn suite(base: &Path, manifests: &Path, seeds: &[u64], out: &Path, doubt: bool) -> Result<()> {
    let base_config = Config::load(base)?;
    let markets = manifest(&manifests.join("markets.csv"))?;
    let folds = manifest(&manifests.join("folds.csv"))?;
    let mut lines =
        vec!["regime_family,market_id,fold,contender,return,maximum_drawdown".to_owned()];
    for market in markets.iter().filter(|row| row["holdout"] == "false") {
        let mut config = base_config.clone();
        config.market.assets = market["assets"].split(';').map(str::to_owned).collect();
        config.data.path.clone_from(&market["dataset"]);
        let data = PolarsDataSource.load(&config).with_context(|| {
            format!(
                "loading {}; run experiments/forge/generate_prompt9.sh first",
                market["dataset"]
            )
        })?;
        for fold in &folds {
            let day = |name: &str| -> Result<NaiveDate> { Ok(fold[name].parse()?) };
            let settings = CampaignConfig {
                base: base.to_path_buf(),
                learn_from: day("training_start")?,
                blind_from: vec![day("validation_start")?],
                blind_until: day("validation_end")?,
                seeds: seeds.to_vec(),
                warmup: 63,
                untrained: 100,
                prior_attempts: 0,
                doubt,
                evolution: EvolutionConfig {
                    // The first fold is too short for the default; match the
                    // length of the folds being predicted.
                    proving_days: 200,
                    ..EvolutionConfig::default()
                },
            };
            let dispatch = campaign::run(&settings, &config, &data, |_| {})?;
            for career in &dispatch.careers {
                let growth = career
                    .wealth
                    .windows(2)
                    .map(|pair| f64::from(pair[1] / pair[0]).ln())
                    .collect::<Vec<_>>();
                let result = midas_forge::stats::performance(&growth);
                lines.push(format!(
                    "{},{},{},\"{}\",{:.8},{:.8}",
                    market["regime_family"],
                    market["market_id"],
                    fold["fold"],
                    career.name,
                    result.total_return,
                    result.maximum_drawdown
                ));
            }
            let basket = dispatch
                .standings
                .iter()
                .find(|standing| standing.evidence.is_none())
                .context("the basket did not compete")?;
            println!(
                "{:<22} {}  hive {:+7.2}%  basket {:+7.2}%  {:?}",
                market["market_id"],
                fold["fold"],
                100.0 * dispatch.standings[0].performance.total_return,
                100.0 * basket.performance.total_return,
                dispatch.verdict
            );
        }
        // Written as it goes, so an interrupted suite keeps its results.
        fs::write(out, lines.join("\n") + "\n")?;
    }
    Ok(())
}

fn release(
    seeds: std::ops::Range<u64>,
    age: usize,
    unnoticed: bool,
    out: Option<&Path>,
) -> Result<()> {
    let mut config = ReleaseConfig {
        age,
        ..ReleaseConfig::default()
    };
    if unnoticed {
        config.shares.truncate(1);
    }
    let mut lines = vec!["seed,age,share,hive,basket,conviction,ahead_of_untrained".to_owned()];
    for seed in seeds {
        let release = release::release(&config, seed)?;
        let lead = |outing: &release::Outing| outing.hive - outing.basket;
        let rank = midas_forge::stats::percentile(lead(&release.outings[0]), &release.untrained);
        let leads = release
            .outings
            .iter()
            .map(|outing| format!("{:+6.1}%", 100.0 * lead(outing)))
            .collect::<Vec<_>>();
        println!(
            "world {seed:>3}: lead over the basket {}  beats {:.0}% of untrained",
            leads.join(" "),
            100.0 * rank
        );
        lines.extend(release.outings.iter().map(|outing| {
            format!(
                "{seed},{age},{},{:.6},{:.6},{:.4},{rank:.4}",
                outing.share, outing.hive, outing.basket, release.conviction
            )
        }));
    }
    if let Some(out) = out {
        fs::write(out, lines.join("\n") + "\n")?;
    }
    Ok(())
}

fn audit(base: &Path) -> Result<()> {
    let config = Config::load(base)?;
    let panel = Panel::new(&PolarsDataSource.load(&config)?, 1)?;
    if panel.fabricated.is_empty() {
        println!("no fabricated spans found");
    }
    for span in &panel.fabricated {
        println!(
            "{}: {} bars from {} to {} have open = high = low = close",
            span.asset, span.bars, span.first, span.last
        );
    }
    Ok(())
}
