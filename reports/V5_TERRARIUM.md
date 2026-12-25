# V5: doubt, and a market made of agents

Date: 2026-12-25. Follows [V4_FORGE.md](V4_FORGE.md).

## Summary

- **Still no proven edge.** On 128 fresh synthetic markets the forge with doubt
  did no better than an equal-weight basket, and lost to PPO.
- **Doubt is a real signal and an expensive one.** Hives it trusted went on to
  lead by far more than hives it did not, in a test registered in advance. It
  also throws away the forge's best result. It stays off by default.
- **The Terrarium** is a new closed market whose prices come only from its
  inhabitants' trades. It runs in a browser from the same Rust code.
- **In that world an edge does not survive its own size.** A trained hive beats
  the basket while too small to notice. At 3% of all wealth it loses money on
  average.

## 1. Doubt

Round 1's hive always traded on what it had learned. With `doubt = true`, it puts
`1 - 1/t^2` of the money in the hive and the rest in the equal-weight basket. `t`
is the t-statistic of the hive's daily lead over the basket on its proving days.
At `t <= 1` it holds only the basket. The rule has no tuned constant.

### Fresh markets

Questions, markets, and intervals were committed before any score was seen
(`experiments/forge/fresh/README.md`). Differences are in mean log growth over a
validation window.

| Question | Mean difference | 98.3% interval | Answer |
|---|---:|---:|---|
| Doubt against no doubt | -0.45% | -1.40% to +0.48% | not shown |
| Doubt against PPO | -1.35% | -2.61% to -0.11% | **no, PPO did better** |
| Doubt against the basket | -0.01% | -0.29% to +0.29% | not shown |

| Regime family | With doubt | Without | PPO | Basket | Cash |
|---|---:|---:|---:|---:|---:|
| Correlated stress | -12.18% | -5.32% | -1.76% | -12.84% | -1.00% |
| Cross-sectional | +0.60% | -1.70% | -0.72% | +0.97% | -1.00% |
| Downtrend | -3.91% | -3.03% | -1.22% | -4.17% | -1.00% |
| High volatility | -2.95% | -3.34% | -0.81% | -2.53% | -1.00% |
| Low volatility | -0.45% | -0.97% | -0.95% | -0.41% | -1.00% |
| Regime switching | -2.39% | -2.05% | -1.00% | -2.61% | -1.00% |
| Sideways | -0.42% | +0.28% | -1.02% | -0.52% | -1.00% |
| Uptrend | +2.74% | +0.82% | -0.60% | +3.25% | -1.00% |
| **All** | -2.37% | -1.91% | -1.01% | -2.36% | -1.00% |

PPO's win is not skill either. It finished level with cash (-0.01%), and cash beat
the basket on these markets. The doubting hive held the basket outright in 236
of 384 folds, so it shared the basket's losses, most of them in correlated stress.

### Where there is something to find

| Test | Without doubt | With doubt |
|---|---:|---:|
| Planted trends called skill | 6 of 8 | 4 of 8 |
| Pure noise called skill | 0 of 8 | 0 of 8 |
| Prompt 3B, validation and test together | +160.5% | -5.2% |

On Prompt 3B, conviction was zero for all ten seeds. The proving days gave no
evidence for the hive, and the large gain came later, in a regime the training
split does not contain. Doubt cannot tell such a hive from a lucky one. These
markets had been used in round 1, so this table describes and does not confirm.

Terrarium worlds contain learnable patterns. In the first 24, trusted hives
(conviction above zero) did much better than the others. That was noticed
afterwards, so the claim was committed and tested on 48 new worlds:

| Hives | Yearly lead over the basket | 95% interval | Median | Ahead |
|---|---:|---:|---:|---:|
| Trusted | +12.1% | +7.1% to +17.7% | +9.9% | 23 of 29 |
| Distrusted | +2.0% | +0.5% to +3.6% | +0.1% | 11 of 19 |
| **Difference** | **+10.2%** | **+4.9% to +15.9%** | | |

The claim holds, in this artificial world. Distrusted hives still led a little, so
doubt has a cost here too.

## 2. The Terrarium

Every other Midas market replays fixed prices, so agents cannot affect them. Here
the agents are the market.

- Four plants bear fruit. Each has 100 shares, all owned by the creatures.
- Twice a day each creature chooses what share of its wealth to hold in each
  plant, before it knows the price. Prices are the one set at which every share
  has an owner, found by solving a 4 by 4 linear system.
- Fruit and interest bring wealth in. Living costs and fees take it out. A ledger
  checks that nothing else does.
- Creatures split when rich and starve when poor. Children inherit a small neural
  network with mutations. There is no training and no fitness function.

Rust and WebAssembly runs agree to the last bit (three worlds, 60 years each).

**How like a real market is it?** Partly. Crashes, fat tails, and nervous spells
appear without being programmed. The large difference is that one day's move
usually carries into the next: the median correlation is +0.56, against -0.13 for
SPY over its last ten years. Prices here are far easier to predict, so an edge
found here says nothing about real ones.

## 3. Experiments

Worlds and questions were committed first (`experiments/terrarium/README.md`).
Intervals are 95% bootstraps over worlds.

### Does inherited change matter?

24 worlds, 600 years.

| | Mutation and strangers | Mutation only | Neither |
|---|---:|---:|---:|
| Worlds that died out completely at least once | 0 of 24 | 0 of 24 | 24 of 24 |
| Complete extinctions, all worlds | 0 | 0 | 190 |
| Worlds ever down to one founding line | 0 of 24 | 1 of 24 | 24 of 24 |
| Worst fall in the last 300 years, median | 90.6% | 93.3% | 96.8% |

Yes. Without mutation the worst fall was deeper by 9.5 points (5.7 to 13.7). The
first run had switched off mutation and the arrival of strangers together, so the
middle column was added to separate them. Mutation alone prevents extinction.
Counting extinctions was also added after the first run.

### Who breaks a market?

48 worlds aged 100 years. Newcomers of one kind arrive with a quarter of all
wealth. The figure is the deepest fall in the next two years.

| Newcomers | Median fall | Mean change against nobody | Falls over 50% |
|---|---:|---:|---:|
| Nobody | 6.6% | | 1 of 48 |
| Peacocks (buy what is dear for its fruit) | 62.5% | +49.9 points (44.9 to 54.8) | 34 of 48 |
| Chasers (buy what has risen) | 59.1% | +47.4 points (44.1 to 50.6) | 36 of 48 |
| Sitters (hardly react) | 23.1% | +13.4 points (9.3 to 18.0) | 4 of 48 |
| Faders (buy what has fallen) | 11.3% | +3.7 points (-0.3 to 7.4) | 0 of 48 |
| Foragers (buy what is cheap for its fruit) | 10.9% | +6.5 points (3.6 to 9.5) | 1 of 48 |

### What is an edge worth once it moves prices?

A forge hive learns from 2,000 days of a world, is frozen, and then trades inside
it for two years, without doubt. 24 worlds. Leads are yearly differences in log
growth.

| Share of all wealth | Hive's yearly growth | Lead over the basket in the untouched world | Ahead | Lead at the moved prices (registered) |
|---|---:|---:|---:|---:|
| 0.0001% | +19.9% | +6.1% (+2.5% to +10.2%) | 19 of 24 | +6.1% (+2.5% to +10.2%) |
| 1% | +4.5% | -7.6% (-20.3% to +3.2%) | 15 of 24 | -8.2% (-20.3% to +2.4%) |
| 3% | -11.9% | -24.7% (-43.2% to -8.4%) | 9 of 24 | -23.9% (-42.4% to -7.4%) |
| 10% | -23.8% | -39.3% (-67.0% to -14.3%) | 10 of 24 | -47.5% (-72.8% to -24.8%) |
| 30% | -38.0% | -59.8% (-97.5% to -23.9%) | 6 of 24 | -79.9% (-116.5% to -45.6%) |

The basket grew 12.8% a year in the untouched worlds. The registered measure
flatters it, because it rebalances on paper at prices the hive is moving, so the
fairer comparison was added afterwards. Both say the same thing. At 1% the
average lead is negative but not shown to be. Averages hide a wide spread: a few
hives lost nearly everything, and a few did better at larger sizes. The median hive
still grew 4.7% at 3% of all wealth, and shrank 9.5% at 10%.

The hive was trained on prices that ignored it and never adapted. A learner that
expected its own impact might do better.

## 4. Limits

- The Terrarium's climate was picked by hand from nine, for lively prices. Other
  climates may give other answers.
- Its results describe that world. They are not evidence about real markets.
- The real-asset test window from round 1 was not touched again.

## 5. Reproduce

```bash
experiments/forge/fresh_markets.py && experiments/forge/run_fresh.sh
experiments/forge/compare_fresh.py
target/release/midas-forge controls --markets 8 --doubt
target/release/midas-forge run --campaign experiments/forge/prompt3b-doubt.toml --out target/forge/prompt3b-doubt
experiments/terrarium/run.sh && experiments/terrarium/analyse.py
```

Results are in `reports/forge/fresh.csv`, `reports/forge/controls-doubt.csv`, and
`reports/terrarium/*.csv`. The live page is `reports/terrarium/index.html`.
