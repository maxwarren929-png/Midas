# V4: The Forge

## Summary

- **The headline champion does not hold up.** `g64_deep_macro_gru` really does
  return +72.15% on the 2024-08-12 to 2026-08-14 test. In the same engine, with
  the same costs, holding all twenty assets equally returns **+79.0%** with a
  smaller drawdown. Three other seeds of the champion return 7.5%, 24.5%, and
  10.3%.
- **Where a strong trend exists, the new learner finds it and holds on.** On the
  synthetic Prompt 3B market, under the Prompt 6 protocol, the forge returns
  **+110.8%** on the test split. The best PPO condition in Prompt 6 returned
  +0.2%. Most of the gain is one correct decision, repeated by all ten seeds.
- **On noisier synthetic markets, it does not.** Across the 24 Prompt 9
  development markets the forge averages −1.46%, behind both PPO (−0.92%) and
  equal weight (−0.29%).
- **On real prices, it beat the champion but proved nothing.** In its single look
  at the champion's test window the forge returned **+122.8%**. It got there by
  carrying about one and a half times the basket's risk in a rising market. Its
  Sharpe ratio is lower than the basket's, and the referee's verdict is
  **unproven**.
- **The simulator is 2.4 to 2.9 times faster** with byte-identical results.

All results are simulations on historical or synthetic daily bars. None is
evidence of profitable trading.

## 1. Audit of the +72.15% champion

Everything here was run through `SimulationEngine` on the champion's own
configuration and test split.

| Contender | Return | Maximum drawdown |
|---|---:|---:|
| Equal weight, rebalanced daily | **+79.0%** | 20.5% |
| `g64_deep_macro_gru`, seed 41 | +72.15% | 24.06% |
| SPY, buy and hold | +42.0% | 19.3% |
| Cash | −2.5% | 2.5% |

The champion's figure is the mean of eight agents that range from −11.5% to
+210%. The −11.5% agent went bankrupt on day 161. For the other three seeds, four
to six of the eight agents did. The master report compares the champion with cash
and SPY, never with an equal holding of the assets it trades.

### Learning adds little

Each trained checkpoint was compared with the same brains restored to their
birth weights (`diagnostics --genome-baseline`).

| Seed | Trained | Same brains, learning removed |
|---|---:|---:|
| 41 | +72.2% | +57.1% |
| 42 | +7.5% | +4.9% |
| 43 | +24.5% | +24.8% |
| 44 | +10.3% | +7.6% |

Seed 41 was a lucky birth. Training moved the average across seeds by about five
points, against a spread between seeds of more than sixty.

### Settings that did nothing

- **V11's 50% trade size was never applied.** The generator searches for a
  `maximum_trade_fraction` line to rewrite, but the configuration has no `[brain.trading]`
  section, so the default of 5% stayed in force.
- **V12's "evolvable" run did not evolve.** Evolution is disabled in its
  configuration. It differs from V11 only in a cap that never binds, which is why
  it reports the same +72.15%.
- **V15's extra training passes trained nothing.** The runner repeats training
  with `midas-cli resume`, but resuming a finished checkpoint has no steps left to
  run. It exits in half a second and writes back the same bytes. The identical
  +72.15% for one, two, and four passes is that one checkpoint, not "asymptotic
  fixed-point convergence".

### Filled-in prices

PLTR did not trade before 2020-09-30. `data/build_hyper_20_universe.py` fills the
1,445 earlier bars from QQQ returns, so brains trained on this file learned from a
company that did not exist yet. `midas-forge audit --base CONFIG` lists such
spans, and the forge refuses to learn from or hold them.

### Benchmarks that get a second chance

In Prompt 9, an agent whose net worth falls below $8,950 is replaced by a new one
with a fresh $10,000, and both are averaged into the run. No PPO run lost an
agent, so PPO's returns stand. Benchmarks did: equal weight lost at least one in
105 of 360 runs. Its reported mean of +2.24% is **−0.29%** when the same basket is
held without resets. On the 51 of 72 market-folds with no reset, the forge and the
screening agree on equal weight to within one part in a million.

## 2. A faster engine

| Build | 200 training steps | Full champion training |
|---|---:|---:|
| Before | 13.0 s | 129 s |
| Indexed price lookup | 11.7 s | |
| Indexed lookup, run inside a one-thread pool | **4.5 s** | **54 s** |

Burn sends tensor operations to rayon. Called from outside a pool, every tiny
operation woke a worker and slept until it answered. The simulation now runs on a
pool worker, so there is no handoff. `RAYON_NUM_THREADS` still overrides the
thread count. Reports from every build are byte-identical, and so is the fully
trained checkpoint.

## 3. How the forge learns

PPO treats the market as a black box and estimates gradients by sampling. The
market here is not a black box: prices are recorded and do not react to the
agent. The derivative of log wealth with respect to every past decision is
therefore exact, and one reverse sweep computes it.

1. **Senses.** Twenty-four features per asset, each using only that day and
   earlier. No feature identifies the asset.
2. **Brain.** One small network shared by every asset, with a pooled view of the
   whole market. It names target weights, cash included, and how fast to move.
3. **Lifetime.** Each brain climbs the exact gradient of risk-adjusted growth
   after costs on its schooling span.
4. **Selection.** Brains are ranked on later proving days that gradients never
   used. The weakest die, and the rest cross and mutate. Learning rate, fear of
   variance, envy of the basket, and trading pace are all inherited.
5. **Hive.** The survivors average their votes, and seeds are averaged again.

Tests hold the two claims that matter most:

- `gradient_matches_finite_differences`: the hand-derived gradient agrees with a
  numerical one within 1%, for every weight block.
- `rewriting_the_future_never_changes_the_past`: a whole campaign is run twice,
  with prices rewritten after a given day. Every contender's wealth up to that
  day must match exactly.

## 4. The referee

A result is called skill only if all six hold:

1. It out-grows the daily equal-weight basket after costs.
2. Zero lies outside the 95% stationary-bootstrap interval.
3. Something is left after removing its exposure to the basket (alpha, one-sided
   5%).
4. The deflated Sharpe ratio stays above 95% after charging for every earlier
   attempt on the same data.
5. It beats 95% of brains that never learned.
6. At least three quarters of independent seeds beat the basket.

The third test was added after the final real-asset run, which showed that the
other five could be passed by taking more risk. Adding it changed none of the
verdicts on the controls, Prompt 3B, or the real assets. The Prompt 9 verdicts
below were made with the other five.

### Does the referee work?

Two kinds of synthetic market share the same volatility and correlation. One has
a planted trend and the other has nothing to find.

| Market | Called skill | Correct |
|---|---:|---:|
| Planted trend | 6 of 8 | 6 of 8 |
| Pure noise | 0 of 8 | 8 of 8 |

It never mistook noise for skill, and it missed two real edges. That is the
intended direction of error. Eight markets of each kind is a small sample: zero
false alarms in eight is compatible with a true rate of up to about 31%. The 72
Prompt 9 verdicts below include one "skill", which would be a small false-alarm
rate if none of those markets holds an edge.

## 5. Results

### Prompt 3B synthetic market

The protocol matches Prompts 4 and 6: learn on the training split only, freeze,
then trade validation and test, with seeds 41 to 50.

| Condition | Validation | Test |
|---|---:|---:|
| Forge hive | **+23.6%** | **+110.8%** |
| Forge, worst to best of ten seeds | +16.3% to +29.0% | +104.7% to +117.7% |
| Combined PPO + evolution (best in Prompt 6) | −1.3% | +0.2% |
| Combined PPO | −1.0% | −0.1% |
| Equal weight, rebalanced daily | −2.9% | −2.4% |

The two sides had different freedoms. The PPO agents trade in small capped steps,
at most 5% of net worth per asset per day, while the forge names target weights
directly. The gap measures the whole design, not the gradient alone.

**This is close to a single bet.** The whole test split is one regime that the
training split never contains. The generator calls it mean reversion, but its pull
is slow, so each price drifts smoothly towards a fixed target for a year. AAA rose
135.5% that way. The hive moved into AAA early and held 80% of its wealth there on
average. It had learned to follow a strong mover, and that carried over. The
referee calls this skill because the daily evidence is overwhelming, but one
long trend is one event, and a bootstrap over days cannot see that.

### Prompt 9 markets

This is the broadest test here, and the forge loses it. It covers 24 markets in
eight regime families, three folds, and seeds 41 to 45: the same 360 validation
runs that Prompt 9 used to screen PPO. The test folds and holdout markets were
left alone, because they are reserved for Prompt 9's own confirmation.

| Regime family | Forge | Combined PPO | Equal weight | Forge profitable | Forge beat PPO | Forge beat equal weight |
|---|---:|---:|---:|---:|---:|---:|
| correlated-stress | −0.07% | −0.94% | −2.58% | 53% | 53% | 71% |
| cross-sectional | +1.21% | −0.59% | +3.27% | 49% | 51% | 56% |
| downtrend | −4.55% | −1.07% | −3.72% | 7% | 13% | 47% |
| high-volatility | −0.79% | −1.05% | −1.06% | 49% | 51% | 44% |
| low-volatility | −1.59% | −1.00% | −0.60% | 11% | 29% | 33% |
| regime-switching | −5.60% | −0.87% | −2.01% | 47% | 51% | 22% |
| sideways | −2.82% | −1.14% | −1.18% | 38% | 44% | 33% |
| uptrend | +2.54% | −0.68% | +5.60% | 60% | 60% | 49% |
| **All** | **−1.46%** | **−0.92%** | **−0.29%** | 39% | 44% | 44% |

PPO stays close to cash (−0.995%), so it loses little when there is little to
find. The forge takes real positions. It does worst under regime switching, which
suggests that it is hurt when a pattern it learned stops. The Prompt 3B result
shows what the forge can do on a market that suits it, not what it does on
average.

### Twenty real assets

**Development.** Three attempts were made on a yearly walk-forward from 2019-01-02
to 2024-08-09, with nothing later loaded into learning.

| Attempt | Return | Excess a year | Beta | Alpha t | Verdict |
|---|---:|---:|---:|---:|---|
| 1. Default | +150.3% | −7.3% | 1.54 | −3.65 | No edge |
| 2. Judged against the basket | +217.5% | −3.0% | 1.37 | −3.97 | No edge |
| 3. Attempt 2 with fewer lessons, more proving | +354.4% | +3.4% | 1.40 | −1.92 | Unproven |
| Equal weight, rebalanced daily | +276.0% | | 1.00 | | |

**Final test.** Attempt 3 went forward under a rule fixed before attempts 2 and 3
had finished: highest development excess, whatever its sign. Its configuration was
committed before it was run. Sixty-six shipped configurations had already been
scored on this window, so the result is charged for sixty-seven attempts.

| Contender, 2024-08-12 to 2026-08-14 | Return | Sharpe | Maximum drawdown | Beta |
|---|---:|---:|---:|---:|
| **Forge hive** | **+122.8%** | 1.27 | 27.6% | 1.54 |
| Momentum, top quarter | +110.0% | 1.38 | 23.1% | 1.22 |
| Equal weight, never touched | +89.8% | 1.18 | 24.4% | 1.34 |
| Equal weight, rebalanced daily | +79.0% | **1.44** | 20.5% | 1.00 |
| `g64_deep_macro_gru` | +72.15% | | 24.06% | |
| SPY, buy and hold | +42.0% | 1.13 | 19.3% | 0.69 |

The two learners did not have equal chances. The forge refits every August, so its
second year had seen the first, and it learned from data up to 2024. The champion
stopped learning at the end of 2022. The yardsticks needed no learning at all.

| Referee's question | Answer | |
|---|---|---|
| Did it out-grow the basket after costs? | +11.0% a year | pass |
| Is zero outside the 95% interval? | −9.9% to +34.3% a year | **fail** |
| Is it more than extra risk? | −4.8% a year at beta 1.54, t = −0.5 | **fail** |
| Is it convincing after every attempt? | 5.8% confidence after 67 | **fail** |
| Does it beat 95% of untrained brains? | beats 100% | pass |
| Did most seeds beat the basket? | 4 of 4 | pass |

**Verdict: unproven.** Every seed beat the basket and every untrained brain did
worse, so the learning did something consistent. What it learned was to lean
towards volatile stocks and leveraged funds: its largest average holdings were
PLTR, SOXL, AMD, SLV, and TQQQ. In a rising market that pays, and in
2022 it did not: the same design lost 46% from its peak in development. A larger
number than +72% is not a better trader.

## 6. Limits

- The twenty assets were chosen with hindsight. They include some of the decade's
  biggest winners, which flatters every long strategy here, the basket included.
- Daily rebalancing of leveraged funds at a fixed cost ignores market impact,
  borrowing, and tax.
- The forge replays recorded prices. If trades moved prices, its gradient would no
  longer be exact.

## 7. Reproduce

Finished pages and tables are in `reports/forge/`: open `hyper20-final.html` or
`prompt3b.html` in a browser to replay a campaign.

```bash
cargo build --release
target/release/midas-forge audit --base configs/matrix_v11_hyper_alpha/g64_deep_macro_gru-seed-41.toml
target/release/midas-forge run --campaign experiments/forge/prompt3b.toml --out target/forge/prompt3b
target/release/midas-forge run --campaign experiments/forge/hyper20-final.toml --out target/forge/hyper20-final
target/release/midas-forge controls --markets 8
experiments/forge/generate_prompt9.sh
target/release/midas-forge suite --out target/forge/prompt9.csv
python3 experiments/forge/compare_prompt9.py target/forge/prompt9.csv
```
