# Fresh markets: does doubt help, and does anything beat holding everything?

Written and committed before either learner was scored on these markets.

**Why.** On Prompt 9's development markets the forge lost to PPO and to equal
weight. Those 360 runs were then used to look at doubt, so they can no longer
test it. They showed almost no link between a hive's lead on its proving days and
its blind result (correlation 0.03).

**The change.** `doubt = true` puts `1 - 1/t^2` of the money with the hive and
the rest in the equal-weight basket, where `t` is the t-statistic of the hive's
daily lead over the basket on its proving days. At `t <= 1` it holds the basket.
The rule has no constant, so none was fitted.

**Markets.** 128 new histories, sixteen from each of Prompt 9's eight regime
families, with new random seeds. `markets.csv` holds a SHA-256 for each.

**Protocol.** Prompt 9's three walk-forward folds, validation windows only, seed
41, the same costs and engine for everyone. PPO is Prompt 9's `combined-ppo`,
unchanged. The unit is a market: its log growth averaged over the three folds.

**Three questions**, each on the mean paired difference in log growth:

1. Does the forge do better with doubt than without it?
2. Does the forge with doubt beat PPO?
3. Does the forge with doubt beat the equal-weight basket?

An answer is yes or no only if a 98.3% interval (95% shared among three
questions) from a bootstrap of markets within families excludes zero. Otherwise
it is "not shown". All three are reported whatever they say. A yes to question 2
would not show skill, because PPO stays near cash and the basket does not. Only
question 3 asks about skill.

**Seen beforehand.** Six PPO runs on two of the markets were made to time the
runner. No forge or basket result was seen.

```bash
experiments/forge/fresh_markets.py
experiments/forge/run_fresh.sh
experiments/forge/compare_fresh.py
```
