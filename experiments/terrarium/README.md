# Terrarium experiments

Written and committed before the runs below. While building the Terrarium I
looked at worlds 1 to 4 and at about a dozen climates, and picked the climate by
hand for lively prices. The runs use only worlds I have not looked at.

| Question | Run | What counts |
|---|---|---|
| Does inherited change matter? | 24 worlds (seeds 101 to 124), 600 years, with mutation and without | founding lines left at year 600, and the worst fall in the price index in each world's last 300 years |
| Who breaks a market? | 48 worlds (seeds 201 to 248) aged 100 years, a quarter of all wealth given to each kind of newcomer | the deepest fall in the two years after |
| What is a trading edge worth once it moves prices? | 24 worlds (seeds 301 to 324) aged 100 years, a forge hive trained on 2,000 days and then trading two years with 0.0001%, 1%, 3%, 10%, and 30% of all wealth | its yearly lead over an equal-weight basket at the prices of the same replay |

Each comparison is paired by world. Intervals are 95% bootstraps over worlds.

```bash
experiments/terrarium/run.sh        # about fifteen minutes on four cores
experiments/terrarium/analyse.py
rustup target add wasm32-unknown-unknown
experiments/terrarium/build_page.py # writes reports/terrarium/index.html
node experiments/terrarium/check_browser.mjs
```

## Added after the first results

**Does doubt work where there is something to find?** On 128 synthetic markets
where no learner showed skill, `conviction` changed nothing. In the 24 worlds
above it separated good hives from poor ones: trusted hives (conviction above
zero) led the basket by 12.0% a year, the others by 1.1%. That was noticed
afterwards, so it is tested again here, written down before the run.

- 48 new worlds, seeds 401 to 448, traded only at the unnoticed size.
- The claim holds if trusted hives lead by more than distrusted ones and a 95%
  bootstrap interval for the difference in means, over worlds within each group,
  excludes zero.

**Is it mutation, or strangers?** Switching mutation off also stopped the 2% of
births that bring in unrelated newcomers. The first question was therefore rerun
on the same 24 worlds with a third arm, mutation without strangers, and with
complete extinctions counted directly.
