#!/bin/sh
# Score both learners on the fresh markets. About twenty minutes on four cores.
set -eu
cd "$(dirname "$0")/../.."
cargo build --release -p midas-forge -p midas-cli --bins
target/release/midas-forge suite --doubt --seeds 41 \
    --manifests experiments/forge/fresh --out target/forge/fresh.csv
python3 experiments/prompt9/run_experiment.py --stage forge-fresh --splits validation \
    --market-manifest experiments/forge/fresh/markets.csv \
    --condition-manifest experiments/forge/fresh/conditions.csv \
    --fold-manifest experiments/forge/fresh/folds.csv \
    --seeds 41 --jobs 4 --implementation-commit "$(git rev-parse HEAD)" >target/forge/fresh-ppo.log
