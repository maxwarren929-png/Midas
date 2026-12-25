#!/bin/sh
# Every Terrarium experiment. Results go to reports/terrarium/.
set -eu
cd "$(dirname "$0")/../.."
cargo build --release -p midas-terrarium -p midas-forge
mkdir -p reports/terrarium target/terrarium
target/release/midas-terrarium invasion --worlds 48 --first-seed 201 --years 100 --out reports/terrarium/invasion.csv
target/release/midas-terrarium evolution --worlds 24 --first-seed 101 --years 600 --out target/terrarium/evolution.csv
for part in 0 1 2 3; do
    target/release/midas-forge release --worlds 6 --first-seed $((301 + 6 * part)) \
        --out target/terrarium/release-$part.csv >target/terrarium/release-$part.log &
done
wait
{
    head -1 target/terrarium/release-0.csv
    for part in 0 1 2 3; do tail -n +2 target/terrarium/release-$part.csv; done
} >reports/terrarium/release.csv
