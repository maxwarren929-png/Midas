#!/bin/sh
# Every Terrarium experiment. Results go to reports/terrarium/.
set -eu
cd "$(dirname "$0")/../.."
cargo build --release -p midas-terrarium -p midas-forge
mkdir -p reports/terrarium target/terrarium
target/release/midas-terrarium invasion --worlds 48 --first-seed 201 --years 100 --out reports/terrarium/invasion.csv
target/release/midas-terrarium evolution --worlds 24 --first-seed 101 --years 600 --out target/terrarium/evolution.csv
release() { # name, worlds in each of four parts, first seed, extra options
    name=$1 each=$2 first=$3
    shift 3
    for part in 0 1 2 3; do
        target/release/midas-forge release --worlds "$each" --first-seed $((first + each * part)) "$@" \
            --out "target/terrarium/$name-$part.csv" >"target/terrarium/$name-$part.log" &
    done
    wait
    {
        head -1 "target/terrarium/$name-0.csv"
        for part in 0 1 2 3; do tail -n +2 "target/terrarium/$name-$part.csv"; done
    } >"reports/terrarium/$name.csv"
}
release release 6 301
release conviction 12 401 --unnoticed
