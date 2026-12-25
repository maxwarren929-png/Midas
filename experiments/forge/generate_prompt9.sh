#!/bin/sh
# Rebuild the gitignored Prompt 9 development markets from their tracked
# specifications and check each against its tracked SHA-256.
set -eu
cd "$(dirname "$0")/../.."
tail -n +2 data/prompt9/manifests/markets.csv | while IFS=, read -r _ _ holdout _ dataset _ spec sum _; do
    [ "$holdout" = false ] || continue
    [ -f "$dataset" ] || python3 experiments/prompt9/generate_market.py --config "$spec" --output "$(dirname "$dataset")" >/dev/null
    echo "$sum  $dataset" | sha256sum --check --quiet
done
echo "development markets ready"
