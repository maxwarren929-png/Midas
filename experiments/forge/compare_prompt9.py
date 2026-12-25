#!/usr/bin/env python3
"""Compare a forge suite with the repository's own Prompt 9 screening runs.

Both sides trade the same markets, validation folds, seeds, costs, and engine.
A forge run is one seed's hive of eight brains; a PPO run is the mean of its
eight agents.
"""

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCREENING = ROOT / "reports/prompt9/screening/per-run-results.csv"
BASKET = "Equal weight, rebalanced daily"


def main() -> None:
    forge: dict[tuple[str, str, int], float] = {}
    basket: dict[tuple[str, str], float] = {}
    family: dict[str, str] = {}
    with open(sys.argv[1], newline="") as source:
        for row in csv.DictReader(source):
            key = (row["market_id"], row["fold"])
            family[row["market_id"]] = row["regime_family"]
            if row["contender"].startswith("Hive of seed "):
                forge[(*key, int(row["contender"].split()[-1]))] = float(row["return"])
            elif row["contender"] == BASKET:
                basket[key] = float(row["return"])

    screened: dict[str, dict[tuple[str, str, int], float]] = defaultdict(dict)
    with open(SCREENING, newline="") as source:
        for row in csv.DictReader(source):
            if row["split"] == "validation":
                key = (row["market_id"], row["fold"], int(row["seed"]))
                screened[row["condition"]][key] = float(row["ending_net_worth"]) / 10_000 - 1

    # Both programs priced the same basket, so any gap is an accounting error.
    drift = max(
        abs(basket[key[:2]] - value)
        for key, value in screened["equal-weight"].items()
        if key[:2] in basket
    )
    ppo = {key: value for key, value in screened["combined-ppo"].items() if key in forge}
    assert ppo.keys() == forge.keys(), "the suite and the screening cover different runs"

    def line(name: str, keys: list[tuple[str, str, int]]) -> str:
        ours = [forge[key] for key in keys]
        theirs = [ppo[key] for key in keys]
        even = [basket[key[:2]] for key in keys]
        share = lambda wins: f"{100 * sum(wins) / len(keys):.0f}%"
        return (
            f"| {name} | {100 * statistics.mean(ours):+.2f}% | {100 * statistics.mean(theirs):+.2f}% "
            f"| {100 * statistics.mean(even):+.2f}% | {share(o > 0 for o in ours)} "
            f"| {share(o > p for o, p in zip(ours, theirs))} "
            f"| {share(o > e for o, e in zip(ours, even))} |"
        )

    print("| Regime family | Forge | Combined PPO | Equal weight | Forge profitable | Forge beat PPO | Forge beat equal weight |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name in sorted(set(family.values())):
        print(line(name, [key for key in forge if family[key[0]] == name]))
    print(line("**All**", list(forge)))
    print(f"\n{len(forge)} paired runs. Largest equal-weight disagreement between programs: {drift:.6f}")


if __name__ == "__main__":
    main()
