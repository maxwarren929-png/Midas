#!/usr/bin/env python3
"""Compare a forge suite with the repository's own Prompt 9 screening runs.

Both sides trade the same markets, validation folds, seeds, costs, and engine.
A forge run is one seed's hive of eight brains; a PPO run is the mean of its
eight agents. No PPO run lost an agent, so its returns are complete.

The screening's own equal-weight figures are not used. Its benchmark agent is
replaced by a fresh one with new cash when it falls below the bankruptcy
threshold, and the reset is averaged into the result.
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

    untouched: dict[tuple[str, str], float] = {}
    screened: dict[str, dict[tuple[str, str, int], float]] = defaultdict(dict)
    with open(SCREENING, newline="") as source:
        for row in csv.DictReader(source):
            if row["split"] == "validation":
                key = (row["market_id"], row["fold"], int(row["seed"]))
                value = float(row["ending_net_worth"]) / 10_000 - 1
                if row["condition"] == "equal-weight" and row["deaths"] == "0":
                    untouched[key[:2]] = value
                if row["condition"] == "combined-ppo":
                    assert row["deaths"] == "0", f"{key} lost an agent"
                screened[row["condition"]][key] = value

    # Where no agent was replaced, both programs must price the basket alike.
    drift = max(abs(basket[key] - value) for key, value in untouched.items())
    assert drift < 1e-4, f"the two programs disagree by {drift}"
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
    print(
        f"\n{len(forge)} paired runs. On the {len(untouched)} of {len(basket)} market-folds where the "
        f"screening replaced nobody,\nboth programs agree on equal weight to within {drift:.1e}."
    )


if __name__ == "__main__":
    main()
