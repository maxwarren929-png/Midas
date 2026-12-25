#!/usr/bin/env python3
"""Answer the three questions fixed in experiments/forge/fresh/README.md."""

import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "reports/prompt9/raw/forge-fresh"
DOUBT, RECKLESS = "The hive", "The hive, without doubt"
BASKET, CASH, PPO = "Equal weight, rebalanced daily", "Cash", "PPO"
DRAWS = 20_000


def main() -> None:
    growth: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    family: dict[str, str] = {}
    with (ROOT / "target/forge/fresh.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            family[row["market_id"]] = row["regime_family"]
            growth[row["contender"]][row["market_id"]].append(math.log1p(float(row["return"])))
    lost = 0
    for market in family:
        for path in sorted(RAW.glob(f"{market}/*/combined-ppo/seed-41-validation.json")):
            run = json.loads(path.read_text())
            lost += run["report"]["deaths"]
            worth = statistics.mean(agent["portfolio"]["net_worth"] for agent in run["agents"])
            growth[PPO][market].append(math.log(worth / 10_000))
    for name in (DOUBT, RECKLESS, BASKET, CASH, PPO):
        assert all(len(growth[name][market]) == 3 for market in family), f"{name} is incomplete"
    mean = {
        name: {market: statistics.mean(growth[name][market]) for market in family}
        for name in (DOUBT, RECKLESS, BASKET, CASH, PPO)
    }
    families = sorted(set(family.values()))
    members = {name: [m for m in family if family[m] == name] for name in families}

    def percent(value: float) -> str:
        return f"{100 * value:+.2f}%"

    print("| Regime family | With doubt | Without doubt | PPO | Basket | Cash |")
    print("|---|---:|---:|---:|---:|---:|")
    for name in [*families, None]:
        markets = members[name] if name else list(family)
        cells = [
            percent(statistics.mean(mean[c][m] for m in markets))
            for c in (DOUBT, RECKLESS, PPO, BASKET, CASH)
        ]
        print(f"| {name or '**All**'} | {' | '.join(cells)} |")

    print("\n| Question | Mean difference | 98.3% interval | Markets ahead | Answer |")
    print("|---|---:|---:|---:|---|")
    rng = random.Random(17)
    for question, one, two in (
        ("Doubt against no doubt", DOUBT, RECKLESS),
        ("Doubt against PPO", DOUBT, PPO),
        ("Doubt against the basket", DOUBT, BASKET),
    ):
        lead = {m: mean[one][m] - mean[two][m] for m in family}
        draws = sorted(
            sum(
                lead[rng.choice(group)] for group in members.values() for _ in range(len(group))
            )
            / len(lead)
            for _ in range(DRAWS)
        )
        low, high = (draws[round(share * (DRAWS - 1))] for share in (0.05 / 6, 1 - 0.05 / 6))
        answer = "yes" if low > 0 else "no" if high < 0 else "not shown"
        ahead = sum(value > 0 for value in lead.values())
        print(
            f"| {question} | {percent(statistics.mean(lead.values()))} | "
            f"{percent(low)} to {percent(high)} | {ahead} of {len(lead)} | {answer} |"
        )
    print(f"\n{len(family)} markets, three folds each. PPO lost {lost} agents.")


if __name__ == "__main__":
    main()
