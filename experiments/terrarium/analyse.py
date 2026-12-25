#!/usr/bin/env python3
"""Answer the questions fixed in experiments/terrarium/README.md."""

import csv
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports/terrarium"
DRAWS = 20_000


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def interval(values: list[float], centre=statistics.mean) -> tuple[float, float, float]:
    """The centre of `values` and its 95% bootstrap interval over worlds."""
    rng = random.Random(17)
    draws = sorted(centre(rng.choices(values, k=len(values))) for _ in range(DRAWS))
    return centre(values), draws[round(0.025 * DRAWS)], draws[round(0.975 * DRAWS) - 1]


def percent(values: tuple[float, float, float]) -> str:
    return "{:+.1f}% ({:+.1f}% to {:+.1f}%)".format(*(100 * value for value in values))


def evolution() -> None:
    worlds: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows(ROOT / "target/terrarium/evolution.csv"):
        worlds[row["arm"], row["seed"]].append(row)
    lines = ["arm,seed,extinctions,first_year_of_one_line,founding_lines,worst_fall,median_volatility,median_echo"]
    summary: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (arm, seed), years in worlds.items():
        assert len(years) == 600
        late = years[300:]
        peak = worst = 0.0
        # The worst fall within any one year misses slower ones, so follow the
        # yearly closes as well.
        for year in late:
            peak = max(peak, float(year["index"]))
            worst = max(worst, float(year["drawdown"]), 1 - float(year["index"]) / peak)
        alone = [int(year["year"]) for year in years if int(year["lines"]) == 1]
        facts = {
            "extinctions": float(years[-1]["extinctions"]),
            "alone": alone[0] if alone else 0,
            "lines": float(years[-1]["lines"]),
            "fall": worst,
            "volatility": statistics.median(float(year["volatility"]) for year in late),
            "echo": statistics.median(float(year["echo"]) for year in late),
        }
        for name, value in facts.items():
            summary[arm][name].append(value)
        lines.append(f"{arm},{seed}," + ",".join(f"{value:.6g}" for value in facts.values()))
    (REPORTS / "evolution.csv").write_text("\n".join(lines) + "\n")
    arms = ("both", "mutation", "neither")
    print("## Does inherited change matter?\n")
    print("| | Mutation and strangers | Mutation only | Neither |\n|---|---:|---:|---:|")
    middle = statistics.median
    for label, show in (
        ("Worlds that died out completely at least once",
         lambda a: f"{sum(v > 0 for v in a['extinctions'])} of {len(a['extinctions'])}"),
        ("Complete extinctions, all worlds", lambda a: f"{sum(a['extinctions']):.0f}"),
        ("Worlds ever down to one founding line",
         lambda a: f"{sum(v > 0 for v in a['alone'])} of {len(a['alone'])}"),
        ("Worst fall in the last 300 years, median", lambda a: f"{middle(a['fall']):.1%}"),
        ("Daily volatility, median", lambda a: f"{middle(a['volatility']):.2%}"),
        ("Correlation of one day with the next, median", lambda a: f"{middle(a['echo']):+.2f}"),
    ):
        print(f"| {label} | {' | '.join(show(summary[arm]) for arm in arms)} |")
    for arm in arms[1:]:
        lead = [a - b for a, b in zip(summary[arm]["fall"], summary["both"]["fall"])]
        print(f"\nWorst fall, {arm} against both: {percent(interval(lead))}, "
              f"deeper in {sum(v > 0 for v in lead)} of {len(lead)}")


def invasion() -> None:
    falls: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows(REPORTS / "invasion.csv"):
        falls[row["newcomers"]][row["seed"]] = float(row["drawdown"])
    print("\n## Who breaks a market?\n")
    print("| Newcomers with a quarter of the wealth | Median fall | Change against nobody | Falls over 50% |")
    print("|---|---:|---:|---:|")
    for kind, worlds in falls.items():
        change = [worlds[seed] - falls["nobody"][seed] for seed in worlds]
        print(
            f"| {kind} | {statistics.median(worlds.values()):.1%} | "
            f"{'' if kind == 'nobody' else percent(interval(change))} | "
            f"{sum(v > 0.5 for v in worlds.values())} of {len(worlds)} |"
        )


def release() -> None:
    worlds: dict[str, dict[float, dict[str, float]]] = defaultdict(dict)
    for row in rows(REPORTS / "release.csv"):
        worlds[row["seed"]][float(row["share"])] = {
            name: float(row[name]) for name in ("hive", "basket", "conviction", "ahead_of_untrained")
        }
    shares = sorted(next(iter(worlds.values())))
    small = shares[0]
    print("\n## What is an edge worth once it moves prices?\n")
    print("Growth is a year's, from mean log growth. Leads are yearly differences in log "
          "growth.\nThe last column is the measure fixed beforehand. It flatters the basket, "
          "which\nrebalances on paper at prices the hive is moving.\n")
    print("| Share of all wealth | Hive's own growth | Against the basket in the untouched world "
          "| Worlds ahead | Against the basket at the moved prices |\n|---|---:|---:|---:|---:|")
    for share in shares:
        own = [world[share]["hive"] for world in worlds.values()]
        lead = [world[share]["hive"] - world[small]["basket"] for world in worlds.values()]
        fixed = [world[share]["hive"] - world[share]["basket"] for world in worlds.values()]
        print(f"| {100 * share:g}% | {100 * math.expm1(statistics.mean(own)):+.1f}% | {percent(interval(lead))} | "
              f"{sum(v > 0 for v in lead)} of {len(lead)} | {percent(interval(fixed))} |")
    for share in shares[1:]:
        lost = [world[share]["hive"] - world[small]["hive"] for world in worlds.values()]
        print(f"\nOwn growth at {100 * share:g}% against unnoticed: {percent(interval(lost))}")
    even = [world[small]["basket"] for world in worlds.values()]
    print(f"\nThe basket in the untouched world: {100 * math.expm1(statistics.mean(even)):+.1f}%")
    ranks = [world[small]["ahead_of_untrained"] for world in worlds.values()]
    print(f"\nIt beats at least 95% of untrained brains in {sum(v >= 0.95 for v in ranks)} of {len(ranks)} worlds.")
    print("\nUnnoticed lead, by how far `conviction` would have trusted the hive (looked at afterwards):")
    for name, keep in (("not at all", lambda c: c == 0), ("in part", lambda c: c > 0)):
        lead = [w[small]["hive"] - w[small]["basket"] for w in worlds.values() if keep(w[small]["conviction"])]
        print(f"- {name}: {percent(interval(lead))}, median {100 * statistics.median(lead):+.1f}%, {len(lead)} worlds")


def conviction() -> None:
    groups: dict[bool, list[float]] = {True: [], False: []}
    for row in rows(REPORTS / "conviction.csv"):
        groups[float(row["conviction"]) > 0].append(float(row["hive"]) - float(row["basket"]))
    print("\n## Does doubt work where there is something to find?\n")
    for trusted, lead in groups.items():
        print(f"- {'trusted' if trusted else 'distrusted'}: {percent(interval(lead))}, "
              f"median {100 * statistics.median(lead):+.1f}%, ahead in {sum(v > 0 for v in lead)} of {len(lead)}")
    rng = random.Random(17)
    gap = lambda: statistics.mean(rng.choices(groups[True], k=len(groups[True]))) - statistics.mean(
        rng.choices(groups[False], k=len(groups[False])))
    draws = sorted(gap() for _ in range(DRAWS))
    centre = statistics.mean(groups[True]) - statistics.mean(groups[False])
    low, high = draws[round(0.025 * DRAWS)], draws[round(0.975 * DRAWS) - 1]
    print(f"\nDifference: {percent((centre, low, high))}. The claim {'holds' if low > 0 else 'does not hold'}.")


if __name__ == "__main__":
    evolution()
    invasion()
    release()
    conviction()
