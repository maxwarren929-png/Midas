#!/usr/bin/env python3
"""Compile the Terrarium for browsers and pack it into one page.

Needs the WebAssembly target once: rustup target add wasm32-unknown-unknown
"""

import base64
import csv
import json
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/terrarium"
WASM = ROOT / "target/wasm32-unknown-unknown/web/midas_terrarium_web.wasm"
PRICES = ROOT / "data/current/current_market_2003_2026.csv"
OUT = ROOT / "reports/terrarium/index.html"
DAYS = 2_520


def fingerprint(prices: list[float]) -> dict[str, float]:
    """The same measurements as `census::fingerprint`."""
    returns = [math.log(b / a) for a, b in zip(prices, prices[1:])]

    def spread(values: list[float]) -> tuple[float, float]:
        mean = sum(values) / len(values)
        return mean, sum((v - mean) ** 2 for v in values) / len(values)

    def correlation(values: list[float], lag: int) -> float:
        mean, variance = spread(values)
        pairs = zip(values[lag:], values)
        return sum((a - mean) * (b - mean) for a, b in pairs) / len(values) / variance

    mean, variance = spread(returns)
    sizes = [abs(value) for value in returns]
    peak = drawdown = 0.0
    for price in prices:
        peak = max(peak, price)
        drawdown = max(drawdown, 1 - price / peak)
    return {
        "volatility": math.sqrt(variance),
        "kurtosis": sum((r - mean) ** 4 for r in returns) / len(returns) / variance**2,
        "echo": correlation(returns, 1),
        "clustering": sum(correlation(sizes, lag) for lag in range(1, 6)) / 5,
        "drawdown": drawdown,
    }


def main() -> None:
    subprocess.run(
        ["cargo", "build", "--quiet", "-p", "midas-terrarium-web", "--profile", "web",
         "--target", "wasm32-unknown-unknown"],
        cwd=ROOT, check=True,
    )
    with PRICES.open(newline="") as source:
        spy = [float(row["close"]) for row in csv.DictReader(source) if row["asset"] == "SPY"]
    findings = HERE / "findings.html"
    page = (HERE / "page.html").read_text(encoding="utf-8")
    for name, value in (
        ("@@WASM@@", base64.b64encode(WASM.read_bytes()).decode("ascii")),
        ("@@SPY@@", json.dumps({k: round(v, 6) for k, v in fingerprint(spy[-DAYS - 1 :]).items()})),
        ("@@FINDINGS@@", findings.read_text(encoding="utf-8") if findings.exists() else ""),
    ):
        assert page.count(name) == 1, name
        page = page.replace(name, value)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(page) // 1024} KB)")


if __name__ == "__main__":
    main()
