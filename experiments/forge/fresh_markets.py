#!/usr/bin/env python3
"""Generate markets that neither learner has seen, from Prompt 9's own recipes.

Sixteen new histories of each of the eight regime families. Only the random
seeds differ from Prompt 9. Data go to the gitignored data/forge/fresh/ and the
manifest, with a SHA-256 for every history, is tracked beside this script.
"""

import concurrent.futures
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/prompt9"))
from build_suite import specification  # noqa: E402
from generate_market import generate  # noqa: E402

FAMILIES = (
    "uptrend", "downtrend", "sideways", "high-volatility",
    "low-volatility", "regime-switching", "cross-sectional", "correlated-stress",
)
INSTANCES = 16
FIRST_SEED = 7_000_000
DATA = ROOT / "data/forge/fresh"
MANIFESTS = ROOT / "experiments/forge/fresh"


def build(job: tuple[int, str, int]) -> dict[str, object]:
    index, family, instance = job
    name = f"fresh-{family}-{instance:02d}"
    seed = FIRST_SEED + 1_000 * index + instance
    output = DATA / name
    output.mkdir(parents=True, exist_ok=True)
    spec = output / "spec.json"
    spec.write_text(json.dumps(specification(name, family, seed)), encoding="ascii")
    metadata = generate(spec, output)
    return {
        "market_id": name,
        "regime_family": family,
        "holdout": "false",
        "seed": seed,
        "dataset": (output / "market.csv").relative_to(ROOT).as_posix(),
        "sha256": metadata["market_sha256"],
        "assets": ";".join(metadata["assets"]),
    }


def main() -> None:
    jobs = [(i, family, n) for i, family in enumerate(FAMILIES) for n in range(1, INSTANCES + 1)]
    with concurrent.futures.ProcessPoolExecutor() as pool:
        rows = list(pool.map(build, jobs))
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    manifest = MANIFESTS / "markets.csv"
    if manifest.exists():
        with manifest.open(newline="") as source:
            tracked = {row["market_id"]: row["sha256"] for row in csv.DictReader(source)}
        assert tracked == {row["market_id"]: row["sha256"] for row in rows}, "histories changed"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    shutil.copy(ROOT / "data/prompt9/manifests/folds.csv", MANIFESTS / "folds.csv")
    print(f"{len(rows)} fresh markets ready")


if __name__ == "__main__":
    main()
