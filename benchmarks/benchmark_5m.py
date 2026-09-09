#!/usr/bin/env python3
"""Run the real 5M benchmark, or a smaller explicitly requested validation run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trajsearch.benchmarks import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-trajectories", type=int, default=5_000_000)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--dimensions", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("benchmark-results/5m"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-size", type=int, default=2)
    args = parser.parse_args()
    report = run_benchmark(
        args.n_trajectories,
        args.length,
        args.dimensions,
        args.output,
        seed=args.seed,
        validation_size=args.validation_size,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
