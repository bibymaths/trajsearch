"""Argparse CLI that delegates all computation to :class:`TrajectorySearch`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .api import TrajectorySearch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trajectory-search")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="build and persist a FAISS trajectory index")
    build.add_argument("--input", required=True, type=Path)
    build.add_argument("--index", default="hnsw", choices=["flat", "hnsw", "ivf", "ivfpq"])
    build.add_argument("--embedding", default="raw", choices=["raw", "raw+derivative", "pca"])
    build.add_argument("--output", required=True, type=Path)
    build.add_argument("--candidate-k", type=int, default=1000)
    build.add_argument("--backend", default="auto", choices=["auto", "numpy", "numba", "jax"])
    query = subparsers.add_parser("query", help="query a persisted index")
    query.add_argument("--index", required=True, type=Path)
    query.add_argument("--query", required=True, type=Path)
    query.add_argument("--top-k", type=int, default=10)
    query.add_argument("--candidate-k", type=int, default=None)
    benchmark = subparsers.add_parser("benchmark", help="run the reproducible benchmark")
    benchmark.add_argument("--n-trajectories", type=int, default=5_000_000)
    benchmark.add_argument("--length", type=int, default=128)
    benchmark.add_argument("--dimensions", type=int, default=1)
    benchmark.add_argument("--output", type=Path, default=Path("benchmark-results"))
    args = parser.parse_args(argv)
    if args.command == "build":
        engine = TrajectorySearch(
            faiss_index=args.index,
            embedding=args.embedding,
            candidate_k=args.candidate_k,
            backend=args.backend,
        ).fit(args.input)
        engine.save(args.output)
        print(f"saved index to {args.output}")
    elif args.command == "query":
        engine = TrajectorySearch.load(args.index)
        result = engine.search(
            np.load(args.query, allow_pickle=False), k=args.top_k, candidate_k=args.candidate_k
        )
        print(result.to_dataframe().to_string(index=False))
    elif args.command == "benchmark":
        from .benchmarks import run_benchmark

        report = run_benchmark(args.n_trajectories, args.length, args.dimensions, args.output)
        print(json.dumps(report, indent=2))
    return 0
