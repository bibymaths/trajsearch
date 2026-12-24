"""Command-line interface.

The CLI is a thin wrapper: every subcommand delegates to `TrajectorySearch`
or `run_benchmark`, so it has no separate numerical path.
It is installed as both ``trajsearch`` and ``trajectory-search``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ._version import __version__
from .api import TrajectorySearch


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the ``build``, ``query`` and ``benchmark`` subcommands.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="trajsearch",
        description=(
            "Retrieve trajectory candidates with FAISS and rerank them by exact "
            "discrete Fréchet distance."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="build and save a FAISS trajectory index")
    build.add_argument(
        "--input",
        required=True,
        type=Path,
        help="trajectories as .npy or .npz, (N, T) or (N, T, D)",
    )
    build.add_argument(
        "--index",
        default="hnsw",
        choices=["flat", "hnsw", "ivf", "ivfpq"],
        help="FAISS index type (default: hnsw)",
    )
    build.add_argument(
        "--embedding",
        default="raw",
        choices=["raw", "raw+derivative", "pca"],
        help="fixed-length representation used for retrieval (default: raw)",
    )
    build.add_argument("--output", required=True, type=Path, help="directory to write the index to")
    build.add_argument(
        "--candidate-k", type=int, default=1000, help="FAISS candidates per query (default: 1000)"
    )
    build.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "numpy", "numba", "jax"],
        help="exact Fréchet backend (default: auto)",
    )

    query = subparsers.add_parser("query", help="query a saved index")
    query.add_argument("--index", required=True, type=Path, help="directory written by `build`")
    query.add_argument("--query", required=True, type=Path, help="query as .npy, (T,) or (T, D)")
    query.add_argument("--top-k", type=int, default=10, help="matches to return (default: 10)")
    query.add_argument(
        "--candidate-k",
        type=int,
        default=None,
        help="FAISS candidates for this query (default: the value saved with the index)",
    )

    benchmark = subparsers.add_parser("benchmark", help="run the reproducible synthetic benchmark")
    benchmark.add_argument("--n-trajectories", type=int, default=5_000_000)
    benchmark.add_argument("--length", type=int, default=128)
    benchmark.add_argument("--dimensions", type=int, default=1)
    benchmark.add_argument("--output", type=Path, default=Path("benchmark-results"))
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: Arguments without the program name. ``None`` reads ``sys.argv``.

    Returns:
        The process exit code, ``0`` on success.
    """
    args = build_parser().parse_args(argv)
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
