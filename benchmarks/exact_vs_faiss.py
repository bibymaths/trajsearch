#!/usr/bin/env python3
"""Top-k quality and speed: FAISS two-stage search against exact search.

For each dataset and database size ``N`` the script builds the database, computes the
exact top-k of every query by brute force (``search(q, among=all rows)``, Numba backend,
ties broken by row index) and then measures each method against it:

``brute``
    ``search(q, k=k, among=np.arange(N))``: exact over every row; recall 1 by definition.
``faiss-flat``, ``faiss-hnsw``
    ``search(q, k=k, candidate_k=c)`` on a flat or HNSW FAISS index, for each ``c`` of
    ``--candidate-k`` (capped at ``N``).
``exact``
    ``search(q, k=k, mode="exact")``, the pruned exact mode. Recorded as
    ``"not available"`` when the installed trajsearch has no ``mode`` keyword.

Datasets (rows depend only on the seed, the dataset and the row number, so a smaller
database is a prefix of a larger one):

``walk``     Gaussian random walks.
``znorm``    The same walks, z-normalised per curve and coordinate.
``loop``     Closed curves (first point equals last point): a Brownian bridge pinned at
             zero plus a closed harmonic of random phase and amplitude. Endpoint and
             bounding-box lower bounds are nearly useless on these.
``cluster``  Prototype walks plus noise and a small monotone time warp, so true near
             neighbours exist.

Queries: by default half are database rows with noise and a time shift of one to three
samples, half are fresh curves from the same generator.

Metrics per (dataset, N, method, candidate_k), averaged over queries: tie-aware recall@k
(returned rows whose true distance is at most the true k-th distance, divided by k),
exact recall (overlap with the true top-k ids), the ratio of the returned to the true
k-th distance, exact distance computations per query, fit time, first-call time
(includes Numba compilation when the kernel was not yet compiled in this process),
warm median and minimum latency, and the wall time of the whole warm query batch.

Example::

    NUMBA_NUM_THREADS=16 python benchmarks/exact_vs_faiss.py --n 10000 20000 \\
        --datasets walk cluster --methods faiss-flat faiss-hnsw --candidate-k 2000 \\
        --output benchmark-results/exact_vs_faiss
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

import trajsearch
from trajsearch import TrajectorySearch
from trajsearch.benchmarks import _gpu_description, _versions

DATASETS = ("walk", "znorm", "loop", "cluster")
METHODS = ("brute", "faiss-flat", "faiss-hnsw", "exact")
LARGE_N = 200_000
CHUNK_ROWS = 10_000
N_PROTOTYPES = 300
STEP_SIGMA = 0.2
TIE_RTOL = 1e-9

Sampler = Callable[[int, np.random.Generator], np.ndarray]


# Data generation -------------------------------------------------------------------


def _walks(rng: np.random.Generator, rows: int, length: int, dims: int) -> np.ndarray:
    return np.cumsum(rng.normal(0.0, STEP_SIGMA, size=(rows, length, dims)), axis=1)


def _znormalise(curves: np.ndarray) -> np.ndarray:
    mean = curves.mean(axis=1, keepdims=True)
    std = curves.std(axis=1, keepdims=True)
    return (curves - mean) / np.maximum(std, 1e-12)


def _loops(rng: np.random.Generator, rows: int, length: int, dims: int) -> np.ndarray:
    walk = _walks(rng, rows, length, dims)
    s = np.linspace(0.0, 1.0, length)[None, :, None]
    bridge = walk - walk[:, :1] - s * (walk[:, -1:] - walk[:, :1])
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(rows, 1, 1))
    amplitude = rng.uniform(0.5, 2.0, size=(rows, 1, 1))
    angle = 2.0 * np.pi * s + phase
    harmonic = np.concatenate(
        [np.cos(angle + j * np.pi / 2.0) for j in range(dims)], axis=2
    )  # cos, -sin, -cos, ...: a circle in the first two coordinates
    curves = bridge + amplitude * harmonic
    curves[:, -1] = curves[:, 0]  # closed exactly, not only up to rounding
    return curves


def _warped(
    rng: np.random.Generator, prototypes: np.ndarray, rows: int, noise: float
) -> np.ndarray:
    _, length, dims = prototypes.shape
    which = rng.integers(0, len(prototypes), size=rows)
    s = np.linspace(0.0, 1.0, length)[None, :]
    strength = rng.uniform(-0.04, 0.04, size=(rows, 1))
    position = (s + strength * np.sin(np.pi * s)) * (length - 1)  # monotone, ends fixed
    left = np.clip(np.floor(position).astype(np.int64), 0, length - 2)
    fraction = (position - left)[:, :, None]
    base = prototypes[which[:, None], left]
    after = prototypes[which[:, None], left + 1]
    curves = base * (1.0 - fraction) + after * fraction
    return curves + rng.normal(0.0, noise, size=(rows, length, dims))


def make_dataset(
    name: str, n: int, length: int, dims: int, seed: int
) -> tuple[np.ndarray, Sampler]:
    """Return ``(data, sampler)``: ``n`` float32 rows and a sampler of fresh curves.

    Rows are generated in chunks of `CHUNK_ROWS`, each from its own seed, so the rows
    of a smaller ``n`` are a prefix of a larger one.
    """
    code = DATASETS.index(name)
    if name == "cluster":
        proto_rng = np.random.default_rng([seed, code, 1_000_000])
        prototypes = _walks(proto_rng, N_PROTOTYPES, length, dims)

        def generate(rng: np.random.Generator, rows: int) -> np.ndarray:
            return _warped(rng, prototypes, rows, noise=0.1)
    elif name == "walk":

        def generate(rng: np.random.Generator, rows: int) -> np.ndarray:
            return _walks(rng, rows, length, dims)
    elif name == "znorm":

        def generate(rng: np.random.Generator, rows: int) -> np.ndarray:
            return _znormalise(_walks(rng, rows, length, dims))
    elif name == "loop":

        def generate(rng: np.random.Generator, rows: int) -> np.ndarray:
            return _loops(rng, rows, length, dims)
    else:
        raise ValueError(f"unknown dataset {name!r}; choose from {', '.join(DATASETS)}")

    chunks = []
    for chunk in range((n + CHUNK_ROWS - 1) // CHUNK_ROWS):
        rng = np.random.default_rng([seed, code, chunk])
        chunks.append(generate(rng, CHUNK_ROWS))
    data = np.concatenate(chunks)[:n].astype(np.float32)

    def sampler(rows: int, rng: np.random.Generator) -> np.ndarray:
        return generate(rng, rows).astype(np.float32)

    return data, sampler


def make_queries(
    data: np.ndarray,
    sampler: Sampler,
    count: int,
    seed: int,
    perturbed_fraction: float = 0.5,
    noise: float = 0.05,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Perturbed database rows (noise plus a time shift) and fresh curves.

    ``noise`` is relative to the median per-row standard deviation of ``data``.
    """
    rng = np.random.default_rng([seed, 7])
    n, length, _ = data.shape
    n_perturbed = int(round(count * perturbed_fraction))
    sigma = noise * float(np.median(data.std(axis=1)))
    queries: list[np.ndarray] = []
    info: list[dict[str, Any]] = []
    for row in rng.choice(n, size=n_perturbed, replace=n_perturbed > n):
        shift = int(rng.integers(1, 4)) * int(rng.choice([-1, 1]))
        source = np.clip(np.arange(length) + shift, 0, length - 1)
        query = data[row][source] + rng.normal(0.0, sigma, size=data[row].shape)
        queries.append(query.astype(np.float32))
        info.append({"kind": "perturbed", "source_row": int(row), "shift": shift})
    for query in sampler(count - n_perturbed, rng):
        queries.append(query)
        info.append({"kind": "fresh", "source_row": None, "shift": 0})
    return queries, info


# Measurement -----------------------------------------------------------------------


def ground_truth(engine: TrajectorySearch, queries: Sequence[np.ndarray], n: int) -> list[Any]:
    """Exact distance from each query to every row, by brute force."""
    rows = np.arange(n)
    truth = []
    for query in queries:
        result = engine.search(query, k=n, among=rows)
        distances = np.empty(n)
        distances[result.indices] = result.distances
        truth.append({"distances": distances, "top": result.indices})
    return truth


def score(
    indices: np.ndarray, distances: np.ndarray, truth: dict[str, Any], k: int
) -> dict[str, float]:
    """Tie-aware recall, exact recall and k-th distance ratio of one result."""
    true_distances = truth["distances"]
    true_top = truth["top"][:k]
    kth = float(true_distances[true_top[-1]])
    returned = true_distances[indices]
    tolerance = TIE_RTOL * max(1.0, kth)
    returned_kth = float(np.sort(returned)[k - 1]) if len(returned) >= k else float("inf")
    if kth > 0:
        ratio = returned_kth / kth
    else:
        ratio = 1.0 if returned_kth <= tolerance else float("inf")
    return {
        "recall": float(np.count_nonzero(returned <= kth + tolerance)) / k,
        "exact_recall": len(np.intersect1d(indices, true_top)) / k,
        "distance_ratio": ratio,
        "distance_mismatch": float(np.max(np.abs(returned - distances), initial=0.0)),
    }


def run_method(
    search: Callable[[np.ndarray], Any],
    queries: Sequence[np.ndarray],
    truth: Sequence[dict[str, Any]],
    k: int,
    evaluations: Callable[[Any], float | None],
) -> dict[str, Any]:
    """Time one method on every query and score its results against the truth."""
    start = time.perf_counter()
    search(queries[0])
    first_call = time.perf_counter() - start

    latencies, results = [], []
    batch_start = time.perf_counter()
    for query in queries:
        start = time.perf_counter()
        results.append(search(query))
        latencies.append(time.perf_counter() - start)
    batch = time.perf_counter() - batch_start

    scores = [
        score(result.indices, result.distances, item, k)
        for result, item in zip(results, truth, strict=True)
    ]
    counts = [evaluations(result) for result in results]
    known = [count for count in counts if count is not None]
    return {
        "status": "measured",
        "recall_mean": float(np.mean([s["recall"] for s in scores])),
        "recall_min": float(np.min([s["recall"] for s in scores])),
        "exact_recall_mean": float(np.mean([s["exact_recall"] for s in scores])),
        "distance_ratio_mean": float(np.mean([s["distance_ratio"] for s in scores])),
        "distance_ratio_max": float(np.max([s["distance_ratio"] for s in scores])),
        "max_distance_mismatch": float(np.max([s["distance_mismatch"] for s in scores])),
        "exact_evaluations_per_query": float(np.mean(known)) if known else None,
        "first_call_seconds": first_call,
        "warm_median_seconds": float(np.median(latencies)),
        "warm_min_seconds": float(np.min(latencies)),
        "batch_seconds": batch,
        "per_query_recall": [s["recall"] for s in scores],
    }


def exact_mode_available(engine: TrajectorySearch, query: np.ndarray, k: int) -> bool:
    try:
        engine.search(query, k=k, mode="exact")  # type: ignore[call-arg]
    except TypeError as error:
        if "mode" in str(error):
            return False
        raise
    return True


def _fit(faiss_index: str, data: np.ndarray, default_k: int) -> tuple[TrajectorySearch, float]:
    engine = TrajectorySearch(faiss_index=faiss_index, backend="numba", candidate_k=default_k)
    start = time.perf_counter()
    engine.fit(data)
    return engine, time.perf_counter() - start


def benchmark_one(
    dataset: str, n: int, args: argparse.Namespace, log: Callable[[str], None]
) -> list[dict[str, Any]]:
    """All methods on one dataset at one size."""
    start = time.perf_counter()
    data, sampler = make_dataset(dataset, n, args.length, args.dims, args.seed)
    generation = time.perf_counter() - start
    queries, query_info = make_queries(
        data, sampler, args.queries, args.seed, args.perturbed_fraction, args.noise
    )
    candidate_sizes = sorted({min(c, n) for c in args.candidate_k})

    flat, flat_fit = _fit("flat", data, candidate_sizes[-1])
    start = time.perf_counter()
    truth = ground_truth(flat, queries, n)
    truth_seconds = time.perf_counter() - start
    log(f"{dataset} N={n}: data {generation:.2f} s, ground truth {truth_seconds:.2f} s")

    base = {
        "dataset": dataset,
        "n": n,
        "length": args.length,
        "dims": args.dims,
        "k": args.k,
        "queries": len(queries),
        "generation_seconds": generation,
        "ground_truth_seconds": truth_seconds,
    }
    rows: list[dict[str, Any]] = []
    k, all_rows = args.k, np.arange(n)
    for method in args.methods:
        if method == "brute":
            measured = run_method(
                lambda q: flat.search(q, k=k, among=all_rows), queries, truth, k, lambda r: n
            )
            rows.append({**base, "method": method, "candidate_k": None, "fit_seconds": flat_fit})
            rows[-1].update(measured)
        elif method in ("faiss-flat", "faiss-hnsw"):
            if method == "faiss-flat":
                engine, fit_seconds = flat, flat_fit
            else:
                engine, fit_seconds = _fit("hnsw", data, candidate_sizes[-1])
            for size in candidate_sizes:
                measured = run_method(
                    lambda q, e=engine, c=size: e.search(q, k=k, candidate_k=c),
                    queries,
                    truth,
                    k,
                    lambda r: float(len(r.candidate_indices)),
                )
                row = {**base, "method": method, "candidate_k": size, "fit_seconds": fit_seconds}
                rows.append({**row, **measured})
        elif method == "exact":
            row = {**base, "method": method, "candidate_k": None, "fit_seconds": flat_fit}
            if hasattr(flat, "prepare_exact"):  # time the bounds, built once per engine
                start = time.perf_counter()
                flat.prepare_exact()
                row["prepare_seconds"] = time.perf_counter() - start
            if not exact_mode_available(flat, queries[0], k):
                rows.append({**row, "status": "not available"})
            else:
                measured = run_method(
                    lambda q: flat.search(q, k=k, mode="exact"),  # type: ignore[call-arg]
                    queries,
                    truth,
                    k,
                    lambda r: getattr(r, "exact_evaluations", None),
                )
                rows.append({**row, **measured})
        else:
            raise ValueError(f"unknown method {method!r}")
        last = rows[-1]
        if last.get("status") == "measured":
            log(
                f"  {method:<10} c={last['candidate_k']}: recall {last['recall_mean']:.3f} "
                f"(min {last['recall_min']:.2f}), median {last['warm_median_seconds'] * 1e3:.1f} ms"
            )
        else:
            log(f"  {method:<10}: {last['status']}")
    for row in rows:
        row["query_kinds"] = [item["kind"] for item in query_info]
    return rows


# Reporting -------------------------------------------------------------------------


def hardware() -> dict[str, Any]:
    model = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    info: dict[str, Any] = {
        "cpu": model,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "gpu": _gpu_description(),
        "NUMBA_NUM_THREADS": os.environ.get("NUMBA_NUM_THREADS"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
    }
    try:
        info["load_average_at_start"] = list(os.getloadavg())
    except OSError:
        info["load_average_at_start"] = None
    try:
        import numba

        info["numba_threads"] = numba.get_num_threads()
    except ImportError:
        info["numba_threads"] = None
    try:
        import faiss

        info["faiss_omp_threads"] = faiss.omp_get_max_threads()
    except (ImportError, AttributeError):
        info["faiss_omp_threads"] = None
    return info


CSV_COLUMNS = (
    "dataset",
    "n",
    "length",
    "dims",
    "k",
    "queries",
    "method",
    "candidate_k",
    "status",
    "recall_mean",
    "recall_min",
    "exact_recall_mean",
    "distance_ratio_mean",
    "distance_ratio_max",
    "max_distance_mismatch",
    "exact_evaluations_per_query",
    "fit_seconds",
    "prepare_seconds",
    "first_call_seconds",
    "warm_median_seconds",
    "warm_min_seconds",
    "batch_seconds",
    "ground_truth_seconds",
)


def write_outputs(report: dict[str, Any], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "exact_vs_faiss.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "exact_vs_faiss.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in report["rows"]:
            writer.writerow({key: row.get(key) for key in CSV_COLUMNS})


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n", type=int, nargs="+", default=[20_000], help="database sizes")
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--dims", type=int, default=1)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--candidate-k", type=int, nargs="+", default=[500, 2000, 5000])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--perturbed-fraction", type=float, default=0.5, help="share of perturbed-row queries"
    )
    parser.add_argument(
        "--noise", type=float, default=0.05, help="query noise, relative to the row std"
    )
    parser.add_argument("--output", type=Path, default=Path("benchmark-results/exact_vs_faiss"))
    parser.add_argument(
        "--allow-large", action="store_true", help=f"allow N above {LARGE_N:,} rows"
    )
    args = parser.parse_args(argv)
    if min(args.n) < 1 or args.length < 2 or args.dims < 1 or args.queries < 1:
        parser.error("--n, --length, --dims and --queries must be positive (length >= 2)")
    if args.k < 1 or args.k > min(args.n) or min(args.candidate_k) < 1:
        parser.error("--k must be between 1 and the smallest --n; --candidate-k positive")
    if max(args.n) > LARGE_N and not args.allow_large:
        parser.error(f"N above {LARGE_N:,} needs --allow-large (ground truth is brute force)")
    if not 0.0 <= args.perturbed_fraction <= 1.0:
        parser.error("--perturbed-fraction must be between 0 and 1")
    return args


def main(argv: Sequence[str] | None = None, *, quiet: bool = False) -> dict[str, Any]:
    """Run the benchmark, write JSON and CSV to ``--output`` and return the report."""
    args = parse_args(argv)

    def log(message: str) -> None:
        if not quiet:
            print(message, flush=True)

    report: dict[str, Any] = {
        "benchmark": "exact_vs_faiss",
        "trajsearch_version": trajsearch.__version__,
        "versions": _versions(),
        "hardware": hardware(),
        "parameters": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in vars(args).items()
        },
        "settings": {
            "backend": "numba",
            "dtype": "float32",
            "hnsw": "trajsearch defaults (hnsw_m=32, ef_search=128, ef_construction=80)",
            "embedding": "raw, standardized (trajsearch defaults)",
            "ground_truth": "search(q, k=N, among=np.arange(N)), backend numba",
            "tie_tolerance": f"relative {TIE_RTOL} of max(1, true k-th distance)",
            "first_call": "the first search of each method; includes Numba compilation "
            "only if that kernel was not yet compiled in this process",
            "chunk_rows": CHUNK_ROWS,
            "cluster_prototypes": N_PROTOTYPES,
        },
        "rows": [],
    }
    started = time.perf_counter()
    for dataset in args.datasets:
        for n in args.n:
            report["rows"].extend(benchmark_one(dataset, n, args, log))
    report["total_seconds"] = time.perf_counter() - started
    write_outputs(report, args.output)
    log(f"wrote {args.output / 'exact_vs_faiss.json'} and .csv")
    return report


if __name__ == "__main__":
    main()
