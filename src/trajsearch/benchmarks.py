"""Reproducible benchmark runner; reports measurements without extrapolating them."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from .api import TrajectorySearch
from .config import estimate_memory
from .frechet import frechet_jax, frechet_numba, frechet_numpy


def _versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {"python": platform.python_version()}
    for name in ("faiss", "jax", "numba"):
        try:
            module = __import__(name)
            result[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            result[name] = None
    return result


def _timed(function: Any) -> tuple[Any, float]:
    start = time.perf_counter()
    value = function()
    return value, time.perf_counter() - start


def _frechet_bench(query: np.ndarray, candidates: np.ndarray) -> dict[str, float | str | None]:
    output: dict[str, float | str | None] = {}
    _, elapsed = _timed(lambda: frechet_numpy(query, candidates))
    output["numpy_seconds"] = elapsed
    try:
        _, compile_time = _timed(lambda: frechet_numba(query, candidates[:1], parallel=False))
        _, steady = _timed(lambda: frechet_numba(query, candidates, parallel=True))
        output["numba_compile_seconds"] = compile_time
        output["numba_steady_seconds"] = steady
    except ImportError:
        output["numba_compile_seconds"] = None
        output["numba_steady_seconds"] = None
    try:
        _, compile_time = _timed(lambda: frechet_jax(query, candidates[:1]))
        _, steady = _timed(lambda: frechet_jax(query, candidates))
        output["jax_compile_seconds"] = compile_time
        output["jax_steady_seconds"] = steady
    except ImportError:
        output["jax_compile_seconds"] = None
        output["jax_steady_seconds"] = None
    return output


def run_benchmark(
    n_trajectories: int,
    length: int,
    dimensions: int = 1,
    output_directory: str | Path = "benchmark-results",
    *,
    seed: int = 42,
    candidate_sizes: tuple[int, ...] = (500, 1000, 2500, 5000),
    index_kind: str = "hnsw",
    validation_size: int = 2,
) -> dict[str, Any]:
    """Benchmark index construction and search on synthetic random-walk data.

    The database is generated once, in chunks, into a memory-mapped ``.npy`` file
    under ``output_directory`` and reused on later runs. Timings are measured for
    this invocation; memory figures come from `estimate_memory`.
    Allocation errors propagate rather than being reported as results.

    Args:
        n_trajectories: Number of trajectories.
        length: Time points per trajectory.
        dimensions: Channels per time point.
        output_directory: Where ``benchmark.json``, ``benchmark.csv`` and the
            generated data are written.
        seed: Seed for the generator.
        candidate_sizes: Candidate pool sizes to time.
        index_kind: FAISS index type.
        validation_size: Queries used for Recall@k. Recall is only measured for
            databases of at most 10,000 trajectories.

    Returns:
        The report that is also written to ``benchmark.json``.

    Raises:
        ValueError: If a size argument is not positive.
    """
    if min(n_trajectories, length, dimensions) < 1:
        raise ValueError("benchmark sizes must be positive")
    if not candidate_sizes or min(candidate_sizes) < 1:
        raise ValueError("candidate_sizes must contain positive values")
    if validation_size < 1:
        raise ValueError("validation_size must be positive")
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / f"trajectories_{n_trajectories}_{length}_{dimensions}.npy"
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    if not raw_path.exists():
        data = np.lib.format.open_memmap(
            raw_path, mode="w+", dtype=np.float32, shape=(n_trajectories, length, dimensions)
        )
        chunk = max(1, min(100_000, n_trajectories))
        for begin in range(0, n_trajectories, chunk):
            end = min(begin + chunk, n_trajectories)
            steps = rng.normal(0.0, 0.2, size=(end - begin, length, dimensions)).astype(np.float32)
            data[begin:end] = np.cumsum(steps, axis=1)
        data.flush()
        del data
    generation_seconds = time.perf_counter() - start
    trajectories = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    estimate = estimate_memory(n_trajectories, length, dimensions)
    engine = TrajectorySearch(
        backend="auto", faiss_index=index_kind, candidate_k=max(candidate_sizes)
    )
    _, build_seconds = _timed(lambda: engine.fit(trajectories))
    query = np.asarray(trajectories[min(1234, n_trajectories - 1)])
    assert engine.trajectories is not None
    small = np.asarray(trajectories[: min(32, n_trajectories)])
    frechet_timings = _frechet_bench(query, small)
    diagnostic_k = min(10, n_trajectories, min(candidate_sizes))
    rows: list[dict[str, Any]] = []
    for candidate_k in candidate_sizes:
        query_embedding, embedding_seconds = _timed(lambda: engine.embedding.transform([query]))
        engine._prepare_search(min(candidate_k, n_trajectories))
        (_faiss_distances, faiss_indices), faiss_seconds = _timed(
            lambda candidate_k=candidate_k, query_embedding=query_embedding: engine.index.search(
                query_embedding, candidate_k
            )
        )
        valid_ids = np.asarray(faiss_indices[0], dtype=np.int64)
        valid_ids = valid_ids[valid_ids >= 0]
        backend = engine._select_backend()
        candidate_data = engine.trajectories[valid_ids]
        _, rerank_seconds = _timed(
            lambda candidate_data=candidate_data, backend=backend: engine._exact(
                query, candidate_data, backend
            )
        )
        _, rerank_steady_seconds = _timed(
            lambda candidate_data=candidate_data, backend=backend: engine._exact(
                query, candidate_data, backend
            )
        )
        result, search_seconds = _timed(
            lambda candidate_k=candidate_k: engine.search(query, k=10, candidate_k=candidate_k)
        )
        rows.append(
            {
                "n_trajectories": n_trajectories,
                "length": length,
                "dimensions": dimensions,
                "dtype": "float32",
                "index": index_kind,
                "candidate_k": candidate_k,
                "candidate_count": len(result.candidate_indices),
                "query_embedding_seconds": embedding_seconds,
                "faiss_retrieval_seconds": faiss_seconds,
                "exact_reranking_compile_seconds": rerank_seconds,
                "exact_reranking_seconds": rerank_steady_seconds,
                "end_to_end_search_seconds": search_seconds,
                "queries_per_second": 1.0 / search_seconds,
                "backend": result.backend,
            }
        )
    report: dict[str, Any] = {
        "measurement_status": "measured",
        "n_trajectories": n_trajectories,
        "length": length,
        "dimensions": dimensions,
        "dtype": "float32",
        "seed": seed,
        "generation_seconds": generation_seconds,
        "index_build_seconds": build_seconds,
        "estimated_memory": estimate.to_dict(),
        "index_memory_bytes_estimate": estimate.faiss_index_bytes,
        "hardware": {
            "cpu": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "gpu": _gpu_description(),
        },
        "versions": _versions(),
        "searches": rows,
        "frechet_timings": frechet_timings,
        "retrieval_quality": (
            engine.evaluate_retrieval(
                trajectories[: min(validation_size, n_trajectories)],
                k=diagnostic_k,
                candidate_sizes=candidate_sizes,
            )
            if n_trajectories <= 10_000
            else {
                "status": "not measured",
                "reason": "global exact comparison is intentionally disabled for large databases",
            }
        ),
        "note": "All reported timings are measured for this invocation; memory is an estimate.",
    }
    (output / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "benchmark.csv").open("w", encoding="utf-8") as handle:
        handle.write(
            "n_trajectories,length,dimensions,dtype,index,candidate_k,candidate_count,query_embedding_seconds,faiss_retrieval_seconds,exact_reranking_compile_seconds,exact_reranking_seconds,end_to_end_search_seconds,queries_per_second,backend\n"
        )
        for row in rows:
            handle.write(
                ",".join(
                    str(row[key])
                    for key in (
                        "n_trajectories",
                        "length",
                        "dimensions",
                        "dtype",
                        "index",
                        "candidate_k",
                        "candidate_count",
                        "query_embedding_seconds",
                        "faiss_retrieval_seconds",
                        "exact_reranking_compile_seconds",
                        "exact_reranking_seconds",
                        "end_to_end_search_seconds",
                        "queries_per_second",
                        "backend",
                    )
                )
                + "\n"
            )
    return report


def _gpu_description() -> str:
    """Return detected JAX accelerator names without making a performance claim."""
    try:
        import jax

        devices = [device for device in jax.devices() if device.platform == "gpu"]
        return ", ".join(str(device) for device in devices) if devices else "none detected"
    except (ImportError, RuntimeError):
        return "none detected"
