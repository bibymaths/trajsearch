"""Configuration dataclasses and memory planning utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class IndexConfig:
    """Concise FAISS index configuration."""

    kind: str = "hnsw"
    hnsw_m: int = 32
    ef_search: int = 128
    ef_construction: int = 80
    nlist: int = 4096
    nprobe: int = 32
    pq_m: int = 16
    pq_bits: int = 8
    train_size: int = 100_000
    add_batch_size: int = 100_000

    def __post_init__(self) -> None:
        kind = self.kind.lower().replace("-", "")
        aliases = {"flat": "flat", "hnsw": "hnsw", "ivf": "ivf", "ivfflat": "ivf", "ivfpq": "ivfpq"}
        if kind not in aliases:
            raise ValueError("index kind must be one of: flat, hnsw, ivf, ivfpq")
        object.__setattr__(self, "kind", aliases[kind])
        if self.hnsw_m < 4 or self.nlist < 1 or self.nprobe < 1 or self.add_batch_size < 1:
            raise ValueError("index parameters must be positive; hnsw_m must be at least 4")


@dataclass(frozen=True)
class MemoryEstimate:
    """Approximate memory plan in bytes; estimates are intentionally conservative."""

    raw_trajectories_bytes: int
    embedding_bytes: int
    faiss_index_bytes: int
    candidate_batch_bytes: int
    approximate_total_bytes: int

    def to_dict(self) -> dict[str, int | float]:
        values: dict[str, int | float] = asdict(self)
        for key, value in list(values.items()):
            values[f"{key}_gib"] = float(value) / 2**30
        return values


def estimate_memory(
    n_trajectories: int,
    trajectory_length: int,
    dimensions: int = 1,
    dtype: str | np.dtype[Any] = "float32",
    embedding: str = "raw",
    index: str = "hnsw",
    candidate_k: int = 1000,
    hnsw_m: int = 32,
) -> MemoryEstimate:
    """Estimate storage and working memory without allocating the dataset."""
    if min(n_trajectories, trajectory_length, dimensions, candidate_k) < 1:
        raise ValueError("sizes must be positive")
    itemsize = np.dtype(dtype).itemsize
    raw = n_trajectories * trajectory_length * dimensions * itemsize
    multiplier = 2 if embedding == "raw+derivative" else 1
    if embedding == "pca":
        raise ValueError(
            "PCA output size depends on pca_components; use raw estimates for planning"
        )
    embedding_bytes = n_trajectories * trajectory_length * dimensions * multiplier * 4
    faiss_bytes: float
    if index == "flat":
        faiss_bytes = embedding_bytes
    elif index == "hnsw":
        faiss_bytes = embedding_bytes + n_trajectories * hnsw_m * 4 * 1.25
    else:
        faiss_bytes = embedding_bytes + n_trajectories * 16
    candidate = candidate_k * trajectory_length * dimensions * itemsize
    total = int(raw + embedding_bytes + faiss_bytes + candidate)
    return MemoryEstimate(raw, embedding_bytes, int(faiss_bytes), candidate, total)
