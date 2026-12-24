"""FAISS index construction, persistence and GPU transfer."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import IndexConfig


def _faiss() -> Any:
    try:
        import faiss
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise ImportError("FAISS is required; install trajsearch or faiss-cpu") from exc
    return faiss


def build_index(
    embeddings: np.ndarray,
    config: IndexConfig,
    *,
    use_gpu: bool = False,
    gpu_device: int = 0,
) -> Any:
    """Build (and for IVF types, train) a FAISS index over the embeddings.

    Args:
        embeddings: Array of shape ``(N, F)``.
        config: Index settings.
        use_gpu: Move the finished index to a GPU.
        gpu_device: GPU device ordinal.

    Returns:
        The populated FAISS index.

    Raises:
        ValueError: If ``F`` is not divisible by ``config.pq_m`` for IVF-PQ.
        ImportError: If FAISS, or GPU FAISS when ``use_gpu`` is set, is unavailable.
    """
    faiss = _faiss()
    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    dimension = vectors.shape[1]
    if config.kind == "flat":
        index = faiss.IndexFlatL2(dimension)
    elif config.kind == "hnsw":
        index = faiss.IndexHNSWFlat(dimension, config.hnsw_m)
        index.hnsw.efSearch = config.ef_search
        index.hnsw.efConstruction = config.ef_construction
    elif config.kind in {"ivf", "ivfpq"}:
        quantizer = faiss.IndexFlatL2(dimension)
        if config.kind == "ivf":
            index = faiss.IndexIVFFlat(quantizer, dimension, min(config.nlist, len(vectors)))
        else:
            if dimension % config.pq_m:
                raise ValueError("embedding dimension must be divisible by pq_m for IVF-PQ")
            index = faiss.IndexIVFPQ(
                quantizer, dimension, min(config.nlist, len(vectors)), config.pq_m, config.pq_bits
            )
        sample = vectors[: min(config.train_size, len(vectors))]
        index.train(sample)
        index.nprobe = min(config.nprobe, index.nlist)
    else:  # pragma: no cover - IndexConfig validates this
        raise ValueError(f"unsupported index kind: {config.kind}")
    for start in range(0, len(vectors), config.add_batch_size):
        index.add(vectors[start : start + config.add_batch_size])
    if use_gpu:
        if not hasattr(faiss, "StandardGpuResources"):
            raise ImportError("GPU FAISS is unavailable; install a FAISS GPU build")
        resources = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(resources, gpu_device, index)
    return index


def save_faiss_index(index: Any, path: str) -> None:
    """Write a FAISS index to ``path``, copying it to the CPU first if needed."""
    faiss = _faiss()
    if hasattr(faiss, "index_gpu_to_cpu") and hasattr(index, "getDevice"):
        index = faiss.index_gpu_to_cpu(index)
    faiss.write_index(index, path)


def load_faiss_index(path: str, *, use_gpu: bool = False, gpu_device: int = 0) -> Any:
    """Read a FAISS index from ``path``, optionally moving it to a GPU.

    Raises:
        ImportError: If ``use_gpu`` is set and GPU FAISS is unavailable.
    """
    index = _faiss().read_index(path)
    if use_gpu:
        faiss = _faiss()
        if not hasattr(faiss, "StandardGpuResources"):
            raise ImportError("GPU FAISS is unavailable; install a FAISS GPU build")
        resources = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(resources, gpu_device, index)
    return index
