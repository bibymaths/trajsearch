"""Exact top-k search over every row, pruned by admissible lower bounds (internal).

`exact_topk` returns the same ``k`` rows and distances as computing the discrete
Fréchet distance to every row with the Numba kernel and sorting by
``(distance, row)``, ties included:

* every distance it computes comes from the same kernel arithmetic (`_pair`, or
  `_pair_bounded`, which gives the same value unless it abandons);
* the threshold is always the ``k``-th best distance among rows computed so far, so it
  never falls below the true ``k``-th best distance ``d_k``;
* a row is skipped only when a lower bound exceeds the threshold (`prunable`), or
  abandoned only when a DP row minimum exceeds it; either way its distance is strictly
  greater than ``d_k``, so it cannot be among the first ``k`` by ``(distance, row)``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .bounds import prunable
from .frechet.numba import (
    _batch,
    _batch_bounded,
    _canonical_query,
    _pair,
    _pair_bounded,
    _seed_size,
)


@dataclass
class ExactTopK:
    """Outcome of `exact_topk`.

    Attributes:
        rows: The ``k`` best rows by ``(distance, row)``.
        distances: Their exact distances.
        computed: Every row whose distance was computed (abandoned ones included).
        evaluations: Number of kernel calls, abandoned ones included.
    """

    rows: np.ndarray
    distances: np.ndarray
    computed: np.ndarray
    evaluations: int


def _distances(
    query: np.ndarray,
    points: np.ndarray | Sequence[np.ndarray],
    rows: np.ndarray,
    threshold: float,
) -> np.ndarray:
    if isinstance(points, np.ndarray):
        block = points[rows]
        if not np.isfinite(threshold):
            return np.asarray(_batch(query, block)) if len(block) > 1 else _single(query, block[0])
        return np.asarray(_batch_bounded(query, block, threshold))
    output = np.empty(len(rows), dtype=np.float64)
    for position, row in enumerate(rows):
        item = points[int(row)]
        if np.isfinite(threshold):
            output[position] = _pair_bounded(query, item, threshold)
        else:
            output[position] = _pair(query, item)
    return output


def _threads() -> int:
    try:
        from numba import get_num_threads
    except ImportError:  # pragma: no cover
        return 1
    return int(get_num_threads())


def _single(query: np.ndarray, item: np.ndarray) -> np.ndarray:
    return np.asarray([_pair(query, item)], dtype=np.float64)


def _update(best: np.ndarray, values: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    """Keep the ``k`` smallest finite values seen so far; return them and the threshold."""
    merged = np.concatenate([best, values[np.isfinite(values)]])
    if len(merged) > k:
        merged = np.partition(merged, k - 1)[:k]
    threshold = float(merged.max()) if len(merged) >= k else float(np.inf)
    return merged, threshold


def exact_topk(
    query: np.ndarray,
    points: np.ndarray | Sequence[np.ndarray],
    k: int,
    *,
    seed_rows: np.ndarray | None = None,
    lower_bounds: np.ndarray | None = None,
    refine: Callable[[np.ndarray], np.ndarray] | None = None,
    pivot_rows: np.ndarray | None = None,
    pivot_bounds: Callable[[np.ndarray], np.ndarray] | None = None,
) -> ExactTopK:
    """The ``k`` nearest rows by exact distance, computing as few as the bounds allow.

    Args:
        query: The query as points, ``(T, D)`` float64.
        points: The database as points: ``(N, T, D)`` float64 (C-contiguous) or a list
            of ``(T_i, D)`` float64 arrays.
        k: Number of matches.
        seed_rows: Rows likely to be near (FAISS candidates, nearest first); the first
            ``max(4k, 64, threads)`` are computed in full to set the first threshold.
            Without them the rows with the smallest lower bounds are used.
        lower_bounds: An admissible lower bound per row, ``(N,)``; ``None`` for zeros.
        refine: Optional tighter admissible bound for a block of rows (applied after
            ``lower_bounds``, before the kernel).
        pivot_rows: Rows of a pivot table; computed in full with the seed, and their
            distances passed to ``pivot_bounds``.
        pivot_bounds: Given the query's distances to ``pivot_rows``, an admissible lower
            bound per row, ``(N,)``; combined with ``lower_bounds`` by maximum.

    Returns:
        The rows, their distances and the work done.

    Raises:
        ValueError: If ``k`` is not positive or the database is empty.
    """
    n = len(points)
    if k < 1:
        raise ValueError("k must be positive")
    if n == 0:
        raise ValueError("the database is empty")
    q = _canonical_query(query)
    k_eff = min(k, n)
    bounds = (
        np.zeros(n, dtype=np.float64)
        if lower_bounds is None
        else np.asarray(lower_bounds, dtype=np.float64).copy()
    )
    distance = np.full(n, np.inf, dtype=np.float64)
    done = np.zeros(n, dtype=bool)
    seed_size = min(n, _seed_size(k_eff))
    if seed_rows is not None and len(seed_rows):
        _, first = np.unique(np.asarray(seed_rows, dtype=np.int64), return_index=True)
        seed = np.asarray(seed_rows, dtype=np.int64)[np.sort(first)][:seed_size]
    else:
        seed = np.lexsort((np.arange(n), bounds))[:seed_size].astype(np.int64)
    if pivot_rows is not None and len(pivot_rows):
        seed = np.unique(np.concatenate([seed, np.asarray(pivot_rows, dtype=np.int64)]))
    distance[seed] = _distances(q, points, seed, np.inf)
    done[seed] = True
    evaluations = len(seed)
    best, threshold = _update(np.empty(0), distance[seed], k_eff)
    if pivot_rows is not None and len(pivot_rows) and pivot_bounds is not None:
        bounds = np.maximum(bounds, pivot_bounds(distance[np.asarray(pivot_rows, dtype=np.int64)]))
    remaining = np.flatnonzero(~done & ~prunable(bounds, threshold))
    order = remaining[np.lexsort((remaining, bounds[remaining]))]
    threads = _threads()
    block, largest = max(2 * threads, 32), max(32 * threads, 1024)
    position = 0
    while position < len(order):
        rows = order[position : position + block]
        position += len(rows)
        block = min(2 * block, largest)
        keep = ~prunable(bounds[rows], threshold)
        if not keep[0]:
            break  # sorted by bound: every later row is pruned too
        rows = rows[keep]
        if refine is not None:
            rows = rows[~prunable(refine(rows), threshold)]
            if not len(rows):
                continue
        values = _distances(q, points, rows, threshold)
        evaluations += len(rows)
        distance[rows] = values
        done[rows] = True
        best, threshold = _update(best, values, k_eff)
    computed = np.flatnonzero(done)
    finite = computed[np.isfinite(distance[computed])]
    top = finite[np.lexsort((finite, distance[finite]))][:k_eff]
    return ExactTopK(rows=top, distances=distance[top], computed=computed, evaluations=evaluations)
