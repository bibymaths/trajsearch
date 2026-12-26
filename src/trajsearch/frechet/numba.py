"""Numba-compiled discrete Fréchet kernels for the CPU."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

try:
    from numba import get_num_threads, njit, prange
except ImportError:  # pragma: no cover - package dependency normally supplies this
    njit = None  # type: ignore[assignment]
    prange = range  # type: ignore[assignment,misc]
    get_num_threads = None  # type: ignore[assignment]


if njit is not None:

    @njit(cache=True)
    def _pair(query: np.ndarray, trajectory: np.ndarray) -> float:
        previous = np.full(trajectory.shape[0], np.inf, dtype=np.float64)
        current = np.empty(trajectory.shape[0], dtype=np.float64)
        for i in range(query.shape[0]):
            left = np.inf
            for j in range(trajectory.shape[0]):
                total = 0.0
                for d in range(query.shape[1]):
                    delta = query[i, d] - trajectory[j, d]
                    total += delta * delta
                local = np.sqrt(total)
                if i == 0 and j == 0:
                    value = local
                elif i == 0:
                    value = max(left, local)
                elif j == 0:
                    value = max(previous[j], local)
                else:
                    predecessor = min(previous[j], previous[j - 1], left)
                    value = max(predecessor, local)
                current[j] = value
                left = value
            previous, current = current, previous
        return previous[-1]

    @njit(cache=True, parallel=True)
    def _batch(query: np.ndarray, trajectories: np.ndarray) -> np.ndarray:
        output = np.empty(trajectories.shape[0], dtype=np.float64)
        for n in prange(trajectories.shape[0]):
            output[n] = _pair(query, trajectories[n])
        return output

    @njit(cache=True)
    def _pair_bounded(query: np.ndarray, trajectory: np.ndarray, threshold: float) -> float:
        # Same arithmetic as _pair, so unabandoned results are bit-identical. Every
        # monotone coupling passes through each row, so the distance is at least the
        # smallest value of any row: once a row's minimum exceeds the threshold the
        # result does too, and +inf is returned. Strictly greater, not greater or
        # equal, so a candidate that ties the threshold is still computed exactly.
        previous = np.full(trajectory.shape[0], np.inf, dtype=np.float64)
        current = np.empty(trajectory.shape[0], dtype=np.float64)
        for i in range(query.shape[0]):
            left = np.inf
            row_min = np.inf
            for j in range(trajectory.shape[0]):
                total = 0.0
                for d in range(query.shape[1]):
                    delta = query[i, d] - trajectory[j, d]
                    total += delta * delta
                local = np.sqrt(total)
                if i == 0 and j == 0:
                    value = local
                elif i == 0:
                    value = max(left, local)
                elif j == 0:
                    value = max(previous[j], local)
                else:
                    predecessor = min(previous[j], previous[j - 1], left)
                    value = max(predecessor, local)
                current[j] = value
                left = value
                if value < row_min:
                    row_min = value
            if row_min > threshold:
                return np.inf
            previous, current = current, previous
        return previous[-1]

    @njit(cache=True, parallel=True)
    def _batch_bounded(query: np.ndarray, trajectories: np.ndarray, threshold: float) -> np.ndarray:
        output = np.empty(trajectories.shape[0], dtype=np.float64)
        for n in prange(trajectories.shape[0]):
            output[n] = _pair_bounded(query, trajectories[n], threshold)
        return output

    @njit(cache=True, parallel=True)
    def _pairs(queries: np.ndarray, trajectories: np.ndarray) -> np.ndarray:
        output = np.empty(queries.shape[0], dtype=np.float64)
        for n in prange(queries.shape[0]):
            output[n] = _pair(queries[n], trajectories[n])
        return output


def _canonical_query(query: np.ndarray) -> np.ndarray:
    result = np.asarray(query)
    if result.ndim == 1:
        result = result[:, None]
    if result.ndim != 2 or result.shape[0] == 0 or result.shape[1] == 0:
        raise ValueError("query must have shape (T,) or (T, D) and cannot be empty")
    return np.ascontiguousarray(result, dtype=np.float64)


def frechet_numba(
    query: np.ndarray,
    trajectories: np.ndarray | Sequence[np.ndarray],
    *,
    parallel: bool = True,
) -> float | np.ndarray:
    """Compute exact discrete Fréchet distances with a compiled CPU kernel.

    The first call compiles the kernel (cached on disk afterwards). Results match
    `frechet_numpy` to floating-point tolerance.

    Args:
        query: Query of shape ``(T,)`` or ``(T, D)``.
        trajectories: One trajectory of shape ``(T',)`` or ``(T', D)``, a batch of
            shape ``(N, T')`` or ``(N, T', D)``, or a sequence of arrays whose
            lengths may differ.
        parallel: Spread a batch over threads with ``numba.prange``.

    Returns:
        A float for a single trajectory (or a batch of one), otherwise an array of
        shape ``(N,)``.

    Raises:
        ImportError: If Numba is not installed.
        ValueError: If shapes are incompatible.
    """
    if njit is None:
        raise ImportError("Numba is required for the numba backend")
    q = _canonical_query(query)
    try:
        array = np.asarray(trajectories)
    except ValueError:
        array = np.asarray(trajectories, dtype=object)
    if (array.ndim == 1 and array.dtype != object) or (
        array.ndim == 2 and np.asarray(query).ndim == 2 and array.dtype != object
    ):
        candidate = array[:, None] if array.ndim == 1 else array
        if candidate.ndim != 2 or candidate.shape[1] != q.shape[1]:
            raise ValueError("trajectories have incompatible dimensions")
        return float(_pair(q, np.ascontiguousarray(candidate, dtype=np.float64)))
    if array.ndim == 2:
        array = array[:, :, None]
    if array.ndim != 3 or array.dtype == object:
        values = np.asarray([frechet_numba(q, item, parallel=False) for item in trajectories])
        return float(values[0]) if len(values) == 1 else values
    x = np.ascontiguousarray(array, dtype=np.float64)
    if x.shape[2] != q.shape[1] or x.shape[1] == 0:
        raise ValueError("candidate trajectories have incompatible dimensions or length")
    values = _batch(q, x) if parallel and len(x) > 1 else np.asarray([_pair(q, item) for item in x])
    return float(values[0]) if len(values) == 1 else np.asarray(values)


def frechet_numba_pairs(queries: np.ndarray, trajectories: np.ndarray) -> np.ndarray:
    """Compute ``d(queries[n], trajectories[n])`` for each ``n``.

    Args:
        queries: Batch of shape ``(N, T)`` or ``(N, T, D)``.
        trajectories: Batch of the same shape.

    Returns:
        Array of shape ``(N,)``.

    Raises:
        ImportError: If Numba is not installed.
        ValueError: If the two batches differ in shape.
    """
    if njit is None:
        raise ImportError("Numba is required for the numba backend")
    q = np.asarray(queries)
    x = np.asarray(trajectories)
    if q.ndim == 2:
        q = q[:, :, None]
    if x.ndim == 2:
        x = x[:, :, None]
    if q.ndim != 3 or x.ndim != 3 or q.shape != x.shape:
        raise ValueError("paired batches must have identical shape (N, T, D)")
    return np.asarray(
        _pairs(np.ascontiguousarray(q, dtype=np.float64), np.ascontiguousarray(x, dtype=np.float64))
    )


def _kth_smallest(values: np.ndarray, k: int) -> float:
    finite = values[np.isfinite(values)]
    if len(finite) < k:
        return float(np.inf)
    return float(np.partition(finite, k - 1)[k - 1])


def _seed_size(k: int) -> int:
    threads = get_num_threads() if get_num_threads is not None else 1
    return max(4 * k, 64, threads)


# Below this many seed sizes of candidates the second parallel pass costs more than the
# abandoned work saves (measured on 96 threads, length 128, 1-D and 3-D random walks),
# so the full computation is used as before.
_MIN_SEEDS = 10


def _frechet_numba_topk(
    query: np.ndarray,
    trajectories: np.ndarray | Sequence[np.ndarray],
    k: int,
) -> np.ndarray:
    """Exact distances where they can matter for the ``k`` best; ``+inf`` elsewhere.

    Internal: used by `TrajectorySearch.search` on the Numba backend. Candidates are
    taken in the given order (FAISS order, nearest first). A seed of the first
    ``max(4k, 64, threads)`` is computed exactly, and its ``k``-th best distance is
    the threshold for one parallel pass over the rest: a candidate whose distance
    must exceed it is abandoned and reported as ``+inf``. Sequences of different
    lengths are computed one by one with the threshold updated after each, as
    0.2.0 computed them one by one. With fewer than ten seeds of candidates every
    distance is computed in full, exactly as `frechet_numba` does.

    A candidate at or below the threshold gets exactly the value `frechet_numba`
    gives, and the threshold is never below the true ``k``-th best, so sorting by
    ``(distance, index)`` and taking the first ``k`` gives the same matches, ties
    included.

    Args:
        query: Query of shape ``(T,)`` or ``(T, D)``.
        trajectories: Batch of shape ``(N, T')`` or ``(N, T', D)``, or a sequence of
            arrays whose lengths may differ.
        k: Number of best matches whose distances must be exact.

    Returns:
        Array of shape ``(N,)``.

    Raises:
        ImportError: If Numba is not installed.
        ValueError: If ``k`` is not positive or dimensions do not match.
    """
    if njit is None:
        raise ImportError("Numba is required for the numba backend")
    if k < 1:
        raise ValueError("k must be positive")
    q = _canonical_query(query)
    try:
        array = np.asarray(trajectories)
    except ValueError:
        array = np.asarray(trajectories, dtype=object)
    if array.ndim == 2 and array.dtype != object:
        array = array[:, :, None]
    if array.ndim != 3 or array.dtype == object:
        items = [_canonical_query(item) for item in trajectories]
        output = np.empty(len(items), dtype=np.float64)
        threshold = float(np.inf)
        for n, item in enumerate(items):
            if item.shape[1] != q.shape[1]:
                raise ValueError("trajectories have incompatible dimensions")
            output[n] = _pair_bounded(q, item, threshold)
            if n + 1 >= k:
                threshold = _kth_smallest(output[: n + 1], k)
        return output
    x = np.ascontiguousarray(array, dtype=np.float64)
    if x.shape[2] != q.shape[1] or x.shape[1] == 0:
        raise ValueError("candidate trajectories have incompatible dimensions or length")
    seed = _seed_size(k)
    if len(x) < _MIN_SEEDS * seed:
        return _batch(q, x) if len(x) > 1 else np.asarray([_pair(q, item) for item in x])
    output = np.empty(len(x), dtype=np.float64)
    output[:seed] = _batch_bounded(q, x[:seed], np.inf)
    output[seed:] = _batch_bounded(q, x[seed:], _kth_smallest(output[:seed], k))
    return output
