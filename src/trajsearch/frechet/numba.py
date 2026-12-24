"""Numba-compiled discrete Fréchet kernels for the CPU."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover - package dependency normally supplies this
    njit = None  # type: ignore[assignment]
    prange = range  # type: ignore[assignment,misc]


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
