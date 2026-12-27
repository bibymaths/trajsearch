"""Private helpers and Numba kernels for `trajsearch.bounds` (bounds 1 to 4).

A database is handled as one contiguous ``(M, D)`` float64 array of all vertices plus
``(N + 1,)`` int64 offsets, so equal and variable lengths share one code path. Exact
distances use `trajsearch.frechet.numba._pair`, the same float64 arithmetic as the
Numba rerank.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

try:
    from numba import njit, prange

    from trajsearch.frechet.numba import _pair
except ImportError:  # pragma: no cover - package dependency normally supplies this
    njit = None
    prange = range

ROUNDING = 4.0 * float(np.finfo(np.float64).eps)
"""Per-coordinate relative rounding allowance; times ``D + 4`` it bounds the relative
error of a computed Euclidean distance (``D`` squares summed, one subtraction per
coordinate, one square root) with a wide margin."""


def rounding_margin(dimension: int) -> float:
    """Relative allowance subtracted from bounds that combine several distances."""
    return ROUNDING * (dimension + 4)


def canonical_query(query: np.ndarray, *, dimension: int | None = None) -> np.ndarray:
    """The query as a contiguous ``(T, D)`` float64 array, checked against ``dimension``."""
    q = np.asarray(query, dtype=np.float64)
    if q.ndim == 1:
        q = q[:, None]
    if q.ndim != 2 or q.shape[0] == 0 or q.shape[1] == 0:
        raise ValueError("query must have shape (T, D) and cannot be empty")
    if dimension is not None and q.shape[1] != dimension:
        raise ValueError("query dimension does not match the database")
    return np.ascontiguousarray(q)


def flatten(points: np.ndarray | Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray, int]:
    """All vertices of a database, their per-curve offsets, and the common length.

    Args:
        points: ``(N, T, D)`` (``(N, T)`` is read as ``D = 1``) or a list of ``(T_i, D)``.

    Returns:
        ``(flat, offsets, length)``: ``flat`` of shape ``(M, D)``, ``offsets`` of shape
        ``(N + 1,)``, and ``length`` the common curve length or ``-1`` if lengths vary.

    Raises:
        ValueError: If a curve is empty or dimensions differ.
    """
    if isinstance(points, np.ndarray) and points.dtype != object:
        array = np.asarray(points, dtype=np.float64)
        if array.ndim == 2:
            array = array[:, :, None]
        if array.ndim != 3 or array.shape[1] == 0 or array.shape[2] == 0:
            raise ValueError("points must have shape (N, T, D) with T, D > 0")
        n, t, d = array.shape
        flat = np.ascontiguousarray(array).reshape(n * t, d)
        return flat, np.arange(n + 1, dtype=np.int64) * t, t
    items = [canonical_query(item) for item in points]
    if not items:
        raise ValueError("points cannot be empty")
    dims = {item.shape[1] for item in items}
    if len(dims) != 1:
        raise ValueError("all curves must have the same dimension D")
    lengths = np.asarray([item.shape[0] for item in items], dtype=np.int64)
    offsets = np.zeros(len(items) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    common = int(lengths[0]) if (lengths == lengths[0]).all() else -1
    return np.ascontiguousarray(np.concatenate(items, axis=0)), offsets, common


def stride_indices(length: int, stride: int) -> np.ndarray:
    """Kept vertices of a curve of ``length``: ``0, s, 2s, ...`` and the last."""
    indices = np.arange(0, length, max(stride, 1), dtype=np.int64)
    if indices[-1] != length - 1:
        indices = np.append(indices, length - 1)
    return indices


def simplify(
    flat: np.ndarray, offsets: np.ndarray, length: int, stride: int
) -> tuple[np.ndarray, np.ndarray]:
    """Simplified vertices of every curve, flattened, and their offsets."""
    n = len(offsets) - 1
    if length > 0:
        keep = stride_indices(length, stride)
        d = flat.shape[1]
        simplified = flat.reshape(n, length, d)[:, keep].reshape(n * len(keep), d)
        return np.ascontiguousarray(simplified), np.arange(n + 1, dtype=np.int64) * len(keep)
    pieces = [
        offsets[i] + stride_indices(int(offsets[i + 1] - offsets[i]), stride) for i in range(n)
    ]
    counts = np.asarray([len(p) for p in pieces], dtype=np.int64)
    new_offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=new_offsets[1:])
    return np.ascontiguousarray(flat[np.concatenate(pieces)]), new_offsets


def choose_point_pivots(flat: np.ndarray, count: int, random_state: int) -> np.ndarray:
    """``count`` points by k-means++ seeding over a seeded sample of the vertices.

    Deterministic for a given ``random_state``. D²-sampling spreads the pivots over
    the occupied region (interior as well as extremes), where ``d(c, P)`` varies most
    between curves.
    """
    rng = np.random.default_rng(random_state)
    sample = flat[rng.integers(0, len(flat), size=min(len(flat), 8192))]
    chosen = [int(rng.integers(0, len(sample)))]
    nearest = ((sample - sample[chosen[0]]) ** 2).sum(axis=1)
    for _ in range(1, count):
        total = float(nearest.sum())
        if total > 0.0:
            index = int(rng.choice(len(sample), p=nearest / total))
        else:
            index = int(rng.integers(0, len(sample)))
        chosen.append(index)
        nearest = np.minimum(nearest, ((sample - sample[index]) ** 2).sum(axis=1))
    return np.ascontiguousarray(sample[chosen])


def nearest_vertex_distances(points: np.ndarray, pivots: np.ndarray) -> np.ndarray:
    """Distance from each pivot to the nearest vertex of one curve, ``(P,)``."""
    delta = points[None, :, :] - pivots[:, None, :]
    return np.asarray(np.sqrt((delta * delta).sum(axis=2).min(axis=1)))


if njit is not None:

    def _nearest_vertex_kernel(
        flat: np.ndarray, offsets: np.ndarray, pivots: np.ndarray
    ) -> np.ndarray:
        n = offsets.shape[0] - 1
        output = np.empty((n, pivots.shape[0]), dtype=np.float64)
        for i in prange(n):
            for p in range(pivots.shape[0]):
                best = np.inf
                for v in range(offsets[i], offsets[i + 1]):
                    total = 0.0
                    for d in range(flat.shape[1]):
                        delta = flat[v, d] - pivots[p, d]
                        total += delta * delta
                    best = min(best, total)
                output[i, p] = np.sqrt(best)
        return output

    def _paired_frechet_kernel(
        flat: np.ndarray, offsets: np.ndarray, other: np.ndarray, other_offsets: np.ndarray
    ) -> np.ndarray:
        n = offsets.shape[0] - 1
        output = np.empty(n, dtype=np.float64)
        for i in prange(n):
            output[i] = _pair(
                flat[offsets[i] : offsets[i + 1]], other[other_offsets[i] : other_offsets[i + 1]]
            )
        return output

    def _rows_frechet_kernel(
        query: np.ndarray, flat: np.ndarray, offsets: np.ndarray, rows: np.ndarray
    ) -> np.ndarray:
        output = np.empty(rows.shape[0], dtype=np.float64)
        for k in prange(rows.shape[0]):
            r = rows[k]
            output[k] = _pair(query, flat[offsets[r] : offsets[r + 1]])
        return output

    def _cheap_kernel(
        first: np.ndarray,
        last: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        pivot_distances: np.ndarray,
        query_first: np.ndarray,
        query_last: np.ndarray,
        query_lower: np.ndarray,
        query_upper: np.ndarray,
        query_pivot_distances: np.ndarray,
        margin: float,
    ) -> np.ndarray:
        n = first.shape[0]
        dims = first.shape[1]
        output = np.empty(n, dtype=np.float64)
        for i in prange(n):
            # Endpoint: every coupling pairs the first points and the last points.
            # Same arithmetic as _pair, so this term is one of the values it maximises.
            head = 0.0
            tail = 0.0
            for d in range(dims):
                delta = query_first[d] - first[i, d]
                head += delta * delta
                delta = query_last[d] - last[i, d]
                tail += delta * delta
            best = np.sqrt(max(head, tail))
            # Bounding box: the vertex of Q with the largest coordinate d is coupled
            # to some vertex p of P, so the distance is at least
            # max Q_d - p_d >= max Q_d - max P_d; symmetrically for P and for minima.
            # Rounding is monotone, so the computed difference never exceeds the
            # computed coordinate difference of that coupled pair.
            for d in range(dims):
                best = max(best, abs(query_upper[d] - upper[i, d]))
                best = max(best, abs(query_lower[d] - lower[i, d]))
            # Point pivots: each vertex of Q is coupled to a vertex of P within the
            # distance, so d(c, P) <= d(c, Q) + frechet and vice versa. The two
            # distances may be much larger than the difference, so their rounding
            # error is subtracted.
            for p in range(pivot_distances.shape[1]):
                a = query_pivot_distances[p]
                b = pivot_distances[i, p]
                best = max(best, abs(a - b) - margin * (a + b))
            output[i] = best
        return output

    nearest_vertex_kernel = njit(cache=True, parallel=True)(_nearest_vertex_kernel)
    paired_frechet_kernel = njit(cache=True, parallel=True)(_paired_frechet_kernel)
    rows_frechet_kernel = njit(cache=True, parallel=True)(_rows_frechet_kernel)
    cheap_kernel = njit(cache=True, parallel=True)(_cheap_kernel)
    frechet_pair = _pair
