"""Private helpers for `trajsearch.bounds.PivotTable`: database layout and kernels.

The exact distances use the same Numba kernel as the search (``_pair`` from
`trajsearch.frechet.numba`), so a table entry is the value the search would compute.
Discrete Fréchet is symmetric, and ``_pair`` is symmetric bit for bit (its only
rounded operations are the squared differences and the square root, which do not
depend on the order of the two curves), so ``table[i, j]`` is also the distance the
search would compute between pivot ``j`` and row ``i``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover - package dependency normally supplies this
    njit = None
    prange = range

if njit is not None:
    from trajsearch.frechet.numba import _pair

    @njit(cache=True, parallel=True)  # type: ignore[untyped-decorator]
    def _batch_ragged(query: np.ndarray, flat: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        output = np.empty(offsets.shape[0] - 1, dtype=np.float64)
        for n in prange(offsets.shape[0] - 1):
            output[n] = _pair(query, flat[offsets[n] : offsets[n + 1]])
        return output

    @njit(cache=True, parallel=True)  # type: ignore[untyped-decorator]
    def _max_abs_difference(
        table: np.ndarray, query_distances: np.ndarray, margin: float
    ) -> np.ndarray:
        output = np.zeros(table.shape[0], dtype=np.float64)
        for i in prange(table.shape[0]):
            best = 0.0
            for j in range(table.shape[1]):
                a, b = query_distances[j], table[i, j]
                gap = abs(a - b) - margin * (a + b)
                if gap > best:
                    best = gap
            output[i] = best
        return output


class Database:
    """A database of curves as points, laid out for the compiled kernels.

    Equal lengths are kept as one C-contiguous ``(N, T, D)`` float64 array; different
    lengths are concatenated into ``flat`` of shape ``(sum T_i, D)`` with row ``i`` at
    ``flat[offsets[i]:offsets[i + 1]]``.

    Attributes:
        dense: The ``(N, T, D)`` array, or ``None`` for different lengths.
        flat: Concatenated points, or ``None`` for equal lengths.
        offsets: Row boundaries in ``flat``, ``(N + 1,)`` int64, or ``None``.
        size: Number of curves ``N``.
        dim: Number of coordinates ``D``.
    """

    def __init__(self, points: np.ndarray | Sequence[np.ndarray]) -> None:
        """Validate and lay out the database.

        Args:
            points: ``(N, T, D)`` float64, or a list of ``(T_i, D)`` arrays.

        Raises:
            ValueError: If the database is empty, a curve is empty or not finite, or
                the curves differ in ``D``.
        """
        self.dense: np.ndarray | None = None
        self.flat: np.ndarray | None = None
        self.offsets: np.ndarray | None = None
        try:
            array = np.asarray(points, dtype=np.float64)
        except ValueError:
            array = None
        if array is not None and array.ndim == 3:
            if array.shape[0] == 0 or array.shape[1] == 0 or array.shape[2] == 0:
                raise ValueError("points must hold at least one non-empty curve")
            if not np.isfinite(array).all():
                raise ValueError("points must be finite")
            self.dense = np.ascontiguousarray(array)
            self.size = int(array.shape[0])
            self.dim = int(array.shape[2])
            return
        if array is not None:
            raise ValueError("points must have shape (N, T, D) or be a list of (T_i, D)")
        items = [np.asarray(item, dtype=np.float64) for item in points]
        dims = {item.shape[1] if item.ndim == 2 else -1 for item in items}
        if len(dims) != 1 or -1 in dims or 0 in dims:
            raise ValueError("every curve must have shape (T_i, D) with the same D >= 1")
        if any(item.shape[0] == 0 for item in items):
            raise ValueError("curves cannot be empty")
        flat = np.ascontiguousarray(np.concatenate(items, axis=0))
        if not np.isfinite(flat).all():
            raise ValueError("points must be finite")
        lengths = np.asarray([item.shape[0] for item in items], dtype=np.int64)
        self.flat = flat
        self.offsets = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(lengths)])
        self.size = len(items)
        self.dim = int(flat.shape[1])

    def curve(self, row: int) -> np.ndarray:
        """Return curve ``row`` as a C-contiguous ``(T_i, D)`` array."""
        if self.dense is not None:
            return np.ascontiguousarray(self.dense[row])
        assert self.flat is not None and self.offsets is not None
        return np.ascontiguousarray(self.flat[self.offsets[row] : self.offsets[row + 1]])

    def distances(self, curve: np.ndarray) -> np.ndarray:
        """Exact distances from ``curve`` to every row, in parallel, ``(N,)``."""
        if njit is None:  # pragma: no cover - Numba is a package dependency
            raise ImportError("Numba is required for PivotTable")
        from trajsearch.frechet.numba import _batch

        if self.dense is not None:
            return np.asarray(_batch(curve, self.dense))
        return np.asarray(_batch_ragged(curve, self.flat, self.offsets))


def canonical_query(query: np.ndarray, dim: int) -> np.ndarray:
    """Return the query as a C-contiguous float64 ``(T, D)`` array, checked against ``D``.

    Raises:
        ValueError: If the query is not ``(T, dim)`` with ``T >= 1`` and finite values.
    """
    q = np.asarray(query, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] == 0 or q.shape[1] != dim:
        raise ValueError(f"query must have shape (T, {dim}) with T >= 1")
    if not np.isfinite(q).all():
        raise ValueError("query must be finite")
    return np.ascontiguousarray(q)


def farthest_first(
    database: Database, n_pivots: int, random_state: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pick pivots farthest-first and return ``(pivot_rows, table)``.

    The first pivot is a row drawn from ``numpy.random.default_rng(random_state)``. Each
    next pivot is the row whose minimum distance to the pivots chosen so far is largest
    (ties to the lowest row index). Rows at distance 0 from a pivot (duplicates of it,
    and the pivots themselves) are never chosen; when no row is at a positive distance
    from every pivot, selection stops with fewer than ``n_pivots``.

    Every distance computed is a table column, so this costs exactly
    ``len(pivot_rows) * N`` exact distances.
    """
    size = database.size
    if n_pivots == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((size, 0), dtype=np.float64)
    rng = np.random.default_rng(random_state)
    rows = [int(rng.integers(size))]
    columns: list[np.ndarray] = []
    nearest = np.full(size, np.inf, dtype=np.float64)
    while True:
        column = database.distances(database.curve(rows[-1]))
        columns.append(column)
        np.minimum(nearest, column, out=nearest)
        if len(rows) == n_pivots:
            break
        candidate = int(np.argmax(nearest))
        if not nearest[candidate] > 0.0:
            break
        rows.append(candidate)
    table = np.ascontiguousarray(np.stack(columns, axis=1))
    return np.asarray(rows, dtype=np.int64), table


def max_abs_difference(
    table: np.ndarray, query_distances: np.ndarray, margin: float = 0.0
) -> np.ndarray:
    """``max(0, max_j |a_j - b_ij| - margin * (a_j + b_ij))`` per row, ``a`` the query's
    distances and ``b = table`` (0 when ``m == 0``).

    Both distances carry rounding error relative to their own size, which can exceed
    `bounds.PRUNE_SLACK` relative to a much smaller threshold; ``margin`` removes it.
    """
    if njit is None:  # pragma: no cover - Numba is a package dependency
        if table.shape[1] == 0:
            return np.zeros(table.shape[0], dtype=np.float64)
        q = query_distances[None, :]
        gaps = np.abs(table - q) - margin * (table + q)
        return np.asarray(np.maximum(gaps.max(axis=1), 0.0))
    return np.asarray(_max_abs_difference(table, query_distances, float(margin)))
