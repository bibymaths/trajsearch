"""Admissible lower bounds on the discrete Fréchet distance, for exact pruned search.

Every bound here is a lower bound: for any query ``Q`` and database curve ``P``,
``bound(Q, P) <= frechet(Q, P)`` in exact arithmetic. Exact search uses them to skip
curves that cannot be among the ``k`` nearest: a curve is skipped only when its bound
exceeds the current ``k``-th best distance by more than `PRUNE_SLACK` (see
`prunable`), so rounding never removes a true neighbour and ties are always computed.

All functions work on the *points* a curve is compared as (see
`trajsearch.timecourse.time_value_points`): float64 arrays of shape ``(T, D)`` for one
curve, and ``(N, T, D)`` or a list of ``(T_i, D)`` arrays for a database. With times,
the first coordinate is ``time / time_scale``; the bounds need no special case for it.

Cascade order, cheapest first (exact search applies them in this order):

1. ``endpoint``: ``max(|q_0 - p_0|, |q_-1 - p_-1|)``, O(D) per curve.
2. ``bbox``: per coordinate, ``max(|max Q - max P|, |min Q - min P|)``, O(D) per curve.
3. ``point_pivot``: for fixed points ``c``, ``|d(c, Q) - d(c, P)|`` where ``d(c, X)`` is
   the distance from ``c`` to the nearest vertex of ``X``; at most the Hausdorff
   distance, hence at most Fréchet. O(P) per curve after O(P T D) for the query.
4. ``simplification``: ``frechet(Q', P') - eps_Q - eps_P`` for simplified curves with
   ``frechet(Q, Q') <= eps_Q`` and ``frechet(P, P') <= eps_P``; a small DP per curve,
   applied to survivors of 1 to 3 only.
5. ``pivot table`` (`PivotTable`): ``|frechet(Q, R) - frechet(P, R)|`` for reference
   curves ``R`` (triangle inequality); O(m) per curve after ``m`` exact distances.

Status: contract only. Bodies raise ``NotImplementedError`` until implemented; names,
signatures and the meaning of each return value are fixed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np

from trajsearch import _bound_kernels as _bk
from trajsearch import _pivots

Points: TypeAlias = np.ndarray | Sequence[np.ndarray]
"""A database of curves as points: ``(N, T, D)`` float64, or a list of ``(T_i, D)``."""

PRUNE_SLACK = 1e-9
"""Relative slack: a bound must exceed the threshold by this fraction to prune."""


def prunable(bounds: np.ndarray, threshold: float) -> np.ndarray:
    """Boolean mask of curves whose lower bound rules them out.

    ``True`` where ``bounds > threshold + PRUNE_SLACK * max(1.0, threshold)``. Strictly
    greater, so a curve whose bound equals the threshold (a possible tie) is kept.

    Args:
        bounds: Lower bounds of shape ``(N,)``.
        threshold: The current ``k``-th best exact distance (may be ``inf``).

    Returns:
        A boolean array of shape ``(N,)``.
    """
    bounds = np.asarray(bounds, dtype=np.float64)
    if not np.isfinite(threshold):
        return np.zeros(bounds.shape, dtype=bool)
    return bounds > threshold + PRUNE_SLACK * max(1.0, threshold)


@dataclass
class BoundState:
    """Per-curve summaries for bounds 1 to 4, computed once at fit time.

    Attributes:
        first: First point of each curve, ``(N, D)``.
        last: Last point of each curve, ``(N, D)``.
        lower: Per-coordinate minimum of each curve, ``(N, D)``.
        upper: Per-coordinate maximum of each curve, ``(N, D)``.
        pivots: Pivot points for the point-pivot bound, ``(P, D)``; ``P`` may be 0.
        pivot_distances: Distance from each pivot to the nearest vertex of each curve,
            ``(N, P)``.
        simplified: Simplified curves, one ``(T'_i, D)`` array per curve.
        simplification_error: ``frechet(P_i, simplified[i])`` as computed (an upper
            bound on it is also allowed), ``(N,)``.
        simplify_stride: The stride ``simplified`` was made with; the query is
            simplified with the same stride. ``1`` means bound 4 is disabled.
        simplified_points: ``simplified`` concatenated, ``(sum T'_i, D)``; ``None``
            to rebuild it from ``simplified`` on first use.
        simplified_offsets: Start of each curve in ``simplified_points``, ``(N + 1,)``.
    """

    first: np.ndarray
    last: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    pivots: np.ndarray
    pivot_distances: np.ndarray
    simplified: list[np.ndarray]
    simplification_error: np.ndarray
    simplify_stride: int = 1
    simplified_points: np.ndarray | None = field(default=None, repr=False)
    simplified_offsets: np.ndarray | None = field(default=None, repr=False)


def fit_bounds(
    points: Points,
    *,
    n_point_pivots: int = 16,
    simplify_stride: int = 8,
    random_state: int = 0,
) -> BoundState:
    """Compute the per-curve summaries for bounds 1 to 4.

    Deterministic for a given ``random_state``, so it can be recomputed at load time
    instead of being saved.

    Args:
        points: The database as points.
        n_point_pivots: Number of point pivots (0 disables bound 3).
        simplify_stride: Simplification keeps roughly every ``simplify_stride``-th
            vertex plus the last (1 disables bound 4).
        random_state: Seed for pivot selection.

    Returns:
        The fitted `BoundState`.

    Raises:
        ValueError: If a curve is empty, dimensions differ or a parameter is negative.

    Example:
        >>> import numpy as np
        >>> from trajsearch import frechet_numpy
        >>> rng = np.random.default_rng(0)
        >>> db = rng.normal(size=(50, 32, 1)).cumsum(axis=1)
        >>> state = fit_bounds(db, n_point_pivots=4, simplify_stride=4)
        >>> q = db[3] + 0.1
        >>> exact = frechet_numpy(q, db)
        >>> bool((cheap_lower_bounds(state, q) <= exact).all())
        True
        >>> rows = np.arange(50)
        >>> bool((simplification_lower_bounds(state, q, rows) <= exact).all())
        True
    """
    if n_point_pivots < 0 or simplify_stride < 1:
        raise ValueError("n_point_pivots must be >= 0 and simplify_stride >= 1")
    flat, offsets, length = _bk.flatten(points)
    n = len(offsets) - 1
    dims = flat.shape[1]
    starts, ends = offsets[:-1], offsets[1:]
    if length > 0:
        curves = flat.reshape(n, length, dims)
        lower, upper = curves.min(axis=1), curves.max(axis=1)
    else:
        lower = np.minimum.reduceat(flat, starts, axis=0)
        upper = np.maximum.reduceat(flat, starts, axis=0)
    if n_point_pivots > 0:
        pivots = _bk.choose_point_pivots(flat, n_point_pivots, random_state)
        pivot_distances = _bk.nearest_vertex_kernel(flat, offsets, pivots)
    else:
        pivots = np.empty((0, dims), dtype=np.float64)
        pivot_distances = np.empty((n, 0), dtype=np.float64)
    if simplify_stride > 1:
        simple, simple_offsets = _bk.simplify(flat, offsets, length, simplify_stride)
        error = _bk.paired_frechet_kernel(flat, offsets, simple, simple_offsets)
    else:
        simple, simple_offsets = flat, offsets
        error = np.zeros(n, dtype=np.float64)
    return BoundState(
        first=flat[starts].copy(),
        last=flat[ends - 1].copy(),
        lower=np.ascontiguousarray(lower),
        upper=np.ascontiguousarray(upper),
        pivots=pivots,
        pivot_distances=np.ascontiguousarray(pivot_distances),
        simplified=[simple[simple_offsets[i] : simple_offsets[i + 1]] for i in range(n)],
        simplification_error=np.asarray(error, dtype=np.float64),
        simplify_stride=simplify_stride,
        simplified_points=simple,
        simplified_offsets=simple_offsets,
    )


def cheap_lower_bounds(state: BoundState, query: np.ndarray) -> np.ndarray:
    """Bounds 1 to 3 for every curve: their maximum, shape ``(N,)``.

    Args:
        state: From `fit_bounds`.
        query: The query as points, ``(T, D)`` float64.

    Returns:
        ``max(endpoint, bbox, point_pivot)`` per curve; each term is admissible.

    Raises:
        ValueError: If the query dimension differs from the database's.
    """
    q = _bk.canonical_query(query, dimension=state.first.shape[1])
    query_pivot = _bk.nearest_vertex_distances(q, state.pivots)
    margin = _bk.rounding_margin(q.shape[1])
    return np.asarray(
        _bk.cheap_kernel(
            state.first,
            state.last,
            state.lower,
            state.upper,
            state.pivot_distances,
            q[0],
            q[-1],
            q.min(axis=0),
            q.max(axis=0),
            query_pivot,
            margin,
        )
    )


def simplification_lower_bounds(
    state: BoundState, query: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    """Bound 4 for the given rows, shape ``(len(rows),)``; may be negative (useless).

    Args:
        state: From `fit_bounds`.
        query: The query as points, ``(T, D)`` float64.
        rows: Row indices to bound.

    Returns:
        ``frechet(Q', P'_i) - eps_Q - eps_P_i`` per row, less a rounding allowance of a
        few ulps of ``frechet(Q', P'_i) + eps_Q + eps_P_i``. Zeros when bound 4 is
        disabled (``simplify_stride=1``).

    Raises:
        ValueError: If the query dimension differs from the database's.
    """
    q = _bk.canonical_query(query, dimension=state.first.shape[1])
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    if state.simplify_stride <= 1:
        return np.zeros(len(rows), dtype=np.float64)
    if state.simplified_points is None or state.simplified_offsets is None:
        state.simplified_points, state.simplified_offsets, _ = _bk.flatten(state.simplified)
    keep = _bk.stride_indices(q.shape[0], state.simplify_stride)
    simple = np.ascontiguousarray(q[keep])
    query_error = 0.0 if len(keep) == len(q) else float(_bk.frechet_pair(q, simple))
    core = np.asarray(
        _bk.rows_frechet_kernel(simple, state.simplified_points, state.simplified_offsets, rows)
    )
    errors = query_error + state.simplification_error[rows]
    return np.asarray(core - errors - _bk.rounding_margin(q.shape[1]) * (core + errors))


class PivotTable:
    """LAESA-style table of exact distances to ``m`` reference curves (bound 5).

    The bound is admissible because the discrete Fréchet distance is a metric on
    curves and so satisfies the triangle inequality: for every reference curve ``R``,
    ``|frechet(Q, R) - frechet(P, R)| <= frechet(Q, P)``. It holds for the curves as
    compared, that is for the points from `trajsearch.timecourse.time_value_points`
    (with a time column, and with scaled values), so the table must be fitted on the
    same points the search compares. In floating point the computed distances differ
    from the exact ones by a few units in the last place, so the bound can exceed the
    computed distance by that much; `PRUNE_SLACK` in `prunable` absorbs it.

    Pivots are database rows chosen farthest-first. Fitting computes ``m * N`` exact
    distances with the same parallel Numba kernel the search uses; the table holds
    ``N * m`` float64 values, ``8 * N * m`` bytes (51.2 MB for ``N = 200000``,
    ``m = 32``).

    Attributes:
        pivot_rows: Database rows used as reference curves, ``(m,)`` int64.
        table: ``frechet(P_i, R_j)`` for every curve and pivot, ``(N, m)`` float64.

    Example:
        >>> import numpy as np
        >>> from trajsearch import frechet_numpy
        >>> from trajsearch.bounds import PivotTable
        >>> rng = np.random.default_rng(0)
        >>> points = rng.normal(size=(50, 20, 1)).cumsum(axis=1)
        >>> pivots = PivotTable.fit(points, n_pivots=4)
        >>> query = points[7] + 0.1
        >>> bounds = pivots.lower_bounds(pivots.query_distances(query, points))
        >>> bool((bounds <= frechet_numpy(query, points) + 1e-12).all())
        True
    """

    pivot_rows: np.ndarray
    table: np.ndarray

    def __init__(self, pivot_rows: np.ndarray, table: np.ndarray, *, dimension: int = 64) -> None:
        """Wrap fitted pivots; use `fit` to compute them.

        Args:
            pivot_rows: Database rows used as reference curves, ``(m,)``.
            table: Distances from every curve to every pivot, ``(N, m)``.
            dimension: Coordinates per point; sets the rounding allowance subtracted
                from each bound (a larger value only loosens the bound slightly).

        Raises:
            ValueError: If ``table`` does not have one column per pivot.
        """
        self.pivot_rows = np.asarray(pivot_rows, dtype=np.int64)
        self.table = np.ascontiguousarray(table, dtype=np.float64)
        self.margin = _bk.rounding_margin(int(dimension))
        if self.table.ndim != 2 or self.table.shape[1] != self.pivot_rows.shape[0]:
            raise ValueError("table must have shape (N, len(pivot_rows))")

    @classmethod
    def fit(cls, points: Points, *, n_pivots: int = 16, random_state: int = 0) -> PivotTable:
        """Select pivots (farthest-first from a seeded start) and fill the table.

        The first pivot is a row drawn from ``numpy.random.default_rng(random_state)``;
        each next pivot is the row whose minimum distance to the pivots chosen so far
        is largest, ties to the lowest row index. Every distance computed on the way
        is a table column, so fitting costs exactly ``m * N`` exact distances. A row
        at distance 0 from a chosen pivot (a duplicate) is never chosen, so fewer
        than ``n_pivots`` pivots are returned when the database has fewer distinct
        curves (in particular when ``N < n_pivots``). Deterministic for a given
        ``random_state``.

        Args:
            points: The database as points.
            n_pivots: Number of reference curves ``m`` (0 gives an empty table and
                bounds of 0).
            random_state: Seed for the first pivot.

        Returns:
            The fitted table.

        Raises:
            ValueError: If ``n_pivots`` is negative or ``points`` is empty, not
                finite or of mixed dimension.
        """
        if n_pivots < 0:
            raise ValueError("n_pivots must be non-negative")
        database = _pivots.Database(points)
        rows, table = _pivots.farthest_first(database, int(n_pivots), int(random_state))
        return cls(rows, table, dimension=database.dim)

    def query_distances(self, query: np.ndarray, points: Points) -> np.ndarray:
        """Exact distances from the query to the ``m`` pivots, shape ``(m,)``.

        Only the pivot rows of ``points`` are read.

        Args:
            query: The query as points, ``(T, D)`` float64.
            points: The same database the table was fitted on.

        Returns:
            ``frechet(Q, R_j)`` per pivot, from the same kernel as the table.

        Raises:
            ValueError: If the query does not match the dimension of the pivots.
        """
        if len(self.pivot_rows) == 0:
            return np.zeros(0, dtype=np.float64)
        curves = [np.asarray(points[int(row)], dtype=np.float64) for row in self.pivot_rows]
        pivots = _pivots.Database(curves)
        return pivots.distances(_pivots.canonical_query(query, pivots.dim))

    def lower_bounds(self, query_distances: np.ndarray) -> np.ndarray:
        """``max_j |query_distances[j] - table[i, j]|`` for every curve, ``(N,)``.

        Args:
            query_distances: From `query_distances`, ``(m,)``.

        Returns:
            Admissible lower bounds on ``frechet(Q, P_i)``; 0 when ``m == 0``.

        Raises:
            ValueError: If ``query_distances`` does not have one entry per pivot.
        """
        distances = np.ascontiguousarray(query_distances, dtype=np.float64)
        if distances.shape != self.pivot_rows.shape:
            raise ValueError("query_distances must have shape (m,)")
        return _pivots.max_abs_difference(self.table, distances, self.margin)
