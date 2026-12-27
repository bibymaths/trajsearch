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
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np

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
    """

    first: np.ndarray
    last: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    pivots: np.ndarray
    pivot_distances: np.ndarray
    simplified: list[np.ndarray]
    simplification_error: np.ndarray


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
    """
    raise NotImplementedError


def cheap_lower_bounds(state: BoundState, query: np.ndarray) -> np.ndarray:
    """Bounds 1 to 3 for every curve: their maximum, shape ``(N,)``.

    Args:
        state: From `fit_bounds`.
        query: The query as points, ``(T, D)`` float64.

    Returns:
        ``max(endpoint, bbox, point_pivot)`` per curve; each term is admissible.
    """
    raise NotImplementedError


def simplification_lower_bounds(
    state: BoundState, query: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    """Bound 4 for the given rows, shape ``(len(rows),)``; may be negative (useless).

    Args:
        state: From `fit_bounds`.
        query: The query as points, ``(T, D)`` float64.
        rows: Row indices to bound.

    Returns:
        ``frechet(Q', P'_i) - eps_Q - eps_P_i`` per row.
    """
    raise NotImplementedError


class PivotTable:
    """LAESA-style table of exact distances to ``m`` reference curves (bound 5).

    Attributes:
        pivot_rows: Database rows used as reference curves, ``(m,)``.
        table: ``frechet(P_i, R_j)`` for every curve and pivot, ``(N, m)``.
    """

    pivot_rows: np.ndarray
    table: np.ndarray

    @classmethod
    def fit(cls, points: Points, *, n_pivots: int = 16, random_state: int = 0) -> PivotTable:
        """Select pivots (farthest-first from a seeded start) and fill the table.

        Args:
            points: The database as points.
            n_pivots: Number of reference curves ``m``.
            random_state: Seed for the first pivot.

        Returns:
            The fitted table.
        """
        raise NotImplementedError

    def query_distances(self, query: np.ndarray, points: Points) -> np.ndarray:
        """Exact distances from the query to the ``m`` pivots, shape ``(m,)``.

        Args:
            query: The query as points, ``(T, D)`` float64.
            points: The same database the table was fitted on.
        """
        raise NotImplementedError

    def lower_bounds(self, query_distances: np.ndarray) -> np.ndarray:
        """``max_j |query_distances[j] - table[i, j]|`` for every curve, ``(N,)``."""
        raise NotImplementedError
