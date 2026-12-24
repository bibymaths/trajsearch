"""Pure NumPy reference implementation of discrete Fréchet distance."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _canonical_pair(query: np.ndarray, trajectory: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(query)
    x = np.asarray(trajectory)
    if q.ndim == 1:
        q = q[:, None]
    if x.ndim == 1:
        x = x[:, None]
    if q.ndim != 2 or x.ndim != 2 or q.shape[1] != x.shape[1]:
        raise ValueError("trajectories must have shape (T,) or (T, D) with matching D")
    if q.shape[0] == 0 or x.shape[0] == 0:
        raise ValueError("trajectories cannot be empty")
    if not np.isfinite(q).all() or not np.isfinite(x).all():
        raise ValueError("trajectories must contain finite values")
    return q, x


def _frechet_pair(query: np.ndarray, trajectory: np.ndarray) -> float:
    q, x = _canonical_pair(query, trajectory)
    previous = np.full(x.shape[0], np.inf, dtype=np.result_type(q, x, np.float64))
    for i in range(q.shape[0]):
        current = np.empty(x.shape[0], dtype=previous.dtype)
        left = np.inf
        for j in range(x.shape[0]):
            local = float(np.linalg.norm(q[i] - x[j]))
            if i == 0 and j == 0:
                value = local
            elif i == 0:
                value = max(left, local)
            elif j == 0:
                value = max(previous[j], local)
            else:
                value = max(min(previous[j], previous[j - 1], left), local)
            current[j] = value
            left = value
        previous = current
    return float(previous[-1])


def frechet_numpy(
    query: np.ndarray,
    trajectories: np.ndarray | Sequence[np.ndarray],
) -> float | np.ndarray:
    """Compute exact discrete Fréchet distances with a two-row dynamic program.

    The recurrence is ``C(i,j) = max(min(C(i-1,j), C(i-1,j-1), C(i,j-1)), d(i,j))``
    with Euclidean ``d``. Only two rows are kept, so memory is ``O(T')`` rather than
    ``O(T * T')``. This is the reference the compiled backends are tested against.

    Args:
        query: Query of shape ``(T,)`` or ``(T, D)``.
        trajectories: One trajectory of shape ``(T',)`` or ``(T', D)``, a batch of
            shape ``(N, T')`` or ``(N, T', D)``, or a sequence of arrays whose
            lengths may differ.

    Returns:
        A float for a single trajectory (or a batch of one), otherwise an array of
        shape ``(N,)``.

    Raises:
        ValueError: If shapes are incompatible, empty or contain non-finite values.
    """
    try:
        array = np.asarray(trajectories)
    except ValueError:
        array = np.asarray(trajectories, dtype=object)
    query_array = np.asarray(query)
    if (array.ndim == 1 and array.dtype != object) or (
        array.ndim == 2 and query_array.ndim == 2 and array.dtype != object
    ):
        return _frechet_pair(query, array)
    if array.ndim in (2, 3) and array.dtype != object:
        if array.ndim == 2:
            array = array[:, :, None]
        values = np.asarray([_frechet_pair(query, item) for item in array])
        return float(values[0]) if len(values) == 1 else values
    values = np.asarray([_frechet_pair(query, item) for item in trajectories])
    return float(values[0]) if len(values) == 1 else values
