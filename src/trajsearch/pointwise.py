"""Pointwise differences between curves sampled on the same time grid."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def pointwise_differences(
    query: np.ndarray,
    trajectories: np.ndarray | Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Compare curves point by point: root mean square and largest difference.

    At each time point the difference is the Euclidean norm over channels. Point
    ``i`` of the query is compared with point ``i`` of each trajectory only, so a
    shift in time is never forgiven; this suits curves measured on one shared grid.

    Args:
        query: Query of shape ``(T,)`` or ``(T, D)``.
        trajectories: One trajectory of shape ``(T,)`` or ``(T, D)``, a batch of
            shape ``(N, T)`` or ``(N, T, D)``, or a sequence of such arrays.

    Returns:
        ``(rms, largest)``, each of shape ``(N,)`` (``(1,)`` for one trajectory).

    Raises:
        ValueError: If a trajectory does not have the query's number of points and
            channels.

    Example:
        >>> import numpy as np
        >>> rms, largest = pointwise_differences(np.zeros(4), np.array([0.0, 0.0, 0.0, 2.0]))
        >>> float(rms[0]), float(largest[0])
        (1.0, 2.0)
    """
    q = np.asarray(query, dtype=np.float64)
    if q.ndim == 1:
        q = q[:, None]
    if q.ndim != 2 or q.shape[0] == 0:
        raise ValueError("query must have shape (T,) or (T, D) and cannot be empty")
    try:
        array = np.asarray(trajectories, dtype=np.float64)
    except ValueError:
        array = None
    if array is not None and array.ndim == 1 and q.shape[1] == 1:
        array = array[None, :, None]
    elif array is not None and array.ndim == 2 and q.shape[1] == 1 and array.shape[1] != 1:
        array = array[:, :, None]
    elif array is not None and array.ndim == 2:
        array = array[None]
    if array is None or array.ndim != 3:
        items = [np.asarray(item, dtype=np.float64) for item in trajectories]
        array_items = [item[:, None] if item.ndim == 1 else item for item in items]
        for index, item in enumerate(array_items):
            if item.shape != q.shape:
                raise ValueError(
                    f"pointwise comparison needs the query's {q.shape[0]} points and "
                    f"{q.shape[1]} channels; trajectory {index} has shape {item.shape}"
                )
        array = np.stack(array_items) if array_items else np.empty((0, *q.shape))
    if array.shape[1:] != q.shape:
        raise ValueError(
            f"pointwise comparison needs the query's {q.shape[0]} points and {q.shape[1]} "
            f"channels; trajectories have shape {array.shape[1:]}"
        )
    norms = np.sqrt(np.sum((array - q[None]) ** 2, axis=2))
    return np.sqrt(np.mean(norms**2, axis=1)), norms.max(axis=1)
