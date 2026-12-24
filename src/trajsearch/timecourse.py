"""Time grids, noise units and the time-value points used by time-aware search.

When times are given, a trajectory with values ``x_i`` measured at times ``t_i`` is
compared as the curve of points ``(t_i / time_scale, x_i / value_scale)``. The
helpers here validate times and scales, build those points, and interpolate
trajectories onto one common grid in real time for candidate retrieval.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeAlias

import numpy as np

TIME_SCALE_REQUIRED = (
    "time_scale is required when times are given: it is how much time counts as much as "
    "one unit of value (with times in minutes, time_scale=30 makes a 30-minute shift cost as "
    "much as a change of 1 in value), a scientific choice with no default"
)

TimesInput: TypeAlias = np.ndarray | Sequence[Any]


def _describe(index: int, labels: np.ndarray | None) -> str:
    if labels is None:
        return f"trajectory {index}"
    return f"trajectory {index} (label {str(labels[index])!r})"


def validate_grid(times: Any, *, name: str, length: int | None = None) -> np.ndarray:
    """Validate one time grid.

    Args:
        times: One-dimensional array of time points.
        name: Name used in error messages, such as ``"trajectory 3 (label 'p3')"``.
        length: Required number of points, if known.

    Returns:
        The grid as a float64 array.

    Raises:
        ValueError: If the grid is not one-dimensional, numeric, finite and strictly
            increasing, or has the wrong length.
    """
    try:
        grid = np.asarray(times, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"times of {name} must be numeric") from exc
    if grid.ndim != 1 or grid.shape[0] == 0:
        raise ValueError(f"times of {name} must be a non-empty one-dimensional array")
    if not np.isfinite(grid).all():
        raise ValueError(f"times of {name} contain NaN or infinite values")
    if grid.shape[0] > 1 and not np.all(np.diff(grid) > 0):
        position = int(np.flatnonzero(np.diff(grid) <= 0)[0])
        raise ValueError(
            f"times of {name} must be strictly increasing; "
            f"time {float(grid[position + 1])!r} at position {position + 1} follows "
            f"{float(grid[position])!r}"
        )
    if length is not None and grid.shape[0] != length:
        raise ValueError(f"{name} has {length} points but {grid.shape[0]} times")
    return grid


def validate_times(
    times: TimesInput,
    lengths: Sequence[int],
    *,
    labels: np.ndarray | None = None,
) -> np.ndarray | list[np.ndarray]:
    """Validate the times of a collection.

    Args:
        times: One grid for all trajectories (a one-dimensional array), or one grid
            per trajectory (a two-dimensional array or a sequence of arrays).
        lengths: Number of points of each trajectory.
        labels: Labels used to name trajectories in error messages.

    Returns:
        A float64 array for one shared grid, or a list of float64 arrays.

    Raises:
        ValueError: If a grid is invalid or does not match its trajectory; the
            message names the trajectory.
    """
    try:
        array = np.asarray(times, dtype=np.float64)
    except (TypeError, ValueError):
        array = None
    if array is not None and array.ndim == 1:
        grid = validate_grid(array, name="the shared time grid")
        for index, length in enumerate(lengths):
            if length != grid.shape[0]:
                raise ValueError(
                    f"the shared time grid has {grid.shape[0]} points but "
                    f"{_describe(index, labels)} has {length}; pass one grid per trajectory"
                )
        return grid
    items = list(array) if array is not None and array.ndim == 2 else list(times)
    if len(items) != len(lengths):
        raise ValueError(
            f"times must be one grid, or one grid per trajectory; received {len(items)} grids "
            f"for {len(lengths)} trajectories"
        )
    return [
        validate_grid(item, name=_describe(index, labels), length=lengths[index])
        for index, item in enumerate(items)
    ]


def validate_value_scale(
    value_scale: Any, n_trajectories: int, *, labels: np.ndarray | None = None
) -> float | np.ndarray | None:
    """Validate a noise level: ``None``, one positive number, or one per trajectory.

    Args:
        value_scale: The noise level(s) values are divided by.
        n_trajectories: Number of trajectories.
        labels: Labels used to name trajectories in error messages.

    Returns:
        ``None``, a float, or a float64 array of shape ``(n_trajectories,)``.

    Raises:
        ValueError: If a scale is not finite and positive, or the count is wrong.
    """
    if value_scale is None:
        return None
    array = np.asarray(value_scale, dtype=np.float64)
    if array.ndim == 0:
        if not np.isfinite(array) or array <= 0:
            raise ValueError("value_scale must be a finite positive number")
        return float(array)
    if array.ndim != 1 or array.shape[0] != n_trajectories:
        raise ValueError(
            f"value_scale must be one number or one per trajectory ({n_trajectories} values); "
            f"received shape {array.shape}"
        )
    bad = np.flatnonzero(~np.isfinite(array) | (array <= 0))
    if bad.size:
        raise ValueError(
            f"value_scale of {_describe(int(bad[0]), labels)} must be a finite positive number"
        )
    return array


def time_value_points(
    values: np.ndarray,
    times: np.ndarray | None = None,
    *,
    time_scale: float | None = None,
    value_scale: float = 1.0,
) -> np.ndarray:
    """Return the points a trajectory is compared as.

    Without times this is ``values / value_scale``. With times it is
    ``(times / time_scale, values / value_scale)``, one row per time point, so the
    discrete Fréchet distance of two such curves accounts for when things happen as
    well as how large they are.

    Args:
        values: Values of shape ``(T,)`` or ``(T, D)``.
        times: Strictly increasing times of shape ``(T,)``, or ``None``.
        time_scale: How much time counts as much as one unit of value; required with
            ``times``.
        value_scale: Divide values by this (for example a known noise level).

    Returns:
        A float64 array of shape ``(T, D)`` without times or ``(T, 1 + D)`` with them.

    Raises:
        ValueError: If ``times`` is given without ``time_scale`` or does not match.

    Example:
        >>> import numpy as np
        >>> from trajsearch import frechet_numpy
        >>> from trajsearch.timecourse import time_value_points
        >>> t = np.arange(0.0, 300.0, 15.0)
        >>> pulse = lambda centre: (np.abs(t - centre) <= 15).astype(float)
        >>> frechet_numpy(pulse(60), pulse(180))
        0.0
        >>> a = time_value_points(pulse(60), t, time_scale=30.0)
        >>> b = time_value_points(pulse(180), t, time_scale=30.0)
        >>> round(frechet_numpy(a, b), 3)
        1.0
    """
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError("values must have shape (T,) or (T, D)")
    scaled = array / value_scale if value_scale != 1.0 else array
    if times is None:
        return scaled
    if time_scale is None:
        raise ValueError(TIME_SCALE_REQUIRED)
    grid = validate_grid(times, name="values", length=array.shape[0])
    return np.column_stack([grid / time_scale, scaled])


def shared_range(grids: Sequence[np.ndarray]) -> tuple[float, float]:
    """Return ``(latest start, earliest end)`` over the grids."""
    return max(float(g[0]) for g in grids), min(float(g[-1]) for g in grids)


def covers(grid: np.ndarray, target: np.ndarray) -> bool:
    """Whether ``grid`` spans ``target``, so interpolation needs no extrapolation."""
    return bool(grid[0] <= target[0] and grid[-1] >= target[-1])


def interpolate(values: np.ndarray, times: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Linearly interpolate ``(T, D)`` values from ``times`` onto ``target``.

    The caller must check `covers` first; values are never extrapolated.
    """
    if times.shape == target.shape and np.array_equal(times, target):
        return np.asarray(values, dtype=np.float64)
    return np.column_stack([np.interp(target, times, values[:, d]) for d in range(values.shape[1])])


def interpolate_shared(data: np.ndarray, times: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Interpolate a batch ``(N, T, D)`` that shares ``times`` onto ``target``."""
    if times.shape == target.shape and np.array_equal(times, target):
        return np.asarray(data, dtype=np.float32)
    upper = np.clip(np.searchsorted(times, target, side="right"), 1, len(times) - 1)
    lower = upper - 1
    width = times[upper] - times[lower]
    weight = np.where(width > 0, (target - times[lower]) / np.where(width > 0, width, 1.0), 0.0)
    weight = weight[None, :, None]
    result = data[:, lower, :] * (1.0 - weight) + data[:, upper, :] * weight
    return np.asarray(result, dtype=np.float32)
