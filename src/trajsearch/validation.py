"""Input validation and conversion to canonical array layouts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias

import numpy as np

TrajectoryInput: TypeAlias = np.ndarray | Sequence[np.ndarray] | str | Path


def validate_trajectory(trajectory: np.ndarray, *, name: str = "trajectory") -> np.ndarray:
    """Validate one trajectory and return it as a ``(T, D)`` float array.

    Args:
        trajectory: Array of shape ``(T,)`` or ``(T, D)``.
        name: Name used in error messages.

    Returns:
        A C-contiguous float32 array (float64 if the input items are wider than 4 bytes).

    Raises:
        ValueError: If the shape is wrong, the array is empty or values are not finite.
        TypeError: If the values are not numeric.
    """
    array = np.asarray(trajectory)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError(f"{name} must have shape (T,) or (T, D); received {array.shape}")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} cannot be empty")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return np.ascontiguousarray(
        array, dtype=np.float32 if array.dtype.itemsize <= 4 else np.float64
    )


def canonicalize_trajectories(
    trajectories: TrajectoryInput,
    *,
    mmap: bool = False,
) -> tuple[np.ndarray | list[np.ndarray], bool]:
    """Convert supported inputs to a canonical layout.

    Args:
        trajectories: Array of shape ``(N, T)`` or ``(N, T, D)``, a sequence of
            arrays, or a ``.npy``/``.npz`` path (the first array in an ``.npz``).
        mmap: Memory-map ``.npy`` files read-only.

    Returns:
        ``(data, variable_length)``: a ``(N, T, D)`` array and ``False`` for
        equal-length input, or a list of ``(T_i, D)`` arrays and whether the
        lengths differ.

    Raises:
        ValueError: If the input is empty, non-finite, of an unsupported type, or
            mixes dimensions.
    """
    if isinstance(trajectories, (str, Path)):
        path = Path(trajectories)
        if path.suffix == ".npy":
            raw = np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)
        elif path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                if not archive.files:
                    raise ValueError(f"{path} contains no arrays")
                raw = archive[archive.files[0]]
        else:
            raise ValueError("trajectory files must be .npy or .npz")
        trajectories = raw

    try:
        array = np.asarray(trajectories)
    except ValueError:
        array = np.asarray(trajectories, dtype=object)
    if array.ndim in (2, 3) and array.dtype != object:
        if array.ndim == 2:
            array = array[:, :, None]
        if array.shape[0] == 0 or array.shape[1] == 0 or array.shape[2] == 0:
            raise ValueError("trajectories cannot be empty")
        if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
            raise ValueError("trajectories must contain finite numeric values")
        return np.ascontiguousarray(array), False

    try:
        items: list[np.ndarray] = [
            validate_trajectory(item, name=f"trajectories[{i}]")
            for i, item in enumerate(trajectories)
        ]
    except TypeError as exc:
        raise ValueError("trajectories must be an ndarray, .npy/.npz path, or sequence") from exc
    if not items:
        raise ValueError("trajectories cannot be empty")
    dimensions = {item.shape[1] for item in items}
    if len(dimensions) != 1:
        raise ValueError("all trajectories must have the same number of dimensions")
    lengths = {item.shape[0] for item in items}
    return items, len(lengths) > 1


def validate_query(query: np.ndarray, *, dimensions: int | None = None) -> np.ndarray:
    """Validate a query and return it as a ``(T, D)`` float array.

    Args:
        query: Array of shape ``(T,)`` or ``(T, D)``.
        dimensions: Required ``D``, if known.

    Returns:
        The validated query.

    Raises:
        ValueError: If the query is invalid or has the wrong number of dimensions.
    """
    result = validate_trajectory(query, name="query")
    if dimensions is not None and result.shape[1] != dimensions:
        raise ValueError(f"query has {result.shape[1]} dimensions; expected {dimensions}")
    return result
