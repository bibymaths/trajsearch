"""Static Matplotlib plots of a query and its matches."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def plot_results(
    query: np.ndarray,
    trajectories: np.ndarray | Sequence[np.ndarray],
    results: Any,
    *,
    n: int | None = None,
    time: np.ndarray | None = None,
    trajectory_times: np.ndarray | Sequence[np.ndarray] | None = None,
    title: str | None = None,
    xlabel: str = "Time",
    ylabel: str = "Value",
    save: str | None = None,
    dpi: int = 300,
    multivariate: str = "separate",
) -> tuple[Any, Any]:
    """Plot a query and its top matches.

    The query is drawn as a black dashed line with white markers; matches use the
    Matplotlib colour cycle and show their distance in the legend (Fréchet, or the
    RMS difference for pointwise results).

    Args:
        query: Query of shape ``(T,)`` or ``(T, D)``.
        trajectories: The database that ``results.indices`` refers to.
        results: A `SearchResults`.
        n: Number of matches to draw (default: all).
        time: Time values for the x-axis, one per query point (default: ``0..T-1``).
        trajectory_times: Times of the database rows, one grid for all or one per
            row, so each match is drawn at its own times.
        title: Axis title (default: names the method).
        xlabel: X-axis label.
        ylabel: Y-axis label.
        save: Write the figure to this path if given.
        dpi: Resolution used with ``save``.
        multivariate: ``"separate"`` draws one axis per dimension; ``"first"``
            draws dimension zero only.

    Returns:
        ``(Figure, Axes)`` for one axis, or ``(Figure, array of Axes)`` for several.

    Raises:
        ValueError: If shapes are invalid, ``results`` is empty or ``multivariate``
            is unknown.
    """
    import matplotlib.pyplot as plt

    q = np.asarray(query)
    if q.ndim == 1:
        q = q[:, None]
    if q.ndim != 2:
        raise ValueError("query must have shape (T,) or (T, D)")
    count = min(len(results.indices), n if n is not None else len(results.indices))
    if count < 1:
        raise ValueError("results contain no trajectories to plot")
    if multivariate not in {"separate", "first"}:
        raise ValueError("multivariate must be 'separate' or 'first'")
    dimensions = q.shape[1] if multivariate == "separate" else 1
    fig, axes = plt.subplots(
        dimensions, 1, figsize=(9, 4.6 * dimensions), squeeze=False, sharex=False
    )
    axes_array = axes[:, 0]
    if time is None:
        time_values = np.arange(q.shape[0])
    else:
        time_values = np.asarray(time)
        if time_values.shape != (q.shape[0],):
            raise ValueError("time must have the same length as the query")
    database = trajectories
    method = getattr(results, "method", "frechet")
    if title is None:
        title = (
            "Nearest trajectories by pointwise RMS difference"
            if method == "pointwise"
            else "Nearest trajectories by exact discrete Fréchet distance"
        )
    measure = "RMS" if method == "pointwise" else "Fréchet"
    for dimension, axis in enumerate(axes_array):
        dim = dimension if multivariate == "separate" else 0
        axis.plot(
            time_values,
            q[:, dim],
            color="black",
            linewidth=2.4,
            linestyle="--",
            marker="o",
            markersize=5.5,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=0.9,
            zorder=5,
            label="Query",
        )
        for rank, (index, distance) in enumerate(
            zip(results.indices[:count], results.distances[:count], strict=True), 1
        ):
            item = database[int(index)]
            item = np.asarray(item)
            if item.ndim == 1:
                item = item[:, None]
            if isinstance(trajectory_times, np.ndarray) and trajectory_times.ndim == 1:
                item_time = trajectory_times
            elif trajectory_times is not None:
                item_time = np.asarray(trajectory_times[int(index)])
            else:
                item_time = (
                    np.arange(item.shape[0])
                    if time is None and item.shape[0] != len(time_values)
                    else time_values
                )
            label = str(results.labels[rank - 1])
            axis.plot(
                item_time,
                item[:, dim],
                linewidth=1.7,
                marker="o",
                markersize=4.2,
                markeredgecolor="black",
                markeredgewidth=0.65,
                label=f"{label} ({measure}={distance:.4g})",
                alpha=0.9,
            )
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel if dimensions == 1 else f"{ylabel} {dim + 1}")
        axis.grid(True, alpha=0.22, linewidth=0.7)
        axis.legend(frameon=True, fontsize=9)
        axis.set_title(title if dimensions == 1 else f"{title} — dimension {dim + 1}")
    fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=dpi, bbox_inches="tight")
    return fig, axes_array[0] if dimensions == 1 else axes_array
