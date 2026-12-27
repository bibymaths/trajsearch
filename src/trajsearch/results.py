"""Search result containers."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class SearchResults:
    """Top matches of one query plus the candidate pool they were chosen from.

    Attributes:
        indices: Database row indices of the top matches, nearest first.
        labels: Labels of the top matches.
        distances: Exact distances of the top matches under ``method``: the
            discrete Fréchet distance for ``"frechet"``, the root mean square
            difference for ``"pointwise"``.
        candidate_indices: Row indices of every candidate, in FAISS order (or in
            row order when ``retrieval`` is ``"among"`` or ``"exact"``; for
            ``"exact"`` these are the rows whose distance was computed).
        candidate_distances: Squared L2 distances FAISS reported in embedding space.
            These rank candidates only; they are not exact distances. ``NaN`` when
            ``retrieval`` is ``"among"`` or ``"exact"``.
        backend: Exact backend that computed ``distances``.
        query_index: Position of the query in a batch, if any.
        method: ``"frechet"`` or ``"pointwise"``.
        max_differences: For ``"pointwise"``, the largest difference at any time
            point of each top match; ``None`` for ``"frechet"``.
        retrieval: ``"faiss"`` when candidates came from the index, ``"among"`` when
            every row passed to ``among`` was compared exactly, ``"exact"`` for
            ``search(..., mode="exact")``.
        excluded: Database rows FAISS could not return because their time range
            does not cover the retrieval grid (always ``0`` without times or with
            ``among``).
        exact_evaluations: With ``mode="exact"``, how many rows had their distance
            computed (the others were ruled out by lower bounds); ``None`` otherwise.
    """

    indices: np.ndarray
    labels: np.ndarray
    distances: np.ndarray
    candidate_indices: np.ndarray
    candidate_distances: np.ndarray
    backend: str
    query_index: int | None = None
    method: str = "frechet"
    max_differences: np.ndarray | None = None
    retrieval: str = "faiss"
    excluded: int = 0
    exact_evaluations: int | None = None

    def __post_init__(self) -> None:
        self.indices = np.asarray(self.indices, dtype=np.int64)
        self.labels = np.asarray(self.labels)
        self.distances = np.asarray(self.distances, dtype=np.float64)
        self.candidate_indices = np.asarray(self.candidate_indices, dtype=np.int64)
        self.candidate_distances = np.asarray(self.candidate_distances, dtype=np.float64)
        if self.max_differences is not None:
            self.max_differences = np.asarray(self.max_differences, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-friendly result fields.

        Fréchet results keep the 0.1.0 key ``frechet_distances``; pointwise results
        have ``rms_differences`` and ``max_differences`` instead. Every result has
        ``method``.
        """
        result: dict[str, Any] = {
            "indices": self.indices.tolist(),
            "labels": self.labels.tolist(),
        }
        if self.method == "pointwise":
            result["rms_differences"] = self.distances.tolist()
            result["max_differences"] = (
                [] if self.max_differences is None else self.max_differences.tolist()
            )
        else:
            result["frechet_distances"] = self.distances.tolist()
        result.update(
            {
                "candidate_indices": self.candidate_indices.tolist(),
                "faiss_distances": [
                    None if np.isnan(value) else value
                    for value in self.candidate_distances.tolist()
                ],
                "backend": self.backend,
                "query_index": self.query_index,
                "method": self.method,
                "retrieval": self.retrieval,
                "excluded": self.excluded,
            }
        )
        if self.exact_evaluations is not None:
            result["exact_evaluations"] = self.exact_evaluations
        return result

    def to_dataframe(self) -> Any:
        """Return the top matches as a DataFrame.

        Returns:
            A ``pandas.DataFrame`` with columns ``rank``, ``index``, ``label`` and
            ``frechet_distance`` (``"frechet"``), or ``rms_difference`` and
            ``max_difference`` (``"pointwise"``). The method is also in
            ``DataFrame.attrs["method"]``.
        """
        import pandas as pd

        columns: dict[str, Any] = {
            "rank": np.arange(1, len(self.indices) + 1),
            "index": self.indices,
            "label": self.labels,
        }
        if self.method == "pointwise":
            columns["rms_difference"] = self.distances
            columns["max_difference"] = self.max_differences
        else:
            columns["frechet_distance"] = self.distances
        frame = pd.DataFrame(columns)
        frame.attrs["method"] = self.method
        return frame

    def plot(self, query: np.ndarray, trajectories: Any, **kwargs: Any) -> tuple[Any, Any]:
        """Plot the query and these matches.

        Args:
            query: The query trajectory.
            trajectories: The database the indices refer to.
            **kwargs: Passed to `plot_results`.

        Returns:
            The Matplotlib ``(Figure, Axes)``.
        """
        from .plotting import plot_results

        return plot_results(query, trajectories, self, **kwargs)


@dataclass
class BatchSearchResults:
    """Container for one ``SearchResults`` object per query."""

    results: list[SearchResults]

    def __iter__(self) -> Iterator[SearchResults]:
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, item: int) -> SearchResults:
        return self.results[item]

    def to_dict(self) -> list[dict[str, Any]]:
        """Return one `to_dict` per query."""
        return [result.to_dict() for result in self.results]
