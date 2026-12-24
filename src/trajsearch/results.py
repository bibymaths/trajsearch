"""Search result containers."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class SearchResults:
    """Top matches of one query plus the FAISS candidate pool they were chosen from.

    Attributes:
        indices: Database row indices of the top matches, nearest first.
        labels: Labels of the top matches.
        distances: Exact discrete Fréchet distances of the top matches.
        candidate_indices: Row indices of every FAISS candidate, in FAISS order.
        candidate_distances: Squared L2 distances FAISS reported in embedding space.
            These rank candidates only; they are not Fréchet distances.
        backend: Exact backend that computed ``distances``.
        query_index: Position of the query in a batch, if any.
    """

    indices: np.ndarray
    labels: np.ndarray
    distances: np.ndarray
    candidate_indices: np.ndarray
    candidate_distances: np.ndarray
    backend: str
    query_index: int | None = None

    def __post_init__(self) -> None:
        self.indices = np.asarray(self.indices, dtype=np.int64)
        self.labels = np.asarray(self.labels)
        self.distances = np.asarray(self.distances, dtype=np.float64)
        self.candidate_indices = np.asarray(self.candidate_indices, dtype=np.int64)
        self.candidate_distances = np.asarray(self.candidate_distances, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-friendly result fields."""
        return {
            "indices": self.indices.tolist(),
            "labels": self.labels.tolist(),
            "frechet_distances": self.distances.tolist(),
            "candidate_indices": self.candidate_indices.tolist(),
            "faiss_distances": self.candidate_distances.tolist(),
            "backend": self.backend,
            "query_index": self.query_index,
        }

    def to_dataframe(self) -> Any:
        """Return the top matches as a DataFrame.

        Returns:
            A ``pandas.DataFrame`` with columns ``rank``, ``index``, ``label`` and
            ``frechet_distance``.
        """
        import pandas as pd

        return pd.DataFrame(
            {
                "rank": np.arange(1, len(self.indices) + 1),
                "index": self.indices,
                "label": self.labels,
                "frechet_distance": self.distances,
            }
        )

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
