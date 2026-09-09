"""Structured search outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class SearchResults:
    """Exact reranking results plus the FAISS candidate pool."""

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
        """Return the top results as a pandas DataFrame."""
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
        """Plot this result using the package's publication-oriented defaults."""
        from .plotting import plot_results

        return plot_results(query, trajectories, self, **kwargs)


@dataclass
class BatchSearchResults:
    """Container for one ``SearchResults`` object per query."""

    results: list[SearchResults]

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, item: int) -> SearchResults:
        return self.results[item]

    def to_dict(self) -> list[dict[str, Any]]:
        return [result.to_dict() for result in self.results]
