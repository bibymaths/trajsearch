"""Fixed-dimensional trajectory representations used for candidate retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _resample(trajectory: np.ndarray, length: int) -> np.ndarray:
    if trajectory.shape[0] == length:
        return trajectory
    old = np.linspace(0.0, 1.0, trajectory.shape[0])
    new = np.linspace(0.0, 1.0, length)
    return np.column_stack(
        [np.interp(new, old, trajectory[:, d]) for d in range(trajectory.shape[1])]
    )


def _flatten(data: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(data.reshape(data.shape[0], -1), dtype=np.float32)


@dataclass
class EmbeddingTransformer:
    """Map trajectories to fixed-length float32 vectors for FAISS.

    ``raw`` flattens the (resampled) values, ``raw+derivative`` appends first
    differences, and ``pca`` projects the standardised features onto principal
    components fitted on a seeded sample. Trailing-underscore fields hold the
    fitted state. See `TrajectorySearch` for the parameters.
    """

    method: str = "raw"
    standardize: bool = True
    embedding_length: int | None = None
    pca_components: int | None = None
    pca_sample_size: int = 10_000
    random_state: int = 0
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    pca_mean_: np.ndarray | None = None
    pca_components_: np.ndarray | None = None
    input_length_: int | None = None
    dimensions_: int | None = None

    def __post_init__(self) -> None:
        aliases = {"raw": "raw", "raw+derivative": "raw+derivative", "pca": "pca"}
        key = self.method.lower()
        if key not in aliases:
            raise ValueError("embedding method must be raw, raw+derivative, or pca")
        self.method = aliases[key]
        if self.pca_sample_size < 1:
            raise ValueError("pca_sample_size must be positive")

    def _prepare(self, trajectories: np.ndarray | list[np.ndarray]) -> np.ndarray:
        if isinstance(trajectories, list):
            if self.embedding_length is not None:
                length = self.embedding_length
            elif self.input_length_ is not None:
                length = self.input_length_
            else:
                length = max(item.shape[0] for item in trajectories)
            data = np.stack([_resample(item, length) for item in trajectories])
        else:
            data = np.asarray(trajectories)
            if data.ndim == 2:
                data = data[:, :, None]
            target_length = self.embedding_length or self.input_length_
            if target_length is not None and data.shape[1] != target_length:
                data = np.stack([_resample(item, target_length) for item in data])
        if data.ndim != 3:
            raise ValueError("trajectory data must be three-dimensional after normalization")
        return np.asarray(data, dtype=np.float32)

    def _base(self, data: np.ndarray) -> np.ndarray:
        raw = _flatten(data)
        if self.method == "raw+derivative":
            derivative = np.diff(data, axis=1, prepend=data[:, :1, :])
            raw = np.concatenate([raw, _flatten(derivative)], axis=1)
        return raw

    def fit_transform(self, trajectories: np.ndarray | list[np.ndarray]) -> np.ndarray:
        """Fit the embedding state and return the embedded database.

        Args:
            trajectories: Array of shape ``(N, T, D)`` or ``(N, T)``, or a list of
                ``(T_i, D)`` arrays.

        Returns:
            A C-contiguous float32 array of shape ``(N, F)``.

        Raises:
            ValueError: If ``pca_components`` is out of range.
        """
        data = self._prepare(trajectories)
        self.input_length_, self.dimensions_ = data.shape[1], data.shape[2]
        features = self._base(data)
        if self.standardize:
            self.mean_ = features.mean(axis=0, dtype=np.float64).astype(np.float32)
            scale = features.std(axis=0, dtype=np.float64).astype(np.float32)
            self.scale_ = np.where(scale > 1e-7, scale, 1.0).astype(np.float32)
            features = (features - self.mean_) / self.scale_
        if self.method == "pca":
            sample = features
            if len(sample) > self.pca_sample_size:
                rng = np.random.default_rng(self.random_state)
                indices = rng.choice(len(sample), size=self.pca_sample_size, replace=False)
                sample = features[np.sort(indices)]
            self.pca_mean_ = sample.mean(axis=0, dtype=np.float64).astype(np.float32)
            centered = sample - self.pca_mean_
            _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
            max_components = min(vt.shape)
            components = self.pca_components or min(64, max_components)
            if components < 1 or components > max_components:
                raise ValueError(f"pca_components must be between 1 and {max_components}")
            self.pca_components_ = vt[:components].astype(np.float32)
            # Project every row with the fitted state, as transform() does: PCA is
            # fitted on the sample, but the index must hold all N rows.
            features = (features - self.pca_mean_) @ self.pca_components_.T
        return np.ascontiguousarray(features, dtype=np.float32)

    def transform(self, trajectories: np.ndarray | list[np.ndarray]) -> np.ndarray:
        """Embed trajectories with the fitted state.

        Args:
            trajectories: Same layouts as `fit_transform`; lengths are resampled
                to the fitted length.

        Returns:
            A C-contiguous float32 array of shape ``(N, F)``.

        Raises:
            RuntimeError: If the transformer has not been fitted.
        """
        if self.input_length_ is None or self.dimensions_ is None:
            raise RuntimeError("embedding transformer has not been fitted")
        features = self._base(self._prepare(trajectories))
        if self.standardize:
            if self.mean_ is None or self.scale_ is None:
                raise RuntimeError("embedding standardization state is incomplete")
            features = (features - self.mean_) / self.scale_
        if self.method == "pca":
            if self.pca_mean_ is None or self.pca_components_ is None:
                raise RuntimeError("PCA state is incomplete")
            features = (features - self.pca_mean_) @ self.pca_components_.T
        return np.ascontiguousarray(features, dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-serialisable settings and fitted shape (no arrays)."""
        result: dict[str, Any] = {
            "method": self.method,
            "standardize": self.standardize,
            "embedding_length": self.embedding_length,
            "pca_components": self.pca_components,
            "pca_sample_size": self.pca_sample_size,
            "random_state": self.random_state,
            "input_length": self.input_length_,
            "dimensions": self.dimensions_,
        }
        return result

    def arrays(self) -> dict[str, np.ndarray]:
        """Return the fitted arrays that exist, keyed by short name."""
        return {
            key: value
            for key, value in {
                "mean": self.mean_,
                "scale": self.scale_,
                "pca_mean": self.pca_mean_,
                "pca_components": self.pca_components_,
            }.items()
            if value is not None
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], arrays: dict[str, np.ndarray]) -> EmbeddingTransformer:
        """Rebuild a fitted transformer from `to_dict` and `arrays` output."""
        transformer = cls(
            method=str(data["method"]),
            standardize=bool(data["standardize"]),
            embedding_length=data.get("embedding_length"),
            pca_components=data.get("pca_components"),
            pca_sample_size=int(data.get("pca_sample_size", 10_000)),
            random_state=int(data.get("random_state", 0)),
        )
        transformer.input_length_ = data.get("input_length")
        transformer.dimensions_ = data.get("dimensions")
        transformer.mean_ = arrays.get("mean")
        transformer.scale_ = arrays.get("scale")
        transformer.pca_mean_ = arrays.get("pca_mean")
        transformer.pca_components_ = arrays.get("pca_components")
        return transformer
