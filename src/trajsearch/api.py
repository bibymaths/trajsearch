"""High-level search API: `TrajectorySearch`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ._version import __version__
from .config import IndexConfig
from .embeddings import EmbeddingTransformer
from .frechet import (
    frechet_jax,
    frechet_numba,
    frechet_numpy,
)
from .index import build_index, load_faiss_index, save_faiss_index
from .results import BatchSearchResults, SearchResults
from .validation import TrajectoryInput, canonicalize_trajectories, validate_query


class TrajectorySearch:
    """Two-stage trajectory search: FAISS candidates, then exact Fréchet ranking.

    Each trajectory is mapped to a fixed-length vector and stored in a FAISS index.
    A query retrieves ``candidate_k`` nearest vectors under L2, and only those
    candidates are ranked by exact discrete Fréchet distance. The final ranking is
    exact within the candidate pool; use `evaluate_retrieval` to measure how
    often the pool contains the true neighbours.

    Args:
        backend: Exact Fréchet backend: ``"auto"``, ``"numpy"``, ``"numba"`` or
            ``"jax"``. ``"auto"`` picks JAX, then Numba, then NumPy, and always uses
            NumPy for variable-length collections.
        faiss_index: FAISS index type: ``"flat"``, ``"hnsw"``, ``"ivf"`` or ``"ivfpq"``.
        candidate_k: Default number of FAISS candidates reranked per query.
        embedding: Retrieval representation: ``"raw"``, ``"raw+derivative"`` or ``"pca"``.
        standardize: Standardise each embedding feature to zero mean and unit variance.
        embedding_length: Length every trajectory is resampled to before embedding.
            ``None`` keeps the fitted length (the longest one for variable lengths).
        pca_components: Number of PCA components for ``embedding="pca"``
            (default ``min(64, available)``).
        pca_sample_size: Rows sampled to fit PCA.
        random_state: Seed for the PCA sample.
        hnsw_m: HNSW graph degree.
        ef_search: HNSW search breadth; raised automatically to the requested candidate count.
        ef_construction: HNSW construction breadth.
        nlist: Number of IVF cells (capped at the database size).
        nprobe: IVF cells visited per query.
        pq_m: Number of product-quantiser subvectors for IVF-PQ; must divide the
            embedding dimension.
        pq_bits: Bits per product-quantiser code.
        train_size: Leading vectors used to train IVF indexes.
        add_batch_size: Vectors added to the index per batch.
        mmap: Open ``.npy`` inputs as read-only memory maps.
        use_gpu: Move the FAISS index to a GPU (needs a FAISS GPU build).
        gpu_device: GPU device ordinal.

    Raises:
        ValueError: If ``backend``, ``faiss_index``, ``embedding`` or a size
            parameter is invalid.

    Example:
        >>> import numpy as np
        >>> from trajsearch import TrajectorySearch
        >>> data = np.random.default_rng(0).normal(size=(500, 32)).astype("float32")
        >>> engine = TrajectorySearch(faiss_index="flat", candidate_k=50).fit(data)
        >>> engine.search(data[3], k=1).indices.tolist()
        [3]
    """

    def __init__(
        self,
        *,
        backend: str = "auto",
        faiss_index: str = "hnsw",
        candidate_k: int = 1000,
        embedding: str = "raw",
        standardize: bool = True,
        embedding_length: int | None = None,
        pca_components: int | None = None,
        pca_sample_size: int = 10_000,
        random_state: int = 0,
        hnsw_m: int = 32,
        ef_search: int = 128,
        ef_construction: int = 80,
        nlist: int = 4096,
        nprobe: int = 32,
        pq_m: int = 16,
        pq_bits: int = 8,
        train_size: int = 100_000,
        add_batch_size: int = 100_000,
        mmap: bool = False,
        use_gpu: bool = False,
        gpu_device: int = 0,
    ) -> None:
        backend = backend.lower()
        if backend not in {"auto", "numpy", "numba", "jax"}:
            raise ValueError("backend must be auto, numpy, numba, or jax")
        if candidate_k < 1:
            raise ValueError("candidate_k must be positive")
        self.backend = backend
        self.candidate_k = candidate_k
        self.mmap = mmap
        self.use_gpu = use_gpu
        self.gpu_device = gpu_device
        self.index_config = IndexConfig(
            kind=faiss_index,
            hnsw_m=hnsw_m,
            ef_search=ef_search,
            ef_construction=ef_construction,
            nlist=nlist,
            nprobe=nprobe,
            pq_m=pq_m,
            pq_bits=pq_bits,
            train_size=train_size,
            add_batch_size=add_batch_size,
        )
        self.embedding = EmbeddingTransformer(
            method=embedding,
            standardize=standardize,
            embedding_length=embedding_length,
            pca_components=pca_components,
            pca_sample_size=pca_sample_size,
            random_state=random_state,
        )
        self.trajectories: np.ndarray | list[np.ndarray] | None = None
        self.labels: np.ndarray | None = None
        self.index: Any = None
        self.variable_length = False
        self.source_path: str | None = None

    @property
    def fitted(self) -> bool:
        """Whether `fit` or `load` has populated the index."""
        return self.index is not None and self.trajectories is not None

    @property
    def dimensions(self) -> int:
        """Number of channels ``D`` per time point in the fitted trajectories.

        Raises:
            RuntimeError: If the engine has not been fitted.
        """
        if self.embedding.dimensions_ is None:
            raise RuntimeError("engine has not been fitted")
        return self.embedding.dimensions_

    @property
    def n_trajectories(self) -> int:
        """Number of trajectories in the fitted database.

        Raises:
            RuntimeError: If the engine has not been fitted.
        """
        if self.trajectories is None:
            raise RuntimeError("engine has not been fitted")
        return len(self.trajectories)

    def fit(self, trajectories: TrajectoryInput, labels: Any = None) -> TrajectorySearch:
        """Fit the embedding and build the FAISS index.

        Args:
            trajectories: An array of shape ``(N, T)`` or ``(N, T, D)``, a sequence of
                ``(T_i,)`` or ``(T_i, D)`` arrays (lengths may differ), or a path to a
                ``.npy`` or ``.npz`` file.
            labels: One label per trajectory. Defaults to the string row indices.

        Returns:
            The fitted engine, so calls can be chained.

        Raises:
            ValueError: If the data are empty, non-finite or inconsistently shaped,
                or ``labels`` has the wrong length.
        """
        if isinstance(trajectories, (str, Path)):
            self.source_path = str(Path(trajectories).resolve())
        data, variable_length = canonicalize_trajectories(trajectories, mmap=self.mmap)
        self.trajectories = data
        self.variable_length = variable_length
        if labels is None:
            self.labels = np.asarray([str(i) for i in range(len(data))])
        else:
            self.labels = np.asarray(labels)
            if self.labels.ndim != 1 or len(self.labels) != len(data):
                raise ValueError("labels must be one-dimensional with one value per trajectory")
        embeddings = self.embedding.fit_transform(data)
        self.index = build_index(
            embeddings, self.index_config, use_gpu=self.use_gpu, gpu_device=self.gpu_device
        )
        return self

    def _require_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("fit must be called before searching")

    def _select_backend(self) -> str:
        if self.backend != "auto":
            return self.backend
        if self.variable_length:
            return "numpy"
        try:
            import jax  # noqa: F401

            return "jax"
        except ImportError:
            try:
                import numba  # noqa: F401

                return "numba"
            except ImportError:
                return "numpy"

    def _exact(self, query: np.ndarray, candidates: Any, backend: str) -> np.ndarray:
        if backend == "numpy":
            values = frechet_numpy(query, candidates)
        elif backend == "numba":
            values = frechet_numba(query, candidates)
        elif backend == "jax":
            values = frechet_jax(query, candidates)
        else:  # pragma: no cover
            raise ValueError(f"unknown backend: {backend}")
        return np.atleast_1d(np.asarray(values, dtype=np.float64))

    def _prepare_search(self, requested: int) -> None:
        """Ensure HNSW can return the requested candidate count."""
        if self.index_config.kind == "hnsw" and hasattr(self.index, "hnsw"):
            self.index.hnsw.efSearch = max(self.index.hnsw.efSearch, requested)

    def search(
        self, query: np.ndarray, *, k: int = 10, candidate_k: int | None = None
    ) -> SearchResults:
        """Return the ``k`` nearest trajectories by exact discrete Fréchet distance.

        Args:
            query: Query trajectory of shape ``(T,)`` or ``(T, D)``; ``T`` may differ
                from the database length.
            k: Number of matches to return.
            candidate_k: FAISS candidates to rerank. Defaults to the value given at
                construction.

        Returns:
            The top matches (ties broken by index) and the full candidate pool.

        Raises:
            RuntimeError: If the engine has not been fitted.
            ValueError: If ``k`` or ``candidate_k`` is not positive or the query
                dimensions do not match.
        """
        self._require_fitted()
        if k < 1:
            raise ValueError("k must be positive")
        assert self.trajectories is not None and self.labels is not None
        q = validate_query(query, dimensions=self.dimensions)
        requested_k = self.candidate_k if candidate_k is None else candidate_k
        if requested_k < 1:
            raise ValueError("candidate_k must be positive")
        requested = min(requested_k, len(self.trajectories))
        self._prepare_search(requested)
        q_embedding = self.embedding.transform([q])
        faiss_distances, faiss_indices = self.index.search(q_embedding, requested)
        candidate_ids = np.asarray(faiss_indices[0], dtype=np.int64)
        candidate_faiss = np.asarray(faiss_distances[0], dtype=np.float64)
        valid = candidate_ids >= 0
        candidate_ids, candidate_faiss = candidate_ids[valid], candidate_faiss[valid]
        candidate_data = (
            [self.trajectories[int(i)] for i in candidate_ids]
            if self.variable_length
            else self.trajectories[candidate_ids]
        )
        backend = self._select_backend()
        exact = self._exact(q, candidate_data, backend)
        order = np.lexsort((candidate_ids, exact))
        top = order[: min(k, len(order))]
        return SearchResults(
            indices=candidate_ids[top],
            labels=self.labels[candidate_ids[top]],
            distances=exact[top],
            candidate_indices=candidate_ids,
            candidate_distances=candidate_faiss,
            backend=backend,
        )

    def search_batch(
        self,
        queries: np.ndarray,
        *,
        k: int = 10,
        candidate_k: int | None = None,
    ) -> BatchSearchResults:
        """Search several equal-length queries.

        Args:
            queries: Array of shape ``(N, T)`` or ``(N, T, D)``.
            k: Number of matches per query.
            candidate_k: FAISS candidates per query.

        Returns:
            One `SearchResults` per query.

        Raises:
            ValueError: If ``queries`` is not two- or three-dimensional.
        """
        self._require_fitted()
        array = np.asarray(queries)
        if array.ndim == 2:
            array = array[:, :, None]
        if array.ndim != 3:
            raise ValueError("queries must have shape (N, T) or (N, T, D)")
        return BatchSearchResults([self.search(q, k=k, candidate_k=candidate_k) for q in array])

    def plot_top(self, query: np.ndarray, results: SearchResults, **kwargs: Any) -> tuple[Any, Any]:
        """Plot a query and its top matches.

        Args:
            query: The query passed to `search`.
            results: The result of that search.
            **kwargs: Passed to `plot_results`.

        Returns:
            The Matplotlib ``(Figure, Axes)``.
        """
        self._require_fitted()
        from .plotting import plot_results

        assert self.trajectories is not None
        return plot_results(query, self.trajectories, results, **kwargs)

    def evaluate_retrieval(
        self,
        validation_queries: np.ndarray,
        *,
        k: int = 10,
        candidate_sizes: list[int] | tuple[int, ...] = (100, 500, 1000, 2500, 5000),
    ) -> dict[str, Any]:
        """Measure Recall@k of the two-stage search against exhaustive search.

        For each validation query the exact ``k`` nearest neighbours are found by
        computing the Fréchet distance to every trajectory with the NumPy reference,
        so this is slow and meant for a validation subset.

        Args:
            validation_queries: Query array of shape ``(T,)``, ``(N, T)`` or ``(N, T, D)``.
            k: Neighbourhood size.
            candidate_sizes: Candidate pool sizes to evaluate; each must be at least ``k``.

        Returns:
            A dictionary with ``k``, ``n_queries`` and ``recall_at_k``, which maps each
            candidate size (as a string) to the mean recall over queries.

        Raises:
            ValueError: If a candidate size is smaller than ``k``.
        """
        self._require_fitted()
        assert self.trajectories is not None
        queries = np.asarray(validation_queries)
        if queries.ndim == 1:
            queries = queries[None, :]
        reports: dict[str, Any] = {"k": k, "n_queries": len(queries), "recall_at_k": {}}
        for size in candidate_sizes:
            if size < k:
                raise ValueError("candidate sizes must be at least k")
            recalls = []
            for query in queries:
                q = validate_query(query, dimensions=self.dimensions)
                global_distances = self._exact(q, self.trajectories, "numpy")
                truth = set(np.argsort(global_distances, kind="stable")[:k].tolist())
                requested = min(size, len(self.trajectories))
                self._prepare_search(requested)
                query_embedding = self.embedding.transform([q])
                _, candidate_indices = self.index.search(query_embedding, requested)
                candidate_ids = np.asarray(candidate_indices[0], dtype=np.int64)
                candidate_ids = candidate_ids[candidate_ids >= 0]
                candidate_data = (
                    [self.trajectories[int(i)] for i in candidate_ids]
                    if self.variable_length
                    else self.trajectories[candidate_ids]
                )
                exact = self._exact(q, candidate_data, "numpy")
                order = np.lexsort((candidate_ids, exact))[:k]
                recalls.append(len(truth.intersection(candidate_ids[order].tolist())) / k)
            reports["recall_at_k"][str(size)] = float(np.mean(recalls))
        return reports

    def save(self, directory: str | Path) -> Path:
        """Save the engine to a directory of plain files.

        The directory holds ``index.faiss`` (native FAISS format), ``metadata.json``,
        ``labels.npy``, the embedding state as ``embedding_*.npy`` and the trajectories
        as ``trajectories.npy`` (or ``trajectories.npz`` for variable lengths).

        Args:
            directory: Target directory; created if needed.

        Returns:
            The directory path.
        """
        self._require_fitted()
        assert self.trajectories is not None and self.labels is not None and self.index is not None
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        save_faiss_index(self.index, str(target / "index.faiss"))
        if isinstance(self.trajectories, list):
            np.savez(
                target / "trajectories.npz",
                **{f"trajectory_{i}": item for i, item in enumerate(self.trajectories)},
            )
            storage = "variable_npz"
        else:
            np.save(target / "trajectories.npy", np.asarray(self.trajectories))
            storage = "array_npy"
        np.save(target / "labels.npy", self.labels)
        for name, array in self.embedding.arrays().items():
            np.save(target / f"embedding_{name}.npy", array)
        metadata = {
            "package_version": __version__,
            "backend": self.backend,
            "candidate_k": self.candidate_k,
            "index_config": self.index_config.__dict__,
            "embedding": self.embedding.to_dict(),
            "variable_length": self.variable_length,
            "storage": storage,
            "source_path": self.source_path,
            "use_gpu": self.use_gpu,
            "gpu_device": self.gpu_device,
        }
        (target / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, directory: str | Path) -> TrajectorySearch:
        """Load an engine written by `save`.

        Trajectories saved as ``.npy`` are memory-mapped read-only.

        Args:
            directory: Directory written by `save`.

        Returns:
            A fitted engine.
        """
        source = Path(directory)
        metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
        index_config = metadata["index_config"]
        embedding_data = metadata["embedding"]
        engine = cls(
            backend=metadata["backend"],
            candidate_k=int(metadata["candidate_k"]),
            faiss_index=index_config["kind"],
            embedding=embedding_data["method"],
            standardize=embedding_data["standardize"],
            embedding_length=embedding_data.get("embedding_length"),
            pca_components=embedding_data.get("pca_components"),
            pca_sample_size=embedding_data.get("pca_sample_size", 10_000),
            random_state=embedding_data.get("random_state", 0),
            hnsw_m=index_config["hnsw_m"],
            ef_search=index_config["ef_search"],
            ef_construction=index_config["ef_construction"],
            nlist=index_config["nlist"],
            nprobe=index_config["nprobe"],
            pq_m=index_config["pq_m"],
            pq_bits=index_config["pq_bits"],
            train_size=index_config["train_size"],
            add_batch_size=index_config["add_batch_size"],
            use_gpu=bool(metadata.get("use_gpu", False)),
            gpu_device=int(metadata.get("gpu_device", 0)),
        )
        if metadata["storage"] == "array_npy":
            engine.trajectories = np.load(
                source / "trajectories.npy", mmap_mode="r", allow_pickle=False
            )
        else:
            with np.load(source / "trajectories.npz", allow_pickle=False) as archive:
                engine.trajectories = [archive[key] for key in sorted(archive.files)]
        engine.labels = np.load(source / "labels.npy", allow_pickle=False)
        arrays = {}
        for name in ("mean", "scale", "pca_mean", "pca_components"):
            path = source / f"embedding_{name}.npy"
            if path.exists():
                arrays[name] = np.load(path, allow_pickle=False)
        engine.embedding = EmbeddingTransformer.from_dict(embedding_data, arrays)
        engine.variable_length = bool(metadata["variable_length"])
        engine.source_path = metadata.get("source_path")
        engine.index = load_faiss_index(
            str(source / "index.faiss"),
            use_gpu=engine.use_gpu,
            gpu_device=engine.gpu_device,
        )
        return engine
