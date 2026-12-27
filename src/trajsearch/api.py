"""High-level search API: `TrajectorySearch`."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from ._exact import exact_topk
from ._version import __version__
from .bounds import (
    PivotTable,
    cheap_lower_bounds,
    fit_bounds,
    simplification_lower_bounds,
)
from .config import IndexConfig
from .embeddings import EmbeddingTransformer
from .frechet import (
    frechet_jax,
    frechet_numba,
    frechet_numpy,
)
from .frechet.numba import _canonical_query, _frechet_numba_topk, _seed_size
from .index import build_index, load_faiss_index, save_faiss_index
from .pointwise import pointwise_differences
from .results import BatchSearchResults, SearchResults
from .timecourse import (
    TIME_SCALE_REQUIRED,
    TimesInput,
    covers,
    interpolate,
    interpolate_shared,
    shared_range,
    validate_grid,
    validate_times,
    validate_value_scale,
)
from .validation import TrajectoryInput, canonicalize_trajectories, validate_query

METHODS = ("frechet", "pointwise")


# Above this magnitude, squared coordinate differences may overflow float64.
_OVERFLOW = 1e150


def _describe(index: int, labels: np.ndarray | None) -> str:
    if labels is None:
        return f"trajectory {index}"
    return f"trajectory {index} (label {str(labels[index])!r})"


def _npz_items(archive: Any, prefix: str) -> list[np.ndarray]:
    """Read ``prefix_0, prefix_1, ...`` from an archive in numeric order."""
    keys = sorted(
        (key for key in archive.files if key.startswith(prefix)),
        key=lambda key: int(key[len(prefix) :]),
    )
    return [archive[key] for key in keys]


class TrajectorySearch:
    """Two-stage trajectory search: FAISS candidates, then exact ranking.

    Each trajectory is mapped to a fixed-length vector and stored in a FAISS index.
    A query retrieves ``candidate_k`` nearest vectors under L2, and only those
    candidates are ranked by an exact distance: discrete Fréchet by default, or a
    pointwise comparison. The final ranking is exact within the candidate pool; use
    `evaluate_retrieval` to measure how often the pool contains the true
    neighbours, or pass ``among=`` to `search` to compare chosen rows exactly with
    no FAISS step.

    By default only values are compared and time is ignored, as in 0.1.0. Pass
    ``times`` to `fit` and `search` (and set ``time_scale``) to compare time courses
    as curves of points ``(time / time_scale, value / value_scale)``.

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
        method: Exact distance: ``"frechet"`` (discrete Fréchet; tolerates small
            shifts in time) or ``"pointwise"`` (root mean square and largest
            difference point by point; needs one shared time grid and forgives no
            shift).
        time_scale: How much time counts as much as one unit of value. Required
            with ``times`` for ``method="frechet"``; it is a scientific choice, so
            there is no default. Unused without times and by ``"pointwise"``.
        embedding_times: Grid, in real time, that trajectories are interpolated onto
            for candidate retrieval when times are given. Default: the shared grid
            when all trajectories share one, otherwise ``embedding_length`` points
            (default: the longest trajectory's count) spaced evenly over the range
            all trajectories share. Values are never extrapolated: trajectories
            whose times do not cover this grid are left out of the FAISS index and
            counted in `n_excluded`; ``among=`` still reaches them.

    Raises:
        ValueError: If ``backend``, ``faiss_index``, ``embedding``, ``method``,
            ``time_scale``, ``embedding_times`` or a size parameter is invalid.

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
        method: str = "frechet",
        time_scale: float | None = None,
        embedding_times: np.ndarray | None = None,
    ) -> None:
        backend = backend.lower()
        if backend not in {"auto", "numpy", "numba", "jax"}:
            raise ValueError("backend must be auto, numpy, numba, or jax")
        if candidate_k < 1:
            raise ValueError("candidate_k must be positive")
        method = method.lower()
        if method not in METHODS:
            raise ValueError("method must be frechet or pointwise")
        if time_scale is not None:
            time_scale = float(time_scale)
            if not np.isfinite(time_scale) or time_scale <= 0:
                raise ValueError("time_scale must be a finite positive number")
        grid = None
        if embedding_times is not None:
            grid = validate_grid(embedding_times, name="embedding_times")
            if grid.shape[0] < 2:
                raise ValueError("embedding_times needs at least two time points")
            if embedding_length is not None and embedding_length != grid.shape[0]:
                raise ValueError(
                    f"embedding_length ({embedding_length}) and embedding_times "
                    f"({grid.shape[0]} points) disagree; give one of them"
                )
        self.method = method
        self.time_scale = time_scale
        self.embedding_times = grid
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
        self.times: np.ndarray | list[np.ndarray] | None = None
        self.value_scale: float | np.ndarray | None = None
        self.retrieval_grid: np.ndarray | None = None
        self.retrieval_rows: np.ndarray | None = None
        self._exact_cache: dict[str, Any] | None = None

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

    @property
    def n_excluded(self) -> int:
        """Rows left out of the FAISS index because their times do not cover the grid."""
        if self.retrieval_rows is None or self.trajectories is None:
            return 0
        return len(self.trajectories) - len(self.retrieval_rows)

    @property
    def excluded_rows(self) -> np.ndarray:
        """Row indices left out of the FAISS index (see `n_excluded`)."""
        if self.retrieval_rows is None or self.trajectories is None:
            return np.empty(0, dtype=np.int64)
        return np.setdiff1d(np.arange(len(self.trajectories)), self.retrieval_rows)

    def fit(
        self,
        trajectories: TrajectoryInput,
        labels: Any = None,
        times: TimesInput | None = None,
        *,
        value_scale: Any = None,
    ) -> TrajectorySearch:
        """Fit the embedding and build the FAISS index.

        Args:
            trajectories: An array of shape ``(N, T)`` or ``(N, T, D)``, a sequence of
                ``(T_i,)`` or ``(T_i, D)`` arrays (lengths may differ), or a path to a
                ``.npy`` or ``.npz`` file.
            labels: One label per trajectory. Defaults to the string row indices.
            times: When each value was measured: one grid for all trajectories (shape
                ``(T,)``), or one grid per trajectory (shape ``(N, T)`` or a sequence
                of ``(T_i,)`` arrays). Finite and strictly increasing. ``None``
                ignores time, as in 0.1.0.
            value_scale: Divide values by a known noise level, one number or one
                per trajectory, so that distances are in units of noise. ``None``
                leaves values as they are.

        Returns:
            The fitted engine, so calls can be chained.

        Raises:
            ValueError: If the data are empty, non-finite or inconsistently shaped,
                ``labels`` has the wrong length, a grid in ``times`` is invalid (the
                message names the trajectory), ``time_scale`` is missing, or
                ``method="pointwise"`` gets trajectories on different grids.
        """
        source_path = None
        if isinstance(trajectories, (str, Path)):
            source_path = str(Path(trajectories).resolve())
        data, variable_length = canonicalize_trajectories(trajectories, mmap=self.mmap)
        n = len(data)
        if labels is None:
            label_array = np.asarray([str(i) for i in range(n)])
        else:
            label_array = np.asarray(labels)
            if label_array.ndim != 1 or len(label_array) != n:
                raise ValueError("labels must be one-dimensional with one value per trajectory")
        lengths = (
            [int(item.shape[0]) for item in data]
            if isinstance(data, list)
            else [int(data.shape[1])] * n
        )
        parsed_times: np.ndarray | list[np.ndarray] | None = None
        if times is None:
            if self.time_scale is not None and self.method == "frechet":
                raise ValueError("time_scale was given but fit received no times")
            if self.embedding_times is not None:
                raise ValueError("embedding_times was given but fit received no times")
        else:
            parsed_times = validate_times(times, lengths, labels=label_array)
            if self.method == "frechet" and self.time_scale is None:
                raise ValueError(TIME_SCALE_REQUIRED)
        scale = validate_value_scale(value_scale, n, labels=label_array)
        if self.method == "pointwise":
            self._check_one_grid(lengths, parsed_times, label_array)

        rows: np.ndarray | None = None
        grid: np.ndarray | None = None
        if parsed_times is None:
            source = data if scale is None else self._scaled(data, scale)
            embeddings = self.embedding.fit_transform(source)
        else:
            grid = self._make_retrieval_grid(parsed_times, lengths, label_array)
            rows, gridded = self._gridded(data, parsed_times, scale, grid)
            embeddings = self.embedding.fit_transform(gridded)
        index = build_index(
            embeddings, self.index_config, use_gpu=self.use_gpu, gpu_device=self.gpu_device
        )
        self.source_path = source_path
        self.trajectories = data
        self.variable_length = variable_length
        self.labels = label_array
        self.times = parsed_times
        self.value_scale = scale
        self.retrieval_grid = grid
        self.retrieval_rows = rows
        self.index = index
        self._exact_cache = None
        return self

    def _check_one_grid(
        self,
        lengths: list[int],
        times: np.ndarray | list[np.ndarray] | None,
        labels: np.ndarray,
    ) -> None:
        reason = (
            "method='pointwise' compares curves point by point, so every trajectory "
            "needs the same time grid; "
        )
        for index, length in enumerate(lengths):
            if length != lengths[0]:
                raise ValueError(
                    f"{reason}{_describe(index, labels)} has {length} points but "
                    f"trajectory 0 has {lengths[0]}"
                )
        if isinstance(times, list):
            for index, grid in enumerate(times):
                if not np.allclose(grid, times[0], rtol=1e-9, atol=0.0):
                    raise ValueError(
                        f"{reason}{_describe(index, labels)} is measured at different times "
                        "from trajectory 0; use method='frechet' or interpolate first"
                    )

    @staticmethod
    def _scaled(
        data: np.ndarray | list[np.ndarray], scale: float | np.ndarray
    ) -> np.ndarray | list[np.ndarray]:
        if isinstance(data, list):
            factors = np.broadcast_to(np.asarray(scale, dtype=np.float64), (len(data),))
            return [
                (item / factor).astype(np.float32)
                for item, factor in zip(data, factors, strict=True)
            ]
        factor = np.asarray(scale, dtype=np.float32)
        if factor.ndim == 1:
            factor = factor[:, None, None]
        return np.asarray(data / factor, dtype=np.float32)

    def _make_retrieval_grid(
        self, times: np.ndarray | list[np.ndarray], lengths: list[int], labels: np.ndarray
    ) -> np.ndarray:
        if self.embedding_times is not None:
            return self.embedding_times
        length = self.embedding.embedding_length
        if isinstance(times, np.ndarray):
            if length is None:
                return times
            return np.linspace(float(times[0]), float(times[-1]), length)
        if length is None and all(np.array_equal(grid, times[0]) for grid in times):
            return times[0]
        start, end = shared_range(times)
        starts = np.asarray([float(grid[0]) for grid in times])
        ends = np.asarray([float(grid[-1]) for grid in times])
        limits = (
            f"{_describe(int(np.argmax(starts)), labels)} starts latest, at {start:g}, and "
            f"{_describe(int(np.argmin(ends)), labels)} ends earliest, at {end:g}"
        )
        if not start < end:
            raise ValueError(
                f"the trajectories share no time range: {limits}; pass embedding_times to "
                "choose a retrieval grid, and trajectories that do not cover it are left out "
                "and counted"
            )
        if end - start < float(np.median(ends - starts)):
            warnings.warn(
                f"candidate retrieval uses only {start:g} to {end:g}, the range all "
                f"trajectories share, which is shorter than most of them span: {limits}; "
                "pass embedding_times for a longer grid, and trajectories that do not cover "
                "it are left out and counted",
                UserWarning,
                stacklevel=3,
            )
        return np.linspace(start, end, max(2, length or max(lengths)))

    def _gridded(
        self,
        data: np.ndarray | list[np.ndarray],
        times: np.ndarray | list[np.ndarray],
        scale: float | np.ndarray | None,
        grid: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray]:
        """Interpolate values onto the retrieval grid; return kept rows and the batch."""
        values = data if scale is None else self._scaled(data, scale)
        if isinstance(times, np.ndarray):
            if not covers(times, grid):
                raise ValueError(
                    f"no trajectory covers the retrieval grid ({grid[0]:g} to {grid[-1]:g}); "
                    "values are never extrapolated"
                )
            batch = values if isinstance(values, np.ndarray) else np.stack(values)
            return None, interpolate_shared(np.asarray(batch), times, grid)
        keep = [index for index, item in enumerate(times) if covers(item, grid)]
        if not keep:
            raise ValueError(
                f"no trajectory covers the retrieval grid ({grid[0]:g} to {grid[-1]:g}); "
                "values are never extrapolated"
            )
        dimensions = values[0].shape[-1]
        gridded = np.empty((len(keep), grid.shape[0], dimensions), dtype=np.float32)
        for out, index in enumerate(keep):
            item = np.asarray(values[index], dtype=np.float64)
            gridded[out] = interpolate(item.reshape(item.shape[0], -1), times[index], grid)
        rows = np.asarray(keep, dtype=np.int64) if len(keep) < len(times) else None
        return rows, gridded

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

    def _index_search(self, embedded: np.ndarray, requested: int) -> Any:
        """Search FAISS for ``requested`` neighbours.

        HNSW needs ``efSearch >= requested`` to return that many candidates. It is
        raised for this one search only and restored afterwards, so a large
        ``candidate_k`` does not slow every later query.
        """
        if self.index_config.kind == "hnsw" and hasattr(self.index, "hnsw"):
            configured = self.index.hnsw.efSearch
            self.index.hnsw.efSearch = max(configured, requested)
            try:
                return self.index.search(embedded, requested)
            finally:
                self.index.hnsw.efSearch = configured
        return self.index.search(embedded, requested)

    @property
    def _plain(self) -> bool:
        """No times and no value scale: compare raw values exactly as 0.1.0 did."""
        return self.times is None and self.value_scale is None

    def _row_scale(self, rows: np.ndarray) -> np.ndarray:
        if self.value_scale is None:
            return np.ones(len(rows))
        if isinstance(self.value_scale, np.ndarray):
            return self.value_scale[rows]
        return np.full(len(rows), self.value_scale)

    def _row_times(self, row: int) -> np.ndarray:
        assert self.times is not None
        return self.times if isinstance(self.times, np.ndarray) else self.times[row]

    def _rows_points(self, rows: np.ndarray, *, with_time: bool) -> np.ndarray | list[np.ndarray]:
        """The points each row is compared as (see `time_value_points`)."""
        assert self.trajectories is not None
        scales = self._row_scale(rows)
        use_time = with_time and self.times is not None
        if isinstance(self.trajectories, np.ndarray):
            values = np.asarray(self.trajectories[rows], dtype=np.float64)
            values = values / scales[:, None, None]
            if not use_time:
                return values
            assert self.time_scale is not None
            if isinstance(self.times, np.ndarray):
                column = np.broadcast_to(
                    (self.times / self.time_scale)[None, :, None], (len(rows), values.shape[1], 1)
                )
            else:
                column = np.stack([self._row_times(int(r)) for r in rows])[:, :, None]
                column = column / self.time_scale
            return np.concatenate([column, values], axis=2)
        points = []
        for row, factor in zip(rows, scales, strict=True):
            item = np.asarray(self.trajectories[int(row)], dtype=np.float64) / factor
            if use_time:
                assert self.time_scale is not None
                item = np.column_stack([self._row_times(int(row)) / self.time_scale, item])
            points.append(item)
        if len({item.shape for item in points}) == 1:
            return np.stack(points)
        return points

    def _query_points(
        self, query: np.ndarray, times: np.ndarray | None, scale: float | None, *, with_time: bool
    ) -> np.ndarray:
        values = np.asarray(query, dtype=np.float64)
        if scale is not None:
            values = values / scale
        if not with_time or times is None:
            return values
        assert self.time_scale is not None
        return np.column_stack([times / self.time_scale, values])

    def _exact_rows(
        self,
        query: np.ndarray,
        times: np.ndarray | None,
        scale: float | None,
        rows: np.ndarray | None,
        backend: str,
        top_k: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Exact distances from the query to ``rows`` (all rows when ``None``).

        With ``top_k`` on the plain Fréchet path and the Numba backend, candidates
        that cannot be among the ``top_k`` best are abandoned early and given
        ``+inf``; the ``top_k`` best by ``(distance, row)`` are unchanged.
        """
        assert self.trajectories is not None
        if self.method == "pointwise":
            selected = np.arange(len(self.trajectories)) if rows is None else rows
            q = self._query_points(query, times, scale, with_time=False)
            candidates = self._rows_points(selected, with_time=False)
            rms, largest = pointwise_differences(q, candidates)
            return rms, largest
        if self._plain:
            if rows is None:
                return self._exact(query, self.trajectories, backend), None
            candidate_data = (
                [self.trajectories[int(i)] for i in rows]
                if self.variable_length
                else self.trajectories[rows]
            )
            if backend == "numba" and top_k is not None and len(rows) > top_k:
                return _frechet_numba_topk(query, candidate_data, top_k), None
            return self._exact(query, candidate_data, backend), None
        selected = np.arange(len(self.trajectories)) if rows is None else rows
        q = self._query_points(query, times, scale, with_time=True)
        return self._exact(q, self._rows_points(selected, with_time=True), backend), None

    def _query_times(self, query: np.ndarray, times: Any) -> np.ndarray | None:
        if self.times is None:
            if times is not None:
                raise ValueError(
                    "this engine was fitted without times, so the query cannot have times"
                )
            return None
        if times is None:
            raise ValueError("this engine was fitted with times; pass the query's times")
        grid = validate_grid(times, name="the query", length=query.shape[0])
        if self.method == "pointwise":
            reference = self._row_times(0)
            if grid.shape != reference.shape or not np.allclose(
                grid, reference, rtol=1e-9, atol=0.0
            ):
                raise ValueError("method='pointwise' needs the query on the database's time grid")
        return grid

    def _query_scale(self, value_scale: Any) -> float | None:
        if self.value_scale is None:
            if value_scale is not None:
                raise ValueError(
                    "the query has a value_scale but fit had none; give both or neither so "
                    "query and database are in the same units"
                )
            return None
        if value_scale is None:
            if isinstance(self.value_scale, float):
                return self.value_scale
            raise ValueError(
                "this engine has one value_scale per trajectory; pass the query's value_scale"
            )
        scale = validate_value_scale(value_scale, 1)
        if not isinstance(scale, float):
            raise ValueError("the query's value_scale must be one number")
        return scale

    def _among_rows(self, among: Any) -> np.ndarray:
        n = self.n_trajectories
        array = np.asarray(among)
        if array.dtype == bool:
            if array.shape != (n,):
                raise ValueError(f"a boolean among needs one value per trajectory ({n})")
            rows = np.flatnonzero(array)
        else:
            array = np.atleast_1d(array)
            if array.size and (array.ndim != 1 or not np.issubdtype(array.dtype, np.integer)):
                raise ValueError("among must be row indices (integers) or a boolean mask")
            bad = array[(array < 0) | (array >= n)] if array.size else array
            if bad.size:
                raise ValueError(f"among contains row {int(bad[0])}, but the rows are 0 to {n - 1}")
            rows = np.unique(array.astype(np.int64))
        if rows.size == 0:
            raise ValueError("among selects no rows")
        return rows.astype(np.int64)

    def _faiss_candidates(
        self,
        query: np.ndarray,
        times: np.ndarray | None,
        scale: float | None,
        requested_k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.trajectories is not None
        indexed = (
            len(self.trajectories) if self.retrieval_rows is None else len(self.retrieval_rows)
        )
        requested = min(requested_k, indexed)
        if self.times is None:
            values = query if scale is None else (query / scale).astype(np.float32)
            embedded = self.embedding.transform([values])
        else:
            grid = self.retrieval_grid
            assert grid is not None and times is not None
            if not covers(times, grid):
                raise ValueError(
                    f"the query's times ({times[0]:g} to {times[-1]:g}) do not cover the "
                    f"retrieval grid ({grid[0]:g} to {grid[-1]:g}); values are never "
                    "extrapolated, so compare it exactly with among="
                )
            values = np.asarray(query, dtype=np.float64)
            if scale is not None:
                values = values / scale
            gridded = interpolate(values, times, grid)[None].astype(np.float32)
            embedded = self.embedding.transform(gridded)
        faiss_distances, faiss_indices = self._index_search(embedded, requested)
        candidate_ids = np.asarray(faiss_indices[0], dtype=np.int64)
        candidate_faiss = np.asarray(faiss_distances[0], dtype=np.float64)
        valid = candidate_ids >= 0
        candidate_ids, candidate_faiss = candidate_ids[valid], candidate_faiss[valid]
        if self.retrieval_rows is not None:
            candidate_ids = self.retrieval_rows[candidate_ids]
        return candidate_ids, candidate_faiss

    def search(
        self,
        query: np.ndarray,
        *,
        k: int = 10,
        candidate_k: int | None = None,
        times: Any = None,
        among: Any = None,
        value_scale: float | None = None,
        mode: str = "faiss",
    ) -> SearchResults:
        """Return the ``k`` nearest trajectories by exact distance.

        Args:
            query: Query trajectory of shape ``(T,)`` or ``(T, D)``; ``T`` may differ
                from the database length (not for ``method="pointwise"``).
            k: Number of matches to return.
            candidate_k: FAISS candidates to rerank. Defaults to the value given at
                construction. Ignored with ``among``.
            times: The query's times, shape ``(T,)``. Required if and only if the
                engine was fitted with times.
            among: Compare only these rows (integer row indices or a boolean mask),
                all of them exactly, with no FAISS step. Use it to search within an
                entity or condition chosen first.
            value_scale: The query's noise level. Defaults to the engine's when that
                is one number; required when `fit` had one per trajectory.
            mode: ``"faiss"`` (default) reranks the FAISS candidates exactly.
                ``"exact"`` returns the true ``k`` nearest of all rows, the same as
                ``among=`` every row, but skips rows that lower bounds rule out (see
                `prepare_exact`); ``candidate_k`` is then ignored, distances come from
                the Numba kernel, and ``exact_evaluations`` counts the rows computed.
                Only for ``method="frechet"`` and without ``among``.

        Returns:
            The top matches (ties broken by index) and the full candidate pool
            (with ``mode="exact"``, every row whose distance was computed).

        Raises:
            RuntimeError: If the engine has not been fitted.
            ValueError: If ``k`` or ``candidate_k`` is not positive, the query
                dimensions do not match, ``times`` or ``value_scale`` is missing or
                invalid, the query's times do not cover the retrieval grid, or
                ``among`` is invalid; or ``mode`` is unknown, or ``"exact"`` with
                ``among`` or ``method="pointwise"``.

        Example:
            >>> import numpy as np
            >>> from trajsearch import TrajectorySearch
            >>> t = np.arange(0.0, 300.0, 15.0)
            >>> pulse = lambda centre: (np.abs(t - centre) <= 15).astype(float)
            >>> data = np.stack([pulse(60), pulse(180)])
            >>> plain = TrajectorySearch(faiss_index="flat", backend="numpy").fit(data)
            >>> plain.search(pulse(60), k=2, among=[0, 1]).distances.tolist()
            [0.0, 0.0]
            >>> timed = TrajectorySearch(faiss_index="flat", backend="numpy", time_scale=30.0)
            >>> timed = timed.fit(data, times=t)
            >>> timed.search(pulse(60), k=2, times=t).distances.tolist()
            [0.0, 1.0]
        """
        self._require_fitted()
        if k < 1:
            raise ValueError("k must be positive")
        assert self.trajectories is not None and self.labels is not None
        q = validate_query(query, dimensions=self.dimensions)
        if self.method == "pointwise" and q.shape[0] != self._row_points_length():
            raise ValueError(
                f"method='pointwise' needs the query on the database's time grid "
                f"({self._row_points_length()} points); the query has {q.shape[0]}"
            )
        q_times = self._query_times(q, times)
        q_scale = self._query_scale(value_scale)
        if mode not in ("faiss", "exact"):
            raise ValueError("mode must be 'faiss' or 'exact'")
        if mode == "exact":
            if among is not None:
                raise ValueError("mode='exact' already compares every row; do not pass among")
            if self.method != "frechet":
                raise ValueError("mode='exact' needs method='frechet'")
            return self._search_exact(q, q_times, q_scale, k)
        if among is not None:
            candidate_ids = self._among_rows(among)
            candidate_faiss = np.full(len(candidate_ids), np.nan)
            retrieval, excluded = "among", 0
        else:
            requested_k = self.candidate_k if candidate_k is None else candidate_k
            if requested_k < 1:
                raise ValueError("candidate_k must be positive")
            candidate_ids, candidate_faiss = self._faiss_candidates(
                q, q_times, q_scale, requested_k
            )
            retrieval, excluded = "faiss", self.n_excluded
        backend = self._select_backend() if self.method == "frechet" else "numpy"
        exact, largest = self._exact_rows(
            q, q_times, q_scale, candidate_ids, backend, top_k=k if among is None else None
        )
        order = np.lexsort((candidate_ids, exact))
        top = order[: min(k, len(order))]
        return SearchResults(
            indices=candidate_ids[top],
            labels=self.labels[candidate_ids[top]],
            distances=exact[top],
            candidate_indices=candidate_ids,
            candidate_distances=candidate_faiss,
            backend=backend,
            method=self.method,
            max_differences=None if largest is None else largest[top],
            retrieval=retrieval,
            excluded=excluded,
        )

    def prepare_exact(
        self,
        *,
        n_pivots: int = 16,
        n_point_pivots: int = 16,
        simplify_stride: int = 1,
    ) -> TrajectorySearch:
        """Build the lower bounds that ``search(..., mode="exact")`` prunes with.

        Called automatically, with these defaults, by the first exact search after
        `fit` or `load`. Nothing is saved: the bounds are rebuilt from the
        trajectories, deterministically for the engine's ``random_state``. The bounds
        keep a float64 copy of the trajectories (as compared, with times and value
        scales applied), a few numbers per row, and an ``N x n_pivots`` table of exact
        distances, which costs ``n_pivots * N`` distance computations to build.

        Args:
            n_pivots: Reference trajectories for the triangle-inequality bound
                (0 disables it).
            n_point_pivots: Points for the nearest-vertex bound (0 disables it).
            simplify_stride: Keep every ``simplify_stride``-th point for the
                simplification bound (1, the default, disables it: on random walks
                of length 128 it never improved on the cheaper bounds).

        Returns:
            The engine itself.

        Raises:
            RuntimeError: If the engine has not been fitted.
            ValueError: If a setting is negative, or ``simplify_stride`` is below 1.
        """
        self._require_fitted()
        if n_pivots < 0 or n_point_pivots < 0 or simplify_stride < 1:
            raise ValueError("n_pivots and n_point_pivots must be >= 0, simplify_stride >= 1")
        assert self.trajectories is not None
        n = len(self.trajectories)
        points: np.ndarray | list[np.ndarray]
        if self._plain:
            if isinstance(self.trajectories, np.ndarray):
                array = np.asarray(self.trajectories)
                array = array[:, :, None] if array.ndim == 2 else array
                points = np.ascontiguousarray(array, dtype=np.float64)
            else:
                points = [_canonical_query(item) for item in self.trajectories]
        else:
            rows = self._rows_points(np.arange(n), with_time=True)
            if isinstance(rows, np.ndarray):
                points = np.ascontiguousarray(rows, dtype=np.float64)
            else:
                points = [_canonical_query(item) for item in rows]
        largest = (
            float(np.abs(points).max())
            if isinstance(points, np.ndarray)
            else max(float(np.abs(item).max()) for item in points)
        )
        if largest > _OVERFLOW:
            # Squared differences could overflow to inf; bounds would be meaningless, so
            # every row is computed (still exact, no pruning).
            self._exact_cache = {"points": points, "overflow": True}
            return self
        seed = int(self.embedding.random_state)
        state = fit_bounds(
            points,
            n_point_pivots=n_point_pivots,
            simplify_stride=simplify_stride,
            random_state=seed,
        )
        table = PivotTable.fit(points, n_pivots=n_pivots, random_state=seed) if n_pivots else None
        self._exact_cache = {
            "points": points,
            "state": state,
            "pivots": table,
            "simplify": simplify_stride > 1,
            "overflow": False,
        }
        return self

    def _search_exact(
        self, query: np.ndarray, times: np.ndarray | None, scale: float | None, k: int
    ) -> SearchResults:
        if self._exact_cache is None:
            self.prepare_exact()
        cache = self._exact_cache
        assert cache is not None and self.labels is not None
        n = self.n_trajectories
        points = cache["points"]
        q = (
            _canonical_query(query)
            if self._plain
            else self._query_points(query, times, scale, with_time=True)
        )
        if cache["overflow"] or float(np.abs(q).max()) > _OVERFLOW:
            everything = np.asarray(frechet_numba(q, points), dtype=np.float64).reshape(-1)
            top = np.lexsort((np.arange(n), everything))[: min(k, n)]
            return SearchResults(
                indices=top,
                labels=self.labels[top],
                distances=everything[top],
                candidate_indices=np.arange(n),
                candidate_distances=np.full(n, np.nan),
                backend="numba",
                method=self.method,
                retrieval="exact",
                excluded=0,
                exact_evaluations=n,
            )
        seed: np.ndarray | None = None
        grid = self.retrieval_grid
        if self.times is None or (grid is not None and times is not None and covers(times, grid)):
            seed, _ = self._faiss_candidates(query, times, scale, _seed_size(min(k, n)))
        state = cache["state"]
        table: PivotTable | None = cache["pivots"]
        outcome = exact_topk(
            q,
            points,
            k,
            seed_rows=seed,
            lower_bounds=cheap_lower_bounds(state, q),
            refine=(
                (lambda rows: simplification_lower_bounds(state, q, rows))
                if cache["simplify"]
                else None
            ),
            pivot_rows=None if table is None else table.pivot_rows,
            pivot_bounds=None if table is None else table.lower_bounds,
        )
        return SearchResults(
            indices=outcome.rows,
            labels=self.labels[outcome.rows],
            distances=outcome.distances,
            candidate_indices=outcome.computed,
            candidate_distances=np.full(len(outcome.computed), np.nan),
            backend="numba",
            method=self.method,
            retrieval="exact",
            excluded=0,
            exact_evaluations=outcome.evaluations,
        )

    def _row_points_length(self) -> int:
        assert self.trajectories is not None
        return int(np.asarray(self.trajectories[0]).shape[0])

    @staticmethod
    def _per_query(value: Any, n: int, *, name: str, grids: bool) -> list[Any]:
        """Spread one value over ``n`` queries, or check there is one per query."""
        if value is None:
            return [None] * n
        if grids:
            try:
                array = np.asarray(value, dtype=np.float64)
            except (TypeError, ValueError):
                array = None
            if array is not None and array.ndim == 1:
                return [array] * n
            items = list(value)
        else:
            array = np.asarray(value, dtype=np.float64)
            if array.ndim == 0:
                return [float(array)] * n
            items = [float(item) for item in array]
        if len(items) != n:
            raise ValueError(f"{name} must be one value for all queries or one per query ({n})")
        return items

    def search_batch(
        self,
        queries: np.ndarray,
        *,
        k: int = 10,
        candidate_k: int | None = None,
        times: Any = None,
        among: Any = None,
        value_scale: Any = None,
        mode: str = "faiss",
    ) -> BatchSearchResults:
        """Search several equal-length queries.

        Args:
            queries: Array of shape ``(N, T)`` or ``(N, T, D)``.
            k: Number of matches per query.
            candidate_k: FAISS candidates per query.
            times: One grid for all queries (shape ``(T,)``) or one per query.
            among: Rows to compare exactly, the same for every query (see `search`).
            value_scale: One noise level for all queries or one per query.
            mode: ``"faiss"`` or ``"exact"``, as in `search`.

        Returns:
            One `SearchResults` per query.

        Raises:
            ValueError: If ``queries`` is not two- or three-dimensional, or ``times``
                or ``value_scale`` does not match the number of queries.
        """
        self._require_fitted()
        array = np.asarray(queries)
        if array.ndim == 2:
            array = array[:, :, None]
        if array.ndim != 3:
            raise ValueError("queries must have shape (N, T) or (N, T, D)")
        query_times = self._per_query(times, len(array), name="times", grids=True)
        scales = self._per_query(value_scale, len(array), name="value_scale", grids=False)
        results = []
        for position, query in enumerate(array):
            result = self.search(
                query,
                k=k,
                candidate_k=candidate_k,
                times=query_times[position],
                among=among,
                value_scale=scales[position],
                mode=mode,
            )
            results.append(result)
        return BatchSearchResults(results)

    def plot_top(
        self,
        query: np.ndarray,
        results: SearchResults,
        *,
        times: Any = None,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        """Plot a query and its top matches.

        Args:
            query: The query passed to `search`.
            results: The result of that search.
            times: The query's times, if the engine was fitted with times; each
                match is then drawn at its own times.
            **kwargs: Passed to `plot_results`.

        Returns:
            The Matplotlib ``(Figure, Axes)``.
        """
        self._require_fitted()
        from .plotting import plot_results

        assert self.trajectories is not None
        if times is not None and self.times is not None:
            kwargs.setdefault("time", np.asarray(times))
            kwargs.setdefault("trajectory_times", self.times)
        return plot_results(query, self.trajectories, results, **kwargs)

    def evaluate_retrieval(
        self,
        validation_queries: np.ndarray,
        *,
        k: int = 10,
        candidate_sizes: list[int] | tuple[int, ...] = (100, 500, 1000, 2500, 5000),
        times: Any = None,
        value_scale: Any = None,
    ) -> dict[str, Any]:
        """Measure Recall@k of the two-stage search against exhaustive search.

        For each validation query the exact ``k`` nearest neighbours are found by
        computing the exact distance (NumPy reference for Fréchet) to every
        trajectory, so this is slow and meant for a validation subset. Rows left out
        of the index (see `n_excluded`) count as misses when they are true
        neighbours.

        Args:
            validation_queries: Query array of shape ``(T,)``, ``(N, T)`` or ``(N, T, D)``.
            k: Neighbourhood size.
            candidate_sizes: Candidate pool sizes to evaluate; each must be at least ``k``.
            times: The queries' times, one grid for all or one per query; required
                if the engine was fitted with times.
            value_scale: The queries' noise level(s), as for `search_batch`.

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
        query_times = self._per_query(times, len(queries), name="times", grids=True)
        scales = self._per_query(value_scale, len(queries), name="value_scale", grids=False)
        reports: dict[str, Any] = {"k": k, "n_queries": len(queries), "recall_at_k": {}}
        for size in candidate_sizes:
            if size < k:
                raise ValueError("candidate sizes must be at least k")
            recalls = []
            for position, query in enumerate(queries):
                q = validate_query(query, dimensions=self.dimensions)
                q_times = self._query_times(q, query_times[position])
                q_scale = self._query_scale(scales[position])
                global_distances, _ = self._exact_rows(q, q_times, q_scale, None, "numpy")
                truth = set(np.argsort(global_distances, kind="stable")[:k].tolist())
                candidate_ids, _ = self._faiss_candidates(q, q_times, q_scale, size)
                exact, _ = self._exact_rows(q, q_times, q_scale, candidate_ids, "numpy")
                order = np.lexsort((candidate_ids, exact))[:k]
                recalls.append(len(truth.intersection(candidate_ids[order].tolist())) / k)
            reports["recall_at_k"][str(size)] = float(np.mean(recalls))
        return reports

    def save(self, directory: str | Path) -> Path:
        """Save the engine to a directory of plain files.

        The directory holds ``index.faiss`` (native FAISS format), ``metadata.json``,
        ``labels.npy``, the embedding state as ``embedding_*.npy`` and the trajectories
        as ``trajectories.npy`` (or ``trajectories.npz`` for variable lengths). With
        times it also holds ``times.npy`` (one grid) or ``times.npz`` (one per
        trajectory), ``retrieval_grid.npy`` and, if rows were left out of the index,
        ``retrieval_rows.npy``; a per-trajectory noise level is in ``value_scale.npy``.
        ``metadata.json`` records the method, ``time_scale`` and a scalar
        ``value_scale``.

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
        times_storage = None
        if isinstance(self.times, np.ndarray):
            np.save(target / "times.npy", self.times)
            times_storage = "shared_npy"
        elif isinstance(self.times, list):
            np.savez(target / "times.npz", **{f"times_{i}": t for i, t in enumerate(self.times)})
            times_storage = "per_trajectory_npz"
        value_scale: float | str | None = None
        if isinstance(self.value_scale, np.ndarray):
            np.save(target / "value_scale.npy", self.value_scale)
            value_scale = "per_trajectory_npy"
        elif self.value_scale is not None:
            value_scale = float(self.value_scale)
        if self.retrieval_grid is not None:
            np.save(target / "retrieval_grid.npy", self.retrieval_grid)
        if self.embedding_times is not None:
            np.save(target / "embedding_times.npy", self.embedding_times)
        if self.retrieval_rows is not None:
            np.save(target / "retrieval_rows.npy", self.retrieval_rows)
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
            "method": self.method,
            "time_scale": self.time_scale,
            "times_storage": times_storage,
            "value_scale": value_scale,
            "embedding_times": self.embedding_times is not None,
            "retrieval_rows": self.retrieval_rows is not None,
        }
        (target / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, directory: str | Path) -> TrajectorySearch:
        """Load an engine written by `save`, including indexes saved by 0.1.0.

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
        embedding_times = (
            np.load(source / "embedding_times.npy", allow_pickle=False)
            if metadata.get("embedding_times")
            else None
        )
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
            method=metadata.get("method", "frechet"),
            time_scale=metadata.get("time_scale"),
            embedding_times=embedding_times,
        )
        if metadata["storage"] == "array_npy":
            engine.trajectories = np.load(
                source / "trajectories.npy", mmap_mode="r", allow_pickle=False
            )
        else:
            with np.load(source / "trajectories.npz", allow_pickle=False) as archive:
                # Numeric order: 0.1.0 read these keys in string order, which put
                # trajectory_10 before trajectory_2 and misaligned rows and labels.
                engine.trajectories = _npz_items(archive, "trajectory_")
        engine.labels = np.load(source / "labels.npy", allow_pickle=False)
        arrays = {}
        for name in ("mean", "scale", "pca_mean", "pca_components"):
            path = source / f"embedding_{name}.npy"
            if path.exists():
                arrays[name] = np.load(path, allow_pickle=False)
        engine.embedding = EmbeddingTransformer.from_dict(embedding_data, arrays)
        engine.variable_length = bool(metadata["variable_length"])
        engine.source_path = metadata.get("source_path")
        times_storage = metadata.get("times_storage")
        if times_storage == "shared_npy":
            engine.times = np.load(source / "times.npy", allow_pickle=False)
        elif times_storage == "per_trajectory_npz":
            with np.load(source / "times.npz", allow_pickle=False) as archive:
                engine.times = _npz_items(archive, "times_")
        value_scale = metadata.get("value_scale")
        if value_scale == "per_trajectory_npy":
            engine.value_scale = np.load(source / "value_scale.npy", allow_pickle=False)
        elif value_scale is not None:
            engine.value_scale = float(value_scale)
        if engine.times is not None:
            engine.retrieval_grid = np.load(source / "retrieval_grid.npy", allow_pickle=False)
        if metadata.get("retrieval_rows"):
            engine.retrieval_rows = np.load(source / "retrieval_rows.npy", allow_pickle=False)
        engine.index = load_faiss_index(
            str(source / "index.faiss"),
            use_gpu=engine.use_gpu,
            gpu_device=engine.gpu_device,
        )
        return engine
