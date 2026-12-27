"""search(..., mode="exact"): the true k nearest of all rows, identical to among=every row."""

from __future__ import annotations

import numpy as np
import pytest

from trajsearch import TrajectorySearch
from trajsearch._exact import exact_topk
from trajsearch.frechet.numba import frechet_numba


def _walks(n: int, t: int, d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(size=(n, t, d)), axis=1).astype(np.float32)


def _same(engine: TrajectorySearch, query: np.ndarray, k: int, **kwargs: object) -> None:
    n = engine.n_trajectories
    want = engine.search(query, k=k, among=np.arange(n), **kwargs)  # type: ignore[arg-type]
    got = engine.search(query, k=k, mode="exact", **kwargs)  # type: ignore[arg-type]
    np.testing.assert_array_equal(got.indices, want.indices)
    np.testing.assert_array_equal(got.distances, want.distances)
    assert got.retrieval == "exact" and got.backend == "numba"
    assert got.exact_evaluations is not None and got.exact_evaluations <= n
    assert set(got.indices.tolist()) <= set(got.candidate_indices.tolist())


@pytest.mark.parametrize("dimensions", [1, 3])
@pytest.mark.parametrize("index", ["flat", "hnsw"])
def test_exact_mode_equals_every_row(dimensions: int, index: str) -> None:
    data = _walks(1500, 48, dimensions, seed=dimensions)
    engine = TrajectorySearch(faiss_index=index, backend="numba", candidate_k=50).fit(data)
    rng = np.random.default_rng(5)
    for row in rng.choice(len(data), 4, replace=False):
        query = data[row] + rng.normal(scale=0.3, size=data[row].shape).astype(np.float32)
        for k in (1, 7, 40):
            _same(engine, query, k)
    _same(engine, _walks(1, 48, dimensions, seed=99)[0], 10)  # a fresh curve


def test_exact_mode_prunes_near_queries() -> None:
    data = _walks(3000, 64, 1, seed=3)
    engine = TrajectorySearch(faiss_index="flat", backend="numba").fit(data)
    result = engine.search(data[17] + np.float32(0.01), k=5, mode="exact")
    assert result.indices[0] == 17
    assert result.exact_evaluations is not None and result.exact_evaluations < len(data) // 2


def test_exact_mode_ties_broken_by_row() -> None:
    base = _walks(300, 32, 1, seed=4)
    data = np.concatenate([base, base, base])
    engine = TrajectorySearch(faiss_index="flat", backend="numba").fit(data)
    result = engine.search(base[9], k=3, mode="exact")
    assert result.indices.tolist() == [9, 309, 609]
    assert result.distances.tolist() == [0.0, 0.0, 0.0]
    _same(engine, base[9] + np.float32(0.2), 8)


def test_exact_mode_variable_lengths() -> None:
    rng = np.random.default_rng(6)
    data = [np.cumsum(rng.normal(size=(int(rng.integers(20, 60)), 2)), axis=0) for _ in range(400)]
    engine = TrajectorySearch(faiss_index="flat", backend="numba", embedding_length=32).fit(data)
    _same(engine, data[11] + 0.1, 6)


def test_exact_mode_with_times_and_value_scale() -> None:
    rng = np.random.default_rng(7)
    data = _walks(600, 30, 1, seed=7)
    grids = [np.r_[0.0, np.sort(rng.uniform(1, 99, size=28)), 100.0] for _ in range(len(data))]
    scales = rng.uniform(0.5, 2.0, size=len(data))
    engine = TrajectorySearch(faiss_index="flat", backend="numba", time_scale=10.0).fit(
        data, times=grids, value_scale=scales
    )
    for row in (0, 123):
        _same(engine, data[row] * 1.1, 5, times=grids[row], value_scale=1.3)
    shared = np.linspace(0.0, 60.0, 30)
    timed = TrajectorySearch(faiss_index="flat", backend="numba", time_scale=5.0)
    timed.fit(data, times=shared)
    _same(timed, data[4], 4, times=shared)
    # times that do not cover the retrieval grid: FAISS cannot seed, exact mode still works
    _same(timed, data[4][:10], 4, times=shared[:10])


def test_exact_mode_settings_and_reload(tmp_path: object) -> None:
    data = _walks(800, 40, 2, seed=8)
    query = data[3] + np.float32(0.05)
    engine = TrajectorySearch(faiss_index="flat", backend="numba").fit(data)
    for settings in (
        {"n_pivots": 0},
        {"n_point_pivots": 0},
        {"simplify_stride": 1},
        {"n_pivots": 0, "n_point_pivots": 0, "simplify_stride": 1},
        {"n_pivots": 4, "n_point_pivots": 4, "simplify_stride": 4},
    ):
        engine.prepare_exact(**settings)
        _same(engine, query, 6)
    with pytest.raises(ValueError, match="simplify_stride"):
        engine.prepare_exact(simplify_stride=0)
    path = engine.save(tmp_path / "engine")  # type: ignore[operator]
    loaded = TrajectorySearch.load(path)
    np.testing.assert_array_equal(
        loaded.search(query, k=6, mode="exact").indices,
        engine.search(query, k=6, mode="exact").indices,
    )
    batch = loaded.search_batch(data[:3], k=2, mode="exact")
    assert [r.retrieval for r in batch] == ["exact"] * 3
    assert batch[0].to_dict()["exact_evaluations"] == batch[0].exact_evaluations
    assert "exact_evaluations" not in loaded.search(query, k=2).to_dict()


def test_exact_mode_refits_bounds_after_fit() -> None:
    engine = TrajectorySearch(faiss_index="flat", backend="numba").fit(_walks(200, 20, 1, 1))
    engine.search(_walks(1, 20, 1, 2)[0], k=3, mode="exact")
    other = _walks(300, 20, 1, 3)
    engine.fit(other)
    _same(engine, other[5], 3)


def test_exact_mode_errors() -> None:
    data = _walks(50, 10, 1, seed=9)
    engine = TrajectorySearch(faiss_index="flat", backend="numba").fit(data)
    with pytest.raises(ValueError, match="mode must be"):
        engine.search(data[0], k=2, mode="nearest")
    with pytest.raises(ValueError, match="among"):
        engine.search(data[0], k=2, mode="exact", among=[0, 1])
    pointwise = TrajectorySearch(faiss_index="flat", method="pointwise").fit(data)
    with pytest.raises(ValueError, match="frechet"):
        pointwise.search(data[0], k=2, mode="exact")


def test_exact_topk_driver_without_bounds() -> None:
    data = np.ascontiguousarray(_walks(500, 24, 1, seed=10), dtype=np.float64)
    query = data[2] + 0.1
    full = np.asarray(frechet_numba(query, data))
    want = np.lexsort((np.arange(len(data)), full))[:9]
    result = exact_topk(query, data, 9)
    np.testing.assert_array_equal(result.rows, want)
    np.testing.assert_array_equal(result.distances, full[want])
    small = exact_topk(query, data[:3], 9)
    assert len(small.rows) == 3
    with pytest.raises(ValueError, match="positive"):
        exact_topk(query, data, 0)
    with pytest.raises(ValueError, match="empty"):
        exact_topk(query, data[:0], 1)


def test_exact_mode_large_magnitudes_keep_the_true_nearest() -> None:
    # Values near 1e8 with neighbours 3e-3 apart: the pivot-table bound combines two
    # distances near 1e8, whose rounding exceeds the pruning slack unless allowed for.
    t, gap = 8, 3e-3
    for trial in range(10):
        rng = np.random.default_rng(trial)
        query = np.array([1e8, 5e3]) + np.cumsum(rng.normal(scale=1e-2, size=(t, 2)), axis=0)
        nearest = query + np.array([gap, 0.0])
        close = float(frechet_numba(query, nearest))
        runner_up = query + np.array([0.0, close + 3e-9])
        fill = [query + np.array([0.05 + 0.002 * i, 0.0]) for i in range(300)]
        data = np.stack([np.zeros((t, 2)), runner_up, *fill, nearest])
        engine = TrajectorySearch(faiss_index="flat", backend="numba", standardize=False)
        engine.fit(data)
        _same(engine, query, 1)
        _same(engine, query, 3)


def test_exact_mode_overflowing_magnitudes_compute_every_row() -> None:
    rng = np.random.default_rng(11)
    data = rng.normal(size=(40, 6, 1)) * 1e160
    engine = TrajectorySearch(faiss_index="flat", backend="numba", standardize=False)
    with pytest.warns(RuntimeWarning):  # FAISS sees float32 infinities
        engine.fit(data)
    got = engine.search(data[0], k=3, mode="exact")
    want = engine.search(data[0], k=3, among=np.arange(40))
    np.testing.assert_array_equal(got.indices, want.indices)
    np.testing.assert_array_equal(got.distances, want.distances)
    assert got.exact_evaluations == 40
