import json

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from trajsearch import TrajectorySearch, estimate_memory


def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(10)
    values = rng.normal(size=(30, 12)).astype(np.float32)
    labels = np.asarray([f"p{i}" for i in range(30)])
    return values, labels


def test_fit_search_results_and_plot(tmp_path) -> None:
    values, labels = data()
    engine = TrajectorySearch(faiss_index="flat", backend="numpy", candidate_k=12)
    assert engine.fit(values, labels).fitted
    result = engine.search(values[2], k=4)
    assert result.indices.shape == (4,)
    assert np.all(np.diff(result.distances) >= 0)
    assert result.labels[0] == labels[result.indices[0]]
    assert result.to_dict()["frechet_distances"] == pytest.approx(result.distances.tolist())
    assert list(result.to_dataframe().columns) == ["rank", "index", "label", "frechet_distance"]
    fig, ax = engine.plot_top(values[2], result, n=3, save=str(tmp_path / "plot.png"))
    assert fig is not None and ax is not None and (tmp_path / "plot.png").exists()


def test_public_state_and_argument_errors(tmp_path) -> None:
    engine = TrajectorySearch(faiss_index="flat", backend="numpy")
    with pytest.raises(RuntimeError):
        engine.search(np.ones(3))
    with pytest.raises(RuntimeError):
        engine.save(tmp_path / "missing")
    with pytest.raises(RuntimeError):
        _ = engine.dimensions
    with pytest.raises(RuntimeError):
        _ = engine.n_trajectories
    values, labels = data()
    with pytest.raises(ValueError):
        TrajectorySearch(faiss_index="flat").fit(values, labels[:-1])
    with pytest.raises(ValueError):
        TrajectorySearch(faiss_index="flat").fit(values, np.zeros((len(values), 1)))
    engine.fit(values)
    with pytest.raises(ValueError):
        engine.search(values[0], k=0)
    with pytest.raises(ValueError):
        engine.search(values[0], candidate_k=0)
    with pytest.raises(ValueError):
        engine.search_batch(np.ones(4))
    assert engine.dimensions == 1


def test_batch_and_retrieval_diagnostics() -> None:
    values, labels = data()
    engine = TrajectorySearch(faiss_index="flat", backend="numpy", candidate_k=10).fit(
        values, labels
    )
    batch = engine.search_batch(values[:3], k=2)
    assert len(batch) == 3
    report = engine.evaluate_retrieval(values[0], k=2, candidate_sizes=(30,))
    assert report["recall_at_k"]["30"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        engine.evaluate_retrieval(values[:1], k=3, candidate_sizes=(2,))


def test_round_trip_and_embeddings(tmp_path) -> None:
    values, labels = data()
    for method in ("raw", "raw+derivative", "pca"):
        kwargs = {"pca_components": 4} if method == "pca" else {}
        engine = TrajectorySearch(
            faiss_index="flat", backend="numpy", embedding=method, **kwargs
        ).fit(values, labels)
        directory = engine.save(tmp_path / method)
        loaded = TrajectorySearch.load(directory)
        before = engine.search(values[4], k=3)
        after = loaded.search(values[4], k=3)
        np.testing.assert_array_equal(before.indices, after.indices)
        np.testing.assert_allclose(before.distances, after.distances)
        assert loaded.labels[4] == labels[4]
        assert json.loads((directory / "metadata.json").read_text())["storage"] == "array_npy"


def test_variable_lengths_and_errors(tmp_path) -> None:
    values = [np.arange(5, dtype=np.float32), np.arange(7, dtype=np.float32) * 2]
    engine = TrajectorySearch(faiss_index="flat", backend="auto", candidate_k=2).fit(values)
    result = engine.search(values[0], k=1)
    assert result.indices[0] == 0
    directory = engine.save(tmp_path / "variable")
    loaded = TrajectorySearch.load(directory)
    assert loaded.variable_length
    with pytest.raises(ValueError):
        engine.search(np.ones((5, 2)), k=1)


def test_explicit_accelerated_backends() -> None:
    values, labels = data()
    numba = pytest.importorskip("numba")
    assert numba is not None
    result_numba = (
        TrajectorySearch(faiss_index="flat", backend="numba", candidate_k=4)
        .fit(values, labels)
        .search(values[0], k=2)
    )
    np.testing.assert_allclose(result_numba.distances, np.sort(result_numba.distances))
    jax = pytest.importorskip("jax")
    assert jax is not None
    result_jax = (
        TrajectorySearch(faiss_index="flat", backend="jax", candidate_k=4)
        .fit(values, labels)
        .search(values[0], k=2)
    )
    np.testing.assert_allclose(result_jax.distances, np.sort(result_jax.distances))
    with pytest.raises(ValueError):
        TrajectorySearch(candidate_k=0)


def test_memory_and_file_input(tmp_path) -> None:
    values, _ = data()
    path = tmp_path / "data.npy"
    np.save(path, values)
    engine = TrajectorySearch(faiss_index="flat", backend="numpy", mmap=True).fit(path)
    assert engine.n_trajectories == len(values)
    estimate = estimate_memory(100, 12, 1)
    assert estimate.raw_trajectories_bytes > 0
    assert estimate.to_dict()["approximate_total_bytes_gib"] > 0
    with pytest.raises(ValueError):
        estimate_memory(0, 2)
    with pytest.raises(ValueError):
        estimate_memory(2, 2, embedding="pca")


# --- 0.2.1 fixes ----------------------------------------------------------------------

from pathlib import Path  # noqa: E402

DATA = Path(__file__).parent / "data"


def walks(n: int, length: int, dimensions: int = 1, seed: int = 0) -> np.ndarray:
    steps = np.random.default_rng(seed).normal(size=(n, length, dimensions))
    return np.cumsum(steps, axis=1).astype(np.float32)


def test_pca_index_holds_every_row_and_finds_each_row_itself() -> None:
    data = walks(300, 20)[:, :, 0]
    engine = TrajectorySearch(
        faiss_index="flat", embedding="pca", pca_sample_size=100, backend="numpy", candidate_k=5
    ).fit(data)
    assert engine.index.ntotal == 300
    for row in (0, 99, 100, 150, 250, 299):
        result = engine.search(data[row], k=1)
        assert result.indices.tolist() == [row]
        assert result.distances[0] == 0.0


def test_hnsw_ef_search_is_restored_after_a_large_candidate_k() -> None:
    data = walks(2500, 16)
    engine = TrajectorySearch(faiss_index="hnsw", backend="numpy", candidate_k=20, ef_search=64)
    engine.fit(data)
    assert engine.index.hnsw.efSearch == 64
    large = engine.search(data[3], k=5, candidate_k=2000)
    assert len(large.candidate_indices) == 2000  # it was raised for that search
    assert engine.index.hnsw.efSearch == 64
    engine.evaluate_retrieval(data[:1], k=2, candidate_sizes=(1500,))
    assert engine.index.hnsw.efSearch == 64
    fresh = TrajectorySearch(faiss_index="hnsw", backend="numpy", candidate_k=20, ef_search=64)
    fresh.fit(data)
    for row in (7, 42):
        after, expected = engine.search(data[row] + 0.1, k=5), fresh.search(data[row] + 0.1, k=5)
        np.testing.assert_array_equal(after.indices, expected.indices)
        np.testing.assert_array_equal(after.candidate_indices, expected.candidate_indices)
        np.testing.assert_array_equal(after.distances, expected.distances)


def reference_numba_search(engine: TrajectorySearch, query: np.ndarray, k: int):
    """0.2.0 path: every FAISS candidate computed exactly with frechet_numba."""
    from trajsearch import frechet_numba
    from trajsearch.frechet.numba import _frechet_numba_topk

    result = engine.search(query, k=k)
    ids = result.candidate_indices
    exact = np.atleast_1d(np.asarray(frechet_numba(query, engine.trajectories[ids]), dtype=float))
    order = np.lexsort((ids, exact))[:k]
    abandoned = int(np.isinf(_frechet_numba_topk(query, engine.trajectories[ids], k)).sum())
    return result, ids[order], exact[order], abandoned


@pytest.mark.parametrize("dimensions", [1, 3])
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("k", [1, 5, 25])
def test_early_abandoning_numba_rerank_gives_the_same_matches(dimensions, seed, k) -> None:
    pytest.importorskip("numba")
    data = walks(2000, 64, dimensions, seed)
    # 1500 candidates: above the cutoff (ten seeds of max(4k, 64, threads)) on 4 to 96
    # threads, so the abandoning path runs.
    engine = TrajectorySearch(faiss_index="flat", backend="numba", candidate_k=1500).fit(data)
    rng = np.random.default_rng(100 + seed)
    abandoned = 0
    for row in rng.choice(2000, size=3, replace=False):
        query = data[row] + rng.normal(scale=0.3, size=data[row].shape).astype(np.float32)
        result, ids, distances, skipped = reference_numba_search(engine, query, k)
        np.testing.assert_array_equal(result.indices, ids)
        np.testing.assert_allclose(result.distances, distances, rtol=1e-12, atol=0)
        abandoned += skipped
    assert abandoned > 0


def test_early_abandoning_keeps_ties_in_row_order() -> None:
    pytest.importorskip("numba")
    base = walks(400, 32, seed=4)
    data = np.concatenate([base, base, base])  # every distance appears three times
    engine = TrajectorySearch(faiss_index="flat", backend="numba", candidate_k=1200).fit(data)
    abandoned = 0
    for k in (1, 2, 3, 4, 7, 10):
        result, ids, distances, skipped = reference_numba_search(engine, base[9] + 0.05, k)
        np.testing.assert_array_equal(result.indices, ids)
        np.testing.assert_array_equal(result.distances, distances)
        abandoned += skipped
    assert abandoned > 0
    assert result.indices[:3].tolist() == [9, 409, 809]


def test_early_abandoning_variable_lengths() -> None:
    pytest.importorskip("numba")
    rng = np.random.default_rng(6)
    data = [np.cumsum(rng.normal(size=int(n))) for n in rng.integers(20, 40, size=120)]
    engine = TrajectorySearch(faiss_index="flat", backend="numba", candidate_k=120).fit(data)
    from trajsearch import frechet_numba

    result = engine.search(data[11], k=4)
    ids = result.candidate_indices
    exact = np.asarray(frechet_numba(data[11], [engine.trajectories[int(i)] for i in ids]))
    order = np.lexsort((ids, exact))[:4]
    np.testing.assert_array_equal(result.indices, ids[order])
    np.testing.assert_array_equal(result.distances, exact[order])


@pytest.mark.parametrize("resave", [False, True])
def test_models_saved_by_0_2_0_load_and_give_the_same_results(tmp_path, resave) -> None:
    golden = json.loads((DATA / "golden_0.2.0_models.json").read_text(encoding="utf-8"))
    x = np.load(DATA / "golden_0.2.0_pca_input.npy")
    for name, expected_results in golden.items():
        engine = TrajectorySearch.load(DATA / f"index-0.2.0-{name}")
        if resave:  # saved again by this version, then loaded
            engine = TrajectorySearch.load(engine.save(tmp_path / name))
        for row, expected in zip((0, 5, 17), expected_results, strict=True):
            if name == "timed-flat":
                times = engine.times[row]
                query = np.ravel(engine.trajectories[row]) + 0.01
                got = engine.search(query, k=5, times=times, value_scale=1.0)
            elif name == "pointwise-flat":
                got = engine.search(x[row] + 0.01, k=5, times=engine.times)
            else:
                got = engine.search(x[row] + 0.01, k=5)
            got_dict = got.to_dict()
            for key in ("indices", "labels", "candidate_indices", "backend", "method"):
                assert got_dict[key] == expected[key], (name, key)
            for key in ("frechet_distances", "rms_differences", "max_differences"):
                if key in expected:
                    np.testing.assert_allclose(got_dict[key], expected[key], rtol=1e-12)
