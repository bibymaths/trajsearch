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
