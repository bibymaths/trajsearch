import numpy as np
import pytest

from trajsearch import BatchSearchResults, TrajectorySearch
from trajsearch.cli import main
from trajsearch.config import IndexConfig, estimate_memory
from trajsearch.index import build_index
from trajsearch.io import load_array


def test_index_variants_and_validation() -> None:
    rng = np.random.default_rng(9)
    vectors = rng.normal(size=(40, 8)).astype(np.float32)
    hnsw = TrajectorySearch(faiss_index="hnsw", backend="numpy", candidate_k=5).fit(vectors)
    assert hnsw.index.ntotal == 40
    ivf = TrajectorySearch(
        faiss_index="ivf", backend="numpy", candidate_k=5, nlist=4, nprobe=2, train_size=40
    ).fit(vectors)
    assert ivf.index.ntotal == 40
    with pytest.raises(ValueError):
        IndexConfig(kind="unknown")
    with pytest.raises(ValueError):
        IndexConfig(hnsw_m=2)
    with pytest.raises(ValueError):
        TrajectorySearch(backend="bad")
    with pytest.raises(ValueError):
        build_index(vectors, IndexConfig(kind="ivfpq", pq_m=3, nlist=2))
    assert estimate_memory(10, 5, index="flat").faiss_index_bytes > 0
    with pytest.raises(ImportError):
        TrajectorySearch(faiss_index="flat", use_gpu=True).fit(vectors)


def test_cli_and_io(tmp_path, capsys) -> None:
    values = np.arange(60, dtype=np.float32).reshape(10, 6)
    input_path = tmp_path / "values.npy"
    query_path = tmp_path / "query.npy"
    np.save(input_path, values)
    np.save(query_path, values[0])
    output = tmp_path / "index"
    assert (
        main(["build", "--input", str(input_path), "--index", "flat", "--output", str(output)]) == 0
    )
    assert main(["query", "--index", str(output), "--query", str(query_path), "--top-k", "2"]) == 0
    assert "frechet_distance" in capsys.readouterr().out
    assert np.array_equal(load_array(input_path), values)
    np.savez(tmp_path / "values.npz", values=values)
    assert np.array_equal(load_array(tmp_path / "values.npz"), values)
    np.savez(tmp_path / "empty.npz")
    with pytest.raises(ValueError):
        load_array(tmp_path / "empty.npz")
    with pytest.raises(ValueError):
        load_array(tmp_path / "values.txt")
    assert estimate_memory(10, 5, index="ivf").faiss_index_bytes > 0


def test_plotting_variants_and_result_helpers(tmp_path) -> None:
    rng = np.random.default_rng(11)
    values = rng.normal(size=(8, 5, 2)).astype(np.float32)
    engine = TrajectorySearch(faiss_index="flat", backend="numpy", candidate_k=5).fit(values)
    result = engine.search(values[0], k=2)
    fig, axes = engine.plot_top(values[0], result, multivariate="separate")
    assert len(axes) == 2
    fig2, ax = result.plot(values[0], values, multivariate="first", time=np.arange(5))
    assert ax is not None
    assert BatchSearchResults([result]).to_dict()[0]["backend"] == "numpy"
    assert (tmp_path / "unused").parent.exists()
    with pytest.raises(ValueError):
        engine.plot_top(values[0], result, time=np.arange(4))
    with pytest.raises(ValueError):
        engine.plot_top(values[0], result, multivariate="bad")
    fig.clf()
    fig2.clf()
