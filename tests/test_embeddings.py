import numpy as np
import pytest

from trajsearch.embeddings import EmbeddingTransformer
from trajsearch.validation import canonicalize_trajectories, validate_query, validate_trajectory


def test_embedding_methods_and_serialization() -> None:
    data = np.arange(24, dtype=np.float32).reshape(4, 6, 1)
    for method in ("raw", "raw+derivative", "pca"):
        transformer = EmbeddingTransformer(method=method, pca_components=2)
        fitted = transformer.fit_transform(data)
        transformed = transformer.transform(data[:1])
        assert fitted.shape[0] == 4 and transformed.shape[0] == 1
        restored = EmbeddingTransformer.from_dict(transformer.to_dict(), transformer.arrays())
        np.testing.assert_allclose(restored.transform(data[:1]), transformed)


def test_variable_resampling_and_validation(tmp_path) -> None:
    variable = [np.arange(4, dtype=np.float32), np.arange(7, dtype=np.float32)]
    result, variable_length = canonicalize_trajectories(variable)
    assert variable_length and isinstance(result, list)
    assert validate_query(np.ones(4)).shape == (4, 1)
    with pytest.raises(ValueError):
        validate_query(np.ones((4, 2)), dimensions=1)
    with pytest.raises(ValueError):
        canonicalize_trajectories(np.ones((0, 4)))
    bad = tmp_path / "bad.txt"
    bad.write_text("bad")
    with pytest.raises(ValueError):
        canonicalize_trajectories(bad)
    with pytest.raises(ValueError):
        canonicalize_trajectories([])
    with pytest.raises(ValueError):
        canonicalize_trajectories([np.ones(3), np.ones((3, 2))])
    empty_archive = tmp_path / "empty.npz"
    np.savez(empty_archive)
    with pytest.raises(ValueError):
        canonicalize_trajectories(empty_archive)


def test_validate_trajectory_errors() -> None:
    with pytest.raises(ValueError):
        validate_trajectory(np.ones((2, 2, 2)))
    with pytest.raises(ValueError):
        validate_trajectory(np.ones((0, 2)))
    with pytest.raises(TypeError):
        validate_trajectory(np.asarray(["a", "b"]))
    with pytest.raises(ValueError):
        validate_trajectory(np.asarray([np.nan, 1.0]))


def test_embedding_parameter_errors() -> None:
    with pytest.raises(ValueError):
        EmbeddingTransformer(method="other")
    with pytest.raises(ValueError):
        EmbeddingTransformer(pca_sample_size=0)
    transformer = EmbeddingTransformer(method="pca", pca_components=100)
    with pytest.raises(ValueError):
        transformer.fit_transform(np.ones((2, 3, 1), dtype=np.float32))
    fitted = EmbeddingTransformer().fit_transform(np.ones((2, 3, 1), dtype=np.float32))
    assert fitted.shape == (2, 3)
    with pytest.raises(RuntimeError):
        EmbeddingTransformer().transform(np.ones((1, 3, 1), dtype=np.float32))


# --- 0.2.1: PCA projects every row, not only the fitting sample -----------------------

DATA = __import__("pathlib").Path(__file__).parent / "data"


def random_walks(n: int, length: int, seed: int = 0) -> np.ndarray:
    steps = np.random.default_rng(seed).normal(size=(n, length))
    return np.cumsum(steps, axis=1).astype(np.float32)


def test_pca_projects_all_rows_when_n_exceeds_the_sample() -> None:
    data = random_walks(300, 20)
    transformer = EmbeddingTransformer(method="pca", pca_components=5, pca_sample_size=100)
    fitted = transformer.fit_transform(data)
    assert fitted.shape == (300, 5)
    np.testing.assert_allclose(fitted, transformer.transform(data), atol=1e-5)


def test_pca_sampled_fit_is_unchanged() -> None:
    # The state is still fitted on the seeded sample of pca_sample_size rows.
    data = random_walks(300, 20)
    transformer = EmbeddingTransformer(method="pca", pca_components=5, pca_sample_size=100)
    transformer.fit_transform(data)
    standardized = (data - transformer.mean_) / transformer.scale_
    rows = np.sort(np.random.default_rng(0).choice(300, size=100, replace=False))
    np.testing.assert_allclose(
        transformer.pca_mean_, standardized[rows].mean(axis=0), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize(("size", "name"), [(100, "n_below"), (80, "n_equal")])
def test_pca_is_bit_identical_to_0_2_0_when_n_fits_the_sample(size: int, name: str) -> None:
    data = np.load(DATA / "golden_0.2.0_pca_input.npy")  # 80 rows, recorded with 0.2.0
    fitted = EmbeddingTransformer(
        method="pca", pca_components=6, pca_sample_size=size
    ).fit_transform(data)
    np.testing.assert_array_equal(fitted, np.load(DATA / f"golden_0.2.0_pca_{name}.npy"))
