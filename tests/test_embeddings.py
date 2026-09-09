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
