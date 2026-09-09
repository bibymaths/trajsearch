import numpy as np
import pytest

from trajsearch import frechet_jax, frechet_numba, frechet_numpy


def test_known_univariate_distance() -> None:
    a = np.array([0.0, 1.0, 2.0])
    b = np.array([0.0, 2.0])
    assert frechet_numpy(a, b) == pytest.approx(1.0)


def test_zero_symmetry_and_multivariate() -> None:
    rng = np.random.default_rng(2)
    a = rng.normal(size=(5, 2))
    b = rng.normal(size=(4, 2))
    assert frechet_numpy(a, a) == pytest.approx(0.0)
    assert frechet_numpy(a, b) == pytest.approx(frechet_numpy(b, a))


def test_vectorized_numpy_and_variable_lengths() -> None:
    q = np.arange(4, dtype=float)
    trajectories = [np.arange(4, dtype=float), np.arange(6, dtype=float) * 2]
    result = frechet_numpy(q, trajectories)
    assert result.shape == (2,)
    assert result[0] == pytest.approx(0.0)


def test_numba_matches_reference() -> None:
    pytest.importorskip("numba")
    rng = np.random.default_rng(3)
    q = rng.normal(size=(6, 2)).astype(np.float32)
    x = rng.normal(size=(4, 6, 2)).astype(np.float32)
    np.testing.assert_allclose(frechet_numba(q, x, parallel=False), frechet_numpy(q, x), rtol=1e-6)


def test_jax_matches_reference() -> None:
    pytest.importorskip("jax")
    rng = np.random.default_rng(4)
    q = rng.normal(size=(5, 2)).astype(np.float32)
    x = rng.normal(size=(3, 5, 2)).astype(np.float32)
    np.testing.assert_allclose(frechet_jax(q, x), frechet_numpy(q, x), rtol=1e-5)


def test_paired_accelerated_batches() -> None:
    rng = np.random.default_rng(12)
    q = rng.normal(size=(3, 4, 1)).astype(np.float32)
    x = rng.normal(size=(3, 4, 1)).astype(np.float32)
    if pytest.importorskip("numba"):
        from trajsearch.frechet.numba import frechet_numba_pairs

        expected = np.asarray([frechet_numpy(q[i], x[i]) for i in range(3)])
        np.testing.assert_allclose(frechet_numba_pairs(q, x), expected, rtol=1e-6)
    if pytest.importorskip("jax"):
        from trajsearch.frechet.jax import frechet_jax_pairs

        np.testing.assert_allclose(frechet_jax_pairs(q, x), expected, rtol=1e-5)


def test_invalid_frechet_inputs() -> None:
    with pytest.raises(ValueError):
        frechet_numpy(np.array([]), np.array([1.0]))
    with pytest.raises(ValueError):
        frechet_numpy(np.array([np.nan]), np.array([1.0]))
    with pytest.raises(ValueError):
        frechet_numba(np.ones((2, 2)), np.ones((2, 3)))
    with pytest.raises(ValueError):
        frechet_numpy(np.ones((2, 2)), np.ones((2, 3)))
