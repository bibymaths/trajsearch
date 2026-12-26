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


# --- 0.2.1: early-abandoning Numba kernel (internal) ----------------------------------


def test_bounded_kernel_with_infinite_threshold_equals_reference() -> None:
    pytest.importorskip("numba")
    from trajsearch.frechet.numba import _pair_bounded

    rng = np.random.default_rng(21)
    for _ in range(25):
        dimensions = int(rng.integers(1, 4))
        q = rng.normal(size=(int(rng.integers(1, 30)), dimensions))
        x = rng.normal(size=(int(rng.integers(1, 30)), dimensions))
        assert _pair_bounded(q, x, np.inf) == pytest.approx(frechet_numpy(q, x), rel=1e-12)
        assert _pair_bounded(q, x, np.inf) == frechet_numba(q, x)


def test_bounded_kernel_abandons_only_above_the_threshold() -> None:
    pytest.importorskip("numba")
    from trajsearch.frechet.numba import _pair_bounded

    rng = np.random.default_rng(22)
    for _ in range(200):
        q = np.cumsum(rng.normal(size=(20, 1)), axis=0)
        x = np.cumsum(rng.normal(size=(24, 1)), axis=0)
        exact = frechet_numba(q, x)
        threshold = float(rng.uniform(0.0, 2.0 * exact + 1e-9))
        bounded = _pair_bounded(q, x, threshold)
        if exact <= threshold:
            assert bounded == exact  # never abandoned at or below the threshold
        else:
            assert bounded == exact or bounded == np.inf
        assert _pair_bounded(q, x, exact) == exact  # a tie is computed exactly


def test_topk_helper_matches_full_computation_on_the_best_k() -> None:
    pytest.importorskip("numba")
    from trajsearch.frechet.numba import _MIN_SEEDS, _frechet_numba_topk, _seed_size

    rng = np.random.default_rng(23)
    q = np.cumsum(rng.normal(size=(30, 2)), axis=0)
    count = _MIN_SEEDS * _seed_size(3) + 50  # large enough to abandon for small k
    x = np.cumsum(rng.normal(size=(count, 30, 2)), axis=1)
    full = frechet_numba(q, x)
    ids = np.arange(count)
    abandoned = 0
    for k in (1, 3, 50, count - 1, count, count + 10):
        values = _frechet_numba_topk(q, x, k)
        np.testing.assert_array_equal(np.lexsort((ids, values))[:k], np.lexsort((ids, full))[:k])
        finite = np.isfinite(values)
        np.testing.assert_array_equal(values[finite], full[finite])
        abandoned += int((~finite).sum())
    assert abandoned > 0  # the abandoning path really ran
    small = _frechet_numba_topk(q, x[:20], 3)  # below the cutoff: full computation
    np.testing.assert_array_equal(small, full[:20])
    np.testing.assert_array_equal(_frechet_numba_topk(q, x[:1], 1), full[:1])
    ragged = [x[i, : 10 + i % 15] for i in range(60)]
    values = _frechet_numba_topk(q, ragged, 4)
    reference = np.asarray([frechet_numba(q, item) for item in ragged])
    np.testing.assert_array_equal(
        np.lexsort((np.arange(60), values))[:4], np.lexsort((np.arange(60), reference))[:4]
    )
    with pytest.raises(ValueError):
        _frechet_numba_topk(q, x, 0)
    with pytest.raises(ValueError):
        _frechet_numba_topk(q, np.ones((3, 30, 3)), 1)
    with pytest.raises(ValueError):
        _frechet_numba_topk(q, [np.ones((30, 3))], 1)
