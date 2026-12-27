"""Tests of the private bit-parallel Fréchet decider (research spike)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

pytest.importorskip("numba")

from trajsearch.frechet._decider import (  # noqa: E402
    _close_bits,
    _close_bits_fast,
    _close_bits_sorted_1d,
    _decide_bitparallel,
    _decide_bits,
    _decide_reference,
    _square_threshold,
)
from trajsearch.frechet.numba import _pair  # noqa: E402
from trajsearch.frechet.numpy import frechet_numpy  # noqa: E402

LENGTHS = (1, 2, 63, 64, 65, 127, 128, 129, 200)


def _walk(rng: np.random.Generator, length: int, dims: int) -> np.ndarray:
    return np.ascontiguousarray(np.cumsum(rng.normal(size=(length, dims)), axis=0))


def _decisions(query: np.ndarray, trajectory: np.ndarray, delta: float) -> list[bool]:
    columns = trajectory.shape[0]
    bits = _close_bits(query, trajectory, delta)
    assert np.array_equal(_close_bits_fast(query, trajectory, delta), bits)
    found = [
        bool(_decide_reference(query, trajectory, delta)),
        bool(_decide_bitparallel(query, trajectory, delta)),
        bool(_decide_bits(bits, columns)),
    ]
    if query.shape[1] == 1:
        order = np.argsort(trajectory[:, 0])
        close = _close_bits_sorted_1d(query, trajectory, order, delta)
        assert np.array_equal(close, bits)
        found.append(bool(_decide_bits(close, columns)))
    return found


def _check(query: np.ndarray, trajectory: np.ndarray, rng: np.random.Generator) -> None:
    exact = float(_pair(query, trajectory))
    # The deciders share _pair's arithmetic, so the boundary is exact.
    assert all(_decisions(query, trajectory, exact))
    below = float(np.nextafter(exact, -np.inf))
    if below >= 0.0:
        assert not any(_decisions(query, trajectory, below))
    for delta in exact * rng.uniform(0.0, 2.0, size=3):
        assert set(_decisions(query, trajectory, float(delta))) == {bool(exact <= delta)}


@pytest.mark.parametrize("dims", [1, 3])
def test_all_length_pairs_agree_with_value_dp(dims: int) -> None:
    rng = np.random.default_rng(10 + dims)
    for rows, columns in itertools.product(LENGTHS, LENGTHS):
        _check(_walk(rng, rows, dims), _walk(rng, columns, dims), rng)


@pytest.mark.parametrize("dims", [1, 3])
def test_agrees_with_numpy_reference(dims: int) -> None:
    # frechet_numpy uses np.linalg.norm, which may differ from _pair in the last ulp,
    # so it is compared away from the boundary.
    rng = np.random.default_rng(20 + dims)
    for rows, columns in [(1, 65), (63, 64), (65, 129), (128, 127), (200, 200)]:
        query, trajectory = _walk(rng, rows, dims), _walk(rng, columns, dims)
        reference = float(frechet_numpy(query, trajectory))
        assert reference == pytest.approx(_pair(query, trajectory), rel=1e-12)
        for delta in (0.9 * reference, 0.999 * reference, 1.001 * reference, 1.1 * reference):
            assert set(_decisions(query, trajectory, delta)) == {reference <= delta}


@pytest.mark.parametrize("dims", [1, 3])
def test_identical_curves_and_closed_loops(dims: int) -> None:
    rng = np.random.default_rng(30 + dims)
    for length in LENGTHS:
        curve = _walk(rng, length, dims)
        assert all(_decisions(curve, curve, 0.0))
        loop = np.ascontiguousarray(np.vstack([curve, curve[:1]]))
        _check(loop, loop, rng)
        _check(loop, np.ascontiguousarray(loop[::-1]), rng)
        _check(curve, loop, rng)


def test_all_close_and_none_close() -> None:
    rng = np.random.default_rng(40)
    for rows, columns in [(64, 64), (65, 129), (200, 1), (1, 200)]:
        query, trajectory = _walk(rng, rows, 3), _walk(rng, columns, 3)
        assert all(_decisions(query, trajectory, 1e9))
        assert not any(_decisions(query + 1e6, trajectory, 1.0))


def test_square_threshold_is_the_largest_square_below_delta() -> None:
    rng = np.random.default_rng(50)
    for delta in [0.0, 5e-324, 1.0, 2.0, 1e-300, 1e150, *rng.uniform(0, 100, size=2000)]:
        limit = _square_threshold(float(delta))
        assert limit >= 0.0
        assert np.sqrt(limit) <= delta
        assert np.sqrt(np.nextafter(limit, np.inf)) > delta


def test_negative_and_infinite_thresholds() -> None:
    from trajsearch.frechet._decider import (
        _close_bits_fast,
        _close_bits_sorted_1d,
        _square_threshold,
    )

    q = np.zeros((5, 1))
    assert _square_threshold(np.inf) == np.inf
    assert _square_threshold(-1.0) == -1.0
    assert _square_threshold(-5e-324) == -1.0
    assert _close_bits_fast(q, q, np.inf).any()
    for delta in (-1.0, -5e-324):
        assert not _close_bits_fast(q, q, delta).any()
        assert not _close_bits_sorted_1d(q, q, np.argsort(q[:, 0]), delta).any()
