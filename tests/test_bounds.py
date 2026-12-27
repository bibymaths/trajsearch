"""Admissibility and behaviour of bounds 1 to 4 in `trajsearch.bounds`."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from trajsearch import frechet_numba, frechet_numpy
from trajsearch._bound_kernels import nearest_vertex_distances, rounding_margin
from trajsearch.bounds import (
    BoundState,
    cheap_lower_bounds,
    fit_bounds,
    simplification_lower_bounds,
)
from trajsearch.timecourse import time_value_points

pytest.importorskip("numba")

TOLERANCE = 1e-12


def _walks(rng: np.random.Generator, n: int, t: int, d: int) -> np.ndarray:
    return rng.normal(size=(n, t, d)).cumsum(axis=1)


def _znorm(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)


def _loops(rng: np.random.Generator, n: int, t: int) -> np.ndarray:
    angle = np.linspace(0.0, 2 * np.pi, t)
    radius = rng.uniform(0.5, 2.0, size=(n, 1))
    centre = rng.normal(size=(n, 1, 2))
    loops = centre + radius[:, :, None] * np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    loops[:, 1:-1] += 0.05 * rng.normal(size=(n, t - 2, 2))
    loops[:, -1] = loops[:, 0]
    return loops


def _datasets() -> dict[str, list[np.ndarray] | np.ndarray]:
    rng = np.random.default_rng(42)
    lengths = rng.integers(1, 30, size=24)
    times = [np.sort(rng.choice(np.arange(200.0), size=int(m), replace=False)) for m in lengths]
    scales = rng.uniform(0.2, 5.0, size=24)
    return {
        "walk1d": _walks(rng, 24, 20, 1),
        "walk3d": _walks(rng, 24, 20, 3),
        "znorm": _znorm(_walks(rng, 24, 20, 1)),
        "loops": _loops(rng, 24, 20),
        "ragged": [rng.normal(size=(int(m), 2)).cumsum(axis=0) for m in lengths],
        "single": rng.normal(size=(24, 1, 2)),
        "timed": [
            time_value_points(rng.normal(size=len(g)).cumsum(), g, time_scale=30.0) for g in times
        ],
        "scaled": [
            time_value_points(rng.normal(size=20).cumsum(), value_scale=float(s)) for s in scales
        ],
    }


def _queries(data: list[np.ndarray] | np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    curves = list(data)
    picks = rng.choice(len(curves), size=3, replace=False)
    near = [
        curves[int(i)] + noise * rng.normal(size=curves[int(i)].shape)
        for i, noise in zip(picks[:2], (1e-3, 1e-9), strict=True)
    ]
    far = rng.normal(size=curves[int(picks[2])].shape) + curves[int(picks[2])][0]
    return [curves[int(picks[0])].copy(), *near, far, curves[0][:1].copy()]


def _assert_admissible(bound: np.ndarray, exact: np.ndarray) -> None:
    excess = bound - exact - TOLERANCE * np.maximum(1.0, exact)
    assert (excess <= 0).all(), float(excess.max())


def _separate_terms(state: BoundState, q: np.ndarray) -> dict[str, np.ndarray]:
    endpoint = np.maximum(
        np.linalg.norm(state.first - q[0], axis=1), np.linalg.norm(state.last - q[-1], axis=1)
    )
    bbox = np.maximum(np.abs(state.upper - q.max(axis=0)), np.abs(state.lower - q.min(axis=0))).max(
        axis=1
    )
    a = nearest_vertex_distances(q, state.pivots)[None, :]
    b = state.pivot_distances
    pivot = (np.abs(a - b) - rounding_margin(q.shape[1]) * (a + b)).max(axis=1, initial=0.0)
    return {"endpoint": endpoint, "bbox": bbox, "pivot": pivot}


@pytest.mark.parametrize("name", list(_datasets()))
def test_bounds_are_admissible(name: str) -> None:
    data = _datasets()[name]
    rng = np.random.default_rng(7)
    state = fit_bounds(data, n_point_pivots=6, simplify_stride=3, random_state=1)
    rows = np.arange(len(data))
    for q in _queries(data, rng):
        exact = np.atleast_1d(frechet_numpy(q, data))
        compiled = np.atleast_1d(frechet_numba(q, data))
        cheap = cheap_lower_bounds(state, q)
        simple = simplification_lower_bounds(state, q, rows)
        terms = _separate_terms(state, q)
        for bound in (cheap, simple, *terms.values()):
            _assert_admissible(bound, exact)
            _assert_admissible(bound, compiled)
        combined = np.maximum.reduce(list(terms.values()))
        np.testing.assert_allclose(cheap, combined, rtol=1e-12, atol=1e-15)


def test_near_neighbours_are_tight_and_admissible_at_scale() -> None:
    rng = np.random.default_rng(3)
    data = _walks(rng, 400, 48, 1)
    state = fit_bounds(data, n_point_pivots=8, simplify_stride=4)
    rows = np.arange(len(data))
    for i in range(5):
        q = data[i] + 1e-4 * rng.normal(size=data[i].shape)
        exact = frechet_numba(q, data)
        cheap = cheap_lower_bounds(state, q)
        simple = simplification_lower_bounds(state, q, rows)
        _assert_admissible(cheap, exact)
        _assert_admissible(simple, exact)
        # The perturbed row itself: endpoint and bbox are within the noise of exact.
        assert cheap[i] > 0.0
        assert cheap[i] <= exact[i] + TOLERANCE


def test_fit_is_deterministic_and_seeded() -> None:
    data = _walks(np.random.default_rng(5), 60, 16, 2)
    a = fit_bounds(data, random_state=11)
    b = fit_bounds(data, random_state=11)
    c = fit_bounds(data, random_state=12)
    for f in dataclasses.fields(BoundState):
        left, right = getattr(a, f.name), getattr(b, f.name)
        if isinstance(left, list):
            for x, y in zip(left, right, strict=True):
                np.testing.assert_array_equal(x, y)
        else:
            np.testing.assert_array_equal(left, right)
    assert not np.array_equal(a.pivots, c.pivots)
    assert a.pivots.shape == (16, 2)
    assert a.pivot_distances.shape == (60, 16)
    assert a.simplified[0].shape == (3, 2)  # vertices 0, 8 and 15


def test_disabled_bounds() -> None:
    data = _walks(np.random.default_rng(6), 20, 12, 1)
    state = fit_bounds(data, n_point_pivots=0, simplify_stride=1)
    assert state.pivots.shape == (0, 1)
    assert state.pivot_distances.shape == (20, 0)
    assert (state.simplification_error == 0).all()
    np.testing.assert_array_equal(state.simplified[4], data[4])
    q = data[2] + 0.3
    np.testing.assert_array_equal(simplification_lower_bounds(state, q, np.arange(5)), 0.0)
    expected = np.maximum(np.abs(data[:, 0, 0] - q[0, 0]), np.abs(data[:, -1, 0] - q[-1, 0]))
    expected = np.maximum(expected, np.abs(data.max(axis=1)[:, 0] - q.max()))
    expected = np.maximum(expected, np.abs(data.min(axis=1)[:, 0] - q.min()))
    np.testing.assert_allclose(cheap_lower_bounds(state, q), expected, rtol=1e-15)


def test_unsimplified_curves_are_exact_and_flat_storage_rebuilds() -> None:
    # Curves of two vertices keep both, so bound 4 is the exact distance.
    data = _walks(np.random.default_rng(8), 10, 2, 2)
    state = fit_bounds(data, simplify_stride=10)
    assert (state.simplification_error == 0).all()
    q = data[1] + 0.01
    exact = frechet_numba(q, data)
    np.testing.assert_allclose(
        simplification_lower_bounds(state, q, np.arange(10)), exact, rtol=1e-13
    )
    rebuilt = dataclasses.replace(state, simplified_points=None, simplified_offsets=None)
    rows = np.array([3, 1, 3])
    np.testing.assert_array_equal(
        simplification_lower_bounds(rebuilt, q, rows),
        simplification_lower_bounds(state, q, rows),
    )


def test_two_dimensional_array_input_and_errors() -> None:
    data = np.random.default_rng(9).normal(size=(5, 7))
    state = fit_bounds(data, n_point_pivots=2)
    assert state.first.shape == (5, 1)
    assert cheap_lower_bounds(state, data[0]).shape == (5,)
    with pytest.raises(ValueError, match="dimension"):
        cheap_lower_bounds(state, np.zeros((3, 2)))
    with pytest.raises(ValueError, match="cannot be empty"):
        cheap_lower_bounds(state, np.zeros((0, 1)))
    with pytest.raises(ValueError, match="simplify_stride"):
        fit_bounds(data, simplify_stride=0)
    with pytest.raises(ValueError, match="n_point_pivots"):
        fit_bounds(data, n_point_pivots=-1)
    with pytest.raises(ValueError, match="same dimension"):
        fit_bounds([np.zeros((3, 1)), np.zeros((3, 2))])
    with pytest.raises(ValueError, match="cannot be empty"):
        fit_bounds([])
    with pytest.raises(ValueError, match="cannot be empty"):
        fit_bounds([np.zeros((0, 1))])
    with pytest.raises(ValueError, match=r"\(N, T, D\)"):
        fit_bounds(np.zeros((2, 0, 1)))


def test_identical_points_pick_pivots() -> None:
    state = fit_bounds(np.ones((4, 3, 1)), n_point_pivots=3)
    assert state.pivots.shape == (3, 1)
    np.testing.assert_array_equal(cheap_lower_bounds(state, np.ones((2, 1))), 0.0)
