"""Tests of the pivot-table bound (bound 5) in trajsearch.bounds."""

from __future__ import annotations

import numpy as np
import pytest

from trajsearch import frechet_numpy
from trajsearch.bounds import PivotTable
from trajsearch.timecourse import time_value_points


def _walks(rng: np.random.Generator, n: int, t: int, d: int) -> np.ndarray:
    return rng.normal(size=(n, t, d)).cumsum(axis=1)


def _znorm(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)


def _loops(rng: np.random.Generator, n: int, t: int) -> np.ndarray:
    angle = np.linspace(0.0, 2.0 * np.pi, t)
    radius = rng.uniform(0.5, 2.0, size=(n, 1))
    centre = rng.normal(size=(n, 1, 2))
    curve = np.stack([np.cos(angle), np.sin(angle)], axis=-1)[None] * radius[:, :, None]
    curve = curve + centre + 0.05 * rng.normal(size=(n, t, 2))
    curve[:, -1] = curve[:, 0]
    return curve


def _check_admissible(points: np.ndarray | list[np.ndarray], queries: list[np.ndarray]) -> None:
    pivots = PivotTable.fit(points, n_pivots=6, random_state=3)
    for query in queries:
        exact = np.asarray(frechet_numpy(query, points))
        bounds = pivots.lower_bounds(pivots.query_distances(query, points))
        assert bounds.shape == exact.shape
        assert (bounds >= 0.0).all()
        assert (bounds <= exact + 1e-12 * np.maximum(1.0, exact)).all()


@pytest.mark.parametrize("dim", [1, 3])
def test_admissible_random_walks(dim: int) -> None:
    rng = np.random.default_rng(dim)
    x = _walks(rng, 60, 24, dim)
    queries = [x[5] + 0.1 * rng.normal(size=x[5].shape), _walks(rng, 1, 30, dim)[0], x[0]]
    _check_admissible(x, queries)


def test_admissible_znormalised() -> None:
    rng = np.random.default_rng(10)
    x = _znorm(_walks(rng, 60, 24, 1))
    _check_admissible(
        x, [x[2] + 0.05 * rng.normal(size=x[2].shape), _znorm(_walks(rng, 1, 24, 1))[0]]
    )


def test_admissible_closed_loops() -> None:
    rng = np.random.default_rng(11)
    x = _loops(rng, 60, 24)
    _check_admissible(x, [x[9][::-1].copy(), _loops(rng, 1, 24)[0]])


def test_admissible_variable_lengths() -> None:
    rng = np.random.default_rng(12)
    x = [rng.normal(size=(int(rng.integers(3, 30)), 2)).cumsum(axis=0) for _ in range(60)]
    _check_admissible(x, [x[4] + 0.1, rng.normal(size=(17, 2)).cumsum(axis=0)])


def test_admissible_with_time_column() -> None:
    rng = np.random.default_rng(13)
    times = np.sort(rng.uniform(0.0, 100.0, size=(60, 20)), axis=1)
    values = rng.normal(size=(60, 20)).cumsum(axis=1)
    x = [
        time_value_points(v, t, time_scale=25.0, value_scale=2.0)
        for v, t in zip(values, times, strict=True)
    ]
    q_times = np.sort(rng.uniform(0.0, 100.0, size=15))
    query = time_value_points(
        rng.normal(size=15).cumsum(), q_times, time_scale=25.0, value_scale=2.0
    )
    _check_admissible(x, [query, x[1]])


def test_table_matches_reference() -> None:
    rng = np.random.default_rng(14)
    x = _walks(rng, 40, 16, 2)
    pivots = PivotTable.fit(x, n_pivots=5)
    assert pivots.table.dtype == np.float64
    assert pivots.table.shape == (40, 5)
    for j, row in enumerate(pivots.pivot_rows):
        np.testing.assert_allclose(pivots.table[:, j], frechet_numpy(x[row], x), rtol=1e-13)
        assert pivots.table[row, j] == 0.0
    ragged = [x[i, : 8 + i % 8] for i in range(40)]
    pivots = PivotTable.fit(ragged, n_pivots=4)
    for j, row in enumerate(pivots.pivot_rows):
        np.testing.assert_allclose(
            pivots.table[:, j], frechet_numpy(ragged[row], ragged), rtol=1e-13
        )


def test_farthest_first_and_deterministic() -> None:
    rng = np.random.default_rng(15)
    x = _walks(rng, 50, 16, 1)
    first = PivotTable.fit(x, n_pivots=6, random_state=7)
    second = PivotTable.fit(list(x), n_pivots=6, random_state=7)
    np.testing.assert_array_equal(first.pivot_rows, second.pivot_rows)
    np.testing.assert_array_equal(first.table, second.table)
    assert first.pivot_rows[0] == np.random.default_rng(7).integers(50)
    for j in range(1, 6):
        nearest = first.table[:, :j].min(axis=1)
        assert first.pivot_rows[j] == int(np.argmax(nearest))
    other = PivotTable.fit(x, n_pivots=6, random_state=8)
    assert other.pivot_rows[0] == np.random.default_rng(8).integers(50)


def test_duplicates_never_pivots() -> None:
    rng = np.random.default_rng(16)
    distinct = _walks(rng, 4, 10, 2)
    x = np.concatenate([distinct, distinct, distinct[:2]])
    pivots = PivotTable.fit(x, n_pivots=8)
    assert len(pivots.pivot_rows) == 4
    assert pivots.table.shape == (10, 4)
    chosen = x[pivots.pivot_rows]
    for a in range(4):
        for b in range(a + 1, 4):
            assert not np.array_equal(chosen[a], chosen[b])
    same = PivotTable.fit(np.repeat(distinct[:1], 5, axis=0), n_pivots=3)
    assert len(same.pivot_rows) == 1


def test_fewer_rows_than_pivots() -> None:
    rng = np.random.default_rng(17)
    x = _walks(rng, 3, 12, 1)
    pivots = PivotTable.fit(x, n_pivots=16)
    assert sorted(pivots.pivot_rows.tolist()) == [0, 1, 2]
    one = PivotTable.fit(x[:1], n_pivots=4)
    np.testing.assert_array_equal(one.pivot_rows, [0])
    query = x[1] + 0.3
    bound = one.lower_bounds(one.query_distances(query, x[:1]))
    assert bound[0] <= frechet_numpy(query, x[0]) + 1e-12


def test_query_equal_to_pivot_gets_zero() -> None:
    rng = np.random.default_rng(18)
    x = _walks(rng, 30, 14, 3)
    pivots = PivotTable.fit(x, n_pivots=5)
    for row in pivots.pivot_rows:
        distances = pivots.query_distances(x[row], x)
        assert pivots.lower_bounds(distances)[row] == 0.0


def test_empty_pivot_table_and_errors() -> None:
    rng = np.random.default_rng(19)
    x = _walks(rng, 10, 8, 1)
    empty = PivotTable.fit(x, n_pivots=0)
    assert empty.table.shape == (10, 0)
    np.testing.assert_array_equal(empty.lower_bounds(empty.query_distances(x[0], x)), 0.0)
    pivots = PivotTable.fit(x, n_pivots=2)
    with pytest.raises(ValueError, match="n_pivots"):
        PivotTable.fit(x, n_pivots=-1)
    with pytest.raises(ValueError, match="query_distances"):
        pivots.lower_bounds(np.zeros(3))
    with pytest.raises(ValueError, match="query"):
        pivots.query_distances(np.zeros((5, 2)), x)
    with pytest.raises(ValueError, match="query"):
        pivots.query_distances(np.full((5, 1), np.nan), x)
    with pytest.raises(ValueError, match="table"):
        PivotTable(np.zeros(2, dtype=np.int64), np.zeros((4, 3)))
    for bad in (
        np.zeros((0, 4, 1)),
        [],
        np.zeros((3, 4)),
        [np.zeros((0, 1))],
        [np.zeros((0, 1)), np.zeros((3, 1))],
    ):
        with pytest.raises(ValueError):
            PivotTable.fit(bad)
    with pytest.raises(ValueError, match="finite"):
        PivotTable.fit(np.full((3, 4, 1), np.inf))
    with pytest.raises(ValueError, match="finite"):
        PivotTable.fit([np.zeros((3, 1)), np.full((4, 1), np.nan)])
    with pytest.raises(ValueError, match="same D"):
        PivotTable.fit([np.zeros((3, 1)), np.zeros((4, 2))])
