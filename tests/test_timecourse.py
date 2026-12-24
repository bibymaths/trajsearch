"""Time-aware search: times, time_scale, value_scale, among, pointwise, save/load."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from trajsearch import (
    TrajectorySearch,
    frechet_jax,
    frechet_numba,
    frechet_numpy,
    pointwise_differences,
    time_value_points,
)

DATA = Path(__file__).parent / "data"
T = np.arange(0.0, 300.0, 15.0)  # minutes


def pulse(centre: float, times: np.ndarray = T, height: float = 1.0) -> np.ndarray:
    return height * (np.abs(times - centre) <= 15).astype(np.float64)


def pulses() -> np.ndarray:
    return np.stack([pulse(60), pulse(180), pulse(75), np.zeros_like(T)])


# --- 1. the shifted pulse -------------------------------------------------------------


def test_shifted_pulse_without_times_is_a_perfect_match() -> None:
    engine = TrajectorySearch(faiss_index="flat", backend="numpy").fit(pulses())
    result = engine.search(pulse(60), k=4, among=[0, 1])
    assert result.distances.tolist() == [0.0, 0.0]  # value-only: 180 min looks the same
    assert frechet_numpy(pulse(60), pulse(180)) == 0.0


def test_shifted_pulse_with_times_is_told_apart() -> None:
    engine = TrajectorySearch(faiss_index="flat", backend="numpy", time_scale=30.0)
    result = engine.fit(pulses(), times=T).search(pulse(60), k=4, times=T)
    assert result.indices[0] == 0 and result.distances[0] == 0.0
    distance = dict(zip(result.indices.tolist(), result.distances.tolist(), strict=True))
    assert distance[1] == pytest.approx(1.0)  # 120 min shift: capped at the pulse height
    assert distance[2] == pytest.approx(0.5)  # 15 min shift costs 15 / time_scale
    assert distance[2] < distance[1]
    assert result.method == "frechet" and result.retrieval == "faiss" and result.excluded == 0


def test_time_scale_sets_the_exchange_rate() -> None:
    coarse = TrajectorySearch(faiss_index="flat", backend="numpy", time_scale=60.0)
    result = coarse.fit(pulses(), times=T).search(pulse(60), k=4, times=T, among=[2])
    assert result.distances[0] == pytest.approx(0.25)  # 15 min / 60 min per unit


def test_distance_is_frechet_on_scaled_time_value_points() -> None:
    rng = np.random.default_rng(1)
    data = rng.normal(size=(12, len(T), 2))
    engine = TrajectorySearch(faiss_index="flat", backend="numpy", time_scale=45.0)
    engine.fit(data, times=T, value_scale=0.5)
    result = engine.search(data[3], k=12, times=T, among=np.arange(12))
    q = time_value_points(data[3], T, time_scale=45.0, value_scale=0.5)
    expected = [
        frechet_numpy(q, time_value_points(data[i], T, time_scale=45.0, value_scale=0.5))
        for i in result.indices
    ]
    np.testing.assert_allclose(result.distances, expected)


# --- 2. times are validated, errors name the trajectory ------------------------------


def test_time_scale_required_with_one_sentence() -> None:
    with pytest.raises(ValueError, match="time_scale is required") as info:
        TrajectorySearch(faiss_index="flat").fit(pulses(), times=T)
    message = str(info.value)
    assert "how much time counts as much as one unit of value" in message
    assert message.count(". ") == 0  # one sentence


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        (np.r_[T[:5], T[4], T[6:]], "strictly increasing"),
        (np.r_[T[:3], np.nan, T[4:]], "NaN or infinite"),
        (np.r_[T[:3], np.inf, T[4:]], "NaN or infinite"),
        (T[:-1], "has 20 points but 19 times"),
    ],
)
def test_invalid_per_trajectory_times_name_the_trajectory(bad: np.ndarray, match: str) -> None:
    times = [T, T, bad, T]
    labels = ["EGFR", "AKT1", "MAPK1", "ctrl"]
    engine = TrajectorySearch(faiss_index="flat", time_scale=30.0)
    with pytest.raises(ValueError, match=match) as info:
        engine.fit(pulses(), labels, times)
    assert "trajectory 2 (label 'MAPK1')" in str(info.value)
    assert not engine.fitted


def test_invalid_shared_grid_and_counts() -> None:
    engine = TrajectorySearch(faiss_index="flat", time_scale=30.0)
    with pytest.raises(ValueError, match="shared time grid.*strictly increasing"):
        engine.fit(pulses(), times=T[::-1])
    with pytest.raises(ValueError, match="trajectory 0 .* has 20"):
        engine.fit(pulses(), times=T[:5])
    with pytest.raises(ValueError, match="3 grids for 4 trajectories"):
        engine.fit(pulses(), times=[T, T, T])
    with pytest.raises(ValueError, match="numeric"):
        engine.fit(pulses(), times=[T, T, T, ["a"] * len(T)])
    with pytest.raises(ValueError, match="no times"):
        engine.fit(pulses())
    with pytest.raises(ValueError, match="time_scale must be"):
        TrajectorySearch(time_scale=0.0)
    with pytest.raises(ValueError, match="method"):
        TrajectorySearch(method="dtw")


def test_query_times_are_required_and_checked() -> None:
    timed = TrajectorySearch(faiss_index="flat", time_scale=30.0).fit(pulses(), times=T)
    with pytest.raises(ValueError, match="pass the query's times"):
        timed.search(pulse(60))
    with pytest.raises(ValueError, match="the query.*strictly increasing"):
        timed.search(pulse(60), times=T[::-1])
    plain = TrajectorySearch(faiss_index="flat").fit(pulses())
    with pytest.raises(ValueError, match="without times"):
        plain.search(pulse(60), times=T)


# --- 3. candidate retrieval respects time --------------------------------------------


def smooth(centre: float, times: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * ((times - centre) / 30.0) ** 2)


def different_grids() -> tuple[list[np.ndarray], list[np.ndarray]]:
    dense = np.arange(0.0, 241.0, 5.0)
    sparse = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0])
    late = np.arange(0.0, 300.0, 15.0)
    grids = [dense, sparse, late, dense, sparse]
    centres = [60, 60, 60, 180, 180]
    values = [smooth(c, g) for c, g in zip(centres, grids, strict=True)]
    return values, grids


def test_different_grids_are_interpolated_in_real_time() -> None:
    values, grids = different_grids()
    engine = TrajectorySearch(faiss_index="flat", backend="numpy", time_scale=30.0)
    engine.fit(values, times=grids)
    grid = engine.retrieval_grid
    assert grid is not None and grid[0] == 0.0 and grid[-1] == 240.0  # range all share
    assert len(grid) == max(len(g) for g in grids)
    assert engine.n_excluded == 0
    query_times = np.arange(0.0, 250.0, 7.5)
    result = engine.search(smooth(180, query_times), k=2, times=query_times, candidate_k=2)
    assert set(result.indices.tolist()) == {3, 4}  # FAISS found the late pulses


def test_resampling_by_position_would_have_failed() -> None:
    # Same pulse at 60 min, one row sampled densely, one sparsely and one over a longer
    # range: by position they differ, in real time they agree.
    values, grids = different_grids()
    engine = TrajectorySearch(faiss_index="flat", backend="numpy", time_scale=30.0)
    engine.fit(values, times=grids)
    query_times = np.arange(0.0, 250.0, 7.5)
    result = engine.search(smooth(60, query_times), k=3, times=query_times, candidate_k=3)
    assert set(result.indices.tolist()) == {0, 1, 2}


def test_explicit_grid_and_missing_range_are_left_out_and_counted() -> None:
    values, grids = different_grids()
    short = np.arange(0.0, 91.0, 15.0)
    values.append(smooth(60, short))
    grids.append(short)
    engine = TrajectorySearch(
        faiss_index="flat",
        backend="numpy",
        time_scale=30.0,
        embedding_times=np.linspace(0, 240, 33),
    ).fit(values, times=grids)
    assert engine.n_excluded == 1 and engine.excluded_rows.tolist() == [5]
    full = np.arange(0.0, 241.0, 10.0)
    result = engine.search(smooth(60, full), k=10, times=full, candidate_k=100)
    assert 5 not in result.indices and result.excluded == 1 and len(result.indices) == 5
    reached = engine.search(smooth(60, short), k=1, times=short, among=[5])
    assert reached.indices.tolist() == [5] and reached.excluded == 0
    with pytest.raises(ValueError, match="do not cover the retrieval grid"):
        engine.search(smooth(60, short), k=1, times=short)


def test_no_shared_range_and_nothing_covering() -> None:
    early, late = np.arange(0.0, 60.0, 10.0), np.arange(100.0, 160.0, 10.0)
    engine = TrajectorySearch(faiss_index="flat", time_scale=30.0)
    with pytest.raises(ValueError, match="share no time range") as info:
        engine.fit([np.ones(6), np.ones(6)], times=[early, late], labels=["a", "b"])
    assert "trajectory 1 (label 'b') starts latest, at 100" in str(info.value)
    assert "trajectory 0 (label 'a') ends earliest, at 50" in str(info.value)
    grid = np.linspace(0.0, 500.0, 10)
    with pytest.raises(ValueError, match="no trajectory covers"):
        TrajectorySearch(faiss_index="flat", time_scale=30.0, embedding_times=grid).fit(
            [np.ones(6), np.ones(6)], times=[early, late]
        )
    with pytest.raises(ValueError, match="no trajectory covers"):
        TrajectorySearch(faiss_index="flat", time_scale=30.0, embedding_times=grid).fit(
            pulses(), times=T
        )
    with pytest.raises(ValueError, match="disagree"):
        TrajectorySearch(embedding_length=5, embedding_times=grid)
    with pytest.raises(ValueError, match="at least two"):
        TrajectorySearch(embedding_times=[1.0])
    with pytest.raises(ValueError, match="embedding_times was given"):
        TrajectorySearch(faiss_index="flat", embedding_times=grid).fit(pulses())


def test_one_short_trajectory_shrinking_the_grid_is_reported() -> None:
    long = np.arange(0.0, 241.0, 15.0)
    short = np.arange(0.0, 61.0, 15.0)
    values = [smooth(60, long), smooth(180, long), smooth(60, short)]
    engine = TrajectorySearch(faiss_index="flat", backend="numpy", time_scale=30.0)
    with pytest.warns(UserWarning, match=r"uses only 0 to 60.*trajectory 2 \(label '2'\) ends"):
        engine.fit(values, times=[long, long, short])
    assert engine.retrieval_grid is not None and engine.retrieval_grid[-1] == 60.0
    chosen = TrajectorySearch(
        faiss_index="flat", backend="numpy", time_scale=30.0, embedding_times=long
    ).fit(values, times=[long, long, short])
    assert chosen.n_excluded == 1 and chosen.excluded_rows.tolist() == [2]


def test_embedding_length_with_times_and_shared_grid() -> None:
    engine = TrajectorySearch(
        faiss_index="flat", backend="numpy", time_scale=30.0, embedding_length=8
    )
    engine.fit(pulses(), times=T)
    assert engine.retrieval_grid is not None and len(engine.retrieval_grid) == 8
    assert engine.search(pulse(180), k=1, times=T).indices.tolist() == [1]


# --- 4. noise units ------------------------------------------------------------------


def test_value_scale_puts_distances_in_noise_units() -> None:
    rng = np.random.default_rng(5)
    data = rng.normal(size=(20, 16)).astype(np.float32)
    plain = TrajectorySearch(faiss_index="flat", backend="numpy").fit(data)
    scaled = TrajectorySearch(faiss_index="flat", backend="numpy").fit(data, value_scale=0.25)
    rows = np.arange(20)
    a = plain.search(data[0], k=20, among=rows)
    b = scaled.search(data[0], k=20, among=rows)
    np.testing.assert_array_equal(a.indices, b.indices)
    np.testing.assert_allclose(b.distances, a.distances / 0.25, rtol=1e-6)
    faiss = scaled.search(data[0], k=1)  # retrieval uses the same units
    assert faiss.indices.tolist() == [0]


def test_value_scale_per_trajectory() -> None:
    noise = np.array([1.0, 1.0, 0.1, 1.0])
    engine = TrajectorySearch(faiss_index="flat", backend="numpy", time_scale=30.0)
    engine.fit(pulses(), times=T, value_scale=noise)
    with pytest.raises(ValueError, match="one value_scale per trajectory"):
        engine.search(pulse(60), times=T)
    result = engine.search(pulse(60), k=4, times=T, value_scale=1.0, among=[0, 2])
    q = time_value_points(pulse(60), T, time_scale=30.0)
    x = time_value_points(pulse(75), T, time_scale=30.0, value_scale=0.1)
    assert dict(zip(result.indices, result.distances, strict=True))[2] == pytest.approx(
        frechet_numpy(q, x)
    )
    with pytest.raises(ValueError, match="trajectory 1 .*finite positive"):
        TrajectorySearch(faiss_index="flat").fit(pulses(), value_scale=[1.0, -1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="one per trajectory"):
        TrajectorySearch(faiss_index="flat").fit(pulses(), value_scale=[1.0, 1.0])
    with pytest.raises(ValueError, match="finite positive number"):
        TrajectorySearch(faiss_index="flat").fit(pulses(), value_scale=np.nan)
    with pytest.raises(ValueError, match="one number"):
        engine.search(pulse(60), times=T, value_scale=[1.0, 2.0])
    plain = TrajectorySearch(faiss_index="flat").fit(pulses())
    with pytest.raises(ValueError, match="fit had none"):
        plain.search(pulse(60), value_scale=2.0)


def test_value_scale_variable_lengths() -> None:
    values = [np.arange(5.0), np.arange(7.0) * 2, np.arange(6.0)]
    engine = TrajectorySearch(faiss_index="flat", backend="numpy").fit(values, value_scale=2.0)
    result = engine.search(values[0], k=3)
    np.testing.assert_allclose(
        sorted(result.distances), sorted(np.asarray(frechet_numpy(values[0], values)) / 2.0)
    )


# --- 5. among ------------------------------------------------------------------------


def test_among_searches_only_those_rows_exactly() -> None:
    rng = np.random.default_rng(9)
    data = np.cumsum(rng.normal(size=(200, 24)), axis=1).astype(np.float32)
    labels = np.asarray([f"{'EGFR' if i % 4 == 0 else 'other'}_{i}" for i in range(200)])
    engine = TrajectorySearch(faiss_index="hnsw", backend="numpy", candidate_k=3)
    engine.fit(data, labels)
    chosen = np.flatnonzero(np.char.startswith(labels, "EGFR"))
    result = engine.search(data[1], k=5, among=chosen, candidate_k=1)
    assert set(result.indices.tolist()) <= set(chosen.tolist())
    assert result.retrieval == "among" and np.isnan(result.candidate_distances).all()
    np.testing.assert_array_equal(result.candidate_indices, chosen)
    brute = np.asarray(frechet_numpy(data[1], data[chosen]))
    np.testing.assert_array_equal(result.indices, chosen[np.lexsort((chosen, brute))[:5]])
    mask = np.zeros(200, dtype=bool)
    mask[chosen] = True
    np.testing.assert_array_equal(engine.search(data[1], k=5, among=mask).indices, result.indices)
    assert result.to_dict()["faiss_distances"] == [None] * len(chosen)


def test_among_errors() -> None:
    engine = TrajectorySearch(faiss_index="flat").fit(pulses())
    with pytest.raises(ValueError, match="no rows"):
        engine.search(pulse(60), among=[])
    with pytest.raises(ValueError, match="no rows"):
        engine.search(pulse(60), among=np.zeros(4, dtype=bool))
    with pytest.raises(ValueError, match="row 7"):
        engine.search(pulse(60), among=[0, 7])
    with pytest.raises(ValueError, match="row -1"):
        engine.search(pulse(60), among=[-1])
    with pytest.raises(ValueError, match="integers"):
        engine.search(pulse(60), among=[0.5])
    with pytest.raises(ValueError, match="one value per trajectory"):
        engine.search(pulse(60), among=np.ones(3, dtype=bool))
    assert engine.search(pulse(60), among=2, k=1).indices.tolist() == [2]


# --- 6. pointwise --------------------------------------------------------------------


def test_pointwise_reports_rms_and_largest_difference() -> None:
    engine = TrajectorySearch(faiss_index="flat", method="pointwise").fit(pulses(), times=T)
    result = engine.search(pulse(60), k=4, times=T)
    assert result.method == "pointwise" and result.backend == "numpy"
    by_row = {
        int(i): (r, m)
        for i, r, m in zip(result.indices, result.distances, result.max_differences, strict=True)
    }
    assert by_row[0] == (0.0, 0.0)
    assert by_row[2][0] == pytest.approx(np.sqrt(2 / len(T)))  # 15 min shift: 2 points off
    assert by_row[2][1] == pytest.approx(1.0)  # ... by the full height
    frame = result.to_dataframe()
    assert list(frame.columns) == ["rank", "index", "label", "rms_difference", "max_difference"]
    assert frame.attrs["method"] == "pointwise"
    as_dict = result.to_dict()
    assert as_dict["method"] == "pointwise" and "frechet_distances" not in as_dict
    assert as_dict["max_differences"] == pytest.approx(result.max_differences.tolist())


def test_frechet_tolerates_small_shifts_pointwise_does_not() -> None:
    shifted = pulse(75)
    frechet = TrajectorySearch(faiss_index="flat", backend="numpy", time_scale=60.0)
    f = frechet.fit(pulses(), times=T).search(shifted, k=1, times=T, among=[0])
    pointwise = TrajectorySearch(faiss_index="flat", method="pointwise").fit(pulses(), times=T)
    p = pointwise.search(shifted, k=1, times=T, among=[0])
    assert f.distances[0] == pytest.approx(0.25)
    assert p.max_differences[0] == pytest.approx(1.0)


def test_pointwise_needs_one_grid() -> None:
    values, grids = different_grids()
    with pytest.raises(ValueError, match="same time grid; trajectory 1 .* has 11 points"):
        TrajectorySearch(method="pointwise").fit(values, times=grids)
    other = T.copy()
    other[3] += 1.0
    with pytest.raises(ValueError, match="trajectory 2 .* different times"):
        TrajectorySearch(method="pointwise").fit(pulses(), times=[T, T, other, T])
    engine = TrajectorySearch(faiss_index="flat", method="pointwise").fit(pulses(), times=T)
    with pytest.raises(ValueError, match="query on the database's time grid"):
        engine.search(pulse(60), times=other)
    with pytest.raises(ValueError, match="query on the database's time grid"):
        engine.search(pulse(60)[:-1], times=T[:-1])
    untimed = TrajectorySearch(faiss_index="flat", method="pointwise").fit(pulses())
    assert untimed.search(pulse(60), k=1).indices.tolist() == [0]
    with pytest.raises(ValueError, match="same time grid"):
        TrajectorySearch(method="pointwise").fit([np.ones(3), np.ones(4)])


def test_pointwise_function() -> None:
    rms, largest = pointwise_differences(np.zeros((3, 2)), np.ones((2, 3, 2)))
    np.testing.assert_allclose(rms, np.sqrt(2.0))
    np.testing.assert_allclose(largest, np.sqrt(2.0))
    rms, _ = pointwise_differences(np.zeros(3), [np.ones(3), np.zeros(3)])
    np.testing.assert_allclose(rms, [1.0, 0.0])
    with pytest.raises(ValueError, match="trajectory 1 has shape"):
        pointwise_differences(np.zeros(3), [np.ones(3), np.ones(4)])
    with pytest.raises(ValueError, match="trajectories have shape"):
        pointwise_differences(np.zeros(3), np.ones((2, 4)))
    with pytest.raises(ValueError, match="cannot be empty"):
        pointwise_differences(np.zeros(0), np.ones(3))


# --- 7. save and load ----------------------------------------------------------------


def roundtrip(engine: TrajectorySearch, tmp_path: Path) -> TrajectorySearch:
    return TrajectorySearch.load(engine.save(tmp_path / "index"))


def assert_same(a, b) -> None:
    np.testing.assert_array_equal(a.indices, b.indices)
    np.testing.assert_allclose(a.distances, b.distances)
    assert (a.method, a.retrieval, a.excluded) == (b.method, b.retrieval, b.excluded)


def test_save_load_keeps_shared_times_scales_and_method(tmp_path: Path) -> None:
    engine = TrajectorySearch(faiss_index="flat", backend="numpy", time_scale=30.0)
    engine.fit(pulses(), times=T, value_scale=0.5)
    loaded = roundtrip(engine, tmp_path)
    assert loaded.time_scale == 30.0 and loaded.value_scale == 0.5
    assert loaded.method == "frechet"
    np.testing.assert_array_equal(loaded.times, T)
    assert_same(engine.search(pulse(75), k=3, times=T), loaded.search(pulse(75), k=3, times=T))
    metadata = json.loads((tmp_path / "index" / "metadata.json").read_text())
    assert metadata["time_scale"] == 30.0 and metadata["times_storage"] == "shared_npy"


def test_save_load_keeps_per_trajectory_grids_and_exclusions(tmp_path: Path) -> None:
    values, grids = different_grids()
    values += [smooth(60, g) for g in [np.arange(0.0, 91.0, 15.0)] * 11]
    grids += [np.arange(0.0, 91.0, 15.0)] * 11  # 16 rows: tests numeric key order too
    noise = np.linspace(0.5, 2.0, 16)
    engine = TrajectorySearch(
        faiss_index="flat", backend="numpy", time_scale=30.0, embedding_times=np.linspace(0, 240, 9)
    ).fit(values, [f"r{i}" for i in range(16)], grids, value_scale=noise)
    loaded = roundtrip(engine, tmp_path)
    assert loaded.n_excluded == engine.n_excluded == 11
    np.testing.assert_array_equal(loaded.embedding_times, engine.embedding_times)
    np.testing.assert_array_equal(loaded.value_scale, noise)
    for a, b in zip(loaded.times, grids, strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(loaded.trajectories, values, strict=True):
        np.testing.assert_array_equal(np.ravel(a), b)
    q_times = np.arange(0.0, 241.0, 20.0)
    for kwargs in ({}, {"among": np.arange(16)}):
        assert_same(
            engine.search(smooth(180, q_times), k=4, times=q_times, value_scale=1.0, **kwargs),
            loaded.search(smooth(180, q_times), k=4, times=q_times, value_scale=1.0, **kwargs),
        )


def test_save_load_pointwise(tmp_path: Path) -> None:
    engine = TrajectorySearch(faiss_index="flat", method="pointwise").fit(pulses(), times=T)
    loaded = roundtrip(engine, tmp_path)
    assert loaded.method == "pointwise"
    a, b = engine.search(pulse(75), k=2, times=T), loaded.search(pulse(75), k=2, times=T)
    assert_same(a, b)
    np.testing.assert_allclose(a.max_differences, b.max_differences)


# --- 8. backends agree ---------------------------------------------------------------


@pytest.mark.filterwarnings("ignore:candidate retrieval uses only")
@pytest.mark.parametrize("grids", ["shared", "per_trajectory"])
def test_numpy_numba_jax_agree_with_times(grids: str) -> None:
    pytest.importorskip("numba")
    pytest.importorskip("jax")
    rng = np.random.default_rng(3)
    data = np.cumsum(rng.normal(size=(30, 18, 2)), axis=1)
    times = (
        np.linspace(0.0, 120.0, 18)
        if grids == "shared"
        else [np.sort(rng.uniform(0.0, 120.0, 18)) for _ in range(30)]
    )
    q_times = np.linspace(0.0, 120.0, 18)
    results = {}
    for backend in ("numpy", "numba", "jax"):
        engine = TrajectorySearch(
            faiss_index="flat", backend=backend, time_scale=20.0, candidate_k=30
        ).fit(data, times=times, value_scale=0.7)
        results[backend] = engine.search(data[4], k=30, times=q_times)
    for backend in ("numba", "jax"):
        np.testing.assert_allclose(
            np.sort(results[backend].distances), np.sort(results["numpy"].distances), rtol=1e-5
        )
        assert results[backend].indices[0] == results["numpy"].indices[0]


def test_kernels_agree_on_time_value_points() -> None:
    pytest.importorskip("numba")
    pytest.importorskip("jax")
    rng = np.random.default_rng(8)
    q = time_value_points(rng.normal(size=(9, 1)), np.arange(9.0) * 10, time_scale=15.0)
    x = np.stack(
        [time_value_points(rng.normal(size=(9, 1)), np.arange(9.0) * 10, time_scale=15.0)] * 3
    )
    expected = frechet_numpy(q, x)
    np.testing.assert_allclose(frechet_numba(q, x), expected, rtol=1e-12)
    np.testing.assert_allclose(frechet_jax(q, x), expected, rtol=1e-5)


# --- 9. batch, evaluation, plotting ---------------------------------------------------


def test_batch_and_evaluation_with_times(tmp_path: Path) -> None:
    engine = TrajectorySearch(faiss_index="flat", backend="numpy", time_scale=30.0, candidate_k=4)
    engine.fit(pulses(), times=T)
    batch = engine.search_batch(np.stack([pulse(60), pulse(180)]), k=1, times=T)
    assert [r.indices[0] for r in batch] == [0, 1]
    per_query = engine.search_batch(np.stack([pulse(60), pulse(180)]), k=1, times=[T, T])
    assert [r.indices[0] for r in per_query] == [0, 1]
    with pytest.raises(ValueError, match="one per query"):
        engine.search_batch(np.stack([pulse(60), pulse(180)]), times=[T, T, T])
    report = engine.evaluate_retrieval(np.stack([pulse(60)]), k=1, candidate_sizes=(4,), times=T)
    assert report["recall_at_k"]["4"] == 1.0
    result = engine.search(pulse(75), k=2, times=T)
    fig, _ = engine.plot_top(pulse(75), result, times=T, save=str(tmp_path / "timed.png"))
    assert fig is not None and (tmp_path / "timed.png").exists()
    values, grids = different_grids()
    varied = TrajectorySearch(faiss_index="flat", backend="numpy", time_scale=30.0).fit(
        values, times=grids
    )
    hit = varied.search(values[1], k=2, times=grids[1])
    fig, _ = varied.plot_top(values[1], hit, times=grids[1])
    assert fig is not None
    pointwise = TrajectorySearch(faiss_index="flat", method="pointwise").fit(pulses())
    fig, ax = pointwise.plot_top(pulse(60), pointwise.search(pulse(60), k=2))
    assert "RMS" in ax.get_title() and "RMS=" in ax.get_legend().get_texts()[1].get_text()


def test_batch_value_scale_per_query() -> None:
    engine = TrajectorySearch(faiss_index="flat", backend="numpy").fit(
        pulses(), value_scale=[1.0, 1.0, 1.0, 1.0]
    )
    batch = engine.search_batch(np.stack([pulse(60), pulse(60)]), k=1, value_scale=[1.0, 2.0])
    assert batch[0].distances[0] == 0.0
    assert batch[1].distances[0] == pytest.approx(0.5)  # the second query is in units of 2


# --- 10. 0.1.0 compatibility ---------------------------------------------------------


def golden_inputs() -> tuple[np.ndarray, list[np.ndarray]]:
    equal = np.load(DATA / "golden_equal.npy")
    with np.load(DATA / "golden_variable.npz") as archive:
        variable = [archive[f"arr_{i}"] for i in range(len(archive.files))]
    return equal, variable


def test_default_calls_give_the_0_1_0_results() -> None:
    pytest.importorskip("numba")
    pytest.importorskip("jax")
    equal, variable = golden_inputs()
    cases = json.loads((DATA / "golden_0.1.0.json").read_text(encoding="utf-8"))
    for name, case in cases.items():
        data = equal if case["data"] == "equal" else variable
        engine = TrajectorySearch(**case["config"]).fit(data)
        k = len(case["results"][0]["indices"])
        for row, expected in zip(case["queries"], case["results"], strict=True):
            got = engine.search(data[row] + 0.01, k=k).to_dict()
            assert got["indices"] == expected["indices"], name
            assert got["labels"] == expected["labels"], name
            assert got["candidate_indices"] == expected["candidate_indices"], name
            assert got["backend"] == expected["backend"], name
            np.testing.assert_allclose(
                got["frechet_distances"], expected["frechet_distances"], rtol=1e-6, err_msg=name
            )
            np.testing.assert_allclose(
                got["faiss_distances"], expected["faiss_distances"], rtol=1e-5, err_msg=name
            )
            assert got["method"] == "frechet" and got["retrieval"] == "faiss"


def test_indexes_saved_by_0_1_0_still_load() -> None:
    equal, variable = golden_inputs()
    loaded = TrajectorySearch.load(DATA / "index-0.1.0-equal")
    assert loaded.method == "frechet" and loaded.times is None and loaded.value_scale is None
    result = loaded.search(equal[7], k=1)
    assert result.labels.tolist() == ["s7"] and result.distances[0] == 0.0
    loaded = TrajectorySearch.load(DATA / "index-0.1.0-variable")
    assert len(loaded.trajectories) == 14
    for row in (0, 2, 10, 13):  # 0.1.0 misread rows 2 to 13 of this index
        np.testing.assert_array_equal(loaded.trajectories[row], variable[row])
        assert loaded.search(variable[row], k=1).labels.tolist() == [f"v{row}"]
