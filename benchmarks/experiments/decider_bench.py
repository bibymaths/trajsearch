#!/usr/bin/env python3
"""Per-pair time of the bit-parallel Fréchet decider against the value DP kernels.

Research spike for the private module ``trajsearch.frechet._decider``. For T = T' in
(128, 512) and D in (1, 3): a database of random walks (steps N(0, 0.2)) and one
random-walk query; delta is set to the 1st, 10th and 50th percentile of the exact
distances from the query to the database. Each method runs over the whole database
inside one compiled loop (no Python call overhead per pair); compilation is done
before timing; the median of the repeats is divided by the database size.

Methods:

* ``pair``: `_pair`, the full value DP (independent of delta).
* ``bounded``: `_pair_bounded(query, trajectory, delta)`, early-abandoning value DP.
* ``fused``: `_decide_bitparallel`, the bit DP fused with a lazy distance pass.
* ``bits``: `_close_bits` (full distance pass into bits) + `_decide_bits` (bit DP),
  also reported separately as ``build`` and ``dp``.
* ``fast``: `_close_bits_fast` (the same bits from a vectorisable pass comparing
  squared distances with an exactly equivalent threshold) + `_decide_bits`.
* ``sorted`` (1-D only): `_close_bits_sorted_1d` (binary searches over the sorted
  values of the trajectory) + `_decide_bits`; the argsort of each trajectory, which an
  index could store, is reported separately as ``argsort``.

Usage::

    NUMBA_NUM_THREADS=8 python benchmarks/experiments/decider_bench.py [out.json]
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable

import numpy as np
from numba import get_num_threads, njit

from trajsearch.frechet._decider import (
    _close_bits,
    _close_bits_fast,
    _close_bits_sorted_1d,
    _decide_bitparallel,
    _decide_bits,
)
from trajsearch.frechet.numba import _batch, _pair, _pair_bounded

REPEATS = 5
SIZES = {128: 2000, 512: 400}
PERCENTILES = (1, 10, 50)


@njit
def _run_pair(query, data):
    total = 0.0
    for n in range(data.shape[0]):
        total += _pair(query, data[n])
    return total


@njit
def _run_bounded(query, data, delta):
    count = 0
    for n in range(data.shape[0]):
        if _pair_bounded(query, data[n], delta) <= delta:
            count += 1
    return count


@njit
def _run_fused(query, data, delta):
    count = 0
    for n in range(data.shape[0]):
        if _decide_bitparallel(query, data[n], delta):
            count += 1
    return count


@njit
def _run_build(query, data, delta, out):
    for n in range(data.shape[0]):
        out[n] = _close_bits(query, data[n], delta)
    return out.shape[0]


@njit
def _run_fast_build(query, data, delta, out):
    for n in range(data.shape[0]):
        out[n] = _close_bits_fast(query, data[n], delta)
    return out.shape[0]


@njit
def _run_dp(close, columns):
    count = 0
    for n in range(close.shape[0]):
        if _decide_bits(close[n], columns):
            count += 1
    return count


@njit
def _run_argsort(data, orders):
    for n in range(data.shape[0]):
        orders[n] = np.argsort(data[n, :, 0])
    return orders.shape[0]


@njit
def _run_sorted_build(query, data, orders, delta, out):
    for n in range(data.shape[0]):
        out[n] = _close_bits_sorted_1d(query, data[n], orders[n], delta)
    return out.shape[0]


def _median_time(function: Callable[..., object], *args: object) -> tuple[float, object]:
    result = function(*args)  # compile or warm up
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        result = function(*args)
        times.append(time.perf_counter() - start)
    return float(np.median(times)), result


def main() -> None:
    rows = []
    for length, size in SIZES.items():
        for dims in (1, 3):
            rng = np.random.default_rng(1000 * length + dims)
            walks = np.cumsum(rng.normal(0, 0.2, size=(size + 1, length, dims)), axis=1)
            query = np.ascontiguousarray(walks[0])
            data = np.ascontiguousarray(walks[1:])
            distances = _batch(query, data)
            words = (length + 63) >> 6
            pair_s, _ = _median_time(_run_pair, query, data)
            orders = np.empty((size, length), dtype=np.int64)
            argsort_s = None
            if dims == 1:
                argsort_s, _ = _median_time(_run_argsort, data, orders)
            for percentile in PERCENTILES:
                delta = float(np.percentile(distances, percentile, method="lower"))
                expected = int(np.sum(distances <= delta))
                close = np.empty((size, length, words), dtype=np.uint64)
                bounded_s, bounded_n = _median_time(_run_bounded, query, data, delta)
                fused_s, fused_n = _median_time(_run_fused, query, data, delta)
                build_s, _ = _median_time(_run_build, query, data, delta, close)
                dp_s, dp_n = _median_time(_run_dp, close, length)
                fast_close = np.empty_like(close)
                fast_s, _ = _median_time(_run_fast_build, query, data, delta, fast_close)
                assert np.array_equal(fast_close, close)
                assert bounded_n == fused_n == dp_n == expected, (bounded_n, fused_n, dp_n)
                row = {
                    "T": length,
                    "D": dims,
                    "N": size,
                    "percentile": percentile,
                    "delta": delta,
                    "true": expected,
                    "pair_us": 1e6 * pair_s / size,
                    "bounded_us": 1e6 * bounded_s / size,
                    "fused_us": 1e6 * fused_s / size,
                    "build_us": 1e6 * build_s / size,
                    "dp_us": 1e6 * dp_s / size,
                    "fast_build_us": 1e6 * fast_s / size,
                }
                if dims == 1:
                    sorted_close = np.empty_like(close)
                    sorted_s, _ = _median_time(
                        _run_sorted_build, query, data, orders, delta, sorted_close
                    )
                    assert np.array_equal(sorted_close, close)
                    row["sorted_build_us"] = 1e6 * sorted_s / size
                    row["argsort_us"] = 1e6 * float(argsort_s or 0.0) / size
                rows.append(row)
                print(_format(row), flush=True)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as handle:
            json.dump({"threads": get_num_threads(), "repeats": REPEATS, "rows": rows}, handle)


def _format(row: dict[str, float]) -> str:
    text = (
        f"T={row['T']:>3} D={row['D']} p{row['percentile']:<2} true={row['true']:>4} | "
        f"pair {row['pair_us']:8.1f} | bounded {row['bounded_us']:8.1f} | "
        f"fused {row['fused_us']:8.1f} | bits {row['build_us'] + row['dp_us']:8.1f} "
        f"(build {row['build_us']:8.1f} + dp {row['dp_us']:6.2f}) | "
        f"fast {row['fast_build_us'] + row['dp_us']:7.1f}"
    )
    if "sorted_build_us" in row:
        text += (
            f" | sorted {row['sorted_build_us'] + row['dp_us']:7.1f} "
            f"(build {row['sorted_build_us']:7.1f}, argsort {row['argsort_us']:6.1f})"
        )
    return text + " us/pair"


if __name__ == "__main__":
    main()
