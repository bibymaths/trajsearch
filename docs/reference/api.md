# Python API

Everything below is importable from the top-level package:

```python
from trajsearch import (
    TrajectorySearch,
    SearchResults,
    BatchSearchResults,
    MemoryEstimate,
    estimate_memory,
    frechet_numpy,
    frechet_numba,
    frechet_jax,
    pointwise_differences,
    time_value_points,
)
```

## Search

::: trajsearch.TrajectorySearch

::: trajsearch.SearchResults

::: trajsearch.BatchSearchResults

## Lower bounds

Used by `search(..., mode="exact")`; see [Exact search](../guide/exact-search.md).

::: trajsearch.bounds

## Fréchet distance

::: trajsearch.frechet_numpy

::: trajsearch.frechet_numba

::: trajsearch.frechet_jax

::: trajsearch.frechet.frechet_numba_pairs

::: trajsearch.frechet.frechet_jax_pairs

## Time courses

See the [time courses guide](../guide/time-courses.md).

::: trajsearch.time_value_points

::: trajsearch.pointwise_differences

## Planning and plotting

::: trajsearch.estimate_memory

::: trajsearch.MemoryEstimate

::: trajsearch.plotting.plot_results

## Benchmarks

::: trajsearch.benchmarks.run_benchmark
