# Exact search

`search(query, k=k)` reranks the `candidate_k` rows FAISS returns. FAISS ranks by
Euclidean distance between embeddings, and for curves of equal length that is at least
the discrete Fréchet distance, never less: the point-by-point coupling is one of the
couplings the Fréchet distance minimises over. A small embedding distance therefore says
little about which rows FAISS left out, and with a fixed `candidate_k` the share of true
neighbours it finds can fall as the database grows. Check it with `evaluate_retrieval`.

`mode="exact"` returns the true `k` nearest of all rows:

```python
engine = TrajectorySearch(faiss_index="hnsw").fit(data)
result = engine.search(query, k=10, mode="exact")
result.exact_evaluations  # rows whose distance was computed
```

The result is the same as `search(query, k=10, among=np.arange(len(data)))`, which
computes every row, ties broken by row index, but most rows are ruled out without
computing their distance:

1. FAISS returns a few candidates, `max(4k, 64, threads)`. Their exact distances, and
   those of a few reference rows, set a first threshold: the `k`-th best distance so far.
2. Every row gets lower bounds that cost a few operations each: the distance between
   first points and between last points; the per-coordinate extremes; and the distance
   from fixed points to each curve's nearest point.
3. A table of exact distances from every row to a few reference rows gives one more
   bound per row, by the triangle inequality.
4. The remaining rows are taken in order of their bound. A row whose bound exceeds the
   threshold is skipped, and so is every row after it. The Numba kernel stops a
   distance as soon as it must exceed the threshold, and the threshold falls as better
   rows are found.

A row is skipped only when its distance must be greater than the `k`-th best, so
results are exact, ties included. How many rows are skipped depends on the data: the
bounds are weak when many curves start and end at the same points and span the same
range, and when no row is close to the query.

## Measured

`benchmarks/exact_vs_faiss.py`, raw output in `benchmarks/results/exact-search/`:
random walks (`walk`), the same walks z-normalised per curve (`znorm`) and closed loops
whose first and last points coincide (`loop`); length 128, one dimension, k = 10, 20
queries per set (half perturbed database rows, half new curves). Recall counts a match
as correct when its distance is at most the true 10th distance. HNSW with `hnsw_m=32`,
`ef_search=128` and 5,000 candidates; the bounds use the defaults of `prepare_exact`.
Median per-query latency after one warm-up search; building the bounds (`prepare`) is
reported separately. AMD EPYC 7451, 96 threads, no GPU, Python 3.13.18, FAISS 1.15.0,
Numba 0.67.0; the machine was shared (load average 7 to 47), so times are indicative.

| Data | N | HNSW recall (worst query) | HNSW latency | Exact recall | Rows computed | Exact latency | Prepare | Every row (`among=`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| walk | 20,000 | 0.98 (0.8) | 23.5 ms | 1.0 | 356 | 4.3 ms | 0.5 s | 42 ms |
| walk | 200,000 | 0.73 (0.4) | 27.0 ms | 1.0 | 1,596 | 28.9 ms | 3.5 s | 411 ms |
| znorm | 20,000 | 0.86 (0.3) | 21.4 ms | 1.0 | 503 | 4.4 ms | 0.4 s | 42 ms |
| znorm | 200,000 | 0.46 (0.2) | 27.2 ms | 1.0 | 1,653 | 17.3 ms | 4.3 s | 433 ms |
| loop | 20,000 | 0.995 (0.9) | 20.2 ms | 1.0 | 219 | 3.7 ms | 0.5 s | 49 ms |
| loop | 200,000 | 0.80 (0.5) | 24.4 ms | 1.0 | 716 | 18.2 ms | 4.3 s | 426 ms |

Exact mode returned the same distances as computing every row in every query. With
5,000 candidates HNSW recall fell from 0.98 to 0.73 on walks between 20,000 and
200,000 rows. In an earlier run with 2,000 candidates (10,000 to 100,000 rows, walks) a
flat index gave exactly the recall HNSW gave, so the loss comes from the embedding, not
from HNSW. These are synthetic curves; how many rows the bounds rule out depends on
the data, so measure on yours.

## Preparing the bounds

The first exact search after `fit` or `load` builds the bounds, or call
`prepare_exact` to choose the settings and pay that cost up front:

```python
engine.prepare_exact(n_pivots=16, n_point_pivots=16)
```

The bounds hold a float64 copy of the trajectories (with times and value scales
applied, as they are compared), a few numbers per row, and a table of `n_pivots`
exact distances per row, which takes `n_pivots * N` distance computations to build.
`simplify_stride` (off by default) adds a bound from coarse copies of the curves; on
random walks it never improved on the others. They are not saved; `load` rebuilds them on the first exact search, with the same
result for the same `random_state`.

## Limits

- Only `method="frechet"`, and not together with `among` (which is already exact).
- Distances are computed with the Numba kernel, whatever `backend` is.
- `candidate_k` is ignored.
- With times, FAISS seeds the search only when the query covers the retrieval grid;
  otherwise the rows with the smallest bounds do.
