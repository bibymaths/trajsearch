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
