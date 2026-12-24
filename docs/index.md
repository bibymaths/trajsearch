# trajsearch

`trajsearch` finds the trajectories in a large collection that are closest to a query under
the discrete Fréchet distance, without treating a vector index as if it were a Fréchet index.

![Database of trajectories, FAISS candidate retrieval, exact Fréchet reranking, top-k matches](assets/brand/pipeline-light.svg){ .only-light }
![Database of trajectories, FAISS candidate retrieval, exact Fréchet reranking, top-k matches](assets/brand/pipeline-dark.svg){ .only-dark }

FAISS retrieves plausible candidates quickly from fixed-length embeddings. NumPy, Numba or
JAX then computes the exact discrete Fréchet distance on that small pool, and the final
ranking uses only that distance.

```bash
pip install trajsearch
```

## Why two stages?

Exact Fréchet distance costs time proportional to the product of the two trajectory
lengths, and no standard FAISS metric computes it. A fixed-length embedding makes search
over millions of trajectories feasible; reranking ties the final order to the exact
distance. The result is exact within the candidate pool, so candidate recall has to be
measured for every dataset and preprocessing choice.

By default only values are compared. For time courses, where *when* a response happens
matters, pass the times and compare in real time: see [time courses](guide/time-courses.md).

Start with the [quickstart](guide/quickstart.md), then read [concepts](guide/concepts.md)
and [benchmarking](guide/benchmarking.md).
