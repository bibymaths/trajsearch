`trajsearch` searches millions of ordered time-series trajectories without pretending that a vector index is a Fréchet index.

```mermaid
flowchart TD
    A[Database trajectories] --> B[Fixed-dimensional embedding]
    B --> C[FAISS index]
    Q[Query] --> E[Query embedding]
    E --> C
    C --> D[Candidate pool]
    D --> F[Exact discrete Fréchet]
    F --> G[Exact ranking]
    G --> H[Top matches and plot]
```

FAISS retrieves plausible candidates quickly. JAX, Numba, or NumPy then calculates the actual scientific criterion on that small pool.

## Why two stages?

Exact Fréchet evaluation is quadratic in trajectory length and cannot be directly implemented by standard FAISS metrics. A fixed-dimensional embedding makes large-scale retrieval possible, while reranking keeps the final ordering tied to the exact distance. Retrieval recall must be measured for every dataset and preprocessing choice.

Start with the [quickstart](guide/quickstart.md), then read [concepts](guide/concepts.md) and [benchmarking](guide/benchmarking.md).
