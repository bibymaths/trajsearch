# Benchmarking

Run the real benchmark on a machine with enough RAM:

```bash
uv run python benchmarks/benchmark_5m.py
```

During development, use an explicitly smaller measured run:

```bash
uv run python benchmarks/benchmark_5m.py --n-trajectories 10000 --length 64 --output benchmark-results/local
```

JSON and CSV contain generation time, index build time, search latency at candidate sizes 500/1000/2500/5000, versions, hardware details, and separate Numba/JAX first-call and steady-state timings. The raw database is deterministic and generated in chunks. Memory figures are estimates; timings are measurements for the actual invocation.

Brute-force global Fréchet comparisons should use a smaller validation dataset. `evaluate_retrieval` reports Recall@k against exact global neighbors, making the candidate-k trade-off explicit.

`benchmarks/numba_rerank.py` times `search()` with `backend="numba"` on 20,000 random walks
and records every result, so two versions can be compared for speed and for identical
results:

```bash
uv run python benchmarks/numba_rerank.py numba_rerank.json
```

The figures in the README, and their raw JSON and CSV in `benchmarks/results/0.2.1/`, come
from these two scripts.
