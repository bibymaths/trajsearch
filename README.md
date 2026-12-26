<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bibymaths/trajsearch/main/docs/assets/brand/wordmark-dark.svg">
    <img alt="trajsearch: trajectory search with exact Fréchet reranking" src="https://raw.githubusercontent.com/bibymaths/trajsearch/main/docs/assets/brand/wordmark-light.svg" width="520">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/trajsearch/"><img alt="PyPI" src="https://img.shields.io/pypi/v/trajsearch"></a>
  <a href="https://github.com/bibymaths/trajsearch/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/bibymaths/trajsearch/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://bibymaths.github.io/trajsearch/"><img alt="Documentation" src="https://img.shields.io/badge/docs-bibymaths.github.io%2Ftrajsearch-1f2a44"></a>
  <img alt="Python 3.11 to 3.14" src="https://img.shields.io/badge/python-3.11%E2%80%933.14-3a8fd6">
  <a href="https://github.com/bibymaths/trajsearch/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-c4692f"></a>
</p>

# trajsearch

`trajsearch` finds the trajectories in a large collection that are closest to a query
under the discrete Fréchet distance. It works in two stages:

1. Each trajectory is mapped to a fixed-length vector, and FAISS retrieves the
   `candidate_k` nearest vectors under L2. This is fast but approximate: FAISS does not
   compute Fréchet distance.
2. The candidates are ranked by exact discrete Fréchet distance with a dynamic program
   (NumPy reference, Numba or JAX).

The ranking is exact within the candidate pool. Whether the pool contains the true
nearest neighbours depends on your data and settings, so measure it with
`evaluate_retrieval`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bibymaths/trajsearch/main/docs/assets/brand/pipeline-dark.svg">
    <img alt="Database of trajectories, FAISS candidate retrieval, exact Fréchet reranking, top-k matches" src="https://raw.githubusercontent.com/bibymaths/trajsearch/main/docs/assets/brand/pipeline-light.svg" width="900">
  </picture>
</p>

## Install

```bash
pip install trajsearch
```

Python 3.11 to 3.14. This installs CPU FAISS (`faiss-cpu`), JAX, Numba, NumPy, pandas and
Matplotlib. For JAX on an NVIDIA GPU, install the CUDA 12 extra:

```bash
pip install "trajsearch[gpu]"
```

## Quickstart

```python
import numpy as np
from trajsearch import TrajectorySearch

rng = np.random.default_rng(0)
trajectories = np.cumsum(rng.normal(scale=0.2, size=(20_000, 128)), axis=1).astype(np.float32)
query = trajectories[42] + rng.normal(scale=0.05, size=128).astype(np.float32)

engine = TrajectorySearch(faiss_index="hnsw", candidate_k=500)
engine.fit(trajectories)

results = engine.search(query, k=5)
print(results.to_dataframe())  # rank, index, label, frechet_distance
engine.plot_top(query, results, save="top_matches.png")

engine.save("my_index")  # plain files: FAISS index, JSON, NPY
engine = TrajectorySearch.load("my_index")
```

Inputs can be an array of shape `(N, T)` or `(N, T, D)`, a list of `(T_i, D)` arrays
with different lengths, or a path to an `.npy` or `.npz` file. Queries are `(T,)` or
`(T, D)`. `results.distances` holds exact Fréchet distances;
`results.candidate_distances` holds the FAISS L2 scores that were used only to pick
candidates.

## Time courses

By default only values are compared and time is ignored, so a pulse at 60 minutes and the
same pulse at 180 minutes are a perfect match (Fréchet distance 0.0). Pass the times,
and a `time_scale` that says how much time counts as much as one unit of value:

```python
t = np.arange(0.0, 300.0, 15.0)  # minutes
engine = TrajectorySearch(faiss_index="flat", time_scale=30.0)
engine.fit(time_courses, labels, times=t)  # one grid, or one per trajectory
results = engine.search(query, k=5, times=t)
results = engine.search(query, k=5, times=t, among=rows)  # exact, chosen rows only
```

The distance is then the discrete Fréchet distance on `(time / time_scale, value)`.
`value_scale=` puts values in units of a known noise level, and `method="pointwise"`
compares curves on a shared grid point by point (RMS and largest difference). See the
[time courses guide](https://bibymaths.github.io/trajsearch/guide/time-courses/).

## Choosing an index

```python
TrajectorySearch(faiss_index="flat")  # exact L2 candidates, brute force
TrajectorySearch(faiss_index="hnsw", hnsw_m=32)  # good CPU default
TrajectorySearch(faiss_index="ivf", nlist=4096)  # large databases
TrajectorySearch(faiss_index="ivfpq", nlist=4096)  # least memory, most approximate
```

Check candidate recall on held-out queries before relying on a setting:

```python
report = engine.evaluate_retrieval(validation_queries, k=10, candidate_sizes=(500, 1000, 2500))
print(report["recall_at_k"])
```

`evaluate_retrieval` computes the exact distance from each validation query to every
trajectory with the NumPy reference, so run it on a subset of the database. Recall
depends on `candidate_k` relative to the number of trajectories `N`, so check it with
`evaluate_retrieval` at the size you deploy.

## Command line

The package installs `trajsearch` (also available as `trajectory-search`):

```bash
trajsearch build --input trajectories.npy --index hnsw --output my_index
trajsearch query --index my_index --query query.npy --top-k 10
trajsearch benchmark --n-trajectories 100000 --length 128 --output benchmark-results
```

## Benchmark

`benchmarks/benchmark_5m.py` generates a random-walk dataset, builds the index and times
retrieval and exact reranking. It writes JSON and CSV. The values below were measured on
the machine described further down; memory figures are estimates.

```bash
python benchmarks/benchmark_5m.py --n-trajectories 5_000_000 --length 128 --output benchmark-results/5m
```

### 5M trajectories

Configuration: 5,000,000 trajectories, length 128, one dimension, float32, seed 42, HNSW
retrieval, JAX exact reranking, CPU only.

| Stage | Measured time |
|---|---:|
| Synthetic data generation | 58.24 s |
| HNSW index construction | 844.80 s (14.08 min) |

| Component | Estimated memory |
|---|---:|
| Raw trajectories | 2.38 GiB |
| Embedding matrix | 2.38 GiB |
| FAISS HNSW index | 3.13 GiB |
| Candidate batch at k=5,000 | 0.00048 GiB |
| Approximate total working memory | 7.90 GiB |

Actual resident memory depends on the allocator, FAISS internals, the JAX runtime and the
operating system.

### Query latency

Measured after index construction, with JAX compilation reported separately.

| Candidate k | Embedding | FAISS retrieval | JAX compile | JAX reranking | End-to-end | Queries/s |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.167 ms | 13.49 ms | 0.241 s | 31.55 ms | 42.24 ms | 23.67 |
| 1,000 | 0.132 ms | 10.34 ms | 0.576 s | 93.80 ms | 146.64 ms | 6.82 |
| 2,500 | 0.174 ms | 60.12 ms | 0.606 s | 186.28 ms | 206.20 ms | 4.85 |
| 5,000 | 0.102 ms | 43.19 ms | 1.303 s | 2.088 s | 862.16 ms | 1.16 |

End-to-end is the latency a user sees. The component timings come from separate calls,
so they do not add up to it: compilation state, caching, scheduling and allocation differ
between isolated calls and a full search.

### Fréchet backends

Length-128 trajectories, a batch of 32 candidates, same machine.

| Backend | First call (incl. compilation) | Steady state |
|---|---:|---:|
| NumPy reference | 2.707 s | — |
| Numba CPU | 2.721 s | 0.892 s |
| JAX CPU | 3.461 s | 0.231 s |

### Hardware and software

AMD EPYC 7451, two sockets, 24 cores per socket, two threads per core (96 logical CPUs),
128 MiB L3 in total, eight NUMA nodes, no GPU.

| Component | Version |
|---|---|
| Python | 3.11.12 |
| FAISS | 1.15.0 |
| JAX | 0.10.2 |
| Numba | 0.67.0 |

## Documentation

Guides and the API reference: <https://bibymaths.github.io/trajsearch/>

## Development

```bash
git clone https://github.com/bibymaths/trajsearch
cd trajsearch
uv sync --all-groups
uv run pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full checks and the release process.

## License

MIT. See [LICENSE](LICENSE).
