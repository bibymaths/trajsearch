# TrajSearch

> PyPI release coming soon. Once published, installation will be:

```bash
pip install trajsearch
```

[![CI](https://github.com/bibymaths/trajsearch/actions/workflows/ci.yml/badge.svg)](https://github.com/bibymaths/trajsearch/actions/workflows/ci.yml)
[![Documentation](https://github.com/bibymaths/trajsearch/actions/workflows/docs.yml/badge.svg)](https://github.com/bibymaths/trajsearch/actions/workflows/docs.yml)
[![PyPI](https://img.shields.io/pypi/v/trajsearch)](https://pypi.org/project/trajsearch/)
[![Python](https://img.shields.io/pypi/pyversions/trajsearch)](https://pypi.org/project/trajsearch/)
[![License](https://img.shields.io/github/license/bibymaths/trajsearch)](LICENSE)
[![Latest release](https://img.shields.io/github/v/release/bibymaths/trajsearch?display_name=tag)](https://github.com/bibymaths/trajsearch/releases)

<img src="docs/assets/logo.png"/>

Efficient retrieval of millions of time-series trajectories with exact discrete Fréchet reranking.

FAISS is the candidate-retrieval engine. It does not calculate Fréchet distance and its L2 neighbors are not guaranteed to be the exact Fréchet neighbors. The candidate pool is deliberately reranked with an independent dynamic-programming implementation.

## Install

For experimenting with the tool, clone the repo first and then:

```bash
uv sync
```

## Index choices

```python
TrajectorySearch(faiss_index="flat")  # exact L2 candidates
TrajectorySearch(faiss_index="hnsw", hnsw_m=32)  # strong CPU default
TrajectorySearch(faiss_index="ivf", nlist=4096)  # large databases
TrajectorySearch(faiss_index="ivfpq", nlist=4096)  # lower memory, approximate
```

Validate the representation on held-out queries with `evaluate_retrieval`; candidate recall is part of the scientific result.

## Benchmarking

The benchmark generates the requested dataset, builds the FAISS index, measures candidate retrieval and exact reranking, and writes JSON and CSV results. The values below are measured, not extrapolated.

```bash
uv run python benchmarks/benchmark_5m.py \
    --n-trajectories 5_000_000 \
    --length 128 \
    --output benchmark-results/5m
```

### 5M-trajectory result

Configuration: 5,000,000 trajectories, length 128, one dimension, float32, seed 42, HNSW retrieval, JAX exact reranking, CPU-only.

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

These are planning estimates from the benchmark utility. Actual resident memory depends on allocator behaviour, FAISS internals, JAX runtime state, and the operating system.

### Query performance

The query measurements were obtained after index construction. Compilation time is reported separately from steady-state exact reranking.

| Candidate k | Embedding | FAISS retrieval | JAX compile | JAX reranking | End-to-end | Queries/s |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.167 ms | 13.49 ms | 0.241 s | 31.55 ms | 42.24 ms | 23.67 |
| 1,000 | 0.132 ms | 10.34 ms | 0.576 s | 93.80 ms | 146.64 ms | 6.82 |
| 2,500 | 0.174 ms | 60.12 ms | 0.606 s | 186.28 ms | 206.20 ms | 4.85 |
| 5,000 | 0.102 ms | 43.19 ms | 1.303 s | 2.088 s | 862.16 ms | 1.16 |

The end-to-end measurement is the primary user-facing latency metric. The component timings are measured in separate calls, so they should not be added mechanically; JAX compilation state, caching, scheduling, and allocation can make isolated timings differ from the complete search call.

### Fréchet backend comparison

The standalone kernel comparison used length-128 trajectories and a small batch of 32 candidates on the same machine.

| Backend | First-call / compilation | Steady state |
|---|---:|---:|
| NumPy reference | 2.707 s | — |
| Numba CPU | 2.721 s | 0.892 s |
| JAX CPU | 3.461 s | 0.231 s |

### Hardware and software

The benchmark ran on an AMD EPYC 7451 system with two sockets, 24 physical cores per socket, two threads per core, 96 logical CPUs, 128 MiB aggregate L3 cache, eight NUMA nodes, and no detected GPU.

| Component | Version |
|---|---|
| Python | 3.11.12 |
| FAISS | 1.15.0 |
| JAX | 0.10.2 |
| Numba | 0.67.0 |
