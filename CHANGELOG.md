# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## 0.1.0 — 2026-12-24

First public release.

### Added

- `TrajectorySearch`: FAISS candidate retrieval (`flat`, `hnsw`, `ivf`, `ivfpq`) over
  `raw`, `raw+derivative` or `pca` embeddings, followed by exact discrete Fréchet
  reranking of the candidate pool.
- Exact discrete Fréchet kernels: NumPy reference (`frechet_numpy`), Numba
  (`frechet_numba`, `frechet_numba_pairs`) and JAX (`frechet_jax`, `frechet_jax_pairs`).
- Equal- and variable-length trajectories, univariate or multivariate, from arrays,
  sequences or `.npy`/`.npz` files, with optional memory mapping.
- `evaluate_retrieval` to measure Recall@k of the candidate pool against exhaustive search.
- Save and load to plain files (native FAISS index, JSON, NPY).
- `estimate_memory` for planning, `plot_top` for Matplotlib figures, and a reproducible
  synthetic benchmark (`trajsearch benchmark`, `benchmarks/benchmark_5m.py`).
- Command-line interface installed as `trajsearch` and `trajectory-search`.
- Type information (`py.typed`), documentation site, and release artefacts: wheel, sdist,
  CycloneDX SBOM, SHA256SUMS and build provenance attestations.
