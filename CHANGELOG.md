# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## 0.3.0 — 2026-12-27

Exact search. Without `mode="exact"` every call gives the same results as 0.2.1.

### Added

- `search(..., mode="exact")` and `search_batch(..., mode="exact")` return the true `k`
  nearest of all rows, the same as `among=` every row, ties included, while computing
  only the rows that lower bounds cannot rule out. `prepare_exact` sets the bounds;
  `SearchResults.exact_evaluations` counts the rows computed. The default
  `mode="faiss"` is unchanged.
- `trajsearch.bounds`: admissible lower bounds on the discrete Fréchet distance
  (endpoints, bounding box, point pivots, simplification, pivot table).
- `benchmarks/exact_vs_faiss.py`: tie-aware recall, rows computed and timings of FAISS
  search against exact search; results in `benchmarks/results/exact-search/`.
- Experiments, not part of the API: a bit-parallel Fréchet decider
  (`trajsearch.frechet._decider`, `benchmarks/experiments/decider_bench.py`) and a
  learned embedding (`benchmarks/experiments/learned_embedding.py`).

## 0.2.1 — 2026-12-27

### Fixed

- PCA embedding indexed only the fitting sample when N > pca_sample_size.
  An index fitted or saved that way with 0.1.0 or 0.2.0 holds the wrong rows, so fit it
  again; loading does not repair it.
- HNSW efSearch no longer stays raised after a large candidate_k.

### Performance

- Early-abandoning Fréchet rerank on the Numba backend; results unchanged.

### Security

- `uv.lock` updates Pillow, a dependency of Matplotlib, from 12.3.0 to 13.0.0 for
  Dependabot alerts on 12.3.0. This affects development and CI; the package does not pin
  Pillow.

### Documentation

- The benchmark figures in the README are from a 20,000-trajectory run with 0.2.1 and
  replace the 5,000,000-trajectory figures of 0.1.0; raw output is in
  `benchmarks/results/0.2.1/`. `benchmarks/numba_rerank.py` times the Numba rerank.

## 0.2.0 — 2026-12-24

Time-aware search. Without the new arguments every call gives the same results as 0.1.0.

### Added

- `fit(trajectories, labels=None, times=None)` and `search(query, k, times=None)`:
  `times` is one grid for all trajectories or one per trajectory, finite and strictly
  increasing; an invalid grid raises an error that names the trajectory and its label.
- `time_scale` (required with times, no default): the exact distance is the discrete
  Fréchet distance on `(time / time_scale, value / value_scale)`.
- Candidate retrieval in real time: with times, trajectories are interpolated onto one
  common grid over the range they share (or `embedding_times=`), never extrapolated.
  Trajectories that do not cover the grid are left out of the FAISS index and counted
  (`n_excluded`, `excluded_rows`, `SearchResults.excluded`). A warning names the
  trajectories that limit the default grid when it is shorter than most trajectories span.
- `value_scale=` in `fit` and `search`: divide values by a known noise level, one number
  or one per trajectory, so that distances are in units of noise.
- `search(..., among=rows)`: compare only these rows (indices or a boolean mask), all
  exactly, with no FAISS step.
- `method="pointwise"`: root mean square and largest difference on a shared time grid.
  Every result names its method (`SearchResults.method`, `to_dict()["method"]`,
  `to_dataframe().attrs["method"]`); pointwise results have `max_differences`.
- `time_value_points` and `pointwise_differences` as public functions.
- `search_batch`, `evaluate_retrieval` and `plot_top` accept `times` (and `value_scale`).
- Save and load keep times, `time_scale`, `value_scale`, the method, the retrieval grid and
  the left-out rows. Indexes saved by 0.1.0 still load.
- Python 3.14 is tested in CI and listed in the classifiers.
- Documentation page "Time courses"; `CITATION.cff` and `.zenodo.json` (title and author
  with ORCID for the Zenodo archive); issue and pull request templates; `CODEOWNERS`.

### Fixed

- Loading a saved variable-length index with more than 10 trajectories read the
  trajectories in string order of their keys (`trajectory_10` before `trajectory_2`), so
  rows no longer matched their labels and searches returned wrong rows. They are now read
  in numeric order; indexes saved by 0.1.0 load correctly.

### Changed

- `SearchResults.to_dict()` also has `method`, `retrieval` and `excluded`; FAISS distances
  that do not exist (`among`) are `None`. The keys of 0.1.0 are unchanged.
- The `.idea/` folder is no longer tracked.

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
