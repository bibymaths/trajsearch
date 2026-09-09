# Reproducibility

Synthetic data generation accepts a seed. PCA sampling is seeded. IVF training uses the first deterministic training slice. Persisted indexes include the embedding and index configuration, labels, dimensions, dtype, and package version.

Benchmark output records Python, FAISS, JAX, and Numba versions plus CPU count and the requested dataset shape. GPU identity is reported only when a future hardware-specific runner detects it; no GPU performance is claimed by default.
