# Reproducibility

Synthetic data generation accepts a seed. PCA sampling is seeded. IVF training uses the first `train_size` vectors, so it is deterministic. Saved indexes record the embedding and index configuration, labels, trajectory dimensions and the `trajsearch` version that wrote them; the trajectories keep their dtype in the NPY files.

Benchmark output records Python, FAISS, JAX, and Numba versions plus CPU count and the requested dataset shape. GPU identity is reported only when a future hardware-specific runner detects it; no GPU performance is claimed by default.
