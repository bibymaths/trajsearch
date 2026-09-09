# Performance tuning

Use HNSW for a good starting point. Increase `candidate_k` until retrieval recall is acceptable, then profile exact reranking. Numba is often preferable for CPU dynamic programming with modest candidate pools; JAX can win for larger batches or accelerators after compilation. These are workload-dependent statements, not guarantees.

Do not include JAX compilation in steady-state throughput. Keep arrays contiguous at the FAISS and numerical-kernel boundaries, avoid converting between JAX and NumPy inside candidate loops, and benchmark the actual trajectory length and dimensionality.
