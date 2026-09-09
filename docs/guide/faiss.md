# FAISS candidate retrieval

Supported indexes are `flat`, `hnsw`, `ivf`, and `ivfpq`.

```python
TrajectorySearch(faiss_index="flat")
TrajectorySearch(faiss_index="hnsw", hnsw_m=32, ef_search=128)
TrajectorySearch(faiss_index="ivf", nlist=4096, nprobe=32)
```

Flat is an exact L2 search over the embedding, not an exact Fréchet search. HNSW is a strong CPU default for large collections. IVF indexes require training and provide tunable speed/recall tradeoffs. IVF-PQ lowers memory at the cost of additional approximation.

The default embeddings are flattened standardized values. `raw+derivative` concatenates finite differences. `pca` fits PCA on a deterministic sample, which avoids an impractical full SVD on a multi-million-row matrix.
