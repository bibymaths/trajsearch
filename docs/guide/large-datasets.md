# Large datasets and memory mapping

An NPY database can be opened with `mmap=True`:

```python
engine = TrajectorySearch(mmap=True, candidate_k=2500)
engine.fit("trajectories.npy")
```

FAISS still needs the embedding vectors. `add_batch_size` controls insertion batches and the benchmark generates the raw database as a memmap. The exact reranker slices only candidate IDs, not the full database.

Plan memory before starting:

```python
from trajsearch import estimate_memory

plan = estimate_memory(5_000_000, 128, 1, dtype="float32", index="hnsw")
print(plan.to_dict())
```

The values are planning estimates. Measure actual resident memory and index file sizes on the target node.
