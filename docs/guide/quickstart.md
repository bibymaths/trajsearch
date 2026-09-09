# Quickstart

```python
import numpy as np
from trajsearch import TrajectorySearch

rng = np.random.default_rng(7)
trajectories = rng.normal(size=(10_000, 64)).astype(np.float32)
labels = np.array([f"protein_{i}" for i in range(len(trajectories))])

engine = TrajectorySearch(faiss_index="hnsw", candidate_k=500, backend="auto")
engine.fit(trajectories, labels=labels)
query = trajectories[17] + rng.normal(scale=0.02, size=64).astype(np.float32)
results = engine.search(query, k=5)
print(results.to_dataframe())
fig, ax = engine.plot_top(query, results, title="Most similar trajectories")
fig.savefig("top_matches.png", dpi=300, bbox_inches="tight")
```

The returned `frechet_distance` column is distinct from the `candidate_distances` field, which contains FAISS L2 distances used only for retrieval.
