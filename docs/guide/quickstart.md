# Quickstart

```python
import numpy as np
from trajsearch import TrajectorySearch

rng = np.random.default_rng(0)
trajectories = np.cumsum(rng.normal(scale=0.2, size=(20_000, 128)), axis=1).astype(np.float32)
labels = np.array([f"trajectory_{i}" for i in range(len(trajectories))])
query = trajectories[42] + rng.normal(scale=0.05, size=128).astype(np.float32)

engine = TrajectorySearch(faiss_index="hnsw", candidate_k=500, backend="auto")
engine.fit(trajectories, labels=labels)

results = engine.search(query, k=5)
print(results.to_dataframe())

fig, ax = engine.plot_top(query, results, title="Most similar trajectories")
fig.savefig("top_matches.png", dpi=300, bbox_inches="tight")
```

`results.distances` (the `frechet_distance` column) holds exact discrete Fréchet
distances. `results.candidate_distances` holds the squared L2 distances FAISS used to pick
candidates; they are not Fréchet distances.

## Save and load

```python
engine.save("my_index")
engine = TrajectorySearch.load("my_index")
```

The directory contains a native FAISS index, `metadata.json` and NPY files, so it can be
inspected without `trajsearch`.

## Several queries

```python
batch = engine.search_batch(trajectories[:8], k=5)
for result in batch:
    print(result.indices)
```
