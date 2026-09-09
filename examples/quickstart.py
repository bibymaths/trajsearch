"""Small end-to-end example."""

import numpy as np

from trajsearch import TrajectorySearch

rng = np.random.default_rng(42)
trajectories = rng.normal(size=(2_000, 64)).astype(np.float32)
labels = np.asarray([f"trajectory_{i}" for i in range(len(trajectories))])
query = trajectories[123] + rng.normal(scale=0.02, size=64).astype(np.float32)

engine = TrajectorySearch(faiss_index="hnsw", candidate_k=100, backend="auto")
engine.fit(trajectories, labels=labels)
results = engine.search(query, k=5)
print(results.to_dataframe())
engine.plot_top(query, results, title="Most similar trajectories", save="top_matches.png")
