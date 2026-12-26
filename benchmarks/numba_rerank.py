#!/usr/bin/env python3
"""Time ``search()`` with ``backend="numba"`` on random walks.

20,000 trajectories of length 128, 1-D and 3-D, flat FAISS index, k=10, seven queries
per candidate size after one warm-up search (Numba compilation or cache load). Writes
the timings and every result (ids and distances) as JSON, so two versions can be
compared for speed and for identical results::

    python benchmarks/numba_rerank.py numba_rerank.json
"""

import json
import sys
import time

import numpy as np

import trajsearch
from trajsearch import TrajectorySearch

n, length = 20_000, 128
out = {"version": trajsearch.__version__, "rows": []}
for dimensions in (1, 3):
    steps = np.random.default_rng(42).normal(0, 0.2, size=(n, length, dimensions))
    data = np.cumsum(steps, axis=1).astype(np.float32)
    engine = TrajectorySearch(faiss_index="flat", backend="numba", candidate_k=5000).fit(data)
    rng = np.random.default_rng(7)
    queries = [
        data[i] + rng.normal(0, 0.05, size=data[i].shape).astype(np.float32)
        for i in rng.choice(n, 7, replace=False)
    ]
    engine.search(queries[0], k=10, candidate_k=500)  # compile / load Numba cache
    for candidate_k in (500, 1000, 2500, 5000):
        times, ids = [], []
        for q in queries:
            start = time.perf_counter()
            r = engine.search(q, k=10, candidate_k=candidate_k)
            times.append(time.perf_counter() - start)
            ids.append([r.indices.tolist(), r.distances.tolist()])
        out["rows"].append(
            {
                "dimensions": dimensions,
                "candidate_k": candidate_k,
                "median_s": float(np.median(times)),
                "min_s": float(np.min(times)),
                "results": ids,
            }
        )
json.dump(out, open(sys.argv[1], "w"))
for row in out["rows"]:
    print(out["version"], row["dimensions"], row["candidate_k"], f"{row['median_s'] * 1e3:.1f} ms")
