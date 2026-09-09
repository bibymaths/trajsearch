# CLI reference

```bash
trajectory-search build --input trajectories.npy --index hnsw --output index_dir
trajectory-search query --index index_dir --query query.npy --top-k 10 --candidate-k 1000
trajectory-search benchmark --n-trajectories 5000000 --length 128
```

The CLI delegates to the same `TrajectorySearch` implementation used by Python. It does not create a separate numerical path.
