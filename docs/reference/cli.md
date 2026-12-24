# CLI reference

The package installs one command under two names, `trajsearch` and `trajectory-search`.
Every subcommand calls the same `TrajectorySearch` code as the Python API.

```bash
trajsearch build --input trajectories.npy --index hnsw --output my_index
trajsearch query --index my_index --query query.npy --top-k 10 --candidate-k 1000
trajsearch benchmark --n-trajectories 5000000 --length 128
trajsearch --version
```

## `build`

| Option | Default | Meaning |
|---|---|---|
| `--input` | required | Trajectories as `.npy` or `.npz`, shape `(N, T)` or `(N, T, D)` |
| `--output` | required | Directory to write the index to |
| `--index` | `hnsw` | `flat`, `hnsw`, `ivf` or `ivfpq` |
| `--embedding` | `raw` | `raw`, `raw+derivative` or `pca` |
| `--candidate-k` | `1000` | FAISS candidates per query, saved with the index |
| `--backend` | `auto` | `auto`, `numpy`, `numba` or `jax` |

## `query`

| Option | Default | Meaning |
|---|---|---|
| `--index` | required | Directory written by `build` |
| `--query` | required | Query as `.npy`, shape `(T,)` or `(T, D)` |
| `--top-k` | `10` | Matches to print |
| `--candidate-k` | saved value | FAISS candidates for this query |

## `benchmark`

| Option | Default |
|---|---|
| `--n-trajectories` | `5000000` |
| `--length` | `128` |
| `--dimensions` | `1` |
| `--output` | `benchmark-results` |
