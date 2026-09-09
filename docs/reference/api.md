# Python API

The stable high-level namespace is:

```python
from trajsearch import (
    TrajectorySearch,
    SearchResults,
    BatchSearchResults,
    frechet_numpy,
    frechet_numba,
    frechet_jax,
    estimate_memory,
)
```

`TrajectorySearch.fit` builds the embedding and index. `search` returns `SearchResults`; `search_batch` returns `BatchSearchResults`; `save` and `load` use transparent files. `SearchResults.to_dataframe()` creates a compact table containing exact Fréchet distances.
