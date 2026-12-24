"""Scalable trajectory retrieval with exact discrete Fréchet reranking."""

from ._version import __version__
from .api import TrajectorySearch
from .config import MemoryEstimate, estimate_memory
from .frechet import frechet_jax, frechet_numba, frechet_numpy
from .results import BatchSearchResults, SearchResults

__all__ = [
    "BatchSearchResults",
    "MemoryEstimate",
    "SearchResults",
    "TrajectorySearch",
    "__version__",
    "estimate_memory",
    "frechet_jax",
    "frechet_numba",
    "frechet_numpy",
]
