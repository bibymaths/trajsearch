"""Scalable trajectory retrieval with exact discrete Fréchet reranking."""

from .api import TrajectorySearch
from .config import MemoryEstimate, estimate_memory
from .frechet import frechet_jax, frechet_numba, frechet_numpy
from .results import BatchSearchResults, SearchResults

__all__ = [
    "BatchSearchResults",
    "MemoryEstimate",
    "SearchResults",
    "TrajectorySearch",
    "estimate_memory",
    "frechet_jax",
    "frechet_numba",
    "frechet_numpy",
]

__version__ = "0.1.0"
