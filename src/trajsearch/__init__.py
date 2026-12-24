"""Scalable trajectory retrieval with exact discrete Fréchet reranking."""

from ._version import __version__
from .api import TrajectorySearch
from .config import MemoryEstimate, estimate_memory
from .frechet import frechet_jax, frechet_numba, frechet_numpy
from .pointwise import pointwise_differences
from .results import BatchSearchResults, SearchResults
from .timecourse import time_value_points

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
    "pointwise_differences",
    "time_value_points",
]
