"""Reference and accelerated discrete Fréchet distance implementations."""

from .jax import frechet_jax, frechet_jax_pairs
from .numba import frechet_numba, frechet_numba_pairs
from .numpy import frechet_numpy

__all__ = [
    "frechet_jax",
    "frechet_jax_pairs",
    "frechet_numba",
    "frechet_numba_pairs",
    "frechet_numpy",
]
