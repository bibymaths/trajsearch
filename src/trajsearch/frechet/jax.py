"""JAX-jitted rolling-row Fréchet kernels with vectorized batching."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np


def _jax_modules() -> tuple[object, object]:
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:  # pragma: no cover - package dependency normally supplies this
        raise ImportError("JAX is required for the jax backend") from exc
    return jax, jnp


@lru_cache(maxsize=1)
def _compiled_pair() -> object:
    jax, jnp = _jax_modules()

    def pair(query: object, trajectory: object) -> object:
        previous = jnp.full((trajectory.shape[0],), jnp.inf, dtype=query.dtype)

        def row_step(i: object, previous_row: object) -> object:
            row = jnp.full_like(previous_row, jnp.inf)

            def column_step(j: object, state: tuple[object, object]) -> tuple[object, object]:
                current, left = state
                local = jnp.linalg.norm(query[i] - trajectory[j])
                predecessor = jnp.minimum(jnp.minimum(previous_row[j], previous_row[j - 1]), left)
                value = jnp.where(
                    (i == 0) & (j == 0),
                    local,
                    jnp.where(
                        i == 0,
                        jnp.maximum(left, local),
                        jnp.where(
                            j == 0,
                            jnp.maximum(previous_row[j], local),
                            jnp.maximum(predecessor, local),
                        ),
                    ),
                )
                return current.at[j].set(value), value

            row, _ = jax.lax.fori_loop(0, trajectory.shape[0], column_step, (row, jnp.inf))
            return row

        final = jax.lax.fori_loop(0, query.shape[0], row_step, previous)
        return final[-1]

    return jax.jit(pair)


def frechet_jax(
    query: np.ndarray,
    trajectories: np.ndarray | Sequence[np.ndarray],
) -> float | np.ndarray:
    """Compute exact distances using a JIT-compiled dynamic program and ``vmap``."""
    jax, jnp = _jax_modules()
    q = np.asarray(query)
    if q.ndim == 1:
        q = q[:, None]
    try:
        array = np.asarray(trajectories)
    except ValueError:
        array = np.asarray(trajectories, dtype=object)
    if (array.ndim == 1 and array.dtype != object) or (
        array.ndim == 2 and np.asarray(query).ndim == 2 and array.dtype != object
    ):
        pair = _compiled_pair()
        candidate = array[:, None] if array.ndim == 1 else array
        if candidate.ndim != 2 or candidate.shape[1] != q.shape[1]:
            raise ValueError("trajectories have incompatible dimensions")
        return float(np.asarray(pair(jnp.asarray(q), jnp.asarray(candidate))))
    if array.ndim == 2:
        array = array[:, :, None]
    if array.ndim != 3 or array.dtype == object:
        values = np.asarray([frechet_jax(q, item) for item in trajectories])
        return float(values[0]) if len(values) == 1 else values
    if q.ndim != 2 or q.shape[1] != array.shape[2] or q.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("query and candidates have incompatible shapes")
    pair = _compiled_pair()
    values = jax.vmap(pair, in_axes=(None, 0))(jnp.asarray(q), jnp.asarray(array))
    result = np.asarray(values)
    return float(result[0]) if len(result) == 1 else result


def frechet_jax_pairs(queries: np.ndarray, trajectories: np.ndarray) -> np.ndarray:
    """Compute paired distances with an outer ``vmap`` over JAX pair kernels."""
    jax, jnp = _jax_modules()
    q = np.asarray(queries)
    x = np.asarray(trajectories)
    if q.ndim == 2:
        q = q[:, :, None]
    if x.ndim == 2:
        x = x[:, :, None]
    if q.ndim != 3 or x.ndim != 3 or q.shape != x.shape:
        raise ValueError("paired batches must have identical shape (N, T, D)")
    pair = _compiled_pair()
    return np.asarray(jax.vmap(pair, in_axes=(0, 0))(jnp.asarray(q), jnp.asarray(x)))
