# Fréchet distance

For pointwise metric `d`, the dynamic-programming recurrence is

\[
C(i,j)=\max\left(\min(C(i-1,j), C(i-1,j-1), C(i,j-1)), d(q_i,x_j)\right).
\]

Boundary cells are initialized according to the same monotone-path definition. The implementation stores only the previous and current rows, so memory is `O(T)` while time remains `O(Tq × Tx × D)`.

```python
from trajsearch import frechet_numpy, frechet_numba, frechet_jax

reference = frechet_numpy(query, candidates)
cpu = frechet_numba(query, candidates)
jitted = frechet_jax(query, candidates)
```

NumPy is the readable reference. Numba uses a compiled rolling-row CPU kernel and parallelizes independent candidates. JAX uses `jax.jit`, `jax.vmap`, and `jax.lax.fori_loop`; its first call includes compilation and should be measured separately from steady-state calls.

To compare time courses in real time rather than values alone, see
[Time courses](time-courses.md).
