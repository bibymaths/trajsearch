# Plotting

```python
fig, ax = engine.plot_top(
    query,
    results,
    n=5,
    title="Most similar signaling trajectories",
    save="matches.png",
    dpi=300,
)
```

The query is emphasized with a black dashed line and white-filled markers. Matches use the Matplotlib default color cycle, crisp marker edges, and Fréchet distances in their labels. Multivariate data uses one axis per dimension by default; use `multivariate="first"` to show only dimension zero.
