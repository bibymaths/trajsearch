# Time courses

By default `trajsearch` compares values only and ignores when they were measured. For
biological time courses that can give a wrong match. A pulse at 60 minutes and the same
pulse at 180 minutes have discrete Fréchet distance 0.0, because the distance may
stretch the flat stretch before the pulse in one curve to line up with the flat stretch
in the other:

```python
import numpy as np
from trajsearch import TrajectorySearch

t = np.arange(0.0, 300.0, 15.0)  # minutes


def pulse(centre):
    return (np.abs(t - centre) <= 15).astype(float)


data = np.stack([pulse(60), pulse(180)])
labels = ["pulse at 60 min", "pulse at 180 min"]

plain = TrajectorySearch(faiss_index="flat").fit(data, labels)
print(plain.search(pulse(60), k=2).to_dataframe())
```

```text
   rank  index             label  frechet_distance
0     1      0   pulse at 60 min               0.0
1     2      1  pulse at 180 min               0.0
```

Pass the times, and say how much time counts as much as one unit of value:

```python
timed = TrajectorySearch(faiss_index="flat", time_scale=30.0)
timed.fit(data, labels, times=t)
print(timed.search(pulse(60), k=2, times=t).to_dataframe())
```

```text
   rank  index             label  frechet_distance
0     1      0   pulse at 60 min               0.0
1     2      1  pulse at 180 min               1.0
```

Without `times` nothing changes: calls written for 0.1.0 give the same results.

## What is compared

With times, each trajectory becomes the curve of points

\[
\left(\frac{t_i}{\text{time\_scale}},\ \frac{x_i}{\text{value\_scale}}\right),
\]

and the exact distance is the discrete Fréchet distance between these curves.
`trajsearch.time_value_points` builds the same points, so you can check a distance with
`frechet_numpy`.

`time_scale` is required with times. It is a scientific choice, so there is no default:
with times in minutes, `time_scale=30.0` makes a 30-minute shift cost as much as a change
of 1 in value. Use the units your times are in, and choose it from how far apart in time
two responses may be and still count as the same.

How a shift is charged: a shift of `Δt` costs about `Δt / time_scale`, until that is more
than the size of the change itself. Past that point the distance is the size of the
change, the same as a pulse compared with a flat line, because the cheapest alignment
then matches the peak of one curve with the baseline of the other. In the example above,
a 15-minute shift costs 0.5 and a 120-minute shift costs 1.0, the pulse height.

## Fréchet or pointwise

| | `method="frechet"` (default) | `method="pointwise"` |
|---|---|---|
| Compares | the curves as ordered points; the alignment may stretch | point `i` with point `i` only |
| Small shifts in time | tolerated, at a cost of about `Δt / time_scale` | not tolerated: a shift is a full difference |
| Grids | any; may differ between trajectories and from the query | one shared grid for the database and the query |
| Reports | the Fréchet distance | the root mean square difference and the largest difference |
| `time_scale` | required with times | not used (the times must be equal anyway) |

Use Fréchet when the same response may come a little earlier or later and should still
match, for example when sampling times or onsets vary between experiments. Use
pointwise when the time grid is shared and timing is part of what you are comparing, so
that a response 15 minutes late is a different response:

```python
data = np.stack([pulse(60), pulse(75), pulse(180), np.zeros_like(t)])
labels = ["60 min", "75 min", "180 min", "flat"]

frechet = TrajectorySearch(faiss_index="flat", time_scale=30.0).fit(data, labels, times=t)
print(frechet.search(pulse(60), k=4, times=t).to_dataframe())

pointwise = TrajectorySearch(faiss_index="flat", method="pointwise").fit(data, labels, times=t)
print(pointwise.search(pulse(60), k=4, times=t).to_dataframe())
```

```text
   rank  index    label  frechet_distance
0     1      0   60 min               0.0
1     2      1   75 min               0.5
2     3      2  180 min               1.0
3     4      3     flat               1.0

   rank  index    label  rms_difference  max_difference
0     1      0   60 min        0.000000             0.0
1     2      1   75 min        0.316228             1.0
2     3      3     flat        0.387298             1.0
3     4      2  180 min        0.547723             1.0
```

Under pointwise comparison the pulse 15 minutes late differs by the full height at its
largest, as much as the flat line. Results are ranked by `distances`, which holds the
Fréchet distance or the RMS difference. Every result names its method in
`results.method`; pointwise results also carry `results.max_differences`.

## Times

`times` is one grid for all trajectories (shape `(T,)`), or one grid per trajectory
(shape `(N, T)`, or a list of `(T_i,)` arrays when lengths differ). Every grid must be
finite and strictly increasing and have one time per point. Otherwise `fit` raises an
error that names the trajectory and its label:

```text
ValueError: times of trajectory 2 (label 'MAPK1') must be strictly increasing; time 60.0 at position 5 follows 60.0
```

The query needs its own times: `search(query, k=10, times=query_times)`. Query and
database grids may differ for Fréchet.

## Candidate retrieval in real time

FAISS needs one vector of the same length for every trajectory. Without times,
trajectories of different length are resampled by position: the 10th of 20 points lines
up with the 50th of 100, whatever their times. With times they are linearly
interpolated onto one common grid in real time:

- If all trajectories share one grid, that grid is used.
- Otherwise the grid has `embedding_length` points (default: the most points any
  trajectory has), evenly spaced over the range all trajectories share.
- `embedding_times=` sets the grid yourself, for example
  `embedding_times=np.linspace(0, 240, 49)`.

Values are never extrapolated. A trajectory whose times do not cover the grid is left
out of the FAISS index and counted: `engine.n_excluded`, `engine.excluded_rows`, and
`results.excluded` on every FAISS result. Left-out rows can still be compared with
`among=`. A query whose times do not cover the grid raises an error that suggests
`among=`.

The default grid covers only the range that *all* trajectories share, so one short
trajectory shortens it for every row. When the shared range is shorter than the median
trajectory's span, `fit` warns and names the trajectories that start latest and end
earliest. Pass `embedding_times` to use a longer grid; the rows that do not cover it are
then left out and counted. If the trajectories share no range at all, `fit` raises an
error that names the same trajectories.

## Searching chosen rows: `among`

To filter by entity or condition first and search after that, pass the rows:

```python
rows = np.flatnonzero(np.char.startswith(engine.labels.astype(str), "EGFR"))
results = engine.search(query, k=5, times=query_times, among=rows)
```

`among` takes integer row indices or a boolean mask. Every chosen row is compared with
the exact distance; there is no FAISS step, so nothing is approximate and `candidate_k` is
ignored. `results.retrieval` is `"among"` and `results.candidate_distances` is `NaN`.
The cost is one exact distance per chosen row.

## Noise units: `value_scale`

If you know the noise level of your measurements, divide by it so that distances are in
units of noise:

```python
engine.fit(data, times=t, value_scale=0.2)  # one level for all
engine.fit(data, times=t, value_scale=per_trajectory_sd)  # one per trajectory
engine.search(query, times=t, value_scale=0.25)  # the query's own level
```

With one number the query uses the same level unless you give another. With one level
per trajectory the query must give its own. `value_scale` also works without times.
With times, it changes the balance between time and value, so choose `time_scale` in
the same noise units.

## Save and load

`save` keeps the times, `time_scale`, `value_scale`, the method, the retrieval grid and the
left-out rows. Indexes saved by 0.1.0 still load and behave as before.
