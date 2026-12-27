#!/usr/bin/env python3
"""Experiment: a learned embedding for FAISS candidate retrieval, against ``raw``.

Question: does a small encoder, trained so that Euclidean distances between its
embeddings track discrete Fréchet distances, give better candidate recall than
trajsearch's ``raw`` embedding at the same candidate pool size, and does it hold up
on data from another distribution? At what cost?

Setup (all seeds fixed):

* In-distribution data: Gaussian random walks, N=20,000, T=128, D=1, step sd 0.2
  (as in ``benchmarks/numba_rerank.py``). Shifted data: smooth walks with AR(1)
  increments (phi=0.95, same marginal increment sd), and the random walks
  z-normalised per curve. Each set has 50 queries: 25 perturbed database rows
  (noise sd = a quarter of the set's increment sd) and 25 fresh curves.
* Training uses a separate pool of 10,000 random walks (other seed) and anchors
  that are perturbed pool rows or fresh walks, so no evaluation curve is seen.
  Two supervision regimes, each counted in exact distances:
  ``cheap``: 4,000 anchors x (raw top-50 in the pool + 50 random pool rows);
  ``full``: 1,000 anchors x the whole pool (true top-100, raw top-100 and random
  rows are then sampled from the known distances).
* Encoder: ``f(x) = x + MLP(x)`` on the values divided by the database's global
  standard deviation (after removing the global mean), so it starts as the
  unstandardised ``raw`` embedding and the scale is refitted per database, as
  ``raw`` refits its standardisation. MLP 128-256-256-128, GELU, Adam written by
  hand in JAX. Loss (scale-free, as FAISS ranks are): variance of the log ratio of
  embedded to exact distance, plus a listwise KL term between softmax(-d / tau)
  of exact and embedded distances per anchor, each scaled by its anchor's mean.
* Evaluation: ``faiss.IndexFlatL2`` on each embedding; for pools of 200, 500 and
  2000 FAISS candidates, the pool's 10 nearest by exact distance are returned and
  tie-aware recall@10 = |{returned r : d(q, r) <= d_10}| / 10 is taken against
  brute-force exact distances to all N rows (Numba kernel). Baselines: ``raw``
  (trajsearch default, per-feature standardised) and ``raw_global`` (raw values,
  global scale only: the encoder's starting point).

Run (about 5-10 minutes on 12 CPU threads)::

    export NUMBA_NUM_THREADS=12
    export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=12"
    python benchmarks/experiments/learned_embedding.py \\
        benchmarks/experiments/results/learned_embedding.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import faiss
import jax
import jax.numpy as jnp
import numpy as np
from numba import get_num_threads

import trajsearch
from trajsearch.embeddings import EmbeddingTransformer
from trajsearch.frechet.numba import _batch

N, T, STEP = 20_000, 128, 0.2
POOL_N = 10_000
N_QUERIES = 50
POOLS = (200, 500, 2000)
K = 10
HIDDEN = 256
STEPS = int(os.environ.get("LEARNED_EMBEDDING_STEPS", "3000"))
BATCH_ANCHORS = 64
SAMPLES_PER_ANCHOR = 64
LR = 1e-3
TAU = 0.05
KL_WEIGHT = 1.0


# ---------------------------------------------------------------- data generators
def random_walks(rng: np.random.Generator, n: int) -> np.ndarray:
    return np.cumsum(rng.normal(0, STEP, size=(n, T)), axis=1).astype(np.float32)


def ar1_walks(rng: np.random.Generator, n: int, phi: float = 0.95) -> np.ndarray:
    innovations = rng.normal(0, STEP * np.sqrt(1 - phi**2), size=(n, T))
    increments = np.empty((n, T))
    increments[:, 0] = rng.normal(0, STEP, size=n)
    for t in range(1, T):
        increments[:, t] = phi * increments[:, t - 1] + innovations[:, t]
    return np.cumsum(increments, axis=1).astype(np.float32)


def znorm_walks(rng: np.random.Generator, n: int) -> np.ndarray:
    x = random_walks(rng, n)
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return ((x - mean) / np.maximum(std, 1e-6)).astype(np.float32)


GENERATORS = {"random_walk": random_walks, "ar1_smooth": ar1_walks, "znorm_walk": znorm_walks}


def make_queries(rng: np.random.Generator, db: np.ndarray, generator) -> np.ndarray:
    noise = 0.25 * float(np.diff(db, axis=1).std())
    rows = rng.choice(len(db), N_QUERIES // 2, replace=False)
    perturbed = db[rows] + rng.normal(0, noise, size=(len(rows), T)).astype(np.float32)
    fresh = generator(rng, N_QUERIES - len(rows))
    return np.concatenate([perturbed, fresh]).astype(np.float32)


# ---------------------------------------------------------------- exact distances
def exact_to_all(queries: np.ndarray, db: np.ndarray) -> np.ndarray:
    """Exact discrete Fréchet distances, shape (len(queries), len(db))."""
    x = np.ascontiguousarray(db[:, :, None], dtype=np.float64)
    return np.stack(
        [_batch(np.ascontiguousarray(q[:, None], dtype=np.float64), x) for q in queries]
    )


def exact_rows(anchor: np.ndarray, db: np.ndarray, ids: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(db[ids][:, :, None], dtype=np.float64)
    return _batch(np.ascontiguousarray(anchor[:, None], dtype=np.float64), x)


# ---------------------------------------------------------------- encoder (JAX)
def init_params(key: jax.Array) -> dict[str, jax.Array]:
    sizes = [(T, HIDDEN), (HIDDEN, HIDDEN), (HIDDEN, T)]
    params = {}
    keys = jax.random.split(key, len(sizes))
    for i, ((fan_in, fan_out), k) in enumerate(zip(sizes, keys, strict=True)):
        scale = np.sqrt(2.0 / fan_in) * (0.01 if i == len(sizes) - 1 else 1.0)
        params[f"w{i}"] = scale * jax.random.normal(k, (fan_in, fan_out), dtype=jnp.float32)
        params[f"b{i}"] = jnp.zeros((fan_out,), dtype=jnp.float32)
    return params


def encode(params: dict[str, jax.Array], x: jax.Array) -> jax.Array:
    h = jax.nn.gelu(x @ params["w0"] + params["b0"])
    h = jax.nn.gelu(h @ params["w1"] + params["b1"])
    return x + h @ params["w2"] + params["b2"]


encode_jit = jax.jit(encode)


def loss_fn(params, pool, anchors, anchor_ids, cand_ids, dists):
    fa = encode(params, anchors[anchor_ids])  # (B, F)
    fc = encode(params, pool[cand_ids])  # (B, M, F)
    e = jnp.sqrt(jnp.sum((fa[:, None, :] - fc) ** 2, axis=-1) + 1e-8)
    eps = 1e-3
    # FAISS ranks are invariant to a global scale of the embedding, so both terms are
    # scale-free: the log-ratio is centred, and each softmax uses its own scale.
    log_ratio = jnp.log(e + eps) - jnp.log(dists + eps)
    regression = jnp.mean((log_ratio - jnp.mean(log_ratio)) ** 2)
    tau_d = TAU * jnp.mean(dists, axis=1, keepdims=True)
    tau_e = TAU * jax.lax.stop_gradient(jnp.mean(e, axis=1, keepdims=True))
    target = jax.nn.softmax(-dists / tau_d, axis=1)
    log_pred = jax.nn.log_softmax(-e / tau_e, axis=1)
    kl = jnp.mean(jnp.sum(target * (jnp.log(target + 1e-12) - log_pred), axis=1))
    return regression + KL_WEIGHT * kl, (regression, kl)


@jax.jit
def adam_step(params, m, v, step, lr, pool, anchors, anchor_ids, cand_ids, dists):
    (loss, parts), grads = jax.value_and_grad(loss_fn, has_aux=True)(
        params, pool, anchors, anchor_ids, cand_ids, dists
    )
    b1, b2 = 0.9, 0.999
    m = jax.tree_util.tree_map(lambda a, g: b1 * a + (1 - b1) * g, m, grads)
    v = jax.tree_util.tree_map(lambda a, g: b2 * a + (1 - b2) * g * g, v, grads)
    mhat = jax.tree_util.tree_map(lambda a: a / (1 - b1**step), m)
    vhat = jax.tree_util.tree_map(lambda a: a / (1 - b2**step), v)
    params = jax.tree_util.tree_map(
        lambda p, a, b: p - lr * a / (jnp.sqrt(b) + 1e-8), params, mhat, vhat
    )
    return params, m, v, loss, parts


# ---------------------------------------------------------------- supervision
def global_scale(db: np.ndarray) -> tuple[float, float]:
    return float(db.mean()), float(db.std())


def raw_topk(index_data: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    transformer = EmbeddingTransformer(method="raw")
    index = faiss.IndexFlatL2(T)
    index.add(transformer.fit_transform(index_data[:, :, None]))
    _, ids = index.search(transformer.transform(queries[:, :, None]), k)
    return ids


def supervision(regime: str, pool: np.ndarray, rng: np.random.Generator):
    """Return anchors, candidate ids (A, C), exact distances (A, C) and the count."""
    n_anchors = 4000 if regime == "cheap" else 1000
    half = n_anchors // 2
    noise = 0.25 * STEP
    rows = rng.choice(len(pool), half, replace=False)
    anchors = np.concatenate(
        [
            pool[rows] + rng.normal(0, noise, size=(half, T)).astype(np.float32),
            random_walks(rng, n_anchors - half),
        ]
    ).astype(np.float32)
    start = time.perf_counter()
    if regime == "cheap":
        near = raw_topk(pool, anchors, 50)
        rand = rng.integers(0, len(pool), size=(n_anchors, 50))
        cand = np.concatenate([near, rand], axis=1)
        dists = np.stack([exact_rows(a, pool, c) for a, c in zip(anchors, cand, strict=True)])
        count = int(cand.size)
    else:
        full = exact_to_all(anchors, pool)
        count = int(full.size)
        near = np.argsort(full, axis=1, kind="stable")[:, :100]
        raw_near = raw_topk(pool, anchors, 100)
        rand = rng.integers(0, len(pool), size=(n_anchors, 200))
        cand = np.concatenate([near, raw_near, rand], axis=1)
        dists = np.take_along_axis(full, cand, axis=1)
    seconds = time.perf_counter() - start
    return anchors, cand.astype(np.int32), dists.astype(np.float32), count, seconds


def train(regime: str, pool_raw: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    anchors_raw, cand, dists, count, sup_seconds = supervision(regime, pool_raw, rng)
    mu, sd = global_scale(pool_raw)
    pool = jnp.asarray((pool_raw - mu) / sd)
    anchors = jnp.asarray((anchors_raw - mu) / sd)
    dists_scaled = dists / sd  # Fréchet distance scales with the data
    n_anchors = len(anchors_raw)
    val = rng.choice(n_anchors, n_anchors // 10, replace=False)
    train_ids = np.setdiff1d(np.arange(n_anchors), val)

    params = init_params(jax.random.PRNGKey(seed))
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)

    def sample(ids: np.ndarray, size: int):
        a = rng.choice(ids, size, replace=len(ids) < size)
        cols = rng.integers(0, cand.shape[1], size=(size, SAMPLES_PER_ANCHOR))
        return (
            jnp.asarray(a),
            jnp.asarray(np.take_along_axis(cand[a], cols, axis=1)),
            jnp.asarray(np.take_along_axis(dists_scaled[a], cols, axis=1)),
        )

    def val_loss(p):
        a, c, d = sample(val, len(val))
        return [float(x) for x in loss_fn(p, pool, anchors, a, c, d)[1]]

    history = [{"step": 0, "val_regression": val_loss(params)[0], "val_kl": val_loss(params)[1]}]
    start = time.perf_counter()
    for step in range(1, STEPS + 1):
        lr = LR * 0.5 * (1 + np.cos(np.pi * step / STEPS))
        a, c, d = sample(train_ids, BATCH_ANCHORS)
        params, m, v, loss, _ = adam_step(
            params, m, v, jnp.float32(step), jnp.float32(lr), pool, anchors, a, c, d
        )
        if step % 500 == 0:
            vr, vk = val_loss(params)
            history.append({"step": step, "train_loss": float(loss), "val_regression": vr})
            history[-1]["val_kl"] = vk
            print(f"  [{regime}] step {step} loss {float(loss):.4f} val reg {vr:.4f} kl {vk:.4f}")
    jax.block_until_ready(params)
    train_seconds = time.perf_counter() - start
    info = {
        "regime": regime,
        "anchors": n_anchors,
        "candidates_per_anchor": int(cand.shape[1]),
        "exact_distances": count,
        "supervision_seconds": sup_seconds,
        "train_seconds": train_seconds,
        "history": history,
    }
    return params, info


# ---------------------------------------------------------------- evaluation
def learned_embed(params, x: np.ndarray, mu: float, sd: float) -> np.ndarray:
    out = [
        np.asarray(encode_jit(params, jnp.asarray((x[i : i + 4096] - mu) / sd)))
        for i in range(0, len(x), 4096)
    ]
    return np.ascontiguousarray(np.concatenate(out), dtype=np.float32)


def recall_table(db_emb: np.ndarray, q_emb: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    index = faiss.IndexFlatL2(db_emb.shape[1])
    index.add(db_emb)
    _, ids = index.search(q_emb, max(POOLS))
    d10 = np.sort(truth, axis=1)[:, K - 1]
    result = {}
    for pool in POOLS:
        recalls = []
        for qi in range(len(truth)):
            cand = ids[qi, :pool]
            exact = truth[qi, cand]
            returned = cand[np.lexsort((cand, exact))[:K]]
            recalls.append(np.sum(truth[qi, returned] <= d10[qi]) / K)
        recalls = np.asarray(recalls)
        half = len(recalls) // 2
        result[str(pool)] = {
            "all": float(recalls.mean()),
            "perturbed": float(recalls[:half].mean()),
            "fresh": float(recalls[half:].mean()),
        }
    return result


def per_query_seconds(fn, queries: np.ndarray) -> float:
    fn(queries[:1])
    times = []
    for q in queries:
        start = time.perf_counter()
        fn(q[None])
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def main(path: str) -> None:
    pool_raw = random_walks(np.random.default_rng(1001), POOL_N)
    models = {}
    out: dict = {
        "version": trajsearch.__version__,
        "settings": {
            "N": N,
            "T": T,
            "D": 1,
            "queries_per_set": N_QUERIES,
            "pools": list(POOLS),
            "k": K,
            "training_pool": POOL_N,
            "hidden": HIDDEN,
            "steps": STEPS,
            "batch_anchors": BATCH_ANCHORS,
            "samples_per_anchor": SAMPLES_PER_ANCHOR,
            "lr": LR,
            "tau": TAU,
            "kl_weight": KL_WEIGHT,
            "numba_threads": get_num_threads(),
        },
        "training": {},
        "sets": {},
    }
    for regime, seed in (("cheap", 11), ("full", 12)):
        print(f"training {regime}")
        params, info = train(regime, pool_raw, seed)
        info["parameters"] = int(sum(p.size for p in jax.tree_util.tree_leaves(params)))
        models[f"learned_{regime}"] = params
        out["training"][regime] = info

    for set_seed, (name, generator) in enumerate(GENERATORS.items()):
        print(f"evaluating {name}")
        db = generator(np.random.default_rng(42 + set_seed), N)
        queries = make_queries(np.random.default_rng(7 + set_seed), db, generator)
        start = time.perf_counter()
        truth = exact_to_all(queries, db)
        truth_seconds = time.perf_counter() - start
        entry: dict = {"ground_truth_seconds": truth_seconds, "recall_at_10": {}}
        timings = {}

        raw = EmbeddingTransformer(method="raw")
        entry["recall_at_10"]["raw"] = recall_table(
            raw.fit_transform(db[:, :, None]), raw.transform(queries[:, :, None]), truth
        )
        timings["raw"] = per_query_seconds(lambda q, e=raw: e.transform(q[:, :, None]), queries)
        mu, sd = global_scale(db)
        entry["recall_at_10"]["raw_global"] = recall_table(
            np.ascontiguousarray((db - mu) / sd), np.ascontiguousarray((queries - mu) / sd), truth
        )
        for label, params in models.items():
            entry["recall_at_10"][label] = recall_table(
                learned_embed(params, db, mu, sd), learned_embed(params, queries, mu, sd), truth
            )
            timings[label] = per_query_seconds(
                lambda q, p=params, m=mu, s=sd: learned_embed(p, q, m, s), queries
            )
        entry["embed_seconds_per_query"] = timings
        out["sets"][name] = entry
        for label, table in entry["recall_at_10"].items():
            row = "  ".join(f"{p}:{table[str(p)]['all']:.3f}" for p in POOLS)
            print(f"  {label:14s} {row}")

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(out, handle, indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "learned_embedding.json")
