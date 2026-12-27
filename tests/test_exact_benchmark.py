"""Smoke test of benchmarks/exact_vs_faiss.py on a small database."""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "exact_vs_faiss.py"


def _load():
    spec = importlib.util.spec_from_file_location("exact_vs_faiss", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_benchmark_smoke(tmp_path: Path) -> None:
    bench = _load()
    argv = ["--n", "300", "--length", "24", "--queries", "4", "--k", "5"]
    argv += ["--datasets", "walk", "loop", "cluster", "--candidate-k", "50", "500"]
    argv += ["--methods", "brute", "faiss-flat", "faiss-hnsw", "exact"]
    report = bench.main([*argv, "--output", str(tmp_path)], quiet=True)

    assert {"hardware", "versions", "parameters", "settings", "rows"} <= set(report)
    assert report["parameters"]["seed"] == 42
    rows = report["rows"]
    # brute + flat (50, 300) + hnsw (50, 300) + exact, per dataset; 500 is capped at N
    assert len(rows) == 3 * 6
    for row in rows:
        assert row["status"] in {"measured", "not available"}
        if row["method"].startswith("faiss"):
            assert row["candidate_k"] in {50, 300}
            # HNSW, built with threads, may return a few fewer rows than asked for
            assert row["exact_evaluations_per_query"] <= row["candidate_k"]
            if row["method"] == "faiss-flat":
                assert row["exact_evaluations_per_query"] == row["candidate_k"]
        if row["status"] == "measured":
            assert 0.0 <= row["recall_mean"] <= 1.0
            assert row["distance_ratio_mean"] >= 1.0 - 1e-9
            assert row["warm_median_seconds"] >= row["warm_min_seconds"] > 0
    for row in rows:
        if row["method"] == "brute":
            assert row["recall_mean"] == 1.0
            assert row["exact_recall_mean"] == 1.0
            assert row["distance_ratio_max"] == pytest.approx(1.0)
            assert row["exact_evaluations_per_query"] == 300
        if row["method"] == "faiss-flat" and row["candidate_k"] == 300:
            assert row["recall_mean"] == 1.0  # every row was reranked
        if row["method"] == "exact":
            assert row["status"] == "measured"
            assert row["recall_mean"] == 1.0 and row["max_distance_mismatch"] == 0.0
            assert 0 < row["exact_evaluations_per_query"] <= 300

    saved = json.loads((tmp_path / "exact_vs_faiss.json").read_text(encoding="utf-8"))
    assert len(saved["rows"]) == len(rows)
    with (tmp_path / "exact_vs_faiss.csv").open(encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == len(rows)


def test_exact_benchmark_datasets_are_deterministic_prefixes() -> None:
    bench = _load()
    small, _ = bench.make_dataset("loop", 50, 16, 2, seed=3)
    large, _ = bench.make_dataset("loop", 80, 16, 2, seed=3)
    np.testing.assert_array_equal(small, large[:50])
    np.testing.assert_array_equal(small[:, 0], small[:, -1])  # closed curves


def test_exact_benchmark_refuses_large_n(tmp_path: Path) -> None:
    bench = _load()
    with pytest.raises(SystemExit):
        bench.parse_args(["--n", "5000000", "--output", str(tmp_path)])
