from pathlib import Path

import pytest

from trajsearch.benchmarks import run_benchmark


def test_small_benchmark_writes_machine_readable_outputs(tmp_path: Path) -> None:
    report = run_benchmark(20, 5, 1, tmp_path, candidate_sizes=(2, 4), seed=1, index_kind="flat")
    assert report["measurement_status"] == "measured"
    assert (tmp_path / "benchmark.json").exists()
    assert (tmp_path / "benchmark.csv").exists()
    with pytest.raises(ValueError):
        run_benchmark(0, 5, output_directory=tmp_path)
