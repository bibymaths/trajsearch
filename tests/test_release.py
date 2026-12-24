"""Release metadata: the version is single-sourced and recorded where it is promised."""

import json

import numpy as np
import pytest

import trajsearch
from trajsearch import TrajectorySearch
from trajsearch.cli import main


def test_saved_metadata_records_package_version(tmp_path):
    data = np.random.default_rng(0).normal(size=(40, 16)).astype(np.float32)
    engine = TrajectorySearch(faiss_index="flat", candidate_k=10, backend="numpy").fit(data)
    engine.save(tmp_path / "idx")
    metadata = json.loads((tmp_path / "idx" / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["package_version"] == trajsearch.__version__


def test_cli_reports_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"trajsearch {trajsearch.__version__}"
