# Contributing

Install the development environment with `uv sync --all-groups`. Before opening a pull request, run the test suite with coverage, Ruff, mypy, the documentation build, and `python -m build`.

Numerical changes should add reference comparisons against `frechet_numpy`. Performance claims must include hardware, data shape, candidate size, compilation treatment, and measured output. Keep new functionality within the trajectory-retrieval scope.
