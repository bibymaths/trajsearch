# Contributing

Run the complete local validation before submitting changes:

```bash
uv run pytest --cov=trajsearch --cov-report=term-missing
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run zensical build --strict
uv run python -m build
```

Numerical changes require tests against `frechet_numpy`. Performance reports must separate compilation from steady state and must distinguish measured timings from memory estimates.
