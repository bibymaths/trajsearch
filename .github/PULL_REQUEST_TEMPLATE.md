## What and why

<!-- One change per PR. Link the issue if there is one: Fixes #123 -->

## How it was checked

<!-- Commands you ran and what they showed. For a performance claim: hardware, data shape,
     candidate size and how compilation was treated, from measured output. -->

## Checklist

- [ ] `uv run pytest --cov=trajsearch --cov-report=term-missing` passes, and behaviour changes have a test
- [ ] `uv run ruff check .`, `uv run ruff format --check .` and `uv run mypy src` are clean
- [ ] `uv run zensical build --strict` and `uv build` succeed
- [ ] Numerical changes are tested against `frechet_numpy`, the reference implementation
- [ ] Default results are unchanged, or the change says why and the changelog says so
- [ ] Docs, docstrings and `CHANGELOG.md` updated
