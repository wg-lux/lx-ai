# Contributing

- Branch from `prototype` and open pull requests against `prototype`; see
  [BRANCHING.md](BRANCHING.md). `main` only moves through the daily promotion.
- Python version: 3.12 (see `.python-version`).
- Install: `uv sync --locked --all-extras --dev`.
- Before pushing, run what CI runs:

  ```bash
  uv lock --check
  uv run ruff check .
  uv run ruff format --check .
  uv run pytest -m "not localfiles"
  uv run mypy lx_ai   # not yet blocking in CI
  ```

## Pre-commit hooks (optional but recommended)

```bash
uv run pre-commit install
uv run pre-commit run --all-files
```

Report security issues privately as described in [SECURITY.md](SECURITY.md).
