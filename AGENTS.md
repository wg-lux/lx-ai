# Agent guide: lx-ai

lx-ai trains and runs image-classification models on data managed by
`endoreg-db`. It is part of the [lx ecosystem](https://github.com/wg-lux/lx-ecosystem)
(layer: applications; depends on `endoreg-db` and `lx-dtypes`). Shared
clinical/storage behaviour belongs to `endoreg-db`; knowledge-base schemas
belong to `lx-dtypes`. Do not copy their logic here.

## Before editing

1. Read `README.md` and `LX_AI_Development_and_Production_Guide.md` for the
   area you change, and inspect call sites and tests.
2. State the files you will change and what stays unchanged.
3. Work on a branch from `prototype` and open the pull request against
   `prototype` ([BRANCHING.md](BRANCHING.md)). Never push to `main`.

## Rules

- `endoreg-db` and `lx-dtypes` come from PyPI at the pinned versions. Do not
  add submodules, uv workspaces or path sources for them.
- Media from `endoreg-db` is ciphertext at rest. Never pass a raw storage path
  to a model loader or image parser; use the existing materialization helpers
  in `lx_ai/integrations/endoreg_db/media/`, which decrypt in a bounded scope.
- Prefer the public `endoreg-db` API. Calls to its private helpers in
  `legacy_bridge.py` break on upgrades; do not add new ones.
- No patient data, credentials, checkpoints or local paths in code, tests,
  fixtures, logs or docs. Tests use synthetic data.
- Fail loudly on inconsistent configuration; no silent fallbacks.
- Documentation is in English.

## Checks

```bash
uv sync --locked --all-extras --dev
uv lock --check
uv run ruff check . && uv run ruff format --check .
uv run pytest -m "not localfiles"          # coverage gate 70 %
uv run mypy lx_ai                          # not yet blocking in CI
```

Releases are `v<X.Y.Z>` tags on `main` matching `pyproject.toml`; the tag
starts `publish.yml`. Never bump the version, tag or publish unless asked.
