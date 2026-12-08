# Implementation Log

What was implemented, why, what went wrong, and what comes next.
Newest entries go at the top.

<!--
Entry template (copy above the latest entry):

## YYYY-MM-DD – Short title

**Done**
-

**Decisions**
- Decision – reason

**Issues / open questions**
-

**Results**
- Metric / observation (link to outputs/ or plots if relevant)

**Next**
-
-->

## 2026-12-08 – Project setup

**Done**
- Set up the repository structure: `src/va4mr/` package, `scripts/`, `configs/`, `notebooks/`, `tests/`, `docs/`.
- Added `pyproject.toml` so the package can be installed with `pip install -e ".[dev]"`.
- Added an import test (`tests/test_import.py`).

**Decisions**
- Used a `src/` layout, so code is tested against the installed package and not against whatever is in the working directory.
- Kept `data/` and `outputs/` out of git, along with model weights (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`). Datasets and checkpoints are too large for git.

**Issues / open questions**
- If ROS Jazzy is sourced, its `PYTHONPATH` makes pytest load a ROS plugin, which fails with `No module named 'yaml'`.
  Workaround: run `env -u PYTHONPATH pytest`, or use a terminal where ROS isn't sourced.

**Next**
- Add dependencies to `pyproject.toml`.
- Add datasets to `data/` and write the first data-loading code.
