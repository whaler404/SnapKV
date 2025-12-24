# Repository Guidelines

## Project Structure & Module Organization
- Core library code lives under `snapkv/`, with `snapkv/monkeypatch/` providing the SnapKV hooks for Llama, Mistral, and Mixtral.
- Experimental scripts and evaluation setups are under `experiments/` (for example LongBench runs), and figures/assets under `assets/`.
- Example usage and exploratory workflows are kept in `notebooks/` (see `notebooks/example.ipynb` for a minimal integration demo).

## Build, Test, and Development Commands
- Install in editable mode for local development: `pip install -e .` (or `pip install -e .[train]` to include training extras).
- After installation you should be able to `python -c "from snapkv.monkeypatch.monkeypatch import replace_mistral"` without errors.
- There is currently no centralized CLI; most work is done through Python scripts, notebooks, or downstream projects that import `snapkv`.

## Coding Style & Naming Conventions
- Use Python 3.9+ with 4-space indentation and standard PEP 8 style; keep lines reasonably short (~88 characters).
- Prefer descriptive function and variable names (`replace_mistral`, `check_version`) rather than abbreviations.
- When adding new modules, place general utilities in `snapkv/monkeypatch/` or a clearly named subpackage; avoid duplicating logic across experiments and library code.

## Testing Guidelines
- The project does not yet have a full test suite; when contributing new features, add small, focused tests or validation scripts where appropriate.
- Prefer `pytest`-style tests placed in a `tests/` directory or alongside experimental scripts, and document how to run them in the PR description.
- For behavior that depends on specific `transformers` versions, include minimal smoke tests that exercise the monkeypatched models.

## Commit & Pull Request Guidelines
- Follow the existing history: short, focused commit messages (e.g., `yl: fix a bug` or `add longbench config`); keep one logical change per commit.
- For pull requests, include: a brief summary, key implementation details, any API changes, how you validated the change (commands or notebooks), and links to relevant issues or papers when applicable.
- Prefer smaller, reviewable PRs over large, multi-purpose changes; note any backward-compatibility or performance implications explicitly.

## Architecture & Configuration Notes
- SnapKV integrates by monkeypatching `transformers` model classes at import time; be careful to keep version checks and warnings accurate.
- If you modify configuration or add new model families, extend the existing patterns in `snapkv/monkeypatch/` and update `README.md` with usage instructions.

