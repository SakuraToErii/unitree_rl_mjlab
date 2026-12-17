# Repo Instructions

- Verify changes: `uv run pytest -q` (or `.venv/bin/pytest -q`) and `ruff check src/ scripts/ tests/`
- List tasks: `uv run python scripts/list_envs.py`
- CLI uses `mjlab.TYRO_FLAGS` (`FlagConversionOff`: pass explicit `True`/`False`).
- `deploy/` C++ is PD (`JointPositionAction`), not 0-PD torque ONNX.
- Do not start long GPU training runs or kill running training processes unless asked.
