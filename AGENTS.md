# AI Coding Agent Instructions

This repository follows a **thin-notebook / modular-src** architecture designed for multi-person collaboration and remote GPU execution on Google Colab.

## Core Rules

1. **Keep notebooks thin (`notebooks/`):**
   - Notebooks are orchestrators only: environment bootstrap, config creation, calling `run_experiment()` / high-level functions, and displaying results.
   - **Never** define model architectures, datasets, training loops, or utility helpers inside `.ipynb` cells.
2. **Put all logic in `src/ml_project/`:**
   - `config.py` — typed configuration dataclasses (`TrainConfig`).
   - `data.py` — dataset generation/loading and `DataLoader` creation.
   - `model.py` — neural network modules.
   - `train.py` — training, evaluation, and `run_experiment()` orchestration.
   - `utils.py` — device detection, seeding, and environment helpers.
3. **Write tests for new logic (`tests/`):**
   - Any new pure logic, data shapes, or config validation should have unit tests runnable locally without a GPU.
4. **Keep `.ipynb` diffs clean:**
   - Do not commit cell execution outputs or execution counts; clear outputs (or rely on `nbstripout`) before committing notebook changes.
