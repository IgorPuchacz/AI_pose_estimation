# Human Pose Estimation on the Penn Action Dataset

Modular **thin-notebook / `src/`-package** setup for 2D human pose estimation on Google Colab (GPU) or locally:
- **`main.ipynb`** — single readable main notebook covering data setup, quality checks, baseline, and Experiments 0–6.
- **`src/`** — all dataset, model, training, diagnostic, and plotting code split into small, testable Python modules.
- **`tests/test_workflow.py`** — fast local unit tests (runnable without a GPU).
- **`AGENTS.md`** — conventions for AI coding agents working on this repo.

## Project Structure

```text
colab-team-workflow/
├── AGENTS.md
├── main.ipynb                    # Thin readable main notebook (21 cells)
├── pyproject.toml
├── README.md
├── src/
│   ├── __init__.py               # Public API exports
│   ├── cache.py                  # Step cache (.cache/ + optional GitHub Releases)
│   ├── config.py                 # DatasetConfig, ModelConfig, AugmentConfig, TrainConfig
│   ├── data.py                   # Penn Action dataset, Gaussian heatmaps, AugPoseDataset
│   ├── diagnostics.py            # Label/split audits + activation & gradient flow hooks
│   ├── model.py                  # ToyUNet, DeepUNet, weight initialization
│   ├── train.py                  # Masked MSE, PCK, EarlyStopping, ExperimentTracker, range_test
│   ├── utils.py                  # GPU/Colab detection, seeding, Drive dataset extraction
│   └── viz.py                    # Formatted summaries and matplotlib plots
└── tests/
    └── test_workflow.py          # Local unit tests
```

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run unit tests locally
python -m unittest discover -s tests

# (Recommended) Automatically strip notebook outputs before git commits
nbstripout --install
```

## Team Workflow (GitHub + Colab)

1. Edit Python modules in `src/` on a feature branch and verify locally with tests.
2. Open `main.ipynb` in Google Colab, set `BRANCH` in Cell 1, and run on GPU.
3. Finished experiment runs are saved automatically by `ExperimentTracker` (`<name>_s<seed>.json`, `.pt`, and `experiment_log.csv`), so re-running reloads completed experiments from disk.
4. Export reports via **File → Download → Download .ipynb** (or PDF) while keeping the committed notebook output-free.
