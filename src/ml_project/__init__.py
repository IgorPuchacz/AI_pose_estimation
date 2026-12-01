"""Modular ML project package orchestrated from notebooks."""

from ml_project.cache import clear_cache
from ml_project.config import TrainConfig
from ml_project.utils import get_device_info, is_colab, set_seed
from ml_project.viz import (
    format_config_summary,
    format_device_summary,
    plot_dataset_overview,
    plot_training_curves,
    summarize_datasets,
    summarize_model,
    summarize_results,
)

__all__ = [
    "TrainConfig",
    "build_model",
    "clear_cache",
    "format_config_summary",
    "format_device_summary",
    "get_device_info",
    "is_colab",
    "plot_dataset_overview",
    "plot_training_curves",
    "prepare_datasets",
    "run_experiment",
    "set_seed",
    "summarize_datasets",
    "summarize_model",
    "summarize_results",
]


def build_model(config: TrainConfig):
    """Lazily import model builder so lightweight helpers work without torch."""
    from ml_project.model import build_model as _build_model

    return _build_model(config)


def prepare_datasets(config: TrainConfig):
    """Lazily import data pipeline so lightweight helpers work without torch."""
    from ml_project.data import prepare_datasets as _prepare_datasets

    return _prepare_datasets(config)


def run_experiment(config: TrainConfig, datasets=None, *, return_details: bool = False) -> dict:
    """Lazily import training entrypoint so lightweight helpers work without torch."""
    from ml_project.train import run_experiment as _run_experiment

    return _run_experiment(config, datasets=datasets, return_details=return_details)
