"""Modular ML project package orchestrated from notebooks."""

from ml_project.cache import clear_cache
from ml_project.config import TrainConfig
from ml_project.utils import get_device_info, is_colab, set_seed

__all__ = [
    "TrainConfig",
    "clear_cache",
    "get_device_info",
    "is_colab",
    "prepare_datasets",
    "run_experiment",
    "set_seed",
]


def prepare_datasets(config: TrainConfig):
    """Lazily import data pipeline so lightweight helpers work without torch."""
    from ml_project.data import prepare_datasets as _prepare_datasets

    return _prepare_datasets(config)


def run_experiment(config: TrainConfig, datasets=None) -> dict[str, float]:
    """Lazily import training entrypoint so lightweight helpers work without torch."""
    from ml_project.train import run_experiment as _run_experiment

    return _run_experiment(config, datasets=datasets)
