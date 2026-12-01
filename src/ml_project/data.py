"""Dataset generation, caching, and DataLoader builders."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from ml_project.cache import build_remote_cache, cached_step
from ml_project.config import TrainConfig


def _print_dataset_summary(datasets: dict[str, torch.Tensor]) -> None:
    print(
        f"Datasets ready: train={len(datasets['train_features'])}, "
        f"val={len(datasets['val_features'])}, "
        f"input_dim={datasets['train_features'].shape[1]}"
    )


def prepare_datasets(config: TrainConfig) -> dict[str, torch.Tensor]:
    """Generate (or load from cache) train/val tensor splits."""

    def _compute() -> dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(config.seed)
        features = torch.randn(config.num_samples, config.input_dim, generator=generator)
        weights = torch.randn(config.input_dim, config.num_classes, generator=generator)
        logits = features @ weights + 0.25 * torch.randn(
            config.num_samples, config.num_classes, generator=generator
        )
        labels = logits.argmax(dim=1)

        val_size = max(1, int(config.num_samples * config.val_split))
        train_size = config.num_samples - val_size
        perm = torch.randperm(config.num_samples, generator=generator)
        train_idx, val_idx = perm[:train_size], perm[train_size:]

        result = {
            "train_features": features[train_idx],
            "train_labels": labels[train_idx],
            "val_features": features[val_idx],
            "val_labels": labels[val_idx],
        }
        _print_dataset_summary(result)
        return result

    remote = build_remote_cache(config.remote_cache_repo, config.remote_cache_tag)
    return cached_step(
        "prepare_datasets",
        config.data_params(),
        _compute,
        source_files=[Path(__file__)],
        cache_dir=config.cache_dir,
        use_cache=config.use_cache,
        force_recompute=config.should_recompute("prepare_datasets"),
        remote=remote,
        on_hit=_print_dataset_summary,
    )


def build_dataloaders(
    config: TrainConfig,
    datasets: dict[str, torch.Tensor] | None = None,
) -> tuple[DataLoader, DataLoader]:
    """Wrap prepared train/val tensors in PyTorch DataLoaders."""
    splits = datasets if datasets is not None else prepare_datasets(config)

    train_ds = TensorDataset(splits["train_features"], splits["train_labels"])
    val_ds = TensorDataset(splits["val_features"], splits["val_labels"])

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader
