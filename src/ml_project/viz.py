"""Readable console summaries and matplotlib plots for orchestrator notebooks."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from torch import nn

    from ml_project.config import TrainConfig


def _format_kv_block(title: str, rows: list[tuple[str, Any]]) -> str:
    """Render an aligned key-value summary block."""
    width = max((len(label) for label, _ in rows), default=0)
    lines = [title, "-" * len(title)]
    lines.extend(f"{label:<{width}} : {value}" for label, value in rows)
    return "\n".join(lines)


def format_device_summary(device_info: dict[str, Any]) -> str:
    """Format runtime and accelerator metadata for notebook output."""
    rows: list[tuple[str, Any]] = [
        ("Runtime", "Google Colab" if device_info.get("colab") else "Local"),
        ("PyTorch", device_info.get("torch_version", "not installed")),
        ("Accelerator", f"{device_info.get('device_name', 'CPU')} ({device_info.get('device', 'cpu')})"),
    ]
    if "vram_gb" in device_info:
        rows.append(("VRAM", f"{device_info['vram_gb']} GB"))
    return _format_kv_block("Runtime Environment", rows)


def format_config_summary(config: TrainConfig) -> str:
    """Format key experiment hyperparameters for notebook output."""
    rows: list[tuple[str, Any]] = [
        ("Seed", config.seed),
        ("Dataset", f"{config.num_samples} samples, {config.input_dim} features, {config.num_classes} classes"),
        ("Split", f"val_split={config.val_split:.0%}, batch_size={config.batch_size}"),
        ("Model", f"SimpleMLP (hidden_dim={config.hidden_dim})"),
        ("Training", f"{config.epochs} epochs, lr={config.learning_rate:g}"),
        ("Cache", f"enabled={config.use_cache}, dir='{config.cache_dir}'"),
    ]
    return _format_kv_block("Experiment Configuration", rows)


def summarize_datasets(datasets: dict[str, torch.Tensor]) -> str:
    """Print and return split sizes, feature statistics, and class balance."""
    train_x, train_y = datasets["train_features"], datasets["train_labels"]
    val_x, val_y = datasets["val_features"], datasets["val_labels"]

    num_classes = int(max(train_y.max().item(), val_y.max().item())) + 1
    train_counts = [int((train_y == c).sum().item()) for c in range(num_classes)]
    val_counts = [int((val_y == c).sum().item()) for c in range(num_classes)]

    summary = _format_kv_block(
        "Dataset Summary",
        [
            ("Train split", f"{len(train_x)} samples, shape={tuple(train_x.shape)}"),
            ("Val split", f"{len(val_x)} samples, shape={tuple(val_x.shape)}"),
            ("Feature stats", f"mean={train_x.mean().item():.3f}, std={train_x.std().item():.3f}"),
            ("Train classes", train_counts),
            ("Val classes", val_counts),
        ],
    )
    print(summary)
    return summary


def summarize_model(model: nn.Module) -> str:
    """Print and return model architecture and parameter counts."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    summary = _format_kv_block(
        f"Model Summary ({type(model).__name__})",
        [
            ("Total params", f"{total_params:,}"),
            ("Trainable params", f"{trainable_params:,}"),
            ("Architecture", repr(model)),
        ],
    )
    print(summary)
    return summary


def summarize_results(
    metrics: dict[str, float],
    checkpoint_path: str | Path | None = None,
) -> str:
    """Print and return formatted final evaluation metrics."""
    rows: list[tuple[str, Any]] = [
        ("Final train loss", f"{metrics['final_train_loss']:.4f}"),
        ("Final val loss", f"{metrics['final_val_loss']:.4f}"),
        ("Best val accuracy", f"{metrics['best_val_accuracy']:.2%}"),
    ]
    if checkpoint_path is not None:
        rows.append(("Checkpoint", str(checkpoint_path)))
    summary = _format_kv_block("Final Results", rows)
    print(summary)
    return summary


def _import_pyplot():
    """Import matplotlib.pyplot lazily, returning None with a notice if unavailable."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[viz] matplotlib is not installed; skipping plot.")
        return None
    return plt


def _finalize_figure(plt_module: Any, fig: Any, *, show: bool) -> Any:
    """Apply tight layout and either render-and-close for notebooks or return the Figure."""
    fig.tight_layout()
    if show:
        plt_module.show()
        plt_module.close(fig)
        return None
    return fig


def plot_dataset_overview(datasets: dict[str, torch.Tensor], *, show: bool = True) -> Any:
    """Plot class balance and feature value distribution across train/val splits."""
    plt = _import_pyplot()
    if plt is None:
        return None

    train_x, train_y = datasets["train_features"], datasets["train_labels"]
    val_x, val_y = datasets["val_features"], datasets["val_labels"]

    num_classes = int(max(train_y.max().item(), val_y.max().item())) + 1
    classes = list(range(num_classes))
    train_counts = [int((train_y == c).sum().item()) for c in classes]
    val_counts = [int((val_y == c).sum().item()) for c in classes]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

    width = 0.38
    axes[0].bar([c - width / 2 for c in classes], train_counts, width=width, label="Train")
    axes[0].bar([c + width / 2 for c in classes], val_counts, width=width, label="Val")
    axes[0].set_title("Class Distribution")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Samples")
    axes[0].set_xticks(classes)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    axes[1].hist(train_x.reshape(-1).tolist(), bins=35, alpha=0.65, density=True, label="Train")
    axes[1].hist(val_x.reshape(-1).tolist(), bins=35, alpha=0.65, density=True, label="Val")
    axes[1].set_title("Feature Value Distribution")
    axes[1].set_xlabel("Feature value")
    axes[1].set_ylabel("Density")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    return _finalize_figure(plt, fig, show=show)


def plot_training_curves(
    history: list[dict[str, float | int]],
    *,
    show: bool = True,
) -> Any:
    """Plot train/val loss and validation accuracy over training epochs."""
    if not history:
        print("[viz] Empty training history; skipping plot.")
        return None

    plt = _import_pyplot()
    if plt is None:
        return None

    epochs = [int(entry["epoch"]) for entry in history]
    train_losses = [float(entry["train_loss"]) for entry in history]
    val_losses = [float(entry["val_loss"]) for entry in history]
    val_accs = [float(entry["val_acc"]) * 100.0 for entry in history]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

    axes[0].plot(epochs, train_losses, marker="o", label="Train loss")
    axes[0].plot(epochs, val_losses, marker="s", label="Val loss")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_xticks(epochs)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    best_idx = max(range(len(val_accs)), key=val_accs.__getitem__)
    axes[1].plot(epochs, val_accs, marker="o", color="tab:green", label="Val accuracy")
    axes[1].scatter([epochs[best_idx]], [val_accs[best_idx]], color="tab:red", zorder=5, label=f"Best ({val_accs[best_idx]:.2f}%)")
    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_xticks(epochs)
    axes[1].set_ylim(0, 105)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    return _finalize_figure(plt, fig, show=show)
