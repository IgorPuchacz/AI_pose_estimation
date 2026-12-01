"""Training loop, validation, and cached experiment entrypoint."""

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

import ml_project.data as data_module
import ml_project.model as model_module
from ml_project.cache import build_remote_cache, cached_step
from ml_project.config import TrainConfig
from ml_project.data import build_dataloaders, prepare_datasets
from ml_project.model import build_model
from ml_project.utils import ensure_dir, get_torch_device, set_seed


def _format_epoch_log(
    epoch: int,
    total_epochs: int,
    train_loss: float,
    val_loss: float,
    val_acc: float,
) -> str:
    return (
        f"[Epoch {epoch:02d}/{total_epochs:02d}] "
        f"train_loss={train_loss:.4f} "
        f"val_loss={val_loss:.4f} "
        f"val_acc={val_acc:.2%}"
    )


def _replay_training_logs(payload: dict[str, Any], total_epochs: int) -> None:
    """Print cached epoch metrics so exported notebooks preserve full output."""
    for entry in payload.get("history", []):
        print(
            _format_epoch_log(
                entry["epoch"],
                total_epochs,
                entry["train_loss"],
                entry["val_loss"],
                entry["val_acc"],
            )
        )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Run one training epoch and return mean loss."""
    model.train()
    total_loss = 0.0
    total_items = 0

    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        batch_len = x.size(0)
        total_loss += loss.item() * batch_len
        total_items += batch_len

    return total_loss / max(1, total_items)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate model on validation loader and return (loss, accuracy)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total_items = 0

    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)

        batch_len = x.size(0)
        total_loss += loss.item() * batch_len
        correct += (logits.argmax(dim=1) == y).sum().item()
        total_items += batch_len

    mean_loss = total_loss / max(1, total_items)
    accuracy = correct / max(1, total_items)
    return mean_loss, accuracy


def run_experiment(
    config: TrainConfig,
    datasets: dict[str, torch.Tensor] | None = None,
    *,
    return_details: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end training (with step caching) and return summary metrics or full details."""
    prepared = datasets if datasets is not None else prepare_datasets(config)

    def _compute_train() -> dict[str, Any]:
        set_seed(config.seed)
        device = get_torch_device()
        train_loader, val_loader = build_dataloaders(config, datasets=prepared)

        model = build_model(config).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

        best_val_acc = 0.0
        final_train_loss = 0.0
        final_val_loss = 0.0
        history: list[dict[str, float | int]] = []

        for epoch in range(1, config.epochs + 1):
            final_train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            final_val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            best_val_acc = max(best_val_acc, val_acc)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": final_train_loss,
                    "val_loss": final_val_loss,
                    "val_acc": val_acc,
                }
            )
            print(_format_epoch_log(epoch, config.epochs, final_train_loss, final_val_loss, val_acc))

        cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        return {
            "metrics": {
                "final_train_loss": round(final_train_loss, 4),
                "final_val_loss": round(final_val_loss, 4),
                "best_val_accuracy": round(best_val_acc, 4),
            },
            "history": history,
            "model_state_dict": cpu_state,
        }

    remote = build_remote_cache(config.remote_cache_repo, config.remote_cache_tag)
    payload = cached_step(
        "train_model",
        config.train_params(),
        _compute_train,
        source_files=[Path(__file__), Path(model_module.__file__), Path(data_module.__file__)],
        cache_dir=config.cache_dir,
        use_cache=config.use_cache,
        force_recompute=config.should_recompute("train_model"),
        remote=remote,
        on_hit=lambda cached: _replay_training_logs(cached, config.epochs),
    )

    ckpt_dir = ensure_dir(config.checkpoint_dir)
    ckpt_path = Path(ckpt_dir) / "model_last.pt"
    torch.save(
        {"model_state_dict": payload["model_state_dict"], "config": config.to_dict()},
        ckpt_path,
    )
    if return_details:
        return {
            "metrics": payload["metrics"],
            "history": payload["history"],
            "checkpoint_path": str(ckpt_path),
        }
    return payload["metrics"]
