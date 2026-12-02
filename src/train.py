"""Loss functions, PCK metrics, training loop, early stopping, LR range test, and experiment tracking."""

from __future__ import annotations

import copy
import itertools
import json
import math
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.model import build_model
from src.utils import ensure_dir, get_torch_device, log_progress, progress, set_seed

_PREFIX_RE = re.compile(r"^\d+_(?P<base>.+)$")


def _strip_exp_prefix(name: str) -> str | None:
    """Return unprefixed legacy name for `'07_A1_flip'` -> `'A1_flip'`, or None if unprefixed.

    Temporary backward-compatibility helper for migrating unprefixed Drive files in place.
    """
    match = _PREFIX_RE.match(name)
    return match.group("base") if match else None


def heatmap_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked MSE over spatial heatmaps.

    - `pred`, `target`: `(B, J, H, W)`
    - `mask`: `(B, J)` with `1.0` for valid joints and `0.0` for invisible/out-of-frame joints.
    """
    m = mask.view(*mask.shape, 1, 1)
    hw = pred.shape[-2] * pred.shape[-1]
    return (((pred - target) ** 2) * m).sum() / (m.sum() * hw).clamp(min=1)


def decode(hm: torch.Tensor, stride: int, *, subpixel: bool = False) -> torch.Tensor:
    """Decode `(B, J, H, W)` heatmaps into `(B, J, 2)` input-pixel `(x, y)` coordinates.

    When `subpixel=True`, applies a 0.25-pixel shift toward the higher neighbor along x and y
    (classic Newell/SimpleBaseline peak refinement) to reduce grid quantization error.
    """
    b, j, h, w = hm.shape
    idx = hm.flatten(2).argmax(-1)
    xs = (idx % w).float()
    ys = (idx // w).float()

    if subpixel and h > 2 and w > 2:
        ix = idx % w
        iy = idx // w
        batch_idx = torch.arange(b, device=hm.device)[:, None].expand(b, j)
        joint_idx = torch.arange(j, device=hm.device)[None, :].expand(b, j)

        x_left = (ix - 1).clamp(min=0)
        x_right = (ix + 1).clamp(max=w - 1)
        y_up = (iy - 1).clamp(min=0)
        y_down = (iy + 1).clamp(max=h - 1)

        dx = torch.sign(hm[batch_idx, joint_idx, iy, x_right] - hm[batch_idx, joint_idx, iy, x_left]) * 0.25
        dy = torch.sign(hm[batch_idx, joint_idx, y_down, ix] - hm[batch_idx, joint_idx, y_up, ix]) * 0.25
        interior_x = (ix > 0) & (ix < w - 1)
        interior_y = (iy > 0) & (iy < h - 1)
        xs = xs + torch.where(interior_x, dx, torch.zeros_like(dx))
        ys = ys + torch.where(interior_y, dy, torch.zeros_like(dy))

    return torch.stack([xs, ys], dim=-1) * stride


def pck_counts(
    pred: torch.Tensor,
    xy: torch.Tensor,
    mask: torch.Tensor,
    ref: torch.Tensor,
    alpha: float = 0.2,
) -> tuple[int, int]:
    """Return `(n_correct, n_total)` for PCK@alpha, excluding frames with NaN `ref`."""
    valid = torch.isfinite(ref)
    m = (mask > 0) & valid[:, None]
    ref_safe = torch.where(valid, ref, torch.ones_like(ref))
    dist = (pred - xy).norm(dim=-1)
    correct = (dist <= alpha * ref_safe[:, None]) & m
    return int(correct.sum()), int(m.sum())


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    *,
    alphas: Sequence[float] = (0.2, 0.1),
    subpixel: bool = False,
    device: torch.device | str | None = None,
    verbose: bool = False,
    show_progress: bool = True,
    desc: str = "Evaluating",
) -> dict[str, Any]:
    """Evaluate a pose model and return validation loss and PCK@alpha statistics."""
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model.eval()

    loss_sum, n_batches = 0.0, 0
    correct = {a: 0 for a in alphas}
    total = {a: 0 for a in alphas}

    with progress(loader, desc=desc, unit="batch", leave=False, disable=not show_progress) as bar:
        for batch_idx, (img, hm, mask, xy, ref) in enumerate(bar):
            if verbose and batch_idx % 10 == 0:
                log_progress(f"  Evaluating batch {batch_idx + 1}/{len(loader)}...")

            img, hm, mask, xy, ref = (t.to(dev, non_blocking=True) for t in (img, hm, mask, xy, ref))
            out = model(img)

            loss_sum += heatmap_loss(out, hm, mask).item()
            n_batches += 1

            pred = decode(out, model.stride, subpixel=subpixel)
            for a in alphas:
                c, t = pck_counts(pred, xy, mask, ref, a)
                correct[a] += c
                total[a] += t

    res: dict[str, Any] = {"loss": loss_sum / max(n_batches, 1)}
    for a in alphas:
        res[f"pck@{a}"] = correct[a] / max(total[a], 1)
        res[f"correct@{a}"] = correct[a]
        res[f"total@{a}"] = total[a]
    return res


def _as_model_list(model_or_models: nn.Module | Sequence[nn.Module]) -> list[nn.Module]:
    if isinstance(model_or_models, nn.Module):
        return [model_or_models]
    models = list(model_or_models)
    if not models:
        raise ValueError("At least one model is required")
    return models


@torch.no_grad()
def evaluate_ensemble(
    models: Sequence[nn.Module],
    loader: DataLoader,
    *,
    alphas: Sequence[float] = (0.2, 0.1),
    subpixel: bool = False,
    device: torch.device | str | None = None,
    show_progress: bool = True,
    desc: str = "Evaluating ensemble",
) -> dict[str, Any]:
    """Evaluate a heatmap-averaging ensemble of models on `loader`."""
    model_list = _as_model_list(models)
    dev = torch.device(device) if device is not None else next(model_list[0].parameters()).device
    stride = model_list[0].stride
    for m in model_list:
        m.eval()

    loss_sum, n_batches = 0.0, 0
    correct = {a: 0 for a in alphas}
    total = {a: 0 for a in alphas}

    with progress(loader, desc=desc, unit="batch", leave=False, disable=not show_progress) as bar:
        for img, hm, mask, xy, ref in bar:
            img, hm, mask, xy, ref = (t.to(dev, non_blocking=True) for t in (img, hm, mask, xy, ref))
            out_avg = sum(m(img) for m in model_list) / len(model_list)

            loss_sum += heatmap_loss(out_avg, hm, mask).item()
            n_batches += 1

            pred = decode(out_avg, stride, subpixel=subpixel)
            for a in alphas:
                c, t = pck_counts(pred, xy, mask, ref, a)
                correct[a] += c
                total[a] += t

    res: dict[str, Any] = {"loss": loss_sum / max(n_batches, 1), "n_models": len(model_list)}
    for a in alphas:
        res[f"pck@{a}"] = correct[a] / max(total[a], 1)
        res[f"correct@{a}"] = correct[a]
        res[f"total@{a}"] = total[a]
    return res


@torch.no_grad()
def evaluate_per_joint_pck(
    model_or_models: nn.Module | Sequence[nn.Module],
    loader: DataLoader,
    *,
    alphas: Sequence[float] = (0.2, 0.1),
    subpixel: bool = False,
    device: torch.device | str | None = None,
    show_progress: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """Compute per-joint PCK@alpha across all 13 Penn Action joints for a model or ensemble."""
    from src.data import JOINT_NAMES

    model_list = _as_model_list(model_or_models)
    dev = torch.device(device) if device is not None else next(model_list[0].parameters()).device
    stride = model_list[0].stride
    for m in model_list:
        m.eval()

    n_joints = len(JOINT_NAMES)
    correct = {a: np.zeros(n_joints, dtype=np.int64) for a in alphas}
    total = {a: np.zeros(n_joints, dtype=np.int64) for a in alphas}

    with progress(loader, desc="Per-joint PCK", unit="batch", leave=False, disable=not show_progress) as bar:
        for img, _, mask, xy, ref in bar:
            img, mask, xy, ref = (t.to(dev, non_blocking=True) for t in (img, mask, xy, ref))
            out = sum(m(img) for m in model_list) / len(model_list)
            pred = decode(out, stride, subpixel=subpixel)

            valid = torch.isfinite(ref)
            m_valid = (mask > 0) & valid[:, None]
            ref_safe = torch.where(valid, ref, torch.ones_like(ref))
            dist = (pred - xy).norm(dim=-1)

            tot_batch = m_valid.sum(dim=0).cpu().numpy()
            for a in alphas:
                c_batch = ((dist <= a * ref_safe[:, None]) & m_valid).sum(dim=0).cpu().numpy()
                correct[a] += c_batch
                total[a] += tot_batch

    result: dict[str, Any] = {"joint_names": list(JOINT_NAMES)}
    for a in alphas:
        rates = correct[a] / np.maximum(total[a], 1)
        result[f"pck@{a}"] = rates.tolist()
        result[f"total@{a}"] = total[a].tolist()

    if verbose:
        print("=" * 60)
        print("PER-JOINT PCK BREAKDOWN")
        print("=" * 60)
        print(f"  {'Joint':<12}" + "".join(f" {'PCK@' + str(a):>10}" for a in alphas) + f" {'Count':>8}")
        print("-" * 60)
        for j, name in enumerate(JOINT_NAMES):
            cols = "".join(f" {result[f'pck@{a}'][j] * 100:9.1f}%" for a in alphas)
            print(f"  {name:<12}{cols} {total[alphas[0]][j]:8d}")
        print("=" * 60)
    return result


@torch.no_grad()
def collect_frame_predictions(
    model_or_models: nn.Module | Sequence[nn.Module],
    dataset,
    *,
    max_samples: int | None = None,
    subpixel: bool = False,
    device: torch.device | str | None = None,
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Run inference on `dataset` and return per-frame records sorted by mean normalized error."""
    model_list = _as_model_list(model_or_models)
    dev = torch.device(device) if device is not None else next(model_list[0].parameters()).device
    stride = model_list[0].stride
    for m in model_list:
        m.eval()

    n_items = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    records: list[dict[str, Any]] = []

    with progress(range(n_items), desc="Collecting val predictions", unit="frame", leave=False, disable=not show_progress) as bar:
        for i in bar:
            img, _, mask, xy, ref = dataset[i]
            ref_val = float(ref.item())
            if not math.isfinite(ref_val) or float(mask.sum().item()) == 0:
                continue
            out = sum(m(img.unsqueeze(0).to(dev)) for m in model_list) / len(model_list)
            pred_xy = decode(out, stride, subpixel=subpixel)[0].cpu()
            vis = mask > 0
            norm_err = ((pred_xy - xy).norm(dim=-1)[vis] / ref_val).mean().item()
            pck02 = float((((pred_xy - xy).norm(dim=-1)[vis] <= 0.2 * ref_val).float().mean().item()))
            records.append(
                {
                    "idx": i,
                    "img": img.cpu(),
                    "gt_xy": xy.cpu(),
                    "pred_xy": pred_xy,
                    "mask": mask.cpu(),
                    "ref": ref_val,
                    "mean_norm_err": norm_err,
                    "pck02": pck02,
                }
            )

    records.sort(key=lambda r: r["mean_norm_err"])
    return records


@torch.no_grad()
def compute_zero_baseline_loss(loader: DataLoader, *, show_progress: bool = True) -> float:
    """Compute the mean MSE loss achieved by predicting all-zero heatmaps on `loader`."""
    tot, n = 0.0, 0
    with progress(loader, desc="Zero-baseline loss", unit="batch", leave=False, disable=not show_progress) as bar:
        for batch in bar:
            hm = batch[1].float()
            tot += (hm**2).mean().item() * hm.shape[0]
            n += hm.shape[0]
    return tot / max(n, 1)


class EarlyStopping:
    """Monitor a validation metric, snapshot best weights in memory, and stop after `patience` stale epochs."""

    def __init__(self, patience: int = 5, mode: str = "max") -> None:
        if mode not in ("max", "min"):
            raise ValueError(f"mode must be 'max' or 'min', got {mode!r}")
        self.patience = patience
        self.mode = mode
        self.best: float | None = None
        self.best_epoch: int | None = None
        self.best_state: dict[str, torch.Tensor] | None = None
        self.bad_epochs = 0

    def step(self, value: float, model: nn.Module, epoch: int) -> bool:
        """Record one epoch's metric. Returns True when training should stop."""
        if self.best is None:
            improved = True
        elif self.mode == "max":
            improved = value > self.best
        else:
            improved = value < self.best

        if improved:
            self.best = value
            self.best_epoch = epoch
            self.best_state = copy.deepcopy(model.state_dict())
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def make_optimizer(
    params,
    optimizer: str = "adam",
    lr: float = 1e-3,
    momentum: float = 0.9,
    weight_decay: float = 0.0,
) -> torch.optim.Optimizer:
    """Create Adam, AdamW, vanilla SGD, or heavy-ball Momentum SGD."""
    if optimizer == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if optimizer == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if optimizer == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.0, weight_decay=weight_decay)
    if optimizer == "momentum":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer: {optimizer!r}")


def _save_partial_checkpoint(
    path: Path,
    *,
    epoch: int,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LRScheduler,
    history: dict[str, list[float]],
    stopper: EarlyStopping | None,
    config: dict[str, Any] | None,
) -> None:
    """Atomically write a rolling mid-run checkpoint so interrupted runs can resume."""
    payload: dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state_dict": opt.state_dict(),
        "scheduler_state_dict": sched.state_dict(),
        "history": history,
        "config": config,
    }
    if stopper is not None:
        payload["stopper"] = {
            "best": stopper.best,
            "best_epoch": stopper.best_epoch,
            "best_state": (
                {k: v.detach().cpu() for k, v in stopper.best_state.items()}
                if stopper.best_state is not None
                else None
            ),
            "bad_epochs": stopper.bad_epochs,
        }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int = 10,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    stopper: EarlyStopping | None = None,
    warmup_epochs: float = 0.0,
    schedule: str = "constant",
    min_lr_factor: float = 0.0,
    optimizer: str = "adam",
    momentum: float = 0.9,
    device: torch.device | str | None = None,
    desc: str | None = None,
    show_progress: bool = True,
    log_epochs: bool = False,
    resume_path: Path | None = None,
    checkpoint_every: int = 5,
    resume_config: dict[str, Any] | None = None,
) -> dict[str, list[float]]:
    """Train a pose estimation model with optional warm-up, cosine decay, early stopping, and 5-epoch resume."""
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    opt = make_optimizer(
        model.parameters(),
        optimizer=optimizer,
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )

    steps_per_epoch = max(1, len(train_loader))
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(warmup_epochs * steps_per_epoch)

    def lr_factor(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        if schedule == "cosine":
            progress_frac = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return min_lr_factor + (1.0 - min_lr_factor) * 0.5 * (1.0 + math.cos(math.pi * progress_frac))
        return 1.0

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_factor)
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_pck@0.2": [],
        "val_pck@0.1": [],
        "lr": [],
    }
    start_epoch = 0

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=dev, weights_only=False)
        saved_cfg = ckpt.get("config")
        if resume_config is None or saved_cfg is None or saved_cfg == resume_config:
            model.load_state_dict(ckpt["model_state_dict"])
            opt.load_state_dict(ckpt["optimizer_state_dict"])
            sched.load_state_dict(ckpt["scheduler_state_dict"])
            history = ckpt["history"]
            start_epoch = int(ckpt["epoch"]) + 1
            if stopper is not None and ckpt.get("stopper") is not None:
                st = ckpt["stopper"]
                stopper.best = st["best"]
                stopper.best_epoch = st["best_epoch"]
                stopper.best_state = (
                    {k: v.to(dev) for k, v in st["best_state"].items()}
                    if st["best_state"] is not None
                    else None
                )
                stopper.bad_epochs = int(st["bad_epochs"])
            log_progress(f"[{desc or optimizer}] resumed from epoch {start_epoch}/{epochs}")

    with progress(
        range(start_epoch, epochs),
        desc=desc or f"Train ({optimizer})",
        total=epochs,
        initial=start_epoch,
        unit="ep",
        leave=False,
        disable=not show_progress,
    ) as epoch_bar:
        for ep in epoch_bar:
            model.train()
            t0, run_loss, n = time.time(), 0.0, 0

            for img, hm, mask, _, _ in train_loader:
                img, hm, mask = (
                    img.to(dev, non_blocking=True),
                    hm.to(dev, non_blocking=True),
                    mask.to(dev, non_blocking=True),
                )

                out = model(img)
                loss = heatmap_loss(out, hm, mask)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()

                run_loss += loss.item()
                n += 1

            mean_train_loss = run_loss / max(n, 1)
            res = evaluate(model, val_loader, device=dev, show_progress=False)
            history["train_loss"].append(mean_train_loss)
            history["val_loss"].append(res["loss"])
            history["val_pck@0.2"].append(res["pck@0.2"])
            history["val_pck@0.1"].append(res["pck@0.1"])
            history["lr"].append(opt.param_groups[0]["lr"])

            epoch_bar.set_postfix(
                train=f"{mean_train_loss:.5f}",
                val=f"{res['loss']:.5f}",
                pck02=f"{res['pck@0.2'] * 100:.1f}%",
                pck01=f"{res['pck@0.1'] * 100:.1f}%",
                s=f"{time.time() - t0:.0f}",
            )
            if log_epochs:
                log_progress(
                    f"ep {ep + 1:02d}/{epochs} | {optimizer} lr {opt.param_groups[0]['lr']:.1e} "
                    f"| train {mean_train_loss:.5f} | val {res['loss']:.5f} "
                    f"| PCK@0.2 {res['pck@0.2'] * 100:5.1f}% | PCK@0.1 {res['pck@0.1'] * 100:5.1f}% "
                    f"| {time.time() - t0:.0f}s"
                )

            if not math.isfinite(mean_train_loss):
                log_progress(f"[{desc or optimizer}] loss is NaN/inf at epoch {ep + 1}: diverged, stopping")
                break

            stopped = stopper is not None and stopper.step(res["pck@0.2"], model, ep)
            if (
                not stopped
                and resume_path is not None
                and checkpoint_every > 0
                and ((ep + 1) % checkpoint_every == 0)
                and (ep + 1) < epochs
            ):
                _save_partial_checkpoint(
                    resume_path,
                    epoch=ep,
                    model=model,
                    opt=opt,
                    sched=sched,
                    history=history,
                    stopper=stopper,
                    config=resume_config,
                )

            if stopped:
                break

    if stopper is not None and stopper.best_state is not None:
        model.load_state_dict(stopper.best_state)
    return history


class ExperimentTracker:
    """Crash-resilient experiment runner backed by JSON histories, `.pt` checkpoints, and CSV logs."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = ensure_dir(run_dir)
        self.log_path = self.run_dir / "experiment_log.csv"
        self.records: list[dict[str, Any]] = self._load_log()

    def _load_log(self) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        import pandas as pd

        return pd.read_csv(self.log_path).to_dict("records")

    def _save_log(self) -> None:
        import pandas as pd

        pd.DataFrame(self.records).to_csv(self.log_path, index=False)

    def log_row(
        self,
        name: str,
        history: dict[str, Any],
        lr: float,
        epochs: int,
        seed: int,
        runtime_s: float = float("nan"),
        **extra: Any,
    ) -> dict[str, Any]:
        """Extract summary metrics from a training history and upsert into `experiment_log.csv`."""
        losses = history.get("train_loss", []) + history.get("val_loss", [])
        diverged = (len(losses) == 0) or any(not math.isfinite(v) for v in losses)
        pck02 = history.get("val_pck@0.2", [])
        pck01 = history.get("val_pck@0.1", [])
        row: dict[str, Any] = {
            "name": name,
            "lr": lr,
            "epochs": epochs,
            "seed": seed,
            "diverged": diverged,
            "train_loss": history["train_loss"][-1] if history.get("train_loss") else float("nan"),
            "val_loss": history["val_loss"][-1] if history.get("val_loss") else float("nan"),
            "pck02": 100.0 * pck02[-1] if pck02 else float("nan"),
            "best_pck02": 100.0 * max(pck02) if pck02 else float("nan"),
            "pck01": 100.0 * pck01[-1] if pck01 else float("nan"),
            "runtime_s": round(runtime_s, 1) if math.isfinite(runtime_s) else float("nan"),
            **extra,
        }
        self.records[:] = [r for r in self.records if not (r["name"] == name and r["seed"] == seed)]
        self.records.append(row)
        self._save_log()
        return row

    def _migrate_legacy_files(self, name: str, seed: int) -> None:
        """Temporarily accept unprefixed legacy files and rename them in place to `NN_<name>`."""
        legacy = _strip_exp_prefix(name)
        if not legacy:
            return
        renamed = False
        for suffix in (f"_s{seed}.json", f"_s{seed}.pt", f"_s{seed}_partial.pt"):
            new_path = self.run_dir / f"{name}{suffix}"
            old_path = self.run_dir / f"{legacy}{suffix}"
            if not new_path.exists() and old_path.exists():
                old_path.rename(new_path)
                renamed = True
        updated_log = False
        for rec in self.records:
            if rec.get("name") == legacy and rec.get("seed") == seed:
                rec["name"] = name
                updated_log = True
        if updated_log:
            self._save_log()
        if renamed:
            log_progress(f"[migrate] renamed '{legacy}_s{seed}' -> '{name}_s{seed}'")

    def load_history(self, name: str, seed: int = 0) -> dict[str, Any] | None:
        """Load a saved `<name>_s<seed>.json` history if it exists, else None."""
        self._migrate_legacy_files(name, seed)
        path = self.run_dir / f"{name}_s{seed}.json"
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def checkpoint_path(self, name: str, seed: int = 0) -> Path:
        """Return the checkpoint path for `(name, seed)`."""
        self._migrate_legacy_files(name, seed)
        return self.run_dir / f"{name}_s{seed}.pt"

    def partial_checkpoint_path(self, name: str, seed: int = 0) -> Path:
        """Return the rolling mid-run checkpoint path for `(name, seed)`."""
        return self.run_dir / f"{name}_s{seed}_partial.pt"

    def run_experiment(
        self,
        name: str,
        train_loader: DataLoader,
        val_loader: DataLoader,
        *,
        lr: float = 1e-3,
        epochs: int = 10,
        seed: int = 0,
        patience: int | None = None,
        keep_best: bool = False,
        warmup_epochs: float = 0.0,
        schedule: str = "constant",
        min_lr_factor: float = 0.0,
        optimizer: str = "adam",
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        model_fn: Callable[[], nn.Module] | None = None,
        device: torch.device | str | None = None,
        show_progress: bool = True,
        log_epochs: bool = False,
        checkpoint_every: int = 5,
        **extra: Any,
    ) -> dict[str, Any]:
        """Run (or resume from disk) a single experiment, saving history JSON, `.pt` weights, and CSV row."""
        self._migrate_legacy_files(name, seed)
        config: dict[str, Any] = {
            "lr": lr,
            "epochs": epochs,
            "warmup_epochs": warmup_epochs,
            "schedule": schedule,
            "min_lr_factor": min_lr_factor,
            "optimizer": optimizer,
            "momentum": momentum if optimizer == "momentum" else 0.0,
            "weight_decay": weight_decay,
            "patience": patience,
        }
        if model_fn is not None:
            config["arch"] = extra.get("arch", name)

        log_extra = {
            "warmup_epochs": warmup_epochs,
            "schedule": schedule,
            "optimizer": optimizer,
            "momentum": config["momentum"],
            "weight_decay": weight_decay,
            **extra,
        }

        path = self.run_dir / f"{name}_s{seed}.json"
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                history = json.load(f)
            saved = history.get("config")
            if saved is not None and saved != config:
                raise ValueError(
                    f"'{name}' already exists with different settings:\n"
                    f"  saved:     {saved}\n  requested: {config}\n"
                    "Use a new name for a new configuration."
                )
            already_logged = any(r["name"] == name and r["seed"] == seed for r in self.records)
            if not already_logged:
                best_ep = int(np.argmax(history["val_pck@0.2"])) + 1 if history.get("val_pck@0.2") else 1
                self.log_row(name, history, lr, epochs, seed, float("nan"), best_epoch=best_ep, **log_extra)
            return history

        dev = torch.device(device) if device is not None else get_torch_device()
        set_seed(seed)
        model = (model_fn() if model_fn is not None else build_model(device=dev)).to(dev)

        if patience:
            stopper: EarlyStopping | None = EarlyStopping(patience=patience, mode="max")
        elif keep_best:
            stopper = EarlyStopping(patience=epochs + 1, mode="max")
        else:
            stopper = None

        partial_path = self.partial_checkpoint_path(name, seed)
        start = time.time()
        history = train(
            model,
            train_loader,
            val_loader,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            stopper=stopper,
            warmup_epochs=warmup_epochs,
            schedule=schedule,
            min_lr_factor=min_lr_factor,
            optimizer=optimizer,
            momentum=momentum,
            device=dev,
            desc=f"{name} (s{seed})",
            show_progress=show_progress,
            log_epochs=log_epochs,
            resume_path=partial_path,
            checkpoint_every=checkpoint_every,
            resume_config=config,
        )
        runtime = time.time() - start
        history["config"] = config

        with path.open("w", encoding="utf-8") as f:
            json.dump(history, f)
        torch.save(model.state_dict(), self.checkpoint_path(name, seed))
        partial_path.unlink(missing_ok=True)

        best_ep = (
            stopper.best_epoch + 1
            if (stopper is not None and stopper.best_epoch is not None)
            else int(np.argmax(history["val_pck@0.2"])) + 1
        )
        self.log_row(name, history, lr, epochs, seed, runtime, best_epoch=best_ep, **log_extra)
        return history

    def summarise(self, names: Sequence[str]):
        """Aggregate mean and std across seeds for the requested experiment names."""
        import pandas as pd

        df = pd.DataFrame(self.records)
        if df.empty:
            return pd.DataFrame()
        df = df[df["name"].isin(names)]
        if df.empty:
            return pd.DataFrame()
        if "best_epoch" not in df.columns:
            df["best_epoch"] = float("nan")
        out = df.groupby("name", sort=False).agg(
            runs=("seed", "count"),
            best_pck02_mean=("best_pck02", "mean"),
            best_pck02_std=("best_pck02", "std"),
            best_epoch=("best_epoch", "mean"),
            pck02_mean=("pck02", "mean"),
            pck02_std=("pck02", "std"),
            pck01_mean=("pck01", "mean"),
            val_loss_mean=("val_loss", "mean"),
            runtime_s=("runtime_s", "mean"),
        )
        return out.reindex([n for n in names if n in out.index]).round(3)


def print_range_summary(name: str, res: dict[str, Any], *, cached: bool = False) -> None:
    """Print a concise one-line summary of an LR range test result."""
    fail = f"{res['lr_failure']:.1e}" if res.get("lr_failure") else "not reached"
    src = " (loaded from disk)" if cached else ""
    print(
        f"[{name}]{src} min loss {res['min_loss']:.5f} at lr {res['lr_at_min']:.1e} | "
        f"back to all-zero level at lr {fail} | learned: {res['learned']} | "
        f"{len(res['lr'])} steps, last lr {res['lr'][-1]:.2e}"
    )


def range_test(
    train_loader: DataLoader,
    *,
    run_dir: str | Path = "outputs/runs",
    optimizer: str = "adam",
    lr_min: float = 1e-6,
    lr_max: float = 1e-1,
    num_steps: int | None = None,
    momentum: float = 0.9,
    seed: int = 0,
    beta: float = 0.95,
    blowup_factor: float = 4.0,
    name: str | None = None,
    model_fn: Callable[[], nn.Module] | None = None,
    device: torch.device | str | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Exponential LR range test with JSON caching in `run_dir`."""
    run_path = ensure_dir(run_dir)
    steps = num_steps or (5 * len(train_loader))
    run_name = name or f"range_{optimizer}"
    cache_file = run_path / f"{run_name}_s{seed}.json"
    legacy = _strip_exp_prefix(run_name)
    if not cache_file.exists() and legacy:
        legacy_file = run_path / f"{legacy}_s{seed}.json"
        if legacy_file.exists():
            legacy_file.rename(cache_file)
            log_progress(f"[migrate] renamed '{legacy}_s{seed}.json' -> '{run_name}_s{seed}.json'")
    if cache_file.exists():
        with cache_file.open("r", encoding="utf-8") as f:
            res = json.load(f)
        return res

    dev = torch.device(device) if device is not None else get_torch_device()
    set_seed(seed)
    model = (model_fn() if model_fn is not None else build_model(device=dev)).to(dev)
    model.train()
    opt = make_optimizer(model.parameters(), optimizer=optimizer, lr=lr_min, momentum=momentum)
    gamma = (lr_max / lr_min) ** (1.0 / max(1, steps - 1))

    res: dict[str, Any] = {"optimizer": optimizer, "lr": [], "loss": [], "smooth": [], "zero_level": []}
    avg, avg_zero, best = 0.0, 0.0, float("inf")
    batches = itertools.chain.from_iterable(itertools.repeat(train_loader))

    with progress(
        zip(range(steps), batches),
        total=steps,
        desc=f"LR range test ({optimizer})",
        unit="step",
        leave=False,
        disable=not show_progress,
    ) as bar:
        for step, (img, hm, mask, _, _) in bar:
            lr = lr_min * (gamma**step)
            for group in opt.param_groups:
                group["lr"] = lr
            img, hm, mask = img.to(dev), hm.to(dev), mask.to(dev)

            out = model(img)
            loss = heatmap_loss(out, hm, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            loss_val = loss.item()
            if not math.isfinite(loss_val):
                log_progress(f"step {step}: loss is NaN/inf at lr {lr:.2e}, stopping")
                break
            with torch.no_grad():
                zero = heatmap_loss(torch.zeros_like(hm), hm, mask).item()

            avg = beta * avg + (1.0 - beta) * loss_val
            avg_zero = beta * avg_zero + (1.0 - beta) * zero
            smooth = avg / (1.0 - beta ** (step + 1))
            res["lr"].append(lr)
            res["loss"].append(loss_val)
            res["smooth"].append(smooth)
            res["zero_level"].append(avg_zero / (1.0 - beta ** (step + 1)))
            bar.set_postfix(lr=f"{lr:.1e}", loss=f"{smooth:.5f}")

            best = min(best, smooth)
            if step > 20 and smooth > blowup_factor * best:
                log_progress(f"step {step}: loss blew up ({smooth:.5f} > {blowup_factor} x best) at lr {lr:.2e}, stopping")
                break

    s = np.asarray(res["smooth"])
    z = np.asarray(res["zero_level"])
    lrs = np.asarray(res["lr"])
    i_min = int(np.argmin(s))
    res["lr_at_min"] = float(lrs[i_min])
    res["min_loss"] = float(s[i_min])
    res["learned"] = bool(s[i_min] < 0.97 * z[i_min])
    back_up = np.where(s[i_min:] >= z[i_min:])[0]
    res["lr_failure"] = float(lrs[i_min + back_up[0]]) if (res["learned"] and len(back_up)) else None

    with cache_file.open("w", encoding="utf-8") as f:
        json.dump(res, f)
    return res


def run_single_batch_overfit(
    train_loader: DataLoader,
    *,
    n_steps: int = 300,
    lr: float = 1e-3,
    seed: int = 0,
    log_every: int = 50,
    device: torch.device | str | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Memorization sanity check: overfit a single mini-batch for `n_steps` gradient steps."""
    dev = torch.device(device) if device is not None else get_torch_device()
    set_seed(seed)
    model = build_model(device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    img, hm, mask, xy, ref = next(iter(train_loader))
    img, hm, mask, xy, ref = (t.to(dev) for t in (img, hm, mask, xy, ref))

    zeros_loss = (
        (hm**2 * mask.view(*mask.shape, 1, 1)).sum().item()
        / max(1.0, mask.sum().item() * hm.shape[-1] * hm.shape[-2])
    )
    print(f"device: {dev} | zeros-baseline loss on this batch: {zeros_loss:.5f}")

    losses: list[float] = []
    pck_milestones: list[tuple[int, int, int]] = []
    t_start = time.time()

    with progress(
        range(n_steps),
        desc="Single-batch overfit",
        unit="step",
        leave=False,
        disable=not show_progress,
    ) as bar:
        for step in bar:
            model.train()
            loss = heatmap_loss(model(img), hm, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_val = loss.item()
            losses.append(loss_val)

            if step % log_every == 0 or step == n_steps - 1:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.time() - t_start
                model.eval()
                with torch.no_grad():
                    c, t = pck_counts(decode(model(img), model.stride), xy, mask, ref, 0.2)
                pck_milestones.append((step, c, t))
                pct = 100.0 * c / max(t, 1)
                bar.set_postfix(loss=f"{loss_val:.5f}", pck02=f"{pct:.1f}%")
                log_progress(
                    f"step {step:3d} | loss {loss_val:.5f} | "
                    f"PCK@0.2 {c:3d}/{t} ({pct:5.1f}%) | elapsed {elapsed:.1f}s"
                )

    return {
        "zeros_baseline_loss": zeros_loss,
        "losses": losses,
        "pck_milestones": pck_milestones,
    }
