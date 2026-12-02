"""Readable console summaries and matplotlib visualizations for Penn Action pose estimation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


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


def format_dataset_summary(data_bundle: Mapping[str, Any]) -> str:
    """Print and return formatted split sizes and sample tensor shapes."""
    train_ds = data_bundle["train_dataset"]
    val_ds = data_bundle["val_dataset"]
    test_ds = data_bundle["test_dataset"]
    sample = train_ds[0]
    img_shape = tuple(sample[0].shape)
    hm_shape = tuple(sample[1].shape)
    vis_shape = tuple(sample[2].shape)

    summary = _format_kv_block(
        "Penn Action Dataset Split Summary",
        [
            (
                "Videos",
                f"train={len(data_bundle['train_ids']):5d} | "
                f"val={len(data_bundle['val_ids']):4d} | test={len(data_bundle['test_ids']):5d}",
            ),
            (
                "Full frames",
                f"train={len(train_ds):5d} | val={len(val_ds):4d} | test={len(test_ds):5d}",
            ),
            (
                "Dev subset",
                f"train_dev={len(data_bundle['train_dev']):4d} | val_dev={len(data_bundle['val_dev']):4d}",
            ),
            ("Sample shapes", f"image={img_shape} | heatmaps={hm_shape} | mask/vis={vis_shape}"),
        ],
    )
    print(summary)
    return summary


def format_meta_batch_summary(batch: Sequence[Any]) -> str:
    """Inspect a 5-tuple metadata batch `(img, hm, mask, xy, ref)` and print a readable summary."""
    import torch

    img, hm, mask, xy, ref = batch
    peak = hm.flatten(2).max(-1).values
    max_zero = float(peak[mask == 0].max().item()) if (mask == 0).any() else 0.0
    min_pos = float(peak[mask > 0].min().item()) if (mask > 0).any() else 0.0

    summary = _format_kv_block(
        f"Metadata Batch Inspection (batch_size={img.shape[0]})",
        [
            ("img", f"{tuple(img.shape)}  | normalized RGB input"),
            ("hm", f"{tuple(hm.shape)}  | range=[{hm.min().item():.2f}, {hm.max().item():.2f}]"),
            ("mask", f"{tuple(mask.shape)}  | mean visible joints={mask.sum(1).mean().item():.1f} / {mask.shape[1]}"),
            ("xy", f"{tuple(xy.shape)}  | range=[{xy.min().item():.0f}, {xy.max().item():.0f}] px"),
            ("ref", f"{tuple(ref.shape)}  | NaN references={int(torch.isnan(ref).sum().item())}"),
            ("Peak check", f"min(mask=1)={min_pos:.2f} | max(mask=0)={max_zero:.2f}"),
        ],
    )
    print(summary)
    return summary


def format_eval_summary(results: Mapping[str, Any], title: str = "Evaluation Results") -> str:
    """Format validation loss and PCK@alpha metrics cleanly."""
    rows: list[tuple[str, Any]] = [("Validation Loss", f"{results['loss']:.5f}")]
    for key in sorted(k for k in results if k.startswith("pck@")):
        alpha = key.split("@", 1)[1]
        pck = results[key] * 100.0
        c = results.get(f"correct@{alpha}")
        t = results.get(f"total@{alpha}")
        detail = f"  ({c} / {t} joints)" if (c is not None and t is not None) else ""
        rows.append((f"PCK@{alpha}", f"{pck:5.2f}%{detail}"))
    summary = _format_kv_block(title, rows)
    print(summary)
    return summary


def format_multiseed_summary(
    histories: Mapping[int, Mapping[str, Sequence[float]]],
    *,
    title: str = "Multi-Seed Summary",
) -> str:
    """Print and return per-seed mean, std, and range for val_loss, PCK@0.2, and PCK@0.1."""
    import numpy as np

    seeds = sorted(histories.keys())
    rows: list[tuple[str, Any]] = []
    for key, scale in (("val_loss", 1.0), ("val_pck@0.2", 100.0), ("val_pck@0.1", 100.0)):
        finals = np.array([histories[s][key][-1] for s in seeds], dtype=float) * scale
        std = float(finals.std(ddof=1)) if len(finals) > 1 else 0.0
        rows.append(
            (
                key,
                f"mean={finals.mean():.4f} ± {std:.4f} | "
                f"range=[{finals.min():.4f}, {finals.max():.4f}] | seeds={np.round(finals, 4).tolist()}",
            )
        )
    summary = _format_kv_block(title, rows)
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


def _finalize_figure(plt_module: Any, fig: Any, *, show: bool, save_path: str | Path | None = None) -> Any:
    """Apply tight layout, optionally save, and either display-and-close or return the Figure."""
    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    if show:
        plt_module.show()
        plt_module.close(fig)
        return None
    return fig


def _to_pct(values: Sequence[float]):
    """Convert PCK history to percent whether stored as [0, 1] or [0, 100]."""
    import numpy as np

    arr = np.asarray(values, dtype=float)
    return arr * 100.0 if (len(arr) and np.nanmax(arr) <= 1.0) else arr


def denormalise(tensor, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """Reverse ImageNet channel normalization and clamp to [0, 1] for RGB display."""
    import torch

    mean_t = torch.tensor(mean, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    return torch.clamp(tensor * std_t + mean_t, 0.0, 1.0)


def plot_annotated_frame_and_heatmaps(dataset, idx: int = 0, *, show: bool = True) -> Any:
    """Plot original RGB frame with numbered visible joints alongside all 13 target heatmaps."""
    plt = _import_pyplot()
    if plt is None:
        return None

    import numpy as np
    from PIL import Image

    sample = dataset[idx]
    hm = sample[1].numpy()
    original_image = np.array(Image.open(dataset.image_paths[idx]).convert("RGB"))
    height, width = original_image.shape[:2]

    xs = np.asarray(dataset.xs[idx]).reshape(-1)
    ys = np.asarray(dataset.ys[idx]).reshape(-1)
    visibility = np.asarray(dataset.vis[idx]).reshape(-1)

    fig1, ax1 = plt.subplots(figsize=(7.5, 5.5))
    ax1.imshow(original_image)
    for j in range(hm.shape[0]):
        if visibility[j] and np.isfinite(xs[j]) and np.isfinite(ys[j]) and 0 <= xs[j] < width and 0 <= ys[j] < height:
            ax1.scatter(xs[j], ys[j], c="red", s=35)
            ax1.text(xs[j] + 3, ys[j] + 3, str(j), color="yellow", fontsize=9)
    ax1.set_title(f"Original frame with annotated joints (idx={idx})")
    ax1.axis("off")
    _finalize_figure(plt, fig1, show=show)

    fig2, axes = plt.subplots(2, 7, figsize=(15, 4.8))
    axes_flat = axes.flatten()
    for j in range(hm.shape[0]):
        axes_flat[j].imshow(hm[j], cmap="hot", vmin=0, vmax=1)
        axes_flat[j].set_title(f"Joint {j}")
        axes_flat[j].axis("off")
    for ax in axes_flat[hm.shape[0] :]:
        ax.axis("off")
    fig2.suptitle(f"Generated Gaussian heatmaps ({hm.shape[1]} × {hm.shape[2]})")
    return _finalize_figure(plt, fig2, show=show)


def plot_pose_samples(dataset, n: int = 8, seed: int = 0, *, show: bool = True) -> Any:
    """Overlay combined target heatmaps and GT joint markers on `n` random frames."""
    plt = _import_pyplot()
    if plt is None:
        return None

    import numpy as np
    from PIL import Image

    n = min(n, len(dataset))
    rng = np.random.RandomState(seed)
    idxs = rng.choice(len(dataset), n, replace=False)

    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows), squeeze=False)
    hm_size = dataset.hm_size

    for ax, idx in zip(axes.ravel(), idxs):
        sample = dataset[idx]
        img = denormalise(sample[0]).permute(1, 2, 0).numpy()
        hm = sample[1]

        ax.imshow(img, extent=(0, hm_size, hm_size, 0))
        peak = np.ma.masked_less(hm.max(dim=0).values.numpy(), 0.05)
        ax.imshow(peak, extent=(0, hm_size, hm_size, 0), alpha=0.6, cmap="jet", vmin=0, vmax=1)

        with Image.open(dataset.image_paths[idx]) as orig:
            w, h = orig.size
        xs = np.asarray(dataset.xs[idx]).reshape(-1)
        ys = np.asarray(dataset.ys[idx]).reshape(-1)
        visible = np.asarray(dataset.vis[idx]).reshape(-1) > 0
        valid = visible & np.isfinite(xs) & np.isfinite(ys) & (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)

        ax.scatter(xs[valid] * hm_size / w, ys[valid] * hm_size / h, c="white", s=18, edgecolors="black", linewidths=0.7)
        ax.set_xlim(0, hm_size)
        ax.set_ylim(hm_size, 0)
        ax.axis("off")
        p = Path(dataset.image_paths[idx])
        ax.set_title(f"idx={idx}: {p.parent.name}/{p.name}", fontsize=8)

    for ax in axes.ravel()[n:]:
        ax.axis("off")

    fig.suptitle("Pose annotation and heatmap sanity check")
    return _finalize_figure(plt, fig, show=show)


def plot_frame_alignment(audit_result: Mapping[str, Any], *, show: bool = True) -> Any:
    """Plot original frame with raw `.mat` joint coordinates from `audit_frame_alignment()`."""
    plt = _import_pyplot()
    if plt is None:
        return None

    image = audit_result["image"]
    xs = audit_result["xs"]
    ys = audit_result["ys"]
    vis = audit_result["visibility"]
    w, h = image.size

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.imshow(image)
    ax.scatter(xs[vis > 0], ys[vis > 0], c="lime", s=40, edgecolors="black")
    for j in range(len(xs)):
        if vis[j] > 0:
            ax.text(xs[j] + 3, ys[j], str(j), color="yellow", fontsize=9)
    ax.set_title(f"Original image + MAT joints: {audit_result['video_id']}/{audit_result['frame_name']}")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    return _finalize_figure(plt, fig, show=show)


def plot_joint_visibility(dataset, *, show: bool = True) -> Any:
    """Plot stacked bar chart of visible vs. invisible frames for all 13 Penn Action joints."""
    plt = _import_pyplot()
    if plt is None:
        return None

    import numpy as np
    from src.data import JOINT_NAMES

    visibility = np.stack([np.asarray(v).reshape(-1) > 0 for v in dataset.vis])
    visible_counts = visibility.sum(axis=0)
    invisible_counts = len(dataset) - visible_counts
    x = np.arange(len(JOINT_NAMES))

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x, visible_counts, label="Visible")
    ax.bar(x, invisible_counts, bottom=visible_counts, label="Invisible")
    ax.set_xticks(x)
    ax.set_xticklabels(JOINT_NAMES, rotation=45, ha="right")
    ax.set_ylabel("Number of frames")
    ax.set_title("Joint visibility distribution")
    ax.legend()
    return _finalize_figure(plt, fig, show=show)


def plot_image_size_distribution(widths: Sequence[int], heights: Sequence[int], *, show: bool = True) -> Any:
    """Plot histograms of sampled native image widths and heights."""
    plt = _import_pyplot()
    if plt is None or not widths:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].hist(widths, bins=20, color="steelblue", edgecolor="white")
    axes[0].set_title("Image widths")
    axes[0].set_xlabel("Pixels")
    axes[1].hist(heights, bins=20, color="coral", edgecolor="white")
    axes[1].set_title("Image heights")
    axes[1].set_xlabel("Pixels")
    fig.suptitle(f"Original image size distribution (n={len(widths)})", fontsize=12)
    return _finalize_figure(plt, fig, show=show)


def plot_lr_sweep(sweep_histories: Mapping[float, Mapping[str, Sequence[float]]], *, show: bool = True) -> Any:
    """Plot train loss, val loss, and val PCK@0.2 curves across swept learning rates."""
    plt = _import_pyplot()
    if plt is None:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for lr in sorted(sweep_histories):
        h = sweep_histories[lr]
        axes[0].plot(h["train_loss"], label=f"{lr:g}")
        axes[1].plot(h["val_loss"], label=f"{lr:g}")
        axes[2].plot(_to_pct(h["val_pck@0.2"]), label=f"{lr:g}")
    for ax, title in zip(axes, ("Train loss", "Validation loss", "Validation PCK@0.2 (%)")):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(title="lr")
    return _finalize_figure(plt, fig, show=show)


def plot_run(history: Mapping[str, Sequence[float]], title: str = "", *, show: bool = True) -> Any:
    """Plot log-scale train/val loss and val PCK@0.2 for a single training run."""
    plt = _import_pyplot()
    if plt is None:
        return None

    import numpy as np

    ep = range(1, len(history["val_loss"]) + 1)
    pck = _to_pct(history["val_pck@0.2"])
    best_loss_ep = int(np.argmin(history["val_loss"])) + 1
    best_pck_ep = int(np.argmax(pck)) + 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4))
    ax1.plot(ep, history["train_loss"], "o-", label="train")
    ax1.plot(ep, history["val_loss"], "o-", label="validation")
    ax1.axvline(best_loss_ep, color="gray", ls="--", label=f"lowest val loss (ep {best_loss_ep})")
    ax1.set_yscale("log")
    ax1.set_xlabel("Epoch")
    ax1.set_title(f"Loss {title}")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(ep, pck, "o-", color="C1")
    ax2.axvline(best_pck_ep, color="gray", ls=":", label=f"best PCK@0.2 (ep {best_pck_ep})")
    ax2.set_xlabel("Epoch")
    ax2.set_title(f"Val PCK@0.2 (%) {title}")
    ax2.legend()
    ax2.grid(alpha=0.3)

    print(
        f"Lowest val loss at epoch {best_loss_ep}, "
        f"best PCK@0.2 {float(np.max(pck)):.1f}% at epoch {best_pck_ep}, ran {len(pck)} epochs"
    )
    return _finalize_figure(plt, fig, show=show)


def plot_warmup_rescue(
    histories: Mapping[str, Mapping[str, Sequence[float]] | None],
    *,
    baseline_history: Mapping[str, Sequence[float]] | None = None,
    noise_floor: tuple[float, float] = (80.7, 0.74),
    show: bool = True,
) -> Any:
    """Compare no-warmup vs. 1-epoch linear warm-up for high learning rates (`3e-3`, `1e-2`)."""
    plt = _import_pyplot()
    if plt is None:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    if baseline_history is not None:
        ep = range(1, len(baseline_history["val_pck@0.2"]) + 1)
        ax1.plot(ep, _to_pct(baseline_history["val_pck@0.2"]), color="gray", label="lr 1e-3 (baseline)")
        ax2.plot(ep, baseline_history["val_loss"], color="gray", label="lr 1e-3 (baseline)")

    mean_nf, std_nf = noise_floor
    ax1.axhspan(mean_nf - std_nf, mean_nf + std_nf, color="gray", alpha=0.2, label=f"noise floor {mean_nf} ± {std_nf}")

    for lr, color in ((3e-3, "C0"), (1e-2, "C3")):
        for suffix, ls, tag in (("", "--", "no warm-up"), ("_wu1", "-", "warm-up 1 ep")):
            key = f"lr_{lr:g}{suffix}"
            h = histories.get(key)
            if h is None:
                continue
            ep = range(1, len(h["val_pck@0.2"]) + 1)
            ax1.plot(ep, _to_pct(h["val_pck@0.2"]), ls, color=color, marker="o", label=f"lr {lr:g}, {tag}")
            ax2.plot(ep, h["val_loss"], ls, color=color, marker="o", label=f"lr {lr:g}, {tag}")

    ax1.axvline(1, color="k", ls=":", alpha=0.5)
    ax1.set_title("Val PCK@0.2 (%)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylim(-2, 100)
    ax2.set_title("Val loss")
    ax2.set_xlabel("Epoch")
    ax2.set_yscale("log")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    return _finalize_figure(plt, fig, show=show)


def plot_cosine_comparison(
    histories: Mapping[tuple[str, int], Mapping[str, Sequence[float]]],
    *,
    high_lr: float = 3e-3,
    ref_band: tuple[float, float] = (84.50, 0.62),
    save_path: str | Path | None = None,
    show: bool = True,
) -> Any:
    """Three-panel figure for Experiment 3: constant vs. cosine loss, multi-seed PCK, and high-LR rescue."""
    plt = _import_pyplot()
    if plt is None:
        return None

    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(17, 4))

    for name, ls in (("L0_constant", "-"), ("L1_cosine", "--")):
        h = histories[(name, 0)]
        ep = range(1, len(h["val_loss"]) + 1)
        axes[0].plot(ep, h["train_loss"], ls, color="C0", lw=2, label=f"{name} (train)")
        axes[0].plot(ep, h["val_loss"], ls, color="C1", lw=2, label=f"{name} (val)")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (log)")
    axes[0].set_title("E3a: constant vs cosine, loss (seed 0)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    for name, c in (("L0_constant", "C2"), ("L1_cosine", "C3")):
        runs = [_to_pct(h["val_pck@0.2"]) for (n, _s), h in histories.items() if n == name]
        if runs:
            stacked = np.stack(runs)
            ep = np.arange(1, stacked.shape[1] + 1)
            axes[1].plot(ep, stacked.mean(0), color=c, lw=2, label=f"{name} (n={len(stacked)})")
            axes[1].fill_between(ep, stacked.min(0), stacked.max(0), color=c, alpha=0.2)
    ref_mean, ref_std = ref_band
    axes[1].axhspan(ref_mean - ref_std, ref_mean + ref_std, color="gray", alpha=0.2, label="early-stop ref ±1σ")
    axes[1].set_ylim(70, None)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val PCK@0.2 (%)")
    axes[1].set_title("E3a: constant vs cosine, PCK@0.2")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    for name in ("W0_high_lr_constant", "W1_high_lr_cosine_no_warmup", "W2_high_lr_cosine_warmup2"):
        if (name, 0) in histories:
            h = histories[(name, 0)]
            axes[2].plot(range(1, len(h["val_pck@0.2"]) + 1), _to_pct(h["val_pck@0.2"]), "o-", lw=2, ms=3, label=name)
    axes[2].set_ylim(0, 100)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Val PCK@0.2 (%)")
    axes[2].set_title(f"E3b: high lr ({high_lr:g}), seed 0")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    return _finalize_figure(plt, fig, show=show, save_path=save_path)


def plot_range_tests(
    results: Sequence[Mapping[str, Any]],
    *,
    title: str = "LR range test",
    save_path: str | Path | None = None,
    show: bool = True,
) -> Any:
    """Plot raw and EMA-smoothed loss vs. log learning rate for multiple optimizers."""
    plt = _import_pyplot()
    if plt is None or not results:
        return None

    import numpy as np

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, r in enumerate(results):
        c = f"C{i}"
        ax.plot(r["lr"], r["loss"], color=c, alpha=0.2, lw=0.8)
        ax.plot(r["lr"], r["smooth"], color=c, lw=2, label=r["optimizer"])
        ax.axvline(r["lr_at_min"], color=c, ls=":", lw=1)
        if r.get("lr_failure"):
            ax.axvline(r["lr_failure"], color=c, ls="--", lw=1)

    zl = float(np.median(results[0]["zero_level"]))
    ax.axhline(zl, color="k", ls="--", lw=1, label=f"all-zero prediction ({zl:.4f})")
    ax.set_xscale("log")
    ax.set_xlabel("Learning rate (log)")
    ax.set_ylabel("Train loss")
    ax.set_ylim(0.5 * min(min(r["smooth"]) for r in results), 2.5 * zl)
    ax.set_title(f"{title}  (dotted: min loss, dashed: back at all-zero level)")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    return _finalize_figure(plt, fig, show=show, save_path=save_path)


def plot_network_diagnostics(model, batch, *, title: str = "", show: bool = True) -> Any:
    """Three-panel diagnostic plot: activation std per conv layer, histograms, and log gradient flow."""
    plt = _import_pyplot()
    if plt is None:
        return None

    from src.diagnostics import activation_stats, grad_flow, run_device_check_device

    dev = run_device_check_device(model)
    imgs, hms, masks = (t.to(dev) for t in batch[:3])
    acts = activation_stats(model, imgs)
    _, grads = grad_flow(model, imgs, hms, masks)

    fig, ax = plt.subplots(1, 3, figsize=(17, 4))
    ax[0].plot([a.std().item() for a in acts.values()], marker="o")
    ax[0].set_title("Activation std per conv layer")
    ax[0].set_xlabel("Layer (input → output)")
    ax[0].grid(alpha=0.3)

    keys = list(acts.keys())
    for k in (keys[0], keys[len(keys) // 2], keys[-1]):
        ax[1].hist(acts[k].numpy(), bins=100, alpha=0.5, label=k, density=True)
    ax[1].set_title("Activation histograms")
    ax[1].legend(fontsize=7)

    ax[2].semilogy(grads, marker="o")
    ax[2].set_title("Mean |grad| per conv layer (log)")
    ax[2].set_xlabel("Layer (input → output)")
    ax[2].grid(alpha=0.3)

    fig.suptitle(title)
    return _finalize_figure(plt, fig, show=show)


def plot_augmentation_samples(dataset, indices: Sequence[int], title: str = "", *, show: bool = True) -> Any:
    """Visual check for geometric augmentation: left joints blue, right red, head yellow."""
    plt = _import_pyplot()
    if plt is None:
        return None

    import numpy as np
    from src.data import LEFT_JOINTS, RIGHT_JOINTS

    fig, axes = plt.subplots(1, len(indices), figsize=(4 * len(indices), 4), squeeze=False)
    img_size = dataset.img_size

    for ax, idx in zip(axes[0], indices):
        img, hm, mask, xy, _ = dataset[idx]
        ax.imshow(denormalise(img).permute(1, 2, 0).numpy())
        peak = np.ma.masked_less(hm.max(0).values.numpy(), 0.05)
        ax.imshow(peak, extent=(0, img_size, img_size, 0), cmap="jet", alpha=0.5, vmin=0, vmax=1)
        for joints, color in ((LEFT_JOINTS, "blue"), (RIGHT_JOINTS, "red"), ((0,), "yellow")):
            vis_j = [j for j in joints if mask[j] > 0]
            if vis_j:
                ax.scatter(xy[vis_j, 0], xy[vis_j, 1], c=color, s=25, edgecolors="white")
        ax.set_title(f"idx {idx}", fontsize=8)
        ax.axis("off")

    fig.suptitle(title)
    return _finalize_figure(plt, fig, show=show)


def plot_augmentation_comparison(
    histories_by_name: Mapping[str, Sequence[Mapping[str, Sequence[float]]]],
    *,
    save_path: str | Path | None = None,
    show: bool = True,
) -> Any:
    """Three-panel comparison of augmentation configs: loss, generalization gap, and val PCK@0.2."""
    plt = _import_pyplot()
    if plt is None:
        return None

    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    for i, (name, hs) in enumerate(histories_by_name.items()):
        c = f"C{i}"
        n = min(len(h["val_loss"]) for h in hs)
        ep = np.arange(1, n + 1)
        tr = np.mean([h["train_loss"][:n] for h in hs], axis=0)
        va = np.mean([h["val_loss"][:n] for h in hs], axis=0)
        pck = np.stack([_to_pct(h["val_pck@0.2"][:n]) for h in hs])

        axes[0].plot(ep, tr, "--", color=c, label=f"{name} train")
        axes[0].plot(ep, va, "-", color=c, label=f"{name} val")
        axes[1].plot(ep, va - tr, color=c, label=name)
        axes[2].plot(ep, pck.mean(0), color=c, lw=2, label=name)
        axes[2].fill_between(ep, pck.min(0), pck.max(0), color=c, alpha=0.2)

    axes[0].set_yscale("log")
    axes[0].set_title("Loss (mean of seeds)")
    axes[1].set_title("Generalisation gap: val − train loss")
    axes[2].set_ylim(70, None)
    axes[2].set_title("Val PCK@0.2 (%), min–max over seeds")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    return _finalize_figure(plt, fig, show=show, save_path=save_path)


def plot_per_joint_pck(
    per_joint: Mapping[str, Any],
    *,
    title: str = "Per-Joint Validation PCK",
    save_path: str | Path | None = None,
    show: bool = True,
) -> Any:
    """Plot grouped bar chart of per-joint PCK@0.2 and PCK@0.1 across all 13 joints."""
    plt = _import_pyplot()
    if plt is None:
        return None

    import numpy as np

    names = list(per_joint["joint_names"])
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12, 4.4))

    has_02 = "pck@0.2" in per_joint
    has_01 = "pck@0.1" in per_joint
    width = 0.38 if (has_02 and has_01) else 0.6

    if has_02:
        offset = -width / 2 if has_01 else 0.0
        vals = [v * 100.0 for v in per_joint["pck@0.2"]]
        ax.bar(x + offset, vals, width=width, label="PCK@0.2", color="steelblue")
    if has_01:
        offset = width / 2 if has_02 else 0.0
        vals = [v * 100.0 for v in per_joint["pck@0.1"]]
        ax.bar(x + offset, vals, width=width, label="PCK@0.1", color="coral")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("PCK (%)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    return _finalize_figure(plt, fig, show=show, save_path=save_path)


def plot_prediction_examples(
    records: Sequence[Mapping[str, Any]],
    *,
    n_best: int = 4,
    n_worst: int = 4,
    title: str = "Validation Predictions: Best (top) vs. Worst (bottom)",
    save_path: str | Path | None = None,
    show: bool = True,
) -> Any:
    """Plot GT joints (green circles) vs. predicted joints (red crosses) for best and worst frames."""
    plt = _import_pyplot()
    if plt is None or not records:
        return None

    best = list(records[: min(n_best, len(records))])
    worst = list(records[-min(n_worst, len(records)) :])[::-1]
    ncols = max(len(best), len(worst), 1)

    fig, axes = plt.subplots(2, ncols, figsize=(3.8 * ncols, 7.6), squeeze=False)
    for row_idx, (group, tag) in enumerate(((best, "Best"), (worst, "Worst"))):
        for col_idx in range(ncols):
            ax = axes[row_idx, col_idx]
            if col_idx >= len(group):
                ax.axis("off")
                continue
            rec = group[col_idx]
            img = denormalise(rec["img"]).permute(1, 2, 0).numpy()
            gt = rec["gt_xy"].numpy()
            pred = rec["pred_xy"].numpy()
            vis = rec["mask"].numpy() > 0

            ax.imshow(img)
            ax.scatter(gt[vis, 0], gt[vis, 1], c="lime", s=36, edgecolors="black", linewidths=0.7, label="GT")
            ax.scatter(pred[vis, 0], pred[vis, 1], c="red", marker="x", s=42, linewidths=1.5, label="Pred")
            for j in range(len(vis)):
                if vis[j]:
                    ax.plot([gt[j, 0], pred[j, 0]], [gt[j, 1], pred[j, 1]], color="yellow", lw=0.8, alpha=0.75)
            ax.set_title(
                f"{tag} #{col_idx + 1} (idx={rec['idx']})\nPCK@0.2={rec['pck02'] * 100:.0f}% | err={rec['mean_norm_err']:.2f}",
                fontsize=8.5,
            )
            ax.axis("off")
            if row_idx == 0 and col_idx == 0:
                ax.legend(loc="lower right", fontsize=7.5)

    fig.suptitle(title, fontsize=12)
    return _finalize_figure(plt, fig, show=show, save_path=save_path)


def display_table(table: Any, *, title: str | None = None) -> Any:
    """Render a pandas DataFrame (or list of row dicts) as a clean notebook table."""
    if title:
        print(f"\n{title}")
    try:
        import pandas as pd

        df = table if isinstance(table, pd.DataFrame) else pd.DataFrame(table)
    except ImportError:
        print(table)
        return table

    try:
        from IPython.display import display

        display(df)
    except ImportError:
        print(df.to_string())
    return df


def eval_results_table(
    named_results: Mapping[str, Mapping[str, Any]],
    *,
    title: str | None = "Evaluation Summary",
    show: bool = True,
) -> Any:
    """Format one or more `evaluate()` / `evaluate_ensemble()` dicts as a clean table."""
    rows = []
    for label, res in named_results.items():
        row: dict[str, Any] = {"Variant": label, "Val Loss": round(float(res["loss"]), 5)}
        for key in sorted(k for k in res if k.startswith("pck@")):
            alpha = key.split("@", 1)[1]
            row[f"PCK@{alpha} (%)"] = round(float(res[key]) * 100.0, 2)
        rows.append(row)
    return display_table(rows, title=title) if show else rows


def per_joint_pck_table(
    per_joint: Mapping[str, Any],
    *,
    title: str | None = "Per-Joint Validation PCK",
    show: bool = True,
) -> Any:
    """Format `evaluate_per_joint_pck()` output as a clean 13-row table."""
    names = list(per_joint["joint_names"])
    alphas = sorted(k.split("@", 1)[1] for k in per_joint if k.startswith("pck@"))
    first_alpha = alphas[0] if alphas else "0.2"
    rows = []
    for j, name in enumerate(names):
        row: dict[str, Any] = {"Joint": name}
        for a in alphas:
            row[f"PCK@{a} (%)"] = round(float(per_joint[f"pck@{a}"][j]) * 100.0, 1)
        if f"total@{first_alpha}" in per_joint:
            row["Count"] = int(per_joint[f"total@{first_alpha}"][j])
        rows.append(row)
    return display_table(rows, title=title) if show else rows


def range_test_table(
    results: Sequence[Mapping[str, Any]],
    *,
    title: str | None = "LR Range Test Summary",
    show: bool = True,
) -> Any:
    """Format `range_test()` results as a clean summary table."""
    rows = []
    for r in results:
        rows.append(
            {
                "Optimizer": r["optimizer"],
                "Min Loss": round(float(r["min_loss"]), 5),
                "LR at Min": f"{r['lr_at_min']:.1e}",
                "LR Failure": f"{r['lr_failure']:.1e}" if r.get("lr_failure") else "not reached",
                "Learned": bool(r["learned"]),
                "Steps": len(r["lr"]),
            }
        )
    return display_table(rows, title=title) if show else rows
