"""Dataset integrity audits, model sanity checks, and layer activation/gradient diagnostics."""

from __future__ import annotations

import random
from collections.abc import Sequence
from glob import glob
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from src.data import AugPoseDataset, NUM_JOINTS, PoseDatasetFromList
from src.train import decode, heatmap_loss
from src.utils import get_torch_device, progress


def scan_annotation_mismatches(
    root: str | Path,
    video_ids: Sequence[str],
    *,
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Scan all `.mat` files to identify videos whose frame count differs from annotation rows."""
    import scipy.io as sio

    root_path = Path(root)
    problems: list[dict[str, Any]] = []

    with progress(
        video_ids,
        desc="Scanning .mat annotations",
        unit="vid",
        leave=False,
        disable=not show_progress,
    ) as bar:
        for vid in bar:
            mat = sio.loadmat(root_path / "labels" / f"{vid}.mat", squeeze_me=True)
            x_arr = np.atleast_2d(mat["x"])
            y_arr = np.atleast_2d(mat["y"])
            v_arr = np.atleast_2d(mat["visibility"])
            b_arr = np.atleast_2d(mat["bbox"])
            frames = sorted(glob(str(root_path / "frames" / vid / "*.jpg")))
            n_frames = len(frames)

            issues: list[str] = []
            if len(x_arr) != n_frames:
                issues.append(f"X: {len(x_arr)} rows")
            if len(y_arr) != n_frames:
                issues.append(f"Y: {len(y_arr)} rows")
            if len(v_arr) != n_frames:
                issues.append(f"Visibility: {len(v_arr)} rows")
            if len(b_arr) != n_frames:
                issues.append(f"BBox: {len(b_arr)} rows")

            if issues:
                problems.append(
                    {
                        "video": vid,
                        "frames": n_frames,
                        "joint_rows": len(x_arr),
                        "bbox_rows": len(b_arr),
                        "issues": issues,
                        "missing_bbox_frames": frames[len(b_arr) :] if len(b_arr) < n_frames else [],
                    }
                )

    print("=" * 60)
    print(f"ANNOTATION MISMATCH SCAN ({len(video_ids)} videos)")
    print("=" * 60)
    for prob in problems:
        print(
            f"  Video {prob['video']}: frames={prob['frames']} | "
            f"joints={prob['joint_rows']} | bboxes={prob['bbox_rows']} | {', '.join(prob['issues'])}"
        )
    print(f"  Total problematic videos: {len(problems)}")
    print("=" * 60)
    return problems


def check_label_stats(
    dataset: PoseDatasetFromList,
    *,
    n: int = 2000,
    seed: int = 0,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Compute visibility fractions and heatmap peak statistics on `n` sampled frames."""
    rng = random.Random(seed)
    idxs = rng.sample(range(len(dataset)), min(n, len(dataset)))
    vis_all, peak_vis, peak_invis = [], [], []

    with progress(idxs, desc="Checking label stats", unit="img", leave=False, disable=not show_progress) as bar:
        for i in bar:
            sample = dataset[i]
            hm = sample[1]
            vis = torch.tensor(dataset.vis[i], dtype=torch.float32)
            peaks = hm.amax(dim=(1, 2))
            vis_all.append(vis)
            peak_vis.append(peaks[vis > 0])
            peak_invis.append(peaks[vis == 0])

    vis_stack = torch.stack(vis_all)
    pv = torch.cat(peak_vis) if peak_vis else torch.tensor([0.0])
    pi = torch.cat(peak_invis) if peak_invis else torch.tensor([])

    stats = {
        "n_sampled": len(idxs),
        "mean_visible_fraction": float(vis_stack.mean().item()),
        "per_joint_visibility": [round(v, 2) for v in vis_stack.mean(0).tolist()],
        "visible_peak_mean": float(pv.mean().item()),
        "visible_peak_min": float(pv.min().item()),
        "invisible_peak_mean": float(pi.mean().item()) if len(pi) else 0.0,
        "invisible_peak_max": float(pi.max().item()) if len(pi) else 0.0,
    }

    print("=" * 70)
    print(f"LABEL QUALITY CHECK ({stats['n_sampled']} sampled frames)")
    print("=" * 70)
    print(
        f"  Mean visible fraction          : {stats['mean_visible_fraction']:.3f} "
        f"({stats['mean_visible_fraction'] * 100:.1f}%)"
    )
    print(f"  Visible fraction per joint     : {stats['per_joint_visibility']}")
    print(
        f"  Heatmap peak (visible joints)  : mean={stats['visible_peak_mean']:.3f} "
        f"| min={stats['visible_peak_min']:.3f}"
    )
    if len(pi):
        print(
            f"  Heatmap peak (invisible joints): mean={stats['invisible_peak_mean']:.3f} "
            f"| max={stats['invisible_peak_max']:.3f}"
        )
    print("=" * 70)
    return stats


def check_empty_visible_heatmaps(
    dataset: PoseDatasetFromList,
    *,
    n: int = 2000,
    seed: int = 0,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Count raw-visible joints whose encoded heatmap is empty (e.g., out-of-frame coordinates)."""
    rng = random.Random(seed)
    idxs = rng.sample(range(len(dataset)), min(n, len(dataset)))

    zero_visible = 0
    total_visible = 0
    with progress(idxs, desc="Checking empty heatmaps", unit="img", leave=False, disable=not show_progress) as bar:
        for i in bar:
            hm = dataset[i][1]
            vis = torch.tensor(dataset.vis[i], dtype=torch.float32)
            peaks = hm.amax(dim=(1, 2))
            zero_visible += int(((vis > 0) & (peaks == 0)).sum().item())
            total_visible += int((vis > 0).sum().item())

    pct = 100.0 * zero_visible / max(total_visible, 1)
    print("=" * 55)
    print("EMPTY HEATMAP DIAGNOSTIC RESULTS")
    print("=" * 55)
    print(f"  Visible joints with empty heatmaps : {zero_visible}")
    print(f"  Total visible joints checked       : {total_visible}")
    print(f"  Percentage affected                : {pct:.3f}%")
    print("=" * 55)
    return {"zero_visible": zero_visible, "total_visible": total_visible, "pct_affected": pct}


def audit_frame_alignment(
    root: str | Path,
    dataset: PoseDatasetFromList,
    idx: int = 42504,
) -> dict[str, Any]:
    """Compare raw `.mat` coordinates, dataset coordinates, and heatmap argmax peaks for one frame."""
    import scipy.io as sio

    root_path = Path(root)
    sample = dataset[idx]
    hm = sample[1]
    image_path = dataset.image_paths[idx]
    original = Image.open(image_path).convert("RGB")
    w, h = original.size

    xs = np.asarray(dataset.xs[idx]).reshape(-1)
    ys = np.asarray(dataset.ys[idx]).reshape(-1)
    visibility = np.asarray(dataset.vis[idx]).reshape(-1)

    video_id = Path(image_path).parent.name
    frame_name = Path(image_path).name
    mat = sio.loadmat(root_path / "labels" / f"{video_id}.mat", squeeze_me=True)
    frame_paths = sorted(glob(str(root_path / "frames" / video_id / "*.jpg")))
    frame_idx = frame_paths.index(image_path)

    mat_x = np.atleast_2d(mat["x"])
    mat_y = np.atleast_2d(mat["y"])

    print("=" * 75)
    print("SINGLE-FRAME COORDINATE ALIGNMENT AUDIT")
    print("=" * 75)
    print(f"  Image path          : {image_path}")
    print(f"  Video ID / Frame    : {video_id} / {frame_name}")
    print(f"  Original image size : {(w, h)}")
    print("-" * 75)
    print(
        f"{'Joint':>5} {'MAT x':>9} {'MAT y':>9} "
        f"{'Dataset x':>10} {'Dataset y':>10} "
        f"{'HM peak x':>10} {'HM peak y':>10} {'Visible':>8}"
    )
    print("-" * 75)
    rows = []
    for j in range(NUM_JOINTS):
        peak_y, peak_x = np.unravel_index(hm[j].numpy().argmax(), hm[j].shape)
        rows.append(
            {
                "joint": j,
                "mat_x": float(mat_x[frame_idx, j]),
                "mat_y": float(mat_y[frame_idx, j]),
                "ds_x": float(xs[j]),
                "ds_y": float(ys[j]),
                "peak_x": int(peak_x),
                "peak_y": int(peak_y),
                "visible": float(visibility[j]),
            }
        )
        print(
            f"{j:5d} {mat_x[frame_idx, j]:9.2f} {mat_y[frame_idx, j]:9.2f} "
            f"{xs[j]:10.2f} {ys[j]:10.2f} {peak_x:10d} {peak_y:10d} {visibility[j]:8.0f}"
        )
    print("=" * 75)

    return {
        "image": original,
        "xs": xs,
        "ys": ys,
        "visibility": visibility,
        "video_id": video_id,
        "frame_name": frame_name,
        "rows": rows,
    }


def check_image_sizes(
    dataset: PoseDatasetFromList,
    *,
    sample_size: int = 200,
    seed: int = 0,
    show_progress: bool = True,
) -> tuple[list[int], list[int]]:
    """Sample original image dimensions before resizing and print summary stats."""
    rng = random.Random(seed)
    sampled = rng.sample(dataset.image_paths, min(sample_size, len(dataset.image_paths)))
    widths: list[int] = []
    heights: list[int] = []

    with progress(sampled, desc="Checking image sizes", unit="img", leave=False, disable=not show_progress) as bar:
        for path in bar:
            try:
                with Image.open(path) as img:
                    w, h = img.size
                    widths.append(w)
                    heights.append(h)
            except Exception:
                pass

    if widths:
        print(f"Width : min={min(widths)}, max={max(widths)}, median={int(np.median(widths))}")
        print(f"Height: min={min(heights)}, max={max(heights)}, median={int(np.median(heights))}")
        if max(widths) / max(min(widths), 1) > 10:
            print("WARNING: Very large variation in image sizes — check for outliers.")
    return widths, heights


def check_tensor_stats(
    loader: DataLoader,
    *,
    n_batches: int = 5,
    show_progress: bool = True,
) -> dict[str, list[float]]:
    """Compute per-channel RGB mean and std across `n_batches` to verify normalization."""
    all_means, all_stds = [], []
    total = min(n_batches, len(loader))
    with progress(loader, total=total, desc="Checking tensor stats", unit="batch", leave=False, disable=not show_progress) as bar:
        for i, batch in enumerate(bar):
            if i >= n_batches:
                break
            images = batch[0]
            all_means.append(images.mean(dim=[0, 2, 3]).numpy())
            all_stds.append(images.std(dim=[0, 2, 3]).numpy())

    mean = np.array(all_means).mean(axis=0)
    std = np.array(all_stds).mean(axis=0)

    print("Post-normalisation channel stats (target: mean ≈ 0, std ≈ 1):")
    for c, name in enumerate(("R", "G", "B")):
        print(f"  {name}: mean={mean[c]:.3f}, std={std[c]:.3f}")
    if np.abs(mean).max() > 0.5:
        print("WARNING: Mean far from 0 — check normalisation values.")
    if np.abs(std - 1.0).max() > 0.5:
        print("WARNING: Std far from 1 — check normalisation values.")

    return {"mean": mean.tolist(), "std": std.tolist()}


def get_num_videos(dataset: PoseDatasetFromList) -> int:
    """Return number of distinct videos in a `PoseDatasetFromList`."""
    return len({Path(p).parent.name for p in dataset.image_paths})


def check_split(train_dataset: PoseDatasetFromList, val_dataset: PoseDatasetFromList) -> dict[str, Any]:
    """Verify video-level and frame-level balance between train and validation splits."""
    n_vid_train = get_num_videos(train_dataset)
    n_vid_val = get_num_videos(val_dataset)
    n_fr_train = len(train_dataset)
    n_fr_val = len(val_dataset)

    vid_pct = n_vid_val / max(n_vid_train + n_vid_val, 1) * 100.0
    fr_pct = n_fr_val / max(n_fr_train + n_fr_val, 1) * 100.0

    print("-" * 52)
    print(f"{'':<10} {'train':>9} {'val':>9} {'val %':>8}")
    print(f"{'Videos':<10} {n_vid_train:>9} {n_vid_val:>9} {vid_pct:>7.1f}%")
    print(f"{'Frames':<10} {n_fr_train:>9} {n_fr_val:>9} {fr_pct:>7.1f}%")
    print(f"Avg frames/video: train={n_fr_train / max(n_vid_train, 1):.1f}, val={n_fr_val / max(n_vid_val, 1):.1f}")
    if vid_pct < 10.0:
        print("WARNING: Validation set has very few videos (< 10%): results may be noisy.")
    if vid_pct > 40.0:
        print("WARNING: Validation set is large (> 40%): consider using more data for training.")

    return {
        "n_vid_train": n_vid_train,
        "n_vid_val": n_vid_val,
        "n_fr_train": n_fr_train,
        "n_fr_val": n_fr_val,
        "vid_val_pct": vid_pct,
        "frame_val_pct": fr_pct,
    }


def count_missing_bboxes(dataset: PoseDatasetFromList, indices: Sequence[int]) -> int:
    """Count frames in `indices` that lack a usable finite bounding box."""
    nan_ref = 0
    for idx in indices:
        bb = np.asarray(dataset.bboxes[idx], dtype=np.float64).reshape(-1)
        if (not np.isfinite(bb).all()) or ((bb[2] - bb[0]) < 1 and (bb[3] - bb[1]) < 1):
            nan_ref += 1
    print(f"Frames with no usable bbox: {nan_ref} of {len(indices)}")
    return nan_ref


def check_model_sanity(
    model: nn.Module,
    loader: DataLoader,
    *,
    img_size: int = 256,
    hm_size: int = 64,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Verify forward output shape, stride, parameter count, and gradient flow to all parameters."""
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    batch = next(iter(loader))
    img, hm = batch[0].to(dev), batch[1]

    model.zero_grad(set_to_none=True)
    out = model(img)
    if out.shape != hm.shape:
        raise AssertionError(f"Output shape {tuple(out.shape)} != target heatmap shape {tuple(hm.shape)}")
    if model.stride != img_size // hm_size:
        raise AssertionError(f"Model stride {model.stride} != expected {img_size // hm_size}")

    out.mean().backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    n_params = sum(p.numel() for p in model.parameters())

    print("=" * 65)
    print("MODEL ARCHITECTURE & GRADIENT FLOW CHECK")
    print("=" * 65)
    print(f"  Trainable parameters        : {n_params:,}")
    print(f"  Output spatial stride       : {model.stride} (input {img_size}x{img_size} -> heatmap {hm_size}x{hm_size})")
    print(f"  Forward shape check         : {tuple(img.shape)} -> {tuple(out.shape)} (target {tuple(hm.shape)})")
    print(f"  Parameters without gradient : {missing}")
    print("=" * 65)

    return {"n_params": n_params, "stride": model.stride, "out_shape": tuple(out.shape), "missing_grads": missing}


def activation_stats(model: nn.Module, imgs: torch.Tensor) -> dict[str, torch.Tensor]:
    """Forward one batch and record flattened pre-activation outputs of every `nn.Conv2d`."""
    acts: dict[str, torch.Tensor] = {}
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(
                module.register_forward_hook(
                    lambda _mod, _inp, out, key=name: acts.__setitem__(key, out.detach().flatten().cpu())
                )
            )
    model.eval()
    with torch.no_grad():
        model(imgs)
    for hook in hooks:
        hook.remove()
    return acts


def grad_flow(
    model: nn.Module,
    imgs: torch.Tensor,
    hms: torch.Tensor,
    masks: torch.Tensor,
) -> tuple[list[str], list[float]]:
    """Run one backward pass and return `(layer_names, mean_abs_grad)` for all 4D conv weights."""
    model.train()
    model.zero_grad(set_to_none=True)
    loss = heatmap_loss(model(imgs), hms, masks)
    loss.backward()
    names: list[str] = []
    grads: list[float] = []
    for name, param in model.named_parameters():
        if param.grad is not None and param.ndim == 4:
            names.append(name.replace(".weight", ""))
            grads.append(param.grad.abs().mean().item())
    return names, grads


def verify_augmentation_noop(
    train_dataset: PoseDatasetFromList,
    indices: Sequence[int],
    *,
    max_samples: int = 50,
    show_progress: bool = True,
) -> bool:
    """Verify `AugPoseDataset(flip_p=0.0)` reproduces `PoseDatasetFromList` targets exactly."""
    prev_meta = train_dataset.return_meta
    train_dataset.return_meta = True
    noop = AugPoseDataset(train_dataset, flip_p=0.0)
    sample_idxs = list(indices)[:max_samples]
    try:
        with progress(sample_idxs, desc="Verifying aug no-op", unit="img", leave=False, disable=not show_progress) as bar:
            for i in bar:
                a, b = noop[i], train_dataset[i]
                assert torch.allclose(a[0], b[0], atol=1e-5), f"image differs at {i}"
                assert torch.allclose(a[1], b[1], atol=1e-6), f"heatmap differs at {i}"
                assert torch.equal(a[2], b[2]) and torch.allclose(a[3], b[3], atol=1e-4), f"mask/xy differ at {i}"
    finally:
        train_dataset.return_meta = prev_meta
    print(f"No-op check passed across {min(max_samples, len(indices))} frames: AugPoseDataset(0) == PoseDatasetFromList")
    return True


def verify_augmentation_peak_alignment(
    aug_dataset: AugPoseDataset,
    indices: Sequence[int],
    *,
    stride: int = 4,
    max_samples: int = 300,
    show_progress: bool = True,
) -> dict[str, float]:
    """Verify decoded heatmap peaks align with transformed `xy` within one heatmap cell (~stride px)."""
    errs = []
    sample_idxs = list(indices)[:max_samples]
    with progress(sample_idxs, desc="Verifying aug peak alignment", unit="img", leave=False, disable=not show_progress) as bar:
        for i in bar:
            _, hm, mask, xy, _ = aug_dataset[i]
            dist = (decode(hm[None], stride)[0] - xy).norm(dim=-1)[mask > 0]
            if len(dist):
                errs.append(dist)
    all_errs = torch.cat(errs) if errs else torch.tensor([0.0])
    mean_px = float(all_errs.mean().item())
    max_px = float(all_errs.max().item())
    print(f"Peak-vs-xy error: mean={mean_px:.2f}px, max={max_px:.2f}px (expected < ~{stride}px)")
    return {"mean_px": mean_px, "max_px": max_px}


def run_device_check_device(model: nn.Module) -> torch.device:
    """Return the device of `model`'s parameters, falling back to `get_torch_device()`."""
    try:
        return next(model.parameters()).device
    except StopIteration:
        return get_torch_device()
