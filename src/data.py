"""Penn Action dataset loading, Gaussian heatmap encoding, splits, and geometric augmentation."""

from __future__ import annotations

import gc
import math
from collections import defaultdict
from collections.abc import Sequence
from glob import glob
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

from src.config import AugmentConfig, DatasetConfig
from src.utils import log_progress, progress

IMG_SIZE = 256
HM_SIZE = 64
NUM_JOINTS = 13
SIGMA = 2.0

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

JOINT_NAMES: tuple[str, ...] = (
    "Head",
    "L_Shoulder",
    "R_Shoulder",
    "L_Elbow",
    "R_Elbow",
    "L_Wrist",
    "R_Wrist",
    "L_Hip",
    "R_Hip",
    "L_Knee",
    "R_Knee",
    "L_Ankle",
    "R_Ankle",
)

# Penn Action joint order: 0 head, then (L, R) pairs: shoulders 1/2, elbows 3/4,
# wrists 5/6, hips 7/8, knees 9/10, ankles 11/12.
FLIP_PERM = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11], dtype=np.int64)
LEFT_JOINTS = (1, 3, 5, 7, 9, 11)
RIGHT_JOINTS = (2, 4, 6, 8, 10, 12)
FILL_RGB = tuple(int(round(255 * m)) for m in IMAGENET_MEAN)


def joint_mask(xs, ys, vis, width: float, height: float) -> np.ndarray:
    """Return 1.0 for joints that are visible, finite, and inside [0, width) x [0, height).

    Single source of truth shared by heatmap encoding, masked loss, and PCK evaluation.
    """
    xs_arr = np.asarray(xs, dtype=np.float64).reshape(-1)
    ys_arr = np.asarray(ys, dtype=np.float64).reshape(-1)
    vis_arr = np.asarray(vis).reshape(-1)
    ok = (
        (vis_arr > 0)
        & np.isfinite(xs_arr)
        & np.isfinite(ys_arr)
        & (xs_arr >= 0)
        & (xs_arr < width)
        & (ys_arr >= 0)
        & (ys_arr < height)
    )
    return ok.astype(np.float32)


def encode_heatmaps(
    xs,
    ys,
    vis,
    width: float,
    height: float,
    *,
    num_joints: int = NUM_JOINTS,
    hm_size: int = HM_SIZE,
    sigma: float = SIGMA,
) -> np.ndarray:
    """Convert 2D joint coordinates into `(num_joints, hm_size, hm_size)` Gaussian heatmaps."""
    heatmaps = np.zeros((num_joints, hm_size, hm_size), dtype=np.float32)

    xs_arr = np.asarray(xs, dtype=np.float64).reshape(-1)
    ys_arr = np.asarray(ys, dtype=np.float64).reshape(-1)
    mask = joint_mask(xs_arr, ys_arr, vis, width, height)

    scale_x = hm_size / width
    scale_y = hm_size / height
    grid_y, grid_x = np.mgrid[0:hm_size, 0:hm_size]
    denom = 2.0 * (sigma**2)

    for j in range(num_joints):
        if not mask[j]:
            continue
        x = xs_arr[j] * scale_x
        y = ys_arr[j] * scale_y
        heatmaps[j] = np.exp(-((grid_x - x) ** 2 + (grid_y - y) ** 2) / denom)

    return heatmaps


def build_default_transform(
    img_size: int = IMG_SIZE,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Standard non-augmented image transform: resize -> tensor -> ImageNet normalize."""
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def build_to_tensor_norm(
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Convert a PIL image already resized to IMG_SIZE into a normalized tensor."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def aug_matrix(flip: bool, scale: float, angle_deg: float, size: int = IMG_SIZE) -> np.ndarray:
    """Build a 3x3 affine matrix in input-pixel coordinates about the image center.

    Applies flip -> scale -> rotate around `(size/2, size/2)`.
    """
    c = size / 2.0
    a = math.radians(angle_deg)
    t_in = np.array([[1.0, 0.0, -c], [0.0, 1.0, -c], [0.0, 0.0, 1.0]])
    t_out = np.array([[1.0, 0.0, c], [0.0, 1.0, c], [0.0, 0.0, 1.0]])
    f_mat = np.diag([-1.0 if flip else 1.0, 1.0, 1.0])
    s_mat = np.diag([scale, scale, 1.0])
    r_mat = np.array(
        [
            [math.cos(a), -math.sin(a), 0.0],
            [math.sin(a), math.cos(a), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return t_out @ r_mat @ s_mat @ f_mat @ t_in


class PoseDatasetFromList(Dataset):
    """Penn Action frame-level pose dataset.

    - `return_meta=False` -> `(image, heatmaps, raw_vis)`
    - `return_meta=True`  -> `(image, heatmaps, mask, xy, ref)`
      where `mask` is effective visibility, `xy` are GT joints in `img_size` pixels,
      and `ref` is `max(w, h)` of the person bbox in `img_size` pixels (or `NaN` if missing).
    """

    def __init__(
        self,
        image_paths: Sequence[str],
        xs: Sequence[Any],
        ys: Sequence[Any],
        vis: Sequence[Any],
        bboxes: Sequence[Any],
        *,
        transform=None,
        return_meta: bool = False,
        img_size: int = IMG_SIZE,
        hm_size: int = HM_SIZE,
        num_joints: int = NUM_JOINTS,
        sigma: float = SIGMA,
    ) -> None:
        if not (len(image_paths) == len(xs) == len(ys) == len(vis) == len(bboxes)):
            raise ValueError("All annotation lists must have the same length")
        self.image_paths = list(image_paths)
        self.xs = list(xs)
        self.ys = list(ys)
        self.vis = list(vis)
        self.bboxes = list(bboxes)
        self.transform = transform
        self.return_meta = return_meta
        self.img_size = img_size
        self.hm_size = hm_size
        self.num_joints = num_joints
        self.sigma = sigma

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        width, height = image.size

        hm = encode_heatmaps(
            self.xs[idx],
            self.ys[idx],
            self.vis[idx],
            width,
            height,
            num_joints=self.num_joints,
            hm_size=self.hm_size,
            sigma=self.sigma,
        )
        if self.transform is not None:
            image = self.transform(image)

        hm_tensor = torch.from_numpy(hm)
        vis_raw = torch.tensor(self.vis[idx], dtype=torch.float32)

        if not self.return_meta:
            return image, hm_tensor, vis_raw

        xs = np.asarray(self.xs[idx], dtype=np.float64).reshape(-1)
        ys = np.asarray(self.ys[idx], dtype=np.float64).reshape(-1)
        mask = joint_mask(xs, ys, self.vis[idx], width, height)

        sx, sy = self.img_size / width, self.img_size / height
        xy = np.stack([xs * sx, ys * sy], axis=-1)
        xy = np.where(mask[:, None] > 0, xy, 0.0)

        bb = np.asarray(self.bboxes[idx], dtype=np.float64).reshape(-1)
        if np.isfinite(bb).all():
            x1, y1, x2, y2 = bb
            ref = max((x2 - x1) * sx, (y2 - y1) * sy)
            if ref < 1.0:
                ref = float("nan")
        else:
            ref = float("nan")

        return (
            image,
            hm_tensor,
            torch.from_numpy(mask),
            torch.from_numpy(xy.astype(np.float32)),
            torch.tensor(ref, dtype=torch.float32),
        )


class AugPoseDataset(PoseDatasetFromList):
    """Training dataset with synchronized geometric augmentation (flip + L/R swap, scale, rotate).

    Always returns the 5-tuple `(img, hm, mask, xy, ref)`.
    """

    def __init__(
        self,
        base: PoseDatasetFromList,
        flip_p: float = 0.0,
        scale_range: tuple[float, float] | None = None,
        max_rot: float = 0.0,
        *,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
    ) -> None:
        super().__init__(
            base.image_paths,
            base.xs,
            base.ys,
            base.vis,
            base.bboxes,
            transform=None,
            return_meta=True,
            img_size=base.img_size,
            hm_size=base.hm_size,
            num_joints=base.num_joints,
            sigma=base.sigma,
        )
        self.flip_p = flip_p
        self.scale_range = scale_range
        self.max_rot = max_rot
        self.fill_rgb = tuple(int(round(255 * m)) for m in mean)
        self.to_tensor_norm = build_to_tensor_norm(mean=mean, std=std)

    def sample_params(self) -> tuple[bool, float, float]:
        """Sample random `(flip, scale, angle_deg)` using PyTorch's RNG for worker reproducibility."""
        flip = torch.rand(1).item() < self.flip_p
        scale = float(torch.empty(1).uniform_(*self.scale_range)) if self.scale_range else 1.0
        angle = float(torch.empty(1).uniform_(-self.max_rot, self.max_rot)) if self.max_rot > 0 else 0.0
        return flip, scale, angle

    def __getitem__(self, idx: int):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        width, height = image.size
        sx, sy = self.img_size / width, self.img_size / height

        # Non-uniform resize matching torchvision Resize (PIL bilinear)
        image = image.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)

        xs = np.asarray(self.xs[idx], dtype=np.float64).reshape(-1) * sx
        ys = np.asarray(self.ys[idx], dtype=np.float64).reshape(-1) * sy
        vis = np.asarray(self.vis[idx], dtype=np.float64).reshape(-1)
        vis = vis * joint_mask(xs, ys, vis, self.img_size, self.img_size)

        flip, scale, angle = self.sample_params()
        mat = aug_matrix(flip, scale, angle, size=self.img_size)
        if flip or scale != 1.0 or angle != 0.0:
            mat_inv = np.linalg.inv(mat)
            image = image.transform(
                (self.img_size, self.img_size),
                Image.Transform.AFFINE,
                data=tuple(mat_inv[:2].ravel()),
                resample=Image.Resampling.BILINEAR,
                fillcolor=self.fill_rgb,
            )
            pts = mat @ np.stack([xs, ys, np.ones_like(xs)])
            xs, ys = pts[0], pts[1]
            if flip:
                xs, ys, vis = xs[FLIP_PERM], ys[FLIP_PERM], vis[FLIP_PERM]

        hm = encode_heatmaps(
            xs,
            ys,
            vis,
            self.img_size,
            self.img_size,
            num_joints=self.num_joints,
            hm_size=self.hm_size,
            sigma=self.sigma,
        )
        mask = joint_mask(xs, ys, vis, self.img_size, self.img_size)
        xy = np.where(mask[:, None] > 0, np.stack([xs, ys], axis=-1), 0.0)

        bb = np.asarray(self.bboxes[idx], dtype=np.float64).reshape(-1)
        ref = float("nan")
        if np.isfinite(bb).all():
            x1, y1, x2, y2 = bb[0] * sx, bb[1] * sy, bb[2] * sx, bb[3] * sy
            corners = mat @ np.array([[x1, x2, x2, x1], [y1, y1, y2, y2], [1.0, 1.0, 1.0, 1.0]])
            ref = float(max(np.ptp(corners[0]), np.ptp(corners[1])))
            if ref < 1.0:
                ref = float("nan")

        return (
            self.to_tensor_norm(image),
            torch.from_numpy(hm),
            torch.from_numpy(mask),
            torch.from_numpy(xy.astype(np.float32)),
            torch.tensor(ref, dtype=torch.float32),
        )


def build_lists(
    root: str | Path,
    video_ids: Sequence[str],
    *,
    warn: bool = True,
    show_progress: bool = True,
    desc: str = "Loading annotations",
) -> tuple[list[str], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Read `.mat` annotations and frame paths for a list of Penn Action video IDs."""
    import scipy.io as sio

    root_path = Path(root)
    paths: list[str] = []
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    vis: list[np.ndarray] = []
    bboxes: list[np.ndarray] = []

    with progress(video_ids, desc=desc, unit="vid", leave=False, disable=not show_progress) as bar:
        for vid in bar:
            mat = sio.loadmat(root_path / "labels" / f"{vid}.mat", squeeze_me=True)
            x_arr, y_arr, v_arr = (np.atleast_2d(mat[k]) for k in ("x", "y", "visibility"))
            b_arr = np.atleast_2d(mat["bbox"])

            frames = sorted(glob(str(root_path / "frames" / vid / "*.jpg")))
            if not (len(frames) == len(x_arr) == len(y_arr) == len(v_arr)):
                raise ValueError(
                    f"Frame/joint count mismatch in video {vid}: "
                    f"frames={len(frames)}, x={len(x_arr)}, y={len(y_arr)}, vis={len(v_arr)}"
                )

            if len(b_arr) != len(frames):
                if warn:
                    log_progress(
                        f"  [Warning] Video {vid}: {len(frames)} frames, {len(b_arr)} bboxes (padding missing with NaN)"
                    )
                if len(b_arr) < len(frames):
                    missing = len(frames) - len(b_arr)
                    b_arr = np.vstack([b_arr, np.full((missing, 4), np.nan)])
                else:
                    raise ValueError(f"Unexpected bbox count in {vid}: {len(b_arr)} > {len(frames)}")

            paths.extend(frames)
            xs.extend(list(x_arr))
            ys.extend(list(y_arr))
            vis.extend(list(v_arr))
            bboxes.extend(list(b_arr))

    return paths, xs, ys, vis, bboxes


def split_video_ids(
    root: str | Path,
    *,
    val_fraction: float = 0.1,
    seed: int = 0,
    show_progress: bool = True,
) -> tuple[list[str], list[str], list[str]]:
    """Split Penn Action videos into `(train_ids, val_ids, test_ids)` by video ID."""
    import scipy.io as sio

    root_path = Path(root)
    video_ids = sorted(p.name for p in (root_path / "frames").iterdir() if p.is_dir())
    flags: dict[str, int] = {}
    with progress(video_ids, desc="Reading video split flags", unit="vid", leave=False, disable=not show_progress) as bar:
        for vid in bar:
            flags[vid] = int(sio.loadmat(root_path / "labels" / f"{vid}.mat", squeeze_me=True)["train"])

    train_pool = [v for v in video_ids if flags[v] == 1]
    test_ids = [v for v in video_ids if flags[v] != 1]

    rng = np.random.RandomState(seed)
    n_val = int(val_fraction * len(train_pool))
    val_set = set(rng.choice(train_pool, n_val, replace=False))

    val_ids = sorted(val_set)
    train_ids = [v for v in train_pool if v not in val_set]
    return train_ids, val_ids, test_ids


def dev_indices(dataset: PoseDatasetFromList, every: int) -> list[int]:
    """Return sorted indices selecting every `every`-th frame from each video."""
    per_video: dict[str, list[int]] = defaultdict(list)
    for i, path in enumerate(dataset.image_paths):
        per_video[Path(path).parent.name].append(i)
    keep: list[int] = []
    for idxs in per_video.values():
        keep.extend(idxs[::every])
    return sorted(keep)


def prepare_penn_action_data(
    config: DatasetConfig | None = None,
    *,
    return_meta: bool = True,
    warn: bool = True,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Build full splits, temporal dev subsets, and PyTorch DataLoaders for Penn Action."""
    cfg = config or DatasetConfig()
    transform = build_default_transform(
        img_size=cfg.img_size,
        mean=cfg.imagenet_mean,
        std=cfg.imagenet_std,
    )

    train_ids, val_ids, test_ids = split_video_ids(
        cfg.root,
        val_fraction=cfg.val_split,
        seed=cfg.split_seed,
        show_progress=show_progress,
    )

    ds_kwargs = {
        "transform": transform,
        "return_meta": return_meta,
        "img_size": cfg.img_size,
        "hm_size": cfg.hm_size,
        "num_joints": cfg.num_joints,
        "sigma": cfg.sigma,
    }
    train_dataset = PoseDatasetFromList(
        *build_lists(cfg.root, train_ids, warn=warn, show_progress=show_progress, desc="Loading train annotations"),
        **ds_kwargs,
    )
    val_dataset = PoseDatasetFromList(
        *build_lists(cfg.root, val_ids, warn=warn, show_progress=show_progress, desc="Loading val annotations"),
        **ds_kwargs,
    )
    test_dataset = PoseDatasetFromList(
        *build_lists(cfg.root, test_ids, warn=warn, show_progress=show_progress, desc="Loading test annotations"),
        **ds_kwargs,
    )

    train_dev_idxs = dev_indices(train_dataset, cfg.dev_every_train)
    val_dev_idxs = dev_indices(val_dataset, cfg.dev_every_val)
    train_dev = Subset(train_dataset, train_dev_idxs)
    val_dev = Subset(val_dataset, val_dev_idxs)

    pin = cfg.pin_memory and torch.cuda.is_available()
    persist = cfg.num_workers > 0
    train_loader = DataLoader(
        train_dev,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=persist,
    )
    val_loader = DataLoader(
        val_dev,
        batch_size=cfg.val_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=persist,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.val_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=persist,
    )

    return {
        "config": cfg,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "train_dev": train_dev,
        "val_dev": val_dev,
        "train_dev_indices": train_dev_idxs,
        "val_dev_indices": val_dev_idxs,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
    }


def make_aug_loader(
    train_dataset: PoseDatasetFromList,
    subset_indices: Sequence[int],
    aug_config: AugmentConfig | dict[str, Any],
    *,
    batch_size: int = 32,
    num_workers: int = 2,
    pin_memory: bool = False,
) -> DataLoader:
    """Create a DataLoader wrapping `AugPoseDataset` over the given dev subset indices."""
    gc.collect()
    if isinstance(aug_config, AugmentConfig):
        aug_kwargs = {
            "flip_p": aug_config.flip_p,
            "scale_range": aug_config.scale_range,
            "max_rot": aug_config.max_rot,
        }
    else:
        aug_kwargs = dict(aug_config)

    aug_ds = AugPoseDataset(train_dataset, **aug_kwargs)
    pin = pin_memory and torch.cuda.is_available()
    return DataLoader(
        Subset(aug_ds, list(subset_indices)),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=num_workers > 0,
    )
