"""Typed configuration dataclasses and validation for Penn Action pose estimation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

DEFAULT_ARCHIVE_CANDIDATES: tuple[str, ...] = (
    "/content/drive/MyDrive/pennaction_project/Penn_Action.tar.gz",
    "/content/drive/MyDrive/PennAction_Project/Penn_Action.tar.gz",
    "/content/drive/MyDrive/Penn_Action.tar.gz",
)

DEFAULT_DRIVE_PROJECT_CANDIDATES: tuple[str, ...] = (
    "/content/drive/MyDrive/pennaction_project",
    "/content/drive/MyDrive/PennAction_Project",
)

VALID_ARCHS = ("toy_unet", "deep_unet")
VALID_INITS = ("default", "small", "kaiming")
VALID_OPTIMIZERS = ("adam", "adamw", "sgd", "momentum")
VALID_SCHEDULES = ("constant", "cosine")


@dataclass
class DatasetConfig:
    """Dataset paths, preprocessing constants, split ratios, and DataLoader settings."""

    root: str = "/content/Penn_Action"
    img_size: int = 256
    hm_size: int = 64
    num_joints: int = 13
    sigma: float = 2.0
    imagenet_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    val_split: float = 0.1
    split_seed: int = 0
    dev_every_train: int = 20
    dev_every_val: int = 10
    batch_size: int = 32
    val_batch_size: int = 64
    num_workers: int = 2
    pin_memory: bool = False
    archive_candidates: tuple[str, ...] = DEFAULT_ARCHIVE_CANDIDATES
    run_dir: str = "/content/drive/MyDrive/pennaction_project/runs"

    def __post_init__(self) -> None:
        self.archive_candidates = tuple(self.archive_candidates)
        if self.img_size < 1 or self.hm_size < 1:
            raise ValueError("img_size and hm_size must be positive")
        if self.img_size % self.hm_size != 0:
            raise ValueError("img_size must be divisible by hm_size")
        if self.num_joints < 1:
            raise ValueError("num_joints must be positive")
        if self.sigma <= 0:
            raise ValueError("sigma must be positive")
        if not 0.0 < self.val_split < 1.0:
            raise ValueError("val_split must be strictly between 0 and 1")
        if self.dev_every_train < 1 or self.dev_every_val < 1:
            raise ValueError("dev_every_train and dev_every_val must be >= 1")
        if self.batch_size < 1 or self.val_batch_size < 1:
            raise ValueError("batch_size and val_batch_size must be positive")

    @property
    def stride(self) -> int:
        """Spatial stride from input image to output heatmap."""
        return self.img_size // self.hm_size

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelConfig:
    """Architecture, depth, normalization, and initialization settings."""

    arch: str = "toy_unet"
    num_joints: int = 13
    widths: tuple[int, ...] = (16, 32, 64, 128, 256)
    n_up: int = 2
    n_convs: int = 2
    batchnorm: bool = False
    init: str = "default"

    def __post_init__(self) -> None:
        self.widths = tuple(self.widths)
        if self.arch not in VALID_ARCHS:
            raise ValueError(f"arch must be one of {VALID_ARCHS}, got {self.arch!r}")
        if self.init not in VALID_INITS:
            raise ValueError(f"init must be one of {VALID_INITS}, got {self.init!r}")
        if self.num_joints < 1:
            raise ValueError("num_joints must be positive")
        if len(self.widths) < 2:
            raise ValueError("widths must have at least 2 levels")
        if not 0 <= self.n_up < len(self.widths):
            raise ValueError("n_up must be between 0 and len(widths) - 1")
        if self.n_convs < 1:
            raise ValueError("n_convs must be >= 1")

    @property
    def stride(self) -> int:
        return 2 ** (len(self.widths) - 1 - self.n_up)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AugmentConfig:
    """Geometric data augmentation parameters for training."""

    flip_p: float = 0.0
    scale_range: tuple[float, float] | None = None
    max_rot: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.flip_p <= 1.0:
            raise ValueError("flip_p must be in [0, 1]")
        if self.scale_range is not None:
            self.scale_range = (float(self.scale_range[0]), float(self.scale_range[1]))
            if self.scale_range[0] <= 0 or self.scale_range[0] > self.scale_range[1]:
                raise ValueError("scale_range must be (low, high) with 0 < low <= high")
        if self.max_rot < 0:
            raise ValueError("max_rot must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainConfig:
    """Hyperparameters and runtime settings for a pose estimation experiment."""

    name: str = "baseline"
    seed: int = 0
    epochs: int = 10
    learning_rate: float = 1e-3
    optimizer: str = "adam"
    momentum: float = 0.9
    weight_decay: float = 0.0
    schedule: str = "constant"
    warmup_epochs: float = 0.0
    min_lr_factor: float = 0.0
    patience: int | None = None
    keep_best: bool = False
    model: ModelConfig = field(default_factory=ModelConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    run_dir: str = "outputs/runs"

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.optimizer not in VALID_OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {VALID_OPTIMIZERS}, got {self.optimizer!r}")
        if self.schedule not in VALID_SCHEDULES:
            raise ValueError(f"schedule must be one of {VALID_SCHEDULES}, got {self.schedule!r}")
        if self.warmup_epochs < 0:
            raise ValueError("warmup_epochs must be non-negative")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if self.patience is not None and self.patience < 1:
            raise ValueError("patience must be positive when specified")

    def to_run_config(self, arch_label: str | None = None) -> dict[str, Any]:
        """Return the compact config dictionary stored in run JSON files for resume verification."""
        cfg: dict[str, Any] = {
            "lr": self.learning_rate,
            "epochs": self.epochs,
            "warmup_epochs": self.warmup_epochs,
            "schedule": self.schedule,
            "min_lr_factor": self.min_lr_factor,
            "optimizer": self.optimizer,
            "momentum": self.momentum if self.optimizer == "momentum" else 0.0,
            "weight_decay": self.weight_decay,
            "patience": self.patience,
        }
        if arch_label is not None:
            cfg["arch"] = arch_label
        return cfg

    def to_dict(self) -> dict[str, Any]:
        """Serialize full configuration to a plain dictionary."""
        return asdict(self)
