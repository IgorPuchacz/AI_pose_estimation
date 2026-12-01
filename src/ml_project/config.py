"""Experiment configuration definitions and validation."""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class TrainConfig:
    """Hyperparameters and runtime settings for a training run."""

    seed: int = 42
    num_samples: int = 2048
    input_dim: int = 16
    hidden_dim: int = 64
    num_classes: int = 2
    batch_size: int = 64
    epochs: int = 10
    learning_rate: float = 1e-3
    val_split: float = 0.2
    checkpoint_dir: str = "outputs/checkpoints"
    use_cache: bool = True
    cache_dir: str = ".cache"
    force_recompute: tuple[str, ...] = ()
    remote_cache_repo: str | None = None
    remote_cache_tag: str = "ml-cache"

    def __post_init__(self) -> None:
        self.force_recompute = tuple(self.force_recompute)
        if self.num_samples < 2:
            raise ValueError("num_samples must be at least 2")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 < self.val_split < 1.0:
            raise ValueError("val_split must be strictly between 0 and 1")

    def data_params(self) -> dict[str, Any]:
        """Return parameters that affect dataset generation and splitting."""
        return {
            "seed": self.seed,
            "num_samples": self.num_samples,
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "val_split": self.val_split,
        }

    def train_params(self) -> dict[str, Any]:
        """Return parameters that affect model architecture and training."""
        return {
            **self.data_params(),
            "hidden_dim": self.hidden_dim,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
        }

    def should_recompute(self, step_name: str) -> bool:
        """Return True if `step_name` (or 'all') is marked for forced recomputation."""
        return "all" in self.force_recompute or step_name in self.force_recompute

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)
