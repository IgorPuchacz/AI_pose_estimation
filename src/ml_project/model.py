"""Neural network architecture definitions."""

import torch
from torch import nn

from ml_project.config import TrainConfig


class SimpleMLP(nn.Module):
    """Lightweight two-layer MLP classifier."""

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(config: TrainConfig) -> SimpleMLP:
    """Instantiate model from TrainConfig."""
    return SimpleMLP(
        input_dim=config.input_dim,
        hidden_dim=config.hidden_dim,
        num_classes=config.num_classes,
    )
