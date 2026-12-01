"""Pose estimation neural network architectures (ToyUNet and DeepUNet) and weight initialization."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from ml_project.config import ModelConfig
from ml_project.utils import get_torch_device


class ConvBlock(nn.Module):
    """Two 3x3 convolutions (+ optional BatchNorm) + ReLU: the baseline ToyUNet block."""

    def __init__(self, cin: int, cout: int, batchnorm: bool) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(2):
            layers.append(nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1, bias=not batchnorm))
            if batchnorm:
                layers.append(nn.BatchNorm2d(cout))
            layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ToyUNet(nn.Module):
    """Compact 5-level U-Net for 2D heatmap regression.

    Output stride = `2 ** (len(widths) - 1 - n_up)`.
    Default: `(B, 3, 256, 256) -> (B, 13, 64, 64)` (stride 4).
    """

    def __init__(
        self,
        num_joints: int = 13,
        widths: Sequence[int] = (16, 32, 64, 128, 256),
        n_up: int = 2,
        batchnorm: bool = False,
    ) -> None:
        super().__init__()
        self.num_joints = num_joints
        self.enc = nn.ModuleList()
        cin = 3
        for w in widths:
            self.enc.append(ConvBlock(cin, w, batchnorm))
            cin = w
        self.pool = nn.MaxPool2d(2)

        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(n_up):
            lvl = len(widths) - 2 - i
            self.up.append(nn.ConvTranspose2d(widths[lvl + 1], widths[lvl], 2, stride=2))
            self.dec.append(ConvBlock(2 * widths[lvl], widths[lvl], batchnorm))

        self.head = nn.Conv2d(widths[len(widths) - 1 - n_up], num_joints, 1)
        self.stride = 2 ** (len(widths) - 1 - n_up)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats: list[torch.Tensor] = []
        for i, blk in enumerate(self.enc):
            x = blk(x) if i == 0 else blk(self.pool(x))
            feats.append(x)
        for i, (up, dec) in enumerate(zip(self.up, self.dec)):
            x = dec(torch.cat([up(x), feats[len(self.enc) - 2 - i]], dim=1))
        return self.head(x)


class DeepConvBlock(nn.Module):
    """Configurable depth block: `n_convs` x `[Conv3x3 -> (BatchNorm) -> ReLU]`."""

    def __init__(self, c_in: int, c_out: int, n_convs: int, batchnorm: bool) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(n_convs):
            layers.append(nn.Conv2d(c_in if i == 0 else c_out, c_out, 3, padding=1, bias=not batchnorm))
            if batchnorm:
                layers.append(nn.BatchNorm2d(c_out))
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DeepUNet(nn.Module):
    """U-Net with configurable convolutions per block (`n_convs`), BatchNorm, and weight init.

    Encoder: 5 levels (`256 -> 16` px). Decoder: `n_up` upsamplings with skips -> `64x64` output.
    """

    def __init__(
        self,
        n_joints: int = 13,
        widths: Sequence[int] = (16, 32, 64, 128, 256),
        n_convs: int = 2,
        n_up: int = 2,
        batchnorm: bool = False,
        init: str = "kaiming",
    ) -> None:
        super().__init__()
        self.stride = 2 ** (len(widths) - 1 - n_up)
        self.num_joints = n_joints

        self.enc = nn.ModuleList()
        c = 3
        for w in widths:
            self.enc.append(DeepConvBlock(c, w, n_convs, batchnorm))
            c = w
        self.pool = nn.MaxPool2d(2)

        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for k in range(n_up):
            skip_w = widths[-2 - k]
            self.up.append(nn.ConvTranspose2d(c, skip_w, 2, stride=2))
            self.dec.append(DeepConvBlock(2 * skip_w, skip_w, n_convs, batchnorm))
            c = skip_w
        self.head = nn.Conv2d(c, n_joints, 1)

        if init != "default":
            init_weights(self, init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        for i, block in enumerate(self.enc):
            x = block(x)
            if i < len(self.enc) - 1:
                skips.append(x)
                x = self.pool(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x)


def init_weights(model: nn.Module, scheme: str) -> None:
    """Apply weight initialization: `'default'`, `'small'` (`N(0, 0.01^2)`), or `'kaiming'`."""
    if scheme == "default":
        return
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            if scheme == "small":
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
            elif scheme == "kaiming":
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            else:
                raise ValueError(f"Unknown initialization scheme: {scheme!r}")
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def build_model(
    config: ModelConfig | None = None,
    *,
    init: str | None = None,
    batchnorm: bool | None = None,
    device: torch.device | str | None = None,
    **kwargs,
) -> nn.Module:
    """Instantiate a `ToyUNet` or `DeepUNet` from `ModelConfig` (or defaults) and move to device."""
    cfg = config or ModelConfig()
    eff_init = init if init is not None else cfg.init
    eff_bn = batchnorm if batchnorm is not None else cfg.batchnorm

    if cfg.arch == "toy_unet":
        model: nn.Module = ToyUNet(
            num_joints=kwargs.pop("num_joints", cfg.num_joints),
            widths=kwargs.pop("widths", cfg.widths),
            n_up=kwargs.pop("n_up", cfg.n_up),
            batchnorm=eff_bn,
            **kwargs,
        )
        init_weights(model, eff_init)
    elif cfg.arch == "deep_unet":
        model = DeepUNet(
            n_joints=kwargs.pop("n_joints", cfg.num_joints),
            widths=kwargs.pop("widths", cfg.widths),
            n_convs=kwargs.pop("n_convs", cfg.n_convs),
            n_up=kwargs.pop("n_up", cfg.n_up),
            batchnorm=eff_bn,
            init=eff_init,
            **kwargs,
        )
    else:
        raise ValueError(f"Unknown model architecture: {cfg.arch!r}")

    target_device = torch.device(device) if device is not None else get_torch_device()
    return model.to(target_device)


def count_conv_layers(model: nn.Module) -> int:
    """Count total `nn.Conv2d` layers in a model."""
    return sum(isinstance(m, nn.Conv2d) for m in model.modules())
