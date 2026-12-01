"""Runtime environment, GPU detection, and reproducibility helpers."""

import random
import sys
from pathlib import Path
from typing import Any


def is_colab() -> bool:
    """Return True when running inside a Google Colab runtime."""
    return "google.colab" in sys.modules


def get_device_info() -> dict[str, Any]:
    """Inspect available compute accelerator without crashing if torch is absent."""
    info: dict[str, Any] = {
        "colab": is_colab(),
        "torch_installed": False,
        "device": "cpu",
        "device_name": "CPU",
    }
    try:
        import torch
    except ImportError:
        return info

    info["torch_installed"] = True
    info["torch_version"] = torch.__version__

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["device"] = "cuda"
        info["device_name"] = props.name
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        info["device"] = "mps"
        info["device_name"] = "Apple Silicon MPS"

    return info


def get_torch_device():
    """Return the best available torch.device (CUDA -> MPS -> CPU)."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Set RNG seeds for reproducible runs across Python and PyTorch."""
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dir(path: str | Path) -> Path:
    """Create directory if missing and return it as a Path."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target
