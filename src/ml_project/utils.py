"""Runtime environment, GPU detection, Google Drive dataset prep, and reproducibility helpers."""

from __future__ import annotations

import os
import random
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ml_project.config import DEFAULT_ARCHIVE_CANDIDATES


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


def set_seed(seed: int = 42, *, verbose: bool = False) -> None:
    """Set RNG seeds for reproducible weight initialization and batch ordering."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    if verbose:
        print(f"Random seed set to: {seed}")


def ensure_dir(path: str | Path) -> Path:
    """Create directory if missing and return it as a Path."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def mount_google_drive(mount_point: str = "/content/drive") -> Path | None:
    """Mount Google Drive when running in Colab; returns None locally."""
    if not is_colab():
        print("[env] Not running in Google Colab; skipping Drive mount.")
        return None
    from google.colab import drive

    drive.mount(mount_point)
    return Path(mount_point)


def prepare_penn_action_dataset(
    local_dir: str | Path = "/content/Penn_Action",
    archive_candidates: Sequence[str | Path] = DEFAULT_ARCHIVE_CANDIDATES,
    *,
    force_extract: bool = False,
) -> Path:
    """Ensure the Penn Action dataset is extracted on local SSD (fast I/O in Colab).

    If `local_dir` already contains `frames/` and `labels/` and `force_extract=False`,
    extraction is skipped immediately.
    """
    local_dataset_dir = Path(local_dir)
    if not force_extract and (local_dataset_dir / "frames").is_dir() and (local_dataset_dir / "labels").is_dir():
        print(f"[data] Dataset already extracted at {local_dataset_dir}")
        return local_dataset_dir

    drive_archive = next((Path(p) for p in archive_candidates if Path(p).exists()), None)
    if drive_archive is None:
        mydrive = Path("/content/drive/MyDrive")
        if mydrive.exists():
            print("Could not find Penn_Action.tar.gz. Entries in MyDrive:")
            for entry in sorted(mydrive.iterdir()):
                if entry.is_dir() or entry.suffix == ".gz":
                    print(f"  - {entry.relative_to(mydrive)}")
        raise FileNotFoundError(
            "Could not find Penn_Action.tar.gz in any candidate path. "
            "Add the shared folder as a Shortcut in 'My Drive' or pass `local_dir` directly."
        )

    local_archive = local_dataset_dir.parent / "Penn_Action.tar.gz"
    if local_dataset_dir.exists():
        print(f"[data] Cleaning existing directory: {local_dataset_dir}")
        shutil.rmtree(local_dataset_dir)
    if local_archive.exists():
        local_archive.unlink()

    drive_sz_gb = drive_archive.stat().st_size / (1024**3)
    print(f"[data] Found archive   : {drive_archive} ({drive_sz_gb:.2f} GB)")
    print(f"[data] Copying archive : {local_archive}")
    local_dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(drive_archive, local_archive)

    print(f"[data] Extracting to   : {local_dataset_dir.parent}")
    try:
        subprocess.run(
            ["tar", "-xzf", str(local_archive), "-C", str(local_dataset_dir.parent)],
            check=True,
        )
    finally:
        if local_archive.exists():
            local_archive.unlink()

    if not (local_dataset_dir / "frames").is_dir():
        raise RuntimeError(f"Extraction finished but {local_dataset_dir / 'frames'} was not found.")
    print(f"[data] Dataset ready at {local_dataset_dir}")
    return local_dataset_dir


def resolve_run_dir(
    colab_dir: str = "/content/drive/MyDrive/PennAction_Project/runs",
    local_dir: str = "outputs/runs",
) -> Path:
    """Select Google Drive run directory in Colab (if mounted) or local outputs/runs."""
    if is_colab() and Path("/content/drive/MyDrive").exists():
        return ensure_dir(colab_dir)
    return ensure_dir(os.environ.get("PENN_RUN_DIR", local_dir))
