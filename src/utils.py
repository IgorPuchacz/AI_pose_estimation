"""Runtime environment, GPU detection, Google Drive dataset prep, and reproducibility helpers."""

from __future__ import annotations

import os
import random
import shutil
import subprocess
import sys
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.config import DEFAULT_ARCHIVE_CANDIDATES, DEFAULT_DRIVE_PROJECT_CANDIDATES


class _DummyProgress:
    """Fallback progress wrapper when `tqdm` is unavailable or disabled."""

    def __init__(self, iterable=None, total: int | None = None, **_kwargs: Any) -> None:
        self._iterable = iterable
        self.total = total

    def __iter__(self):
        if self._iterable is None:
            return iter(())
        return iter(self._iterable)

    def __enter__(self) -> _DummyProgress:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def update(self, n: int = 1) -> None:
        pass

    def set_postfix(self, ordered_dict=None, refresh: bool = True, **kwargs: Any) -> None:
        pass

    def set_description(self, desc: str | None = None, refresh: bool = True) -> None:
        pass

    def close(self) -> None:
        pass


def progress(
    iterable=None,
    *,
    desc: str | None = None,
    total: int | None = None,
    unit: str = "it",
    leave: bool = True,
    disable: bool = False,
    **kwargs: Any,
):
    """Wrap an iterable or manual counter with `tqdm.auto`, falling back cleanly if unavailable."""
    if disable:
        return _DummyProgress(iterable, total=total)
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return _DummyProgress(iterable, total=total)
    return tqdm(iterable, desc=desc, total=total, unit=unit, leave=leave, **kwargs)


def log_progress(message: str) -> None:
    """Print a status line without corrupting active tqdm progress bars."""
    try:
        from tqdm.auto import tqdm
    except ImportError:
        print(message)
        return
    tqdm.write(message)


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
    """Mount Google Drive when running in Colab (no-op if already mounted); returns None locally."""
    if not is_colab():
        print("[env] Not running in Google Colab; skipping Drive mount.")
        return None
    mount_path = Path(mount_point)
    if (mount_path / "MyDrive").exists():
        return mount_path
    from google.colab import drive

    drive.mount(mount_point)
    return mount_path


def _copy_file_with_progress(
    src: Path,
    dst: Path,
    *,
    total_bytes: int | None = None,
    chunk_size: int = 8 * 1024 * 1024,
) -> None:
    """Copy a large file in chunks while displaying a byte-level progress bar."""
    size = total_bytes if total_bytes is not None else src.stat().st_size
    with (
        src.open("rb") as f_src,
        dst.open("wb") as f_dst,
        progress(
            total=size,
            desc="Copying archive",
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            leave=False,
        ) as bar,
    ):
        while True:
            chunk = f_src.read(chunk_size)
            if not chunk:
                break
            f_dst.write(chunk)
            bar.update(len(chunk))
    shutil.copystat(src, dst)


def _extract_tar_gz_with_progress(archive_path: Path, dest_dir: Path) -> None:
    """Extract a `.tar.gz` archive with native `tar` while streaming progress."""
    cmd = ["tar", "-xzvf", str(archive_path), "-C", str(dest_dir)]
    tail: deque[str] = deque(maxlen=20)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    assert proc.stdout is not None
    with progress(desc="Extracting archive", unit="file", leave=False) as bar:
        for line in proc.stdout:
            tail.append(line.rstrip())
            bar.update(1)
    ret = proc.wait()
    if ret != 0:
        detail = "\n".join(tail)
        raise subprocess.CalledProcessError(ret, cmd, output=detail)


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

    drive_sz = drive_archive.stat().st_size
    drive_sz_gb = drive_sz / (1024**3)
    print(f"[data] Found archive   : {drive_archive} ({drive_sz_gb:.2f} GB)")
    print(f"[data] Copying archive : {local_archive}")
    local_dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    _copy_file_with_progress(drive_archive, local_archive, total_bytes=drive_sz)

    print(f"[data] Extracting to   : {local_dataset_dir.parent}")
    try:
        _extract_tar_gz_with_progress(local_archive, local_dataset_dir.parent)
    finally:
        if local_archive.exists():
            local_archive.unlink()

    if not (local_dataset_dir / "frames").is_dir():
        raise RuntimeError(f"Extraction finished but {local_dataset_dir / 'frames'} was not found.")
    print(f"[data] Dataset ready at {local_dataset_dir}")
    return local_dataset_dir


def resolve_run_dir(
    colab_dir: str | None = None,
    local_dir: str = "outputs/runs",
    project_candidates: Sequence[str | Path] = DEFAULT_DRIVE_PROJECT_CANDIDATES,
) -> Path:
    """Select Google Drive run directory in Colab (if mounted) or local outputs/runs."""
    if is_colab() and Path("/content/drive/MyDrive").exists():
        if colab_dir is not None:
            return ensure_dir(colab_dir)
        project_dir = next((Path(p) for p in project_candidates if Path(p).is_dir()), None)
        if project_dir is not None:
            return ensure_dir(project_dir / "runs")
        return ensure_dir(Path(project_candidates[0]) / "runs")
    return ensure_dir(os.environ.get("PENN_RUN_DIR", local_dir))


def verify_drive_project_dir(
    project_candidates: Sequence[str | Path] = DEFAULT_DRIVE_PROJECT_CANDIDATES,
    *,
    mydrive_root: str | Path = "/content/drive/MyDrive",
    require_in_colab: bool = True,
    require_runs_dir: bool = False,
) -> Path | None:
    """Fail fast if the shared `pennaction_project` Drive folder is missing, and report `runs/` contents.

    Returns the resolved `runs/` directory Path in Colab (or when `project_candidates` exist),
    or `None` when running locally without Google Drive mounted.
    """
    mydrive = Path(mydrive_root)
    if not is_colab() and not mydrive.exists():
        print("[drive] Local runtime — skipping Google Drive shortcut check.")
        return None

    if require_in_colab and not mydrive.exists():
        raise FileNotFoundError(
            f"Google Drive is not mounted at '{mydrive}'. Call mount_google_drive() first."
        )

    project_dir = next((Path(p) for p in project_candidates if Path(p).is_dir()), None)
    if project_dir is None:
        visible = []
        if mydrive.exists():
            visible = sorted(p.name for p in mydrive.iterdir())[:25]
        raise FileNotFoundError(
            "Cannot find 'pennaction_project' in Google Drive ('MyDrive'). "
            "If the folder was shared with you, open Google Drive -> 'Shared with me' -> "
            "right-click 'pennaction_project' -> Organize -> Add shortcut to Drive -> My Drive.\n"
            f"Checked: {[str(p) for p in project_candidates]}\n"
            f"Visible in MyDrive: {visible}"
        )

    runs_dir = project_dir / "runs"
    if require_runs_dir and not runs_dir.is_dir():
        raise FileNotFoundError(
            f"Found '{project_dir}', but expected subfolder '{runs_dir}' does not exist."
        )
    runs_dir.mkdir(parents=True, exist_ok=True)

    files = [p for p in runs_dir.iterdir() if p.is_file()]
    n_json = sum(1 for p in files if p.suffix == ".json")
    n_pt = sum(1 for p in files if p.suffix == ".pt")
    has_csv = (runs_dir / "experiment_log.csv").is_file()

    print("=" * 60)
    print("GOOGLE DRIVE PROJECT CHECK")
    print("=" * 60)
    print(f"  Project folder    : {project_dir}")
    print(f"  Runs folder       : {runs_dir}")
    print(f"  Files in runs/    : {len(files)} total ({n_json} .json, {n_pt} .pt, log_csv={has_csv})")
    print("=" * 60)
    return runs_dir


def load_state_dict_safe(path: str | Path, device: Any = "cpu") -> dict[str, Any]:
    """Load a PyTorch state_dict cleanly across PyTorch versions (`weights_only` safe)."""
    import torch

    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)
