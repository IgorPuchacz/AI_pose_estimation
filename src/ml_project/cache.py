"""Content-addressed local disk cache with optional GitHub Release remote sync."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pickle
import shutil
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol


class RemoteCache(Protocol):
    """Minimal protocol for a shared remote artifact store."""

    def download(self, key: str, dest_path: Path) -> bool:
        """Download cached artifact for `key` to `dest_path`. Return True on hit."""

    def upload(self, key: str, src_path: Path) -> bool:
        """Upload cached artifact at `src_path` for `key`. Return True on success."""


def compute_cache_key(
    step_name: str,
    params: Mapping[str, Any],
    source_files: Sequence[str | Path] = (),
) -> str:
    """Compute a deterministic cache key from step name, parameters, and source files."""
    hasher = hashlib.sha256()
    hasher.update(step_name.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(json.dumps(params, sort_keys=True, default=str).encode("utf-8"))

    for src in sorted(Path(p) for p in source_files):
        hasher.update(b"\0")
        hasher.update(src.name.encode("utf-8"))
        if src.is_file():
            hasher.update(src.read_bytes())

    return f"{step_name}-{hasher.hexdigest()[:12]}"


def _has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


def _save_artifact(payload: Any, dest_path: Path) -> None:
    """Atomically write payload to disk using torch.save when available, else pickle."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest_path.parent, prefix=".tmp_", suffix=dest_path.suffix)
    tmp_path = Path(tmp_name)
    os.close(fd)
    try:
        if _has_torch():
            import torch

            torch.save(payload, tmp_path)
        else:
            with tmp_path.open("wb") as handle:
                pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_path.replace(dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_artifact(src_path: Path) -> Any:
    """Load payload from disk using torch.load when available, else pickle."""
    if _has_torch():
        import torch

        try:
            return torch.load(src_path, map_location="cpu", weights_only=True)
        except Exception:
            return torch.load(src_path, map_location="cpu", weights_only=False)
    with src_path.open("rb") as handle:
        return pickle.load(handle)


def _artifact_filename(key: str) -> str:
    ext = ".pt" if _has_torch() else ".pkl"
    return f"{key}{ext}"


def resolve_github_token(explicit_token: str | None = None) -> str | None:
    """Resolve a GitHub token from argument, environment, or Google Colab secrets."""
    if explicit_token:
        return explicit_token
    for env_name in ("GITHUB_TOKEN", "GH_TOKEN"):
        token = os.environ.get(env_name)
        if token:
            return token
    try:
        from google.colab import userdata

        return userdata.get("GITHUB_TOKEN")
    except Exception:
        return None


class GitHubReleaseCache:
    """Share cached artifacts via a GitHub Release tag without Google Drive."""

    def __init__(
        self,
        repo: str,
        tag: str = "ml-cache",
        token: str | None = None,
        timeout: int = 30,
    ) -> None:
        self.repo = repo
        self.tag = tag
        self.token = resolve_github_token(token)
        self.timeout = timeout
        self._api_base = f"https://api.github.com/repos/{self.repo}"

    def _headers(self, content_type: str | None = None) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "ml-project-cache",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def _request_json(
        self,
        url: str,
        method: str = "GET",
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers("application/json" if body is not None else None),
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    def _get_or_create_release(self, create: bool) -> dict[str, Any] | None:
        release = self._request_json(f"{self._api_base}/releases/tags/{self.tag}")
        if release is not None or not create or not self.token:
            return release
        return self._request_json(
            f"{self._api_base}/releases",
            method="POST",
            body={
                "tag_name": self.tag,
                "name": f"Cached Artifacts ({self.tag})",
                "body": "Automated cache storage for ml-project steps.",
                "draft": False,
                "prerelease": True,
            },
        )

    def download(self, key: str, dest_path: Path) -> bool:
        """Download `key` asset from the GitHub Release to `dest_path`."""
        filename = dest_path.name
        try:
            release = self._get_or_create_release(create=False)
            if not release:
                return False
            asset = next((a for a in release.get("assets", []) if a.get("name") == filename), None)
            if not asset:
                return False

            asset_url = asset["url"] if self.token else asset["browser_download_url"]
            headers = self._headers()
            if self.token:
                headers["Accept"] = "application/octet-stream"

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=dest_path.parent, prefix=".dl_")
            tmp_path = Path(tmp_name)
            os.close(fd)
            try:
                req = urllib.request.Request(asset_url, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as resp, tmp_path.open("wb") as out:
                    shutil.copyfileobj(resp, out)
                tmp_path.replace(dest_path)
                return True
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
        except Exception as exc:
            print(f"[cache] Remote download skipped for {key}: {exc}")
            return False

    def upload(self, key: str, src_path: Path) -> bool:
        """Upload `src_path` as a release asset when a token is available."""
        if not self.token:
            return False
        try:
            release = self._get_or_create_release(create=True)
            if not release:
                return False
            for asset in release.get("assets", []):
                if asset.get("name") == src_path.name:
                    return True

            upload_base = release["upload_url"].split("{", 1)[0]
            upload_url = f"{upload_base}?name={src_path.name}"
            req = urllib.request.Request(
                upload_url,
                data=src_path.read_bytes(),
                headers=self._headers("application/octet-stream"),
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout):
                return True
        except Exception as exc:
            print(f"[cache] Remote upload skipped for {key}: {exc}")
            return False


def build_remote_cache(
    remote_repo: str | None,
    remote_tag: str = "ml-cache",
    token: str | None = None,
) -> RemoteCache | None:
    """Build a remote cache backend from config, or return None when disabled."""
    if not remote_repo:
        return None
    return GitHubReleaseCache(repo=remote_repo, tag=remote_tag, token=token)


def cached_step(
    step_name: str,
    params: Mapping[str, Any],
    compute_fn: Callable[[], Any],
    *,
    source_files: Sequence[str | Path] = (),
    cache_dir: str | Path = ".cache",
    use_cache: bool = True,
    force_recompute: bool = False,
    remote: RemoteCache | None = None,
    on_hit: Callable[[Any], None] | None = None,
) -> Any:
    """Load a cached step result if valid, otherwise compute, store, and return it."""
    if not use_cache:
        print(f"[cache] DISABLED: {step_name} — computing...")
        return compute_fn()

    key = compute_cache_key(step_name, params, source_files=source_files)
    cache_path = Path(cache_dir) / _artifact_filename(key)

    if not force_recompute and cache_path.exists():
        print(f"[cache] HIT (local): {key}")
        payload = _load_artifact(cache_path)
        if on_hit is not None:
            on_hit(payload)
        return payload

    if not force_recompute and remote is not None and remote.download(key, cache_path):
        print(f"[cache] HIT (remote): {key}")
        payload = _load_artifact(cache_path)
        if on_hit is not None:
            on_hit(payload)
        return payload

    reason = "forced recompute" if force_recompute else "miss"
    print(f"[cache] {reason.upper()}: {key} — computing...")
    payload = compute_fn()
    _save_artifact(payload, cache_path)
    if remote is not None:
        remote.upload(key, cache_path)
    return payload


def clear_cache(cache_dir: str | Path = ".cache", step_prefix: str | None = None) -> int:
    """Delete cached artifacts in `cache_dir` (optionally filtered by step prefix)."""
    target = Path(cache_dir)
    if not target.exists():
        return 0

    removed = 0
    for item in target.iterdir():
        if not item.is_file():
            continue
        if step_prefix and not item.name.startswith(f"{step_prefix}-"):
            continue
        item.unlink()
        removed += 1
    return removed
