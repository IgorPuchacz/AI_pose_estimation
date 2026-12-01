"""Unit tests runnable locally without requiring a GPU."""

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cache import cached_step, clear_cache, compute_cache_key  # noqa: E402
from src.config import AugmentConfig, DatasetConfig, ModelConfig, TrainConfig  # noqa: E402
from src.utils import ensure_dir, get_device_info, is_colab, log_progress, progress, set_seed  # noqa: E402
from src.viz import format_device_summary, format_eval_summary  # noqa: E402

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
NUMPY_AVAILABLE = importlib.util.find_spec("numpy") is not None


class _FakeRemoteCache:
    """In-memory RemoteCache implementation for offline unit tests."""

    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}
        self.downloads = 0
        self.uploads = 0

    def download(self, key: str, dest_path: Path) -> bool:
        self.downloads += 1
        data = self.store.get(key)
        if data is None:
            return False
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(data)
        return True

    def upload(self, key: str, src_path: Path) -> bool:
        self.uploads += 1
        self.store[key] = src_path.read_bytes()
        return True


class TestConfigAndUtils(unittest.TestCase):
    def test_default_configs_are_valid(self) -> None:
        ds_cfg = DatasetConfig()
        self.assertEqual(ds_cfg.stride, 4)
        self.assertEqual(ds_cfg.num_joints, 13)

        model_cfg = ModelConfig()
        self.assertEqual(model_cfg.stride, 4)
        self.assertEqual(model_cfg.arch, "toy_unet")

        aug_cfg = AugmentConfig(flip_p=0.5, scale_range=(0.75, 1.25), max_rot=30.0)
        self.assertEqual(aug_cfg.scale_range, (0.75, 1.25))

        train_cfg = TrainConfig(name="exp0", epochs=20, learning_rate=1e-3, schedule="cosine")
        run_cfg = train_cfg.to_run_config()
        self.assertEqual(run_cfg["lr"], 1e-3)
        self.assertEqual(run_cfg["schedule"], "cosine")
        self.assertEqual(run_cfg["momentum"], 0.0)

    def test_invalid_configs_raise(self) -> None:
        with self.assertRaises(ValueError):
            DatasetConfig(img_size=250, hm_size=64)
        with self.assertRaises(ValueError):
            DatasetConfig(val_split=1.5)
        with self.assertRaises(ValueError):
            ModelConfig(arch="unknown")
        with self.assertRaises(ValueError):
            ModelConfig(init="bogus")
        with self.assertRaises(ValueError):
            AugmentConfig(flip_p=1.2)
        with self.assertRaises(ValueError):
            AugmentConfig(scale_range=(1.5, 0.5))
        with self.assertRaises(ValueError):
            TrainConfig(epochs=0)
        with self.assertRaises(ValueError):
            TrainConfig(optimizer="rmsprop")

    def test_device_info_and_seed(self) -> None:
        set_seed(123)
        info = get_device_info()
        self.assertFalse(is_colab())
        self.assertIn(info["device"], {"cpu", "cuda", "mps"})
        self.assertIn("Runtime Environment", format_device_summary(info))

    def test_eval_summary_renders_cleanly(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            summary = format_eval_summary(
                {"loss": 0.00192, "pck@0.2": 0.8074, "correct@0.2": 7550, "total@0.2": 9351},
                title="Validation Summary",
            )
        self.assertIn("80.74%", summary)
        self.assertIn("7550 / 9351", buf.getvalue())

    def test_main_notebook_is_clean_and_thin(self) -> None:
        nb_path = ROOT / "main.ipynb"
        self.assertTrue(nb_path.is_file())
        self.assertFalse((ROOT / "notebooks").exists())
        self.assertFalse((ROOT / "src" / "ml_project").exists())
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        for cell in data["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
                src = "".join(cell["source"])
                self.assertNotIn("class ToyUNet", src)
                self.assertNotIn("class DeepUNet", src)
                self.assertNotIn("class PoseDatasetFromList", src)

    def test_progress_helper_and_log_progress(self) -> None:
        items = [1, 2, 3]
        self.assertEqual(list(progress(items, desc="test", disable=True)), items)

        collected = []
        with progress(items, desc="ctx", total=len(items), disable=True) as bar:
            bar.set_description("running")
            for item in bar:
                collected.append(item)
                bar.set_postfix(item=item)
        self.assertEqual(collected, items)

        with progress(total=2, desc="manual", disable=True) as manual_bar:
            manual_bar.update(1)
            manual_bar.update(1)

        buf = io.StringIO()
        with redirect_stdout(buf):
            log_progress("epoch finished")
        self.assertIn("epoch finished", buf.getvalue())


class TestStepCache(unittest.TestCase):
    def test_cache_key_changes_with_params_and_source_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            src_file = Path(tmpdir) / "step.py"
            src_file.write_text("x = 1\n", encoding="utf-8")

            key1 = compute_cache_key("prep", {"a": 1, "b": 2}, source_files=[src_file])
            key2 = compute_cache_key("prep", {"b": 2, "a": 1}, source_files=[src_file])
            self.assertEqual(key1, key2)

            key_diff_param = compute_cache_key("prep", {"a": 2, "b": 2}, source_files=[src_file])
            self.assertNotEqual(key1, key_diff_param)

            src_file.write_text("x = 2\n", encoding="utf-8")
            key_diff_src = compute_cache_key("prep", {"a": 1, "b": 2}, source_files=[src_file])
            self.assertNotEqual(key1, key_diff_src)

    def test_local_hit_miss_force_and_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir) / ".cache"
            calls = 0

            def compute() -> dict[str, int]:
                nonlocal calls
                calls += 1
                return {"value": 42, "call": calls}

            res1 = cached_step("demo", {"seed": 1}, compute, cache_dir=cache_dir)
            res2 = cached_step("demo", {"seed": 1}, compute, cache_dir=cache_dir)
            self.assertEqual(calls, 1)
            self.assertEqual(res1, res2)

            res3 = cached_step("demo", {"seed": 1}, compute, cache_dir=cache_dir, force_recompute=True)
            self.assertEqual(calls, 2)
            self.assertEqual(res3["call"], 2)

            self.assertEqual(clear_cache(cache_dir, step_prefix="demo"), 1)
            self.assertEqual(clear_cache(cache_dir), 0)

    def test_remote_cache_sync(self) -> None:
        remote = _FakeRemoteCache()
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            calls = 0

            def compute() -> dict[str, str]:
                nonlocal calls
                calls += 1
                return {"summary": "ok"}

            out1 = cached_step("step", {"k": 1}, compute, cache_dir=tmp1, remote=remote)
            out2 = cached_step("step", {"k": 1}, compute, cache_dir=tmp2, remote=remote)
            self.assertEqual(calls, 1)
            self.assertEqual(remote.uploads, 1)
            self.assertEqual(out1, out2)


@unittest.skipUnless(TORCH_AVAILABLE and NUMPY_AVAILABLE, "PyTorch/NumPy not installed in this local environment")
class TestPoseModules(unittest.TestCase):
    def test_heatmap_encoding_and_decoding_roundtrip(self) -> None:
        import numpy as np
        import torch
        from src.data import encode_heatmaps, joint_mask
        from src.train import decode, heatmap_loss, pck_counts

        xs = np.array([128.0] * 13)
        ys = np.array([64.0] * 13)
        vis = np.array([1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32)

        mask = joint_mask(xs, ys, vis, width=256, height=256)
        self.assertEqual(mask[2], 0.0)
        self.assertEqual(mask[0], 1.0)

        hm = encode_heatmaps(xs, ys, vis, width=256, height=256)
        self.assertEqual(hm.shape, (13, 64, 64))
        self.assertEqual(float(hm[2].max()), 0.0)
        self.assertGreater(float(hm[0].max()), 0.99)

        hm_t = torch.from_numpy(hm)[None]
        mask_t = torch.from_numpy(mask)[None]
        self.assertAlmostEqual(float(heatmap_loss(hm_t, hm_t, mask_t).item()), 0.0, places=6)

        pred_xy = decode(hm_t, stride=4)
        gt_xy = torch.tensor(np.stack([xs, ys], axis=-1), dtype=torch.float32)[None]
        ref = torch.tensor([100.0])
        c, t = pck_counts(pred_xy, gt_xy, mask_t, ref, alpha=0.2)
        self.assertEqual(c, 12)
        self.assertEqual(t, 12)

    def test_toy_unet_and_deep_unet_shapes(self) -> None:
        import torch
        from src.model import DeepUNet, ToyUNet, count_conv_layers

        x = torch.zeros(2, 3, 256, 256)
        toy = ToyUNet()
        out_toy = toy(x)
        self.assertEqual(tuple(out_toy.shape), (2, 13, 64, 64))
        self.assertEqual(toy.stride, 4)

        deep = DeepUNet(n_convs=6, batchnorm=True, init="default")
        out_deep = deep(x)
        self.assertEqual(tuple(out_deep.shape), (2, 13, 64, 64))
        self.assertEqual(deep.stride, 4)
        self.assertGreater(count_conv_layers(deep), 40)

    def test_early_stopping_restores_best_state(self) -> None:
        import torch
        from src.train import EarlyStopping

        model = torch.nn.Linear(2, 1)
        stopper = EarlyStopping(patience=2, mode="max")
        self.assertFalse(stopper.step(0.5, model, epoch=0))
        self.assertFalse(stopper.step(0.4, model, epoch=1))
        self.assertTrue(stopper.step(0.3, model, epoch=2))
        self.assertEqual(stopper.best_epoch, 0)


if __name__ == "__main__":
    unittest.main()
