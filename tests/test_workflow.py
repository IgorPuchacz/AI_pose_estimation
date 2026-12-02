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

from src.config import AugmentConfig, DatasetConfig, ModelConfig, TrainConfig  # noqa: E402
from src.utils import ensure_dir, get_device_info, is_colab, log_progress, progress, set_seed, verify_drive_project_dir  # noqa: E402
from src.viz import (  # noqa: E402
    eval_results_table,
    format_device_summary,
    format_eval_summary,
    per_joint_pck_table,
    range_test_table,
)

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
NUMPY_AVAILABLE = importlib.util.find_spec("numpy") is not None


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

    def test_verify_drive_project_dir_validation_and_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mydrive = Path(tmpdir) / "MyDrive"
            mydrive.mkdir()
            missing_cand = mydrive / "pennaction_project"

            with self.assertRaises(FileNotFoundError):
                verify_drive_project_dir([missing_cand], mydrive_root=mydrive, require_in_colab=True)

            runs_dir = missing_cand / "runs"
            runs_dir.mkdir(parents=True)
            (runs_dir / "baseline_s0.json").write_text("{}", encoding="utf-8")
            (runs_dir / "baseline_s0.pt").write_bytes(b"pt")
            (runs_dir / "experiment_log.csv").write_text("name\n", encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                resolved = verify_drive_project_dir([missing_cand], mydrive_root=mydrive, require_in_colab=True)
            self.assertEqual(resolved, runs_dir)
            out = buf.getvalue()
            self.assertIn("3 total (1 .json, 1 .pt, log_csv=True)", out)

    def test_table_helpers_build_rows(self) -> None:
        eval_rows = eval_results_table({"A": {"loss": 0.0018, "pck@0.2": 0.85, "pck@0.1": 0.70}}, show=False)
        self.assertEqual(eval_rows[0]["Variant"], "A")
        self.assertEqual(eval_rows[0]["PCK@0.2 (%)"], 85.0)

        pj_rows = per_joint_pck_table(
            {"joint_names": ["Head", "L_Wrist"], "pck@0.2": [0.95, 0.75], "total@0.2": [100, 80]},
            show=False,
        )
        self.assertEqual(len(pj_rows), 2)
        self.assertEqual(pj_rows[0]["Joint"], "Head")

        rt_rows = range_test_table(
            [{"optimizer": "adam", "min_loss": 0.002, "lr_at_min": 1e-3, "lr_failure": 3e-3, "learned": True, "lr": [1e-4, 1e-3]}],
            show=False,
        )
        self.assertEqual(rt_rows[0]["Optimizer"], "adam")
        self.assertEqual(rt_rows[0]["Steps"], 2)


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

        toy_128 = ToyUNet(n_up=3)
        out_128 = toy_128(x)
        self.assertEqual(tuple(out_128.shape), (2, 13, 128, 128))
        self.assertEqual(toy_128.stride, 2)

    def test_subpixel_decode_ensemble_and_per_joint(self) -> None:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from src.model import ToyUNet
        from src.train import decode, evaluate_ensemble, evaluate_per_joint_pck

        hm = torch.zeros(1, 13, 16, 16)
        hm[0, :, 8, 8] = 1.0
        hm[0, :, 8, 9] = 0.6
        hm[0, :, 8, 7] = 0.2
        xy_std = decode(hm, stride=4, subpixel=False)
        xy_sub = decode(hm, stride=4, subpixel=True)
        self.assertAlmostEqual(float(xy_std[0, 0, 0].item()), 32.0, places=5)
        self.assertAlmostEqual(float(xy_sub[0, 0, 0].item()), 33.0, places=5)

        imgs = torch.zeros(2, 3, 64, 64)
        hms = torch.zeros(2, 13, 16, 16)
        masks = torch.ones(2, 13)
        xys = torch.full((2, 13, 2), 32.0)
        refs = torch.full((2,), 40.0)
        loader = DataLoader(TensorDataset(imgs, hms, masks, xys, refs), batch_size=2)

        models = [ToyUNet(widths=(4, 8, 16, 16, 16), n_up=2), ToyUNet(widths=(4, 8, 16, 16, 16), n_up=2)]
        ens_res = evaluate_ensemble(models, loader, subpixel=True, show_progress=False)
        self.assertEqual(ens_res["n_models"], 2)
        self.assertIn("pck@0.2", ens_res)

        pj = evaluate_per_joint_pck(models, loader, subpixel=True, show_progress=False)
        self.assertEqual(len(pj["joint_names"]), 13)
        self.assertEqual(len(pj["pck@0.2"]), 13)

    def test_early_stopping_restores_best_state(self) -> None:
        import torch
        from src.train import EarlyStopping

        model = torch.nn.Linear(2, 1)
        stopper = EarlyStopping(patience=2, mode="max")
        self.assertFalse(stopper.step(0.5, model, epoch=0))
        self.assertFalse(stopper.step(0.4, model, epoch=1))
        self.assertTrue(stopper.step(0.3, model, epoch=2))
        self.assertEqual(stopper.best_epoch, 0)

    def test_legacy_prefix_in_place_migration_and_partial_resume(self) -> None:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from src.model import ToyUNet
        from src.train import ExperimentTracker, _strip_exp_prefix

        self.assertEqual(_strip_exp_prefix("07_A1_flip_50ep"), "A1_flip_50ep")
        self.assertIsNone(_strip_exp_prefix("baseline"))

        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            (run_dir / "A1_flip_s0.json").write_text(
                json.dumps({"train_loss": [0.002], "val_loss": [0.002], "val_pck@0.2": [0.85], "val_pck@0.1": [0.65]}),
                encoding="utf-8",
            )
            (run_dir / "A1_flip_s0.pt").write_bytes(b"weights")

            tracker = ExperimentTracker(run_dir)
            hist = tracker.load_history("07_A1_flip", seed=0)
            self.assertIsNotNone(hist)
            self.assertTrue((run_dir / "07_A1_flip_s0.json").exists())
            self.assertTrue((run_dir / "07_A1_flip_s0.pt").exists())
            self.assertFalse((run_dir / "A1_flip_s0.json").exists())
            self.assertFalse((run_dir / "A1_flip_s0.pt").exists())

            # Verify 2-epoch partial checkpoint save & final cleanup
            imgs = torch.zeros(2, 3, 64, 64)
            hms = torch.zeros(2, 13, 16, 16)
            masks = torch.ones(2, 13)
            xys = torch.full((2, 13, 2), 32.0)
            refs = torch.full((2,), 40.0)
            loader = DataLoader(TensorDataset(imgs, hms, masks, xys, refs), batch_size=2)

            tracker.run_experiment(
                "99_smoke",
                loader,
                loader,
                epochs=2,
                seed=0,
                model_fn=lambda: ToyUNet(widths=(4, 8, 16, 16, 16), n_up=2),
                show_progress=False,
                checkpoint_every=1,
            )
            self.assertTrue((run_dir / "99_smoke_s0.json").exists())
            self.assertFalse((run_dir / "99_smoke_s0_partial.pt").exists())


if __name__ == "__main__":
    unittest.main()
