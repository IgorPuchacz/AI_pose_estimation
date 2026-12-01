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
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ml_project.cache import cached_step, clear_cache, compute_cache_key  # noqa: E402
from ml_project.config import TrainConfig  # noqa: E402
from ml_project.utils import ensure_dir, get_device_info, is_colab, set_seed  # noqa: E402
from ml_project.viz import format_config_summary, format_device_summary, summarize_results  # noqa: E402

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
MATPLOTLIB_AVAILABLE = importlib.util.find_spec("matplotlib") is not None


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
    def test_default_config_is_valid(self) -> None:
        cfg = TrainConfig()
        as_dict = cfg.to_dict()
        self.assertEqual(as_dict["seed"], 42)
        self.assertEqual(as_dict["epochs"], 10)
        self.assertTrue(as_dict["use_cache"])

    def test_config_param_slices_and_force_recompute(self) -> None:
        cfg_a = TrainConfig(epochs=5, learning_rate=1e-3, force_recompute=["train_model"])
        cfg_b = TrainConfig(epochs=20, learning_rate=5e-4)
        self.assertEqual(cfg_a.data_params(), cfg_b.data_params())
        self.assertNotEqual(cfg_a.train_params(), cfg_b.train_params())
        self.assertTrue(cfg_a.should_recompute("train_model"))
        self.assertFalse(cfg_a.should_recompute("prepare_datasets"))
        self.assertTrue(TrainConfig(force_recompute=("all",)).should_recompute("anything"))

    def test_invalid_config_raises(self) -> None:
        with self.assertRaises(ValueError):
            TrainConfig(epochs=0)
        with self.assertRaises(ValueError):
            TrainConfig(val_split=1.5)
        with self.assertRaises(ValueError):
            TrainConfig(learning_rate=-0.1)

    def test_device_info_and_seed(self) -> None:
        set_seed(123)
        info = get_device_info()
        self.assertFalse(is_colab())
        self.assertIn(info["device"], {"cpu", "cuda", "mps"})

    def test_notebook_is_valid_json_with_empty_outputs(self) -> None:
        nb_path = ROOT / "notebooks" / "01_orchestrator.ipynb"
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        for cell in data["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])

    def test_text_summaries_render_cleanly(self) -> None:
        cfg = TrainConfig(epochs=3, hidden_dim=32)
        dev_summary = format_device_summary(get_device_info())
        cfg_summary = format_config_summary(cfg)
        self.assertIn("Runtime Environment", dev_summary)
        self.assertIn("3 epochs", cfg_summary)

        buf = io.StringIO()
        with redirect_stdout(buf):
            res_summary = summarize_results(
                {"final_train_loss": 0.25, "final_val_loss": 0.3, "best_val_accuracy": 0.9},
                checkpoint_path="outputs/checkpoints/model_last.pt",
            )
        self.assertIn("90.00%", res_summary)
        self.assertIn("model_last.pt", buf.getvalue())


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
            replayed: list[int] = []

            def compute() -> dict[str, int]:
                nonlocal calls
                calls += 1
                return {"value": 42, "call": calls}

            res1 = cached_step(
                "demo",
                {"seed": 1},
                compute,
                cache_dir=cache_dir,
                on_hit=lambda payload: replayed.append(payload["value"]),
            )
            res2 = cached_step(
                "demo",
                {"seed": 1},
                compute,
                cache_dir=cache_dir,
                on_hit=lambda payload: replayed.append(payload["value"]),
            )
            self.assertEqual(calls, 1)
            self.assertEqual(res1, res2)
            self.assertEqual(replayed, [42])

            res3 = cached_step(
                "demo",
                {"seed": 1},
                compute,
                cache_dir=cache_dir,
                force_recompute=True,
            )
            self.assertEqual(calls, 2)
            self.assertEqual(res3["call"], 2)

            removed = clear_cache(cache_dir, step_prefix="demo")
            self.assertEqual(removed, 1)
            self.assertEqual(clear_cache(cache_dir), 0)

    def test_remote_cache_sync_and_replay(self) -> None:
        remote = _FakeRemoteCache()
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            calls = 0

            def compute() -> dict[str, str]:
                nonlocal calls
                calls += 1
                return {"summary": "ok"}

            out1 = cached_step("step", {"k": 1}, compute, cache_dir=tmp1, remote=remote)
            self.assertEqual(calls, 1)
            self.assertEqual(remote.uploads, 1)

            replayed: list[str] = []
            out2 = cached_step(
                "step",
                {"k": 1},
                compute,
                cache_dir=tmp2,
                remote=remote,
                on_hit=lambda payload: replayed.append(payload["summary"]),
            )
            self.assertEqual(calls, 1)
            self.assertEqual(out1, out2)
            self.assertEqual(replayed, ["ok"])


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in this local environment")
class TestTrainingPipeline(unittest.TestCase):
    def test_run_experiment_end_to_end_and_cache_replay(self) -> None:
        from ml_project import prepare_datasets, run_experiment

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = ensure_dir(Path(tmpdir) / "ckpt")
            cache_dir = Path(tmpdir) / ".cache"
            cfg = TrainConfig(
                num_samples=64,
                input_dim=8,
                hidden_dim=16,
                num_classes=2,
                batch_size=16,
                epochs=2,
                checkpoint_dir=str(ckpt_dir),
                cache_dir=str(cache_dir),
            )
            datasets = prepare_datasets(cfg)
            metrics1 = run_experiment(cfg, datasets=datasets)
            self.assertIn("best_val_accuracy", metrics1)
            self.assertTrue((ckpt_dir / "model_last.pt").exists())

            buf = io.StringIO()
            with redirect_stdout(buf):
                metrics2 = run_experiment(cfg)
            output = buf.getvalue()
            self.assertEqual(metrics1, metrics2)
            self.assertIn("HIT (local)", output)
            self.assertIn("[Epoch 02/02]", output)

            details = run_experiment(cfg, datasets=datasets, return_details=True)
            self.assertEqual(details["metrics"], metrics1)
            self.assertEqual(len(details["history"]), 2)
            self.assertTrue(Path(details["checkpoint_path"]).exists())

    def test_dataset_model_summaries_and_plots(self) -> None:
        from ml_project import build_model, prepare_datasets, run_experiment, summarize_datasets, summarize_model

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = TrainConfig(
                num_samples=48,
                input_dim=6,
                hidden_dim=12,
                num_classes=3,
                batch_size=16,
                epochs=2,
                checkpoint_dir=str(Path(tmpdir) / "ckpt"),
                cache_dir=str(Path(tmpdir) / ".cache"),
            )
            datasets = prepare_datasets(cfg)
            model = build_model(cfg)
            details = run_experiment(cfg, datasets=datasets, return_details=True)

            buf = io.StringIO()
            with redirect_stdout(buf):
                ds_summary = summarize_datasets(datasets)
                model_summary = summarize_model(model)
            self.assertIn("Train split", ds_summary)
            self.assertIn("SimpleMLP", model_summary)

            if MATPLOTLIB_AVAILABLE:
                import matplotlib

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                from ml_project import plot_dataset_overview, plot_training_curves

                fig_ds = plot_dataset_overview(datasets, show=False)
                fig_tr = plot_training_curves(details["history"], show=False)
                self.assertEqual(len(fig_ds.axes), 2)
                self.assertEqual(len(fig_tr.axes), 2)
                plt.close(fig_ds)
                plt.close(fig_tr)


if __name__ == "__main__":
    unittest.main()
