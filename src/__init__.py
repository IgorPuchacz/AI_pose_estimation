"""Modular Penn Action 2D Human Pose Estimation package orchestrated from thin notebooks."""

from src.config import AugmentConfig, DatasetConfig, ModelConfig, TrainConfig
from src.utils import (
    ensure_dir,
    get_device_info,
    is_colab,
    load_state_dict_safe,
    log_progress,
    mount_google_drive,
    prepare_penn_action_dataset,
    progress,
    resolve_run_dir,
    set_seed,
    verify_drive_project_dir,
)
from src.viz import (
    denormalise,
    display_table,
    eval_results_table,
    format_dataset_summary,
    format_device_summary,
    format_eval_summary,
    format_meta_batch_summary,
    format_multiseed_summary,
    per_joint_pck_table,
    plot_annotated_frame_and_heatmaps,
    plot_augmentation_comparison,
    plot_augmentation_samples,
    plot_cosine_comparison,
    plot_frame_alignment,
    plot_image_size_distribution,
    plot_joint_visibility,
    plot_lr_sweep,
    plot_network_diagnostics,
    plot_per_joint_pck,
    plot_pose_samples,
    plot_prediction_examples,
    plot_range_tests,
    plot_run,
    plot_warmup_rescue,
    range_test_table,
)

__all__ = [
    "AugmentConfig",
    "DatasetConfig",
    "ModelConfig",
    "TrainConfig",
    "build_model",
    "denormalise",
    "display_table",
    "ensure_dir",
    "eval_results_table",
    "format_dataset_summary",
    "format_device_summary",
    "format_eval_summary",
    "format_meta_batch_summary",
    "format_multiseed_summary",
    "get_device_info",
    "is_colab",
    "load_state_dict_safe",
    "log_progress",
    "mount_google_drive",
    "per_joint_pck_table",
    "plot_annotated_frame_and_heatmaps",
    "plot_augmentation_comparison",
    "plot_augmentation_samples",
    "plot_cosine_comparison",
    "plot_frame_alignment",
    "plot_image_size_distribution",
    "plot_joint_visibility",
    "plot_lr_sweep",
    "plot_network_diagnostics",
    "plot_per_joint_pck",
    "plot_pose_samples",
    "plot_prediction_examples",
    "plot_range_tests",
    "plot_run",
    "plot_warmup_rescue",
    "prepare_penn_action_data",
    "prepare_penn_action_dataset",
    "progress",
    "range_test_table",
    "resolve_run_dir",
    "set_seed",
    "verify_drive_project_dir",
]


def build_model(config: ModelConfig | None = None, **kwargs):
    """Lazily import model builder so lightweight helpers work without torch."""
    from src.model import build_model as _build_model

    return _build_model(config, **kwargs)


def prepare_penn_action_data(config: DatasetConfig | None = None, **kwargs):
    """Lazily import Penn Action data pipeline so lightweight helpers work without torch."""
    from src.data import prepare_penn_action_data as _prepare_penn_action_data

    return _prepare_penn_action_data(config, **kwargs)
