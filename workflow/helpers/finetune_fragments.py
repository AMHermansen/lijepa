"""Shared pure-Python helpers for finetune-shaped Snakemake rules."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict

import yaml

from helpers.pretrain_fragments import (
    baseline_finetune_pooling_fragment,
    config_flags as config_flags,
)
from helpers.pretrain_registry import PretrainRunSpec, run_finetune_pooling_fragment

FROZEN_MODE = "frozen_backbone_and_pooling"
FROZEN_MODES = (FROZEN_MODE,)
_POOLING_DIR = "fragments/pooling/"
_TASK_DIR = "fragments/tasks/"
_ENCODER_DIR = "fragments/encoders/"


class TaskConfig(TypedDict):
    """Per-task finetune-grid fields consumed by the functions below."""

    metric_name: str
    metric_mode: str
    train_command: str
    size_flag: str


class SizedTaskConfig(TypedDict):
    """Task-table field listing the task's training-set sizes."""

    data_sizes: list[int]


class BatchSizeTaskConfig(TypedDict):
    """Task-table field naming the task's batch-size CLI flag."""

    batch_size_flag: str


def finetune_config_paths_for_run(names: Sequence[str], spec: PretrainRunSpec, config_dir: Path) -> list[Path]:
    """Finetune stack `names` with the pooling head derived from a registry run's pretrain head."""
    return _stack_with_pooling(names, run_finetune_pooling_fragment(spec), config_dir)


def scratch_config_paths_for_architecture(
    names: Sequence[str], architecture: str, config_dir: Path
) -> list[Path]:
    """Finetune stack `names` with the pooling head of the architecture's baseline pretrain run."""
    return _stack_with_pooling(names, baseline_finetune_pooling_fragment(architecture), config_dir)


def _stack_with_pooling(names: Sequence[str], pooling_fragment: str, config_dir: Path) -> list[Path]:
    """Replaces the stack's pooling fragments by pooling_fragment, placed after the last encoder fragment."""
    if not _task_takes_pooling_head(names, config_dir):
        return [config_dir / name for name in names]
    kept = [name for name in names if not name.startswith(_POOLING_DIR)]
    insert_at = 1 + max(index for index, name in enumerate(kept) if name.startswith(_ENCODER_DIR))
    return [config_dir / name for name in [*kept[:insert_at], pooling_fragment, *kept[insert_at:]]]


def _task_takes_pooling_head(names: Sequence[str], config_dir: Path) -> bool:
    """Whether the stack's task fragment names a finetuner class with a pooling_head argument."""
    (task_name,) = [name for name in names if name.startswith(_TASK_DIR)]
    class_path = yaml.safe_load((config_dir / task_name).read_text())["model"]["class_path"]
    module_name, class_name = class_path.rsplit(".", 1)
    finetuner = getattr(importlib.import_module(module_name), class_name)
    return "pooling_head" in inspect.signature(finetuner.__init__).parameters


def data_arg_prefix_for(task: str) -> str:
    """Argument path prefix for --data.* CLI overrides."""
    # cwola's CLI pins a non-polymorphic datamodule, so it has no "init_args." segment.
    return "data." if task == "cwola" else "data.init_args."


def freeze_override_for_mode(mode: str) -> str:
    """--model.init_args.freeze_mode override for the frozen_backbone_and_pooling mode."""
    if mode == "frozen_backbone_and_pooling":
        return "--model.init_args.freeze_mode=backbone_and_pooling"
    return ""


def callbacks_reset_override_for_mode(mode: str) -> str:
    """Resets trainer.callbacks for the frozen mode, dropping a recipe overlay's StagedUnfreeze."""
    # The frozen mode excludes the backbone from the optimizer, so StagedUnfreeze could only
    # re-enable requires_grad and waste backward compute through the encoder.
    if mode in FROZEN_MODES:
        return "--trainer.callbacks=[]"
    return ""


def frozen_fit_out_dir_for(finetune_root: Path, task: str, variant: str) -> Path:
    """Directory of the one frozen_fit job of (task, variant); its confirm.txt is the job's output."""
    return finetune_root / task / variant / "finetune" / FROZEN_MODE


def batch_size_for_data_size(task: str, size: str) -> int:
    """Finetune batch size: 1000 for cwola, else 100 up to 10k training samples and 1000 above."""
    if task == "cwola":
        return 1000
    return 100 if int(size) <= 10_000 else 1000


def batch_size_override_for_task(task: str, size: str, batch_size_flag: str) -> str:
    """--data.*<batch_size_flag>=<batch size> override for an explicit per-task flag name."""
    prefix = data_arg_prefix_for(task)
    return f"--{prefix}{batch_size_flag}={batch_size_for_data_size(task, size)}"


def batch_size_override_from_tasks(task: str, size: str, tasks: Mapping[str, BatchSizeTaskConfig]) -> str:
    """--data.* batch-size override using the task table's own batch_size_flag."""
    return batch_size_override_for_task(task, size, tasks[task]["batch_size_flag"])


def metric_name_for_task(task: str, tasks: Mapping[str, TaskConfig]) -> str:
    """Task's finetune/early-stopping metric name."""
    return tasks[task]["metric_name"]


def metric_mode_for_task(task: str, tasks: Mapping[str, TaskConfig]) -> str:
    """Task's metric optimization direction ("max" or "min")."""
    return tasks[task]["metric_mode"]


def train_command_for(task: str, tasks: Mapping[str, TaskConfig]) -> str:
    """Task's CLI entry-point command."""
    return tasks[task]["train_command"]


def size_flag_for_task(task: str, tasks: Mapping[str, TaskConfig]) -> str:
    """Dotted config key (without leading dashes) that sets the task's training-set size."""
    return f"{data_arg_prefix_for(task)}{tasks[task]['size_flag']}"


def size_override_for_task(task: str, size: str, tasks: Mapping[str, TaskConfig]) -> str:
    """--data.*<size_flag>=<size> override using the task's own size_flag."""
    return f"--{size_flag_for_task(task, tasks)}={size}"


def data_sizes_for_task(task: str, tasks: Mapping[str, SizedTaskConfig]) -> list[int]:
    """Training-set sizes of the task's data-size axis."""
    return list(tasks[task]["data_sizes"])


def frozen_head_override_for_task(task: str) -> str:
    """--model override giving the frozen CWoLa finetuner the linear head the closed-form fit needs."""
    return "--model.init_args.head_type=linear" if task == "cwola" else ""


def load_finetune_root(path: Path) -> Path:
    """Reads the shared finetune output root from workflow/config/finetune_root.yaml."""
    return Path(yaml.safe_load(path.read_text())["finetune_root"])


def grid_out_dir_for(
    finetune_root: Path,
    task: str,
    variant: str,
    mode: str,
    size: int | str,
    seed: int | str,
) -> Path:
    """Finetune-grid output directory for one cell; variant is an architecture name in scratch mode."""
    return finetune_root / task / variant / "finetune" / mode / f"size{size}" / f"seed{seed}"


def grid_run_name_for(
    task: str, variant: str, mode: str, size: int | str, seed: int | str
) -> str:
    """WandB run name for one finetune-grid cell."""
    return f"{task}_{variant}_{mode}_size{size}_seed{seed}"


def grid_tags_for(
    task: str,
    variant: str,
    mode: str,
    size: int | str,
    seed: int | str,
    *,
    study_name: str,
    variant_key: str,
    scratch_variant_key: str | None = None,
) -> list[str]:
    """WandB tags for one finetune-grid cell.

    Args:
        task: Downstream task name.
        variant: Method or checkpoint_variant name.
        mode: Finetune mode.
        size: Training-set size.
        seed: Finetune seed.
        study_name: First tag identifying the study.
        variant_key: Tag key for variant, e.g. "method".
        scratch_variant_key: Tag key used instead of variant_key in scratch mode, if set.

    Returns:
        Tags in the order study, "finetune", task, variant, mode, size, seed.
    """
    key = scratch_variant_key if (mode == "scratch" and scratch_variant_key) else variant_key
    return [
        study_name,
        "finetune",
        f"task:{task}",
        f"{key}:{variant}",
        f"mode:{mode}",
        f"size:{size}",
        f"seed:{seed}",
    ]


def finetune_out_dir_for(base_output_dir: Path, variant: str, seed: str | int) -> Path:
    """Finetune-stage output directory `<base>/<variant>/finetune/seed<seed>`."""
    return base_output_dir / variant / "finetune" / f"seed{seed}"


def finetune_ckpt_for(base_output_dir: Path, variant: str, seed: str | int) -> Path:
    """Best finetune checkpoint path under finetune_out_dir_for."""
    return finetune_out_dir_for(base_output_dir, variant, seed) / "ckpts" / "best.ckpt"


def final_validate_out_dir_for(base_output_dir: Path, variant: str, seed: str | int) -> Path:
    """Final-validation output directory `<base>/<variant>/final_validate/seed<seed>`."""
    return base_output_dir / variant / "final_validate" / f"seed{seed}"
