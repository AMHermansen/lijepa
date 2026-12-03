"""Producer hooks for workflow/ssl_finetune_benchmark.smk."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NotRequired, Required, TypedDict

from helpers.finetune_fragments import (
    data_arg_prefix_for,
    finetune_config_paths_for_run,
    scratch_config_paths_for_architecture,
)
from helpers.finetune_grid_studies import check_val_every_n_epoch_for_data_size, grid_confirm_files_for_task
from helpers.pretrain_registry import PretrainRegistry, resolve_run
from lijepa.scripts.plot_finetune_benchmark import finetune_modes_for


class MethodConfig(TypedDict, total=False):
    """Per-method fields consumed by the functions below."""

    pretrain_run: Required[str]
    architecture: Required[str]
    supports_pooled_finetune: bool
    task_pretrain_runs: Mapping[str, str]
    checkpoint_branch: str


class TaskGridConfig(TypedDict):
    """Per-task fields: finetune config names keyed by method, scratch config names keyed by architecture, data sizes."""

    finetune_config_names: Mapping[str, list[str]]
    scratch_config_names: Mapping[str, list[str]]
    data_sizes: list[int]
    val_limit_samples: NotRequired[int]
    eval_batch_size: NotRequired[int]


def pretrain_run_for(task: str, method: str, methods: Mapping[str, MethodConfig]) -> str:
    """Registry run a method's pretrained cells of `task` start from: its `task_pretrain_runs` entry (for tasks whose inputs differ from pretraining, e.g. top tagging) else its `pretrain_run`."""
    return methods[method].get("task_pretrain_runs", {}).get(task, methods[method]["pretrain_run"])


def scratch_recipe_overrides_for(task: str, mode: str, size: str) -> str:
    """CLI overrides that drop the recipe overlay's StagedUnfreeze and layer-wise LR decay from scratch cells."""
    # Both belong to finetuning a pretrained backbone; scratch keeps only the overlay's optimizer and budget.
    del task, size
    return "--trainer.callbacks=[] --model.init_args.layer_lr_decay=null" if mode == "scratch" else ""


def config_paths_for_mode(
    task: str,
    variant: str,
    mode: str,
    config_dir: Path,
    tasks: Mapping[str, TaskGridConfig],
    pretrained_modes: tuple[str, ...],
    methods: Mapping[str, MethodConfig],
    registry: PretrainRegistry,
) -> list[Path]:
    """Finetune fragment stack of a task cell with its pooling head derived from the pretrain head.

    Args:
        task: Downstream task name.
        variant: Architecture in scratch mode, else a method name.
        mode: "scratch" or one of pretrained_modes.
        config_dir: Root of the configs/ directory.
        tasks: Per-task stacks.
        pretrained_modes: Modes that load a pretrain checkpoint.
        methods: Method table; a pretrained cell takes its head from the method's registry run.
        registry: Pretrain run registry.

    Returns:
        Fragment paths; scratch cells use the architecture's baseline head.

    Raises:
        ValueError: If mode is neither "scratch" nor one of pretrained_modes.
    """
    if mode == "scratch":
        return scratch_config_paths_for_architecture(tasks[task]["scratch_config_names"][variant], variant, config_dir)
    if mode not in pretrained_modes:
        raise ValueError(f"Unknown mode: {mode}")
    spec = resolve_run(registry, pretrain_run_for(task, variant, methods))
    return finetune_config_paths_for_run(tasks[task]["finetune_config_names"][variant], spec, config_dir)


def val_size_override_for_task(
    task: str, finetune_val_limit_samples: int, tasks: Mapping[str, TaskGridConfig]
) -> str:
    """--data.* validation-set size override for tasks whose default validation set is oversized.

    Args:
        task: Downstream task name.
        finetune_val_limit_samples: Validation sample cap of jetclass.
        tasks: Per-task config; a task with `val_limit_samples` (and `eval_batch_size`) is capped to those values.

    Returns:
        CLI override string, empty if the task keeps its default validation set.
    """
    prefix = data_arg_prefix_for(task)
    if "val_limit_samples" in tasks[task]:
        return (
            f"--{prefix}val_limit_samples={tasks[task]['val_limit_samples']} "
            f"--{prefix}eval_batch_size={tasks[task]['eval_batch_size']}"
        )
    if task == "jetclass":
        return f"--{prefix}val_limit_samples={finetune_val_limit_samples}"
    if task == "cwola":
        return f"--{prefix}val_num_signal=10000 --{prefix}val_num_background=100000"
    return ""


def val_check_override_for(task: str, mode: str, size: str) -> str:
    """--trainer.* validation cadence: fixed step interval for cwola, epoch cadence otherwise."""
    if task == "cwola":
        return (
            "--trainer.val_check_interval=2000 "
            "--trainer.check_val_every_n_epoch=null "
            "--trainer.num_sanity_val_steps=0"
        )
    return f"--trainer.check_val_every_n_epoch={check_val_every_n_epoch_for_data_size(size)}"


def run_path_for(
    task: str,
    method: str,
    *,
    methods: Mapping[str, MethodConfig],
    ssl_seed: int | str,
    path_for: Callable[[str, int | str], Path],
) -> Path:
    """Path of the registry pretrain run method uses for task at ssl_seed, built by path_for(run, seed)."""
    return path_for(pretrain_run_for(task, method, methods), ssl_seed)


def pretrained_input_for_task(
    task: str,
    variant: str,
    mode: str,
    *,
    pretrained_modes: tuple[str, ...],
    confirm_for: Callable[[str, str], Path],
) -> list[str]:
    """SSL confirm file a finetune cell depends on: the method's pretrain run for task in pretrained modes, none otherwise."""
    if mode in pretrained_modes:
        return [str(confirm_for(task, variant))]
    return []


def checkpoint_override_for_task_mode(
    task: str,
    mode: str,
    variant: str,
    *,
    pretrained_modes: tuple[str, ...],
    ckpt_for: Callable[[str, str], Path],
    methods: Mapping[str, MethodConfig],
) -> str:
    """--model.init_args checkpoint overrides of a cell (path, plus branch for a method naming one), empty outside pretrained_modes."""
    if mode not in pretrained_modes:
        return ""
    override = f"--model.init_args.checkpoint_path={ckpt_for(task, variant)}"
    branch = methods[variant].get("checkpoint_branch")
    if branch is not None:
        override += f" --model.init_args.checkpoint_branch={branch}"
    return override


def confirm_files_for_task(
    task: str,
    *,
    method_names: list[str],
    methods: Mapping[str, MethodConfig],
    tasks: Mapping[str, TaskGridConfig],
    seeds: list[int],
    out_dir_for: Callable[[str, str, str, int | str, int | str], Path],
    frozen_out_dir_for: Callable[[str, str], Path],
) -> list[str]:
    """confirm.txt paths of one task's grid, one frozen_fit confirm per frozen method; scratch cells are keyed by architecture, not method, and a method without a `finetune_config_names` entry for the task is skipped."""
    cells = [
        (methods[method]["architecture"] if mode == "scratch" else method, mode)
        for method in method_names
        if method in tasks[task]["finetune_config_names"]
        for mode in finetune_modes_for(methods[method])
    ]
    return grid_confirm_files_for_task(task, cells, tasks[task]["data_sizes"], seeds, out_dir_for, frozen_out_dir_for)
