"""Hooks for finetune grids built on rules/finetune.smk."""

from __future__ import annotations

import functools
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TypeVar

from ml_utils.snakemake import add_early_stopping_command

from helpers.finetune_fragments import FROZEN_MODES, TaskConfig

T = TypeVar("T")


def bind_kwargs(*functions: Callable[..., T], **fixed: object) -> tuple[functools.partial[T], ...]:
    """Binds the same keyword arguments onto each function."""
    return tuple(functools.partial(function, **fixed) for function in functions)


def grid_confirm_files_for_task(
    task: str,
    variant_modes: Iterable[tuple[str, str]],
    sizes: Sequence[int],
    seeds: Sequence[int],
    out_dir_for: Callable[[str, str, str, int | str, int | str], Path],
    frozen_out_dir_for: Callable[[str, str], Path],
) -> list[str]:
    """confirm.txt paths of one task's (variant, mode) x size x seed grid, each distinct cell once; a frozen-mode variant lists its one frozen_fit confirm instead."""
    cells = dict.fromkeys(variant_modes)
    paths: list[str] = []
    for variant, mode in cells:
        if mode in FROZEN_MODES:
            paths.append(str(frozen_out_dir_for(task, variant) / "confirm.txt"))
            continue
        paths.extend(
            str(out_dir_for(task, variant, mode, size, seed) / "confirm.txt") for size in sizes for seed in seeds
        )
    return paths


def check_val_every_n_epoch_for_data_size(size: str) -> int:
    """Epoch validation cadence: every 10 epochs up to 10k training samples, every epoch above."""
    return 10 if int(size) <= 10_000 else 1


def early_stopping_command_for(
    task: str,
    mode: str,
    *,
    tasks: Mapping[str, TaskConfig],
    no_early_stopping_tasks: Collection[str],
    scratch_patience: int,
    pretrained_patience: int,
) -> str:
    """EarlyStopping command on the task's metric; empty for tasks that train to budget."""
    if task in no_early_stopping_tasks:
        return ""
    return add_early_stopping_command(
        monitor=tasks[task]["metric_name"],
        mode=tasks[task]["metric_mode"],
        patience=scratch_patience if mode == "scratch" else pretrained_patience,
    )
