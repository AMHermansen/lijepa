"""Shared finetune rules: the checkpoint_variant x mode x size x seed grid and the frozen-head fit."""

# Wildcard regexes are pinned because the default `.+` crosses path separators.

import functools
from pathlib import Path

from helpers.finetune_fragments import (
    FROZEN_MODE,
    FROZEN_MODES,
    callbacks_reset_override_for_mode,
    config_flags,
    freeze_override_for_mode,
    frozen_fit_out_dir_for,
    frozen_head_override_for_task,
    grid_out_dir_for,
    grid_run_name_for,
    load_finetune_root,
)
from ml_utils.snakemake import (
    add_best_checkpoint_command,
    add_learning_rate_monitor_command,
    add_snakemake_confirm_callback_command,
    add_wandb_csv_logger_command,
)

# Every finetune_grid and frozen_fit output lives under this root. Scratch cells pass
# an architecture name as `checkpoint_variant`, so a scratch run is keyed by
# (task, architecture, size, seed) and shared by every SSL method that uses the architecture.
finetune_root = load_finetune_root(Path(workflow.basedir) / "config" / "finetune_root.yaml")
finetune_grid_out_dir = functools.partial(grid_out_dir_for, finetune_root)
frozen_fit_out_dir = functools.partial(frozen_fit_out_dir_for, finetune_root)


rule finetune_grid:
    """Checkpoint_variant x mode x data-size x seed grid, without the frozen mode (rule frozen_fit).

    Args:
        Producer-defined names: activate_venv_cmd, project_name, and the hooks below.
        Output directory and run name come from finetune_grid_out_dir and grid_run_name_for;
        in scratch mode checkpoint_variant is an architecture name.
        train_command_for(task) -> str
        config_paths_for_mode(task, checkpoint_variant, mode) -> list[Path]
        lightning_config_flag_for_mode(mode) -> str
        ssl_input_for(task, checkpoint_variant, mode) -> list[str]: [] for "scratch".
        checkpoint_override_for_mode(task, mode, checkpoint_variant) -> str
        recipe_overlay_override_for_mode(task, mode) -> str
        extra_overrides_for_mode(task, mode, size) -> str
        size_override_for_task(task, size) -> str
        val_size_override_for_task(task) -> str
        batch_size_override_for_task(task, size) -> str
        val_check_override_for(task, mode, size) -> str
        metric_name_for_task(task) -> str
        metric_mode_for_task(task) -> str
        early_stopping_command_for(task, mode) -> str
        tags_for(task, checkpoint_variant, mode, size, seed) -> list[str]
    """

    input:
        lambda wildcards: ssl_input_for(
            wildcards.task, wildcards.checkpoint_variant, wildcards.mode
        ),
    output:
        str(
            finetune_root
            / "{task}"
            / "{checkpoint_variant}"
            / "finetune"
            / "{mode}"
            / "size{size}"
            / "seed{seed}"
            / "confirm.txt"
        ),
    wildcard_constraints:
        task=r"[^/]+",
        checkpoint_variant=r"[^/]+",
        # A frozen cell is not trained: rule frozen_fit fits all of them in one job.
        mode=rf"(?!(?:{'|'.join(FROZEN_MODES)})/)[^/]+",
        size=r"\d+",
        seed=r"\d+",
    resources:
        runtime=1440,
    params:
        activate_venv_cmd=activate_venv_cmd,
        train_command=lambda wildcards: train_command_for(wildcards.task),
        config_flags=lambda wildcards: config_flags(
            config_paths_for_mode(
                wildcards.task, wildcards.checkpoint_variant, wildcards.mode
            )
        ),
        lightning_config_flag=lambda wildcards: lightning_config_flag_for_mode(
            wildcards.mode
        ),
        recipe_overlay_override=lambda wildcards: recipe_overlay_override_for_mode(
            wildcards.task, wildcards.mode
        ),
        checkpoint_override=lambda wildcards: checkpoint_override_for_mode(
            wildcards.task, wildcards.mode, wildcards.checkpoint_variant
        ),
        size_override=lambda wildcards: size_override_for_task(
            wildcards.task, wildcards.size
        ),
        val_size_override=lambda wildcards: val_size_override_for_task(wildcards.task),
        batch_size_override=lambda wildcards: batch_size_override_for_task(
            wildcards.task, wildcards.size
        ),
        val_check_override=lambda wildcards: val_check_override_for(
            wildcards.task, wildcards.mode, wildcards.size
        ),
        # Bundled into one hook/shell position: no CLI key here collides with
        # anything between this position and its template's original position.
        extra_overrides=lambda wildcards: extra_overrides_for_mode(
            wildcards.task, wildcards.mode, wildcards.size
        ),
        seed=lambda wildcards: wildcards.seed,
        wandb_logger_command=lambda wildcards: add_wandb_csv_logger_command(
            project=project_name,
            name=grid_run_name_for(
                wildcards.task,
                wildcards.checkpoint_variant,
                wildcards.mode,
                wildcards.size,
                wildcards.seed,
            ),
            save_dir=finetune_grid_out_dir(
                wildcards.task,
                wildcards.checkpoint_variant,
                wildcards.mode,
                wildcards.size,
                wildcards.seed,
            )
            / "logs",
            tags=tags_for(
                wildcards.task,
                wildcards.checkpoint_variant,
                wildcards.mode,
                wildcards.size,
                wildcards.seed,
            ),
        ),
        best_checkpoint_command=lambda wildcards: add_best_checkpoint_command(
            dir_path=finetune_grid_out_dir(
                wildcards.task,
                wildcards.checkpoint_variant,
                wildcards.mode,
                wildcards.size,
                wildcards.seed,
            )
            / "ckpts",
            monitor=metric_name_for_task(wildcards.task),
            mode=metric_mode_for_task(wildcards.task),
            save_last=True,
        ),
        early_stopping_command=lambda wildcards: early_stopping_command_for(
            wildcards.task, wildcards.mode
        ),
        learning_rate_command=lambda wildcards: add_learning_rate_monitor_command(),
        snakemake_confirm_command=lambda wildcards: add_snakemake_confirm_callback_command(
            finetune_grid_out_dir(
                wildcards.task,
                wildcards.checkpoint_variant,
                wildcards.mode,
                wildcards.size,
                wildcards.seed,
            )
            / "confirm.txt",
        ),
    shell:
        """
        {params.activate_venv_cmd}

        {params.train_command} {params.config_flags} \
            {params.lightning_config_flag} \
            {params.recipe_overlay_override} \
            {params.checkpoint_override} \
            {params.size_override} \
            {params.val_size_override} \
            {params.batch_size_override} \
            {params.val_check_override} \
            {params.extra_overrides} \
            {params.wandb_logger_command} \
            {params.best_checkpoint_command} \
            {params.early_stopping_command} \
            {params.learning_rate_command} \
            {params.snakemake_confirm_command} \
            --seed {params.seed}
        """


rule frozen_fit:
    """All frozen-head fits (every data size and seed) of one (task, checkpoint_variant).

    Args:
        Producer-defined names: activate_venv_cmd, and the finetune_grid hooks
        config_paths_for_mode, lightning_config_flag_for_mode, ssl_input_for,
        checkpoint_override_for_mode, recipe_overlay_override_for_mode, val_size_override_for_task,
        batch_size_override_for_task, size_flag_for_task, plus:
        data_sizes_for_task(task) -> list[int]
        frozen_seeds_for(task, checkpoint_variant) -> list[int]
    """

    input:
        lambda wildcards: ssl_input_for(
            wildcards.task, wildcards.checkpoint_variant, FROZEN_MODE
        ),
    output:
        str(
            frozen_fit_out_dir_for(
                finetune_root, "{task}", "{checkpoint_variant}"
            )
            / "confirm.txt"
        ),
    wildcard_constraints:
        task=r"[^/]+",
        checkpoint_variant=r"[^/]+",
    resources:
        runtime=120,
    params:
        activate_venv_cmd=activate_venv_cmd,
        config_flags=lambda wildcards: config_flags(
            config_paths_for_mode(
                wildcards.task, wildcards.checkpoint_variant, FROZEN_MODE
            )
        ),
        lightning_config_flag=lambda wildcards: lightning_config_flag_for_mode(
            FROZEN_MODE
        ),
        recipe_overlay_override=lambda wildcards: recipe_overlay_override_for_mode(
            wildcards.task, FROZEN_MODE
        ),
        checkpoint_override=lambda wildcards: checkpoint_override_for_mode(
            wildcards.task, FROZEN_MODE, wildcards.checkpoint_variant
        ),
        freeze_override=lambda wildcards: freeze_override_for_mode(FROZEN_MODE),
        callbacks_reset_override=lambda wildcards: callbacks_reset_override_for_mode(
            FROZEN_MODE
        ),
        head_override=lambda wildcards: frozen_head_override_for_task(wildcards.task),
        val_size_override=lambda wildcards: val_size_override_for_task(wildcards.task),
        # The loaders only encode, so one batch size serves every size of the job: the largest
        # size's, which is the finetune batch size of the large cells.
        batch_size_override=lambda wildcards: batch_size_override_for_task(
            wildcards.task, str(max(data_sizes_for_task(wildcards.task)))
        ),
        sizes=lambda wildcards: " ".join(
            map(str, data_sizes_for_task(wildcards.task))
        ),
        size_flag=lambda wildcards: size_flag_for_task(wildcards.task),
        seeds=lambda wildcards: " ".join(
            map(str, frozen_seeds_for(wildcards.task, wildcards.checkpoint_variant))
        ),
        output_root=lambda wildcards: frozen_fit_out_dir(
            wildcards.task, wildcards.checkpoint_variant
        ),
    shell:
        """
        {params.activate_venv_cmd}

        lijepa-fit-frozen-heads --sizes {params.sizes} --size-flag {params.size_flag} \
            --seeds {params.seeds} --output-root {params.output_root} \
            {params.config_flags} \
            {params.lightning_config_flag} \
            {params.recipe_overlay_override} \
            {params.checkpoint_override} \
            {params.freeze_override} \
            {params.callbacks_reset_override} \
            {params.head_override} \
            {params.val_size_override} \
            {params.batch_size_override} \
            --seed 0
        """

