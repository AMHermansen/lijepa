"""Finetune, final_validate and converged-probe plot rules for the LeJEPA num_views sweep."""

# Included after rules/pretrain.smk and rules/converged_probe.smk. The entry defines: config_dir, activate_venv_cmd and
# sweep_runs (sweep label to registry run; several labels may map to one run). The finetune
# recipe lives in config/view_sweeps_finetune.yaml and its outputs are keyed by registry run
# under the shared finetune root.

import functools
import sys
from pathlib import Path

import yaml

from ml_utils.snakemake import (
    add_best_checkpoint_command,
    add_early_stopping_command,
    add_learning_rate_monitor_command,
    add_snakemake_confirm_callback_command,
    add_wandb_logger_command,
)

sys.path.insert(0, str(Path(workflow.basedir)))
from helpers.finetune_fragments import (
    final_validate_out_dir_for as _final_validate_out_dir_for,
    finetune_config_paths_for_run,
    finetune_ckpt_for as _finetune_ckpt_for,
    finetune_out_dir_for as _finetune_out_dir_for,
    load_finetune_root,
)
from helpers.pretrain_family import finetune_lightning_config_flag
from helpers.pretrain_fragments import config_flags, format_run_name, sweep_tags_for

recipe = yaml.safe_load((Path(workflow.basedir) / "config" / "view_sweeps_finetune.yaml").read_text())
finetune_root = load_finetune_root(Path(workflow.basedir) / "config" / "finetune_root.yaml")
base_output_dir = finetune_root / recipe["output_name"]
project_name = config["project_name"]
metric_name = recipe["metric_name"]
metric_mode = recipe["metric_mode"]

train_command = recipe["train_command"]
validate_command = recipe["validate_command"]
finetune_config_paths_for = functools.partial(
    finetune_config_paths_for_run, recipe["finetune_train_config_names"], config_dir=config_dir
)
finetune_train_limit_samples = recipe["finetune_train_limit_samples"]
finetune_val_limit_samples = recipe["finetune_val_limit_samples"]
finetune_lightning_config = finetune_lightning_config_flag(config_dir)

seeds = config["seeds"]
# Sweep labels that map to the same registry run are one job.
runs = list(dict.fromkeys(sweep_runs.values()))

for _run in runs:
    resolve_run(pretrain_registry, _run)

finetune_out_dir_for = functools.partial(_finetune_out_dir_for, base_output_dir)
finetune_ckpt_for = functools.partial(_finetune_ckpt_for, base_output_dir)
final_validate_out_dir_for = functools.partial(_final_validate_out_dir_for, base_output_dir)

tags_for = functools.partial(sweep_tags_for, sweep_label="view_sweeps", variant_key="run")
finetune_run_name_for = functools.partial(format_run_name, template="view_sweeps_finetune_{variant}_seed{seed}")
final_validate_run_name_for = functools.partial(
    format_run_name, template="view_sweeps_finetune_{variant}_seed{seed}_final_validate"
)

confirm_files = [str(final_validate_out_dir_for(run, seed) / "confirm.txt") for run in runs for seed in seeds]

probe_files = [str(converged_probe_for(run, seed)) for run in runs for seed in seeds]

# The sweep's results land in the repo's plots/<sweep_name>/ folder.
sweep_name = config["sweep_name"]
plot_dir = package_dir / "plots" / sweep_name
plot_files = [str(plot_dir / f"{sweep_name}.{extension}") for extension in ("csv", "png", "pdf")]


rule finetune:
    input:
        lambda wc: str(ssl_confirm_for(wc.run, wc.seed)),
    output:
        confirm=str(finetune_out_dir_for("{run}", "{seed}") / "confirm.txt"),
        ckpt=str(finetune_ckpt_for("{run}", "{seed}")),
    resources:
        runtime=2880,
    params:
        activate_venv_cmd=activate_venv_cmd,
        train_command=train_command,
        config_flags=lambda wc: config_flags(finetune_config_paths_for(resolve_run(pretrain_registry, wc.run))),
        lightning_config_flag=finetune_lightning_config,
        checkpoint_path=lambda wc: str(ssl_ckpt_for(wc.run, wc.seed)),
        train_limit_samples=finetune_train_limit_samples,
        val_limit_samples=finetune_val_limit_samples,
        seed=lambda wc: wc.seed,
        wandb_logger_command=lambda wc: add_wandb_logger_command(
            project=project_name,
            name=finetune_run_name_for(wc.run, wc.seed),
            save_dir=finetune_out_dir_for(wc.run, wc.seed) / "logs",
            tags=tags_for("finetune", wc.run, wc.seed),
        ),
        best_checkpoint_command=lambda wc: add_best_checkpoint_command(
            dir_path=finetune_out_dir_for(wc.run, wc.seed) / "ckpts",
            monitor=metric_name,
            mode=metric_mode,
        ),
        early_stopping_command=lambda wc: add_early_stopping_command(
            monitor=metric_name,
            mode=metric_mode,
            patience=10,
        ),
        learning_rate_command=lambda wc: add_learning_rate_monitor_command(),
        snakemake_confirm_command=lambda wc: add_snakemake_confirm_callback_command(
            finetune_out_dir_for(wc.run, wc.seed) / "confirm.txt",
        ),
    shell:
        """
        {params.activate_venv_cmd}

        {params.train_command} {params.config_flags} \
            {params.lightning_config_flag} \
            --model.init_args.checkpoint_path={params.checkpoint_path} \
            --data.train_limit_samples={params.train_limit_samples} \
            --data.val_limit_samples={params.val_limit_samples} \
            {params.wandb_logger_command} \
            {params.best_checkpoint_command} \
            {params.early_stopping_command} \
            {params.learning_rate_command} \
            {params.snakemake_confirm_command} \
            --seed {params.seed}
        """


rule final_validate:
    input:
        lambda wc: str(finetune_ckpt_for(wc.run, wc.seed)),
    output:
        str(final_validate_out_dir_for("{run}", "{seed}") / "confirm.txt"),
    resources:
        runtime=2880,
    params:
        activate_venv_cmd=activate_venv_cmd,
        validate_command=validate_command,
        config_flags=lambda wc: config_flags(finetune_config_paths_for(resolve_run(pretrain_registry, wc.run))),
        lightning_config_flag=finetune_lightning_config,
        ssl_checkpoint_path=lambda wc: str(ssl_ckpt_for(wc.run, wc.seed)),
        finetune_ckpt_path=lambda wc: str(finetune_ckpt_for(wc.run, wc.seed)),
        seed=lambda wc: wc.seed,
        wandb_logger_command=lambda wc: add_wandb_logger_command(
            project=project_name,
            name=final_validate_run_name_for(wc.run, wc.seed),
            save_dir=final_validate_out_dir_for(wc.run, wc.seed) / "logs",
            tags=tags_for("final_validate", wc.run, wc.seed),
        ),
        snakemake_confirm_command=lambda wc: add_snakemake_confirm_callback_command(
            final_validate_out_dir_for(wc.run, wc.seed) / "confirm.txt",
        ),
    shell:
        """
        {params.activate_venv_cmd}

        {params.validate_command} {params.config_flags} \
            {params.lightning_config_flag} \
            --model.init_args.checkpoint_path={params.ssl_checkpoint_path} \
            --data.data_config.infinite=false \
            --ckpt_path={params.finetune_ckpt_path} \
            {params.wandb_logger_command} \
            {params.snakemake_confirm_command} \
            --seed {params.seed}
        """


rule plot_sweep:
    input:
        probe_files,
    output:
        plot_files,
    resources:
        # CPU-only: overrides the profile's GPU defaults (an empty constraint selects any node).
        # The partition comes from the profile's set-resources.
        constraint="",
        gpu=0,
        runtime=20,
        mem_mb=8000,
        cpus_per_task=1,
    params:
        activate_venv_cmd=activate_venv_cmd,
        script_path=str(package_dir / "scripts" / "plot_view_sweeps.py"),
        sweep_config_path=str(Path(workflow.basedir) / "config" / f"{sweep_name}.yaml"),
        pretrain_root=str(pretrain_root),
        output_dir=str(plot_dir),
    shell:
        """
        {params.activate_venv_cmd}

        python {params.script_path} --sweep-config {params.sweep_config_path} \
            --pretrain-root {params.pretrain_root} \
            --output-dir {params.output_dir}
        """
