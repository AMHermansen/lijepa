"""Shared `rule pretrain`: one SSL pretrain per pretrain-registry run at `{pretrain_root}/{run}/ssl/seed{seed}`.

Args:
    Include before the producer's own rules. The producer defines `activate_venv_cmd` and
    `config_dir` (read when a job is built). This file defines `pretrain_registry`,
    `pretrain_root` and the `ssl_{out_dir,ckpt,last_ckpt,confirm}_for(run, seed)` path
    functions that producers use for their targets and downstream inputs.
"""

import functools
import re
import sys
from pathlib import Path

from ml_utils.snakemake import (
    add_best_checkpoint_command,
    add_learning_rate_monitor_command,
    add_snakemake_confirm_callback_command,
)

sys.path.insert(0, str(Path(workflow.basedir)))
from helpers.pretrain_family import (
    lejepa_linked_defaults_flags,
    ssl_logger_command_for,
    study_tags_for,
)
from helpers.pretrain_fragments import (
    converged_probe_for as _converged_probe_for,
    resume_flag_for,
    format_run_name,
    ssl_ckpt_for as _ssl_ckpt_for,
    ssl_confirm_for as _ssl_confirm_for,
    ssl_last_ckpt_for as _ssl_last_ckpt_for,
    ssl_out_dir_for as _ssl_out_dir_for,
)
from helpers.pretrain_registry import (
    load_registry,
    resolve_run,
    run_config_flags,
    run_override_flags,
)

pretrain_registry = load_registry(Path(workflow.basedir) / "config" / "pretrain_runs.yaml")
pretrain_root = Path(pretrain_registry["pretrain_root"])
pretrain_settings = pretrain_registry["settings"]

ssl_out_dir_for = functools.partial(_ssl_out_dir_for, pretrain_root)
ssl_ckpt_for = functools.partial(_ssl_ckpt_for, pretrain_root)
ssl_last_ckpt_for = functools.partial(_ssl_last_ckpt_for, pretrain_root)
ssl_confirm_for = functools.partial(_ssl_confirm_for, pretrain_root)
converged_probe_for = functools.partial(_converged_probe_for, pretrain_root)

pretrain_logger_command_for = functools.partial(
    ssl_logger_command_for,
    pretrain_settings["wandb_project"],
    ssl_out_dir_for,
    functools.partial(format_run_name, template="pretrain_{variant}_seed{seed}"),
    functools.partial(study_tags_for, "pretrain", "run"),
)


rule pretrain:
    output:
        str(pretrain_root) + "/{run}/ssl/seed{seed}/confirm.txt",
    wildcard_constraints:
        run="|".join(re.escape(name) for name in sorted(pretrain_registry["runs"], key=len, reverse=True)),
        seed=r"\d+",
    resources:
        runtime=2880,
    params:
        activate_venv_cmd=lambda wc: activate_venv_cmd,
        ssl_train_command=pretrain_settings["train_command"],
        config_flags=lambda wc: run_config_flags(resolve_run(pretrain_registry, wc.run), config_dir),
        linked_defaults_flags=lambda wc: lejepa_linked_defaults_flags(config_dir),
        extra_overrides=lambda wc: run_override_flags(resolve_run(pretrain_registry, wc.run)),
        max_steps=pretrain_settings["max_steps"],
        warmup_steps=pretrain_settings["warmup_steps"],
        val_limit_samples=pretrain_settings["val_limit_samples"],
        seed=lambda wc: wc.seed,
        wandb_logger_command=lambda wc: pretrain_logger_command_for(wc.run, wc.seed),
        best_checkpoint_command=lambda wc: add_best_checkpoint_command(
            dir_path=ssl_out_dir_for(wc.run, wc.seed) / "ckpts",
            monitor=pretrain_settings["metric_name"],
            mode=pretrain_settings["metric_mode"],
            save_last=True,
        ),
        learning_rate_command=lambda wc: add_learning_rate_monitor_command(),
        snakemake_confirm_command=lambda wc: add_snakemake_confirm_callback_command(
            ssl_confirm_for(wc.run, wc.seed),
        ),
        resume_flag=lambda wc: resume_flag_for(ssl_last_ckpt_for(wc.run, wc.seed)),
    shell:
        """
        {params.activate_venv_cmd}

        echo "resume flag: '{params.resume_flag}'"

        {params.ssl_train_command} {params.config_flags} \
            {params.linked_defaults_flags} \
            {params.resume_flag} \
            {params.extra_overrides} \
            --probe.update_every_n=1 \
            --data.val_limit_samples={params.val_limit_samples} \
            --trainer.max_steps={params.max_steps} \
            --lightning_config.scheduler_kwargs.warmup_steps={params.warmup_steps} \
            --lightning_config.scheduler_kwargs.total_steps={params.max_steps} \
            {params.wandb_logger_command} \
            {params.best_checkpoint_command} \
            {params.learning_rate_command} \
            {params.snakemake_confirm_command} \
            --seed {params.seed}
        """
