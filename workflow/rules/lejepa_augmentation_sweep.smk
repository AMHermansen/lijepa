"""Finetune, final_validate, results-collection and plot rules for the LeJEPA augmentation sweep."""

# Included after rules/pretrain.smk. The entry defines package_dir, config_dir and activate_venv_cmd. Each
# augmentation point is a registry run name.

import functools
import sys
from pathlib import Path
from typing import cast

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
    finetune_ckpt_for as _finetune_ckpt_for,
    finetune_out_dir_for as _finetune_out_dir_for,
)
from helpers.lejepa_augmentation_sweep import (
    AugmentationPoint,
    finetune_config_paths_for as _finetune_config_paths_for,
)
from helpers.pretrain_family import finetune_lightning_config_flag
from helpers.pretrain_fragments import config_flags, format_run_name, sweep_tags_for

base_output_dir = Path(config["base_output_dir"])

project_name = config["project_name"]
metric_name = config["metric_name"]
metric_mode = config["metric_mode"]

train_command = config["train_command"]
validate_command = config["validate_command"]
finetune_train_limit_samples = config["finetune_train_limit_samples"]
finetune_val_limit_samples = config["finetune_val_limit_samples"]
finetune_lightning_config = finetune_lightning_config_flag(config_dir)

# Finetune recipe shared with ssl_finetune_benchmark.
finetune_recipe_overlay_path = config_dir / "finetune_recipes/lpft_llrd.yaml"

# Finetune seeds; every finetune starts from the checkpoint of the single `pretrain_seed` pretrain.
seeds = config["seeds"]
pretrain_seed = config["pretrain_seed"]
finetune_arms = config["finetune_arms"]
augmentation_points = cast("dict[str, AugmentationPoint]", config["augmentation_points"])

finetune_config_paths_for = functools.partial(
    _finetune_config_paths_for, augmentation_points, pretrain_registry, config_dir
)
finetune_out_dir_for = functools.partial(_finetune_out_dir_for, base_output_dir)
finetune_ckpt_for = functools.partial(_finetune_ckpt_for, base_output_dir)
final_validate_out_dir_for = functools.partial(_final_validate_out_dir_for, base_output_dir)

tags_for = functools.partial(sweep_tags_for, sweep_label="augmentation_sweep", variant_key="aug_point")
finetune_run_name_for = functools.partial(
    format_run_name, template="lejepa_augsweep_finetune_{variant}_seed{seed}"
)
final_validate_run_name_for = functools.partial(
    format_run_name, template="lejepa_augsweep_finetune_{variant}_seed{seed}_final_validate"
)

confirm_files = [
    str(final_validate_out_dir_for(aug_point, seed) / "confirm.txt")
    for aug_point in finetune_arms
    for seed in seeds
]

comparison_arms = cast("dict[str, dict[str, str]]", config["comparison_arms"])

for _arm in (*comparison_arms, *finetune_arms):
    resolve_run(pretrain_registry, _arm)

# Augmentation subsets of the restricted plots; one definition feeds both the rule's `input:`
# (which pretrains must finish first) and its `--augmentations` argument.
rino_vs_jetclr_augmentations = ["rino_so13", "jetclr"]
by_encoder_augmentation_sets = {
    "by_encoder": ["rino_so13", "rino", "jetclr", "jetclr_so13"],
    "by_encoder_with_so13_only": ["rino_so13", "rino", "jetclr", "jetclr_so13", "so13_only"],
    "by_encoder_masking_ablation": ["mask_only", "so13_only", "so13_masked", "jetclr_so13", "rino_so13"],
}


def plot_converged_probes(augmentations: list[str] | None = None) -> list[str]:
    """Converged-probe reports of the comparison arms a plot draws (all arms when `augmentations` is None)."""
    return [
        str(converged_probe_for(aug_point, pretrain_seed))
        for aug_point, arm in comparison_arms.items()
        if augmentations is None or arm["augmentation"] in augmentations
    ]


plot_dir = base_output_dir / "plots"
comparison_plot = plot_dir / "augmentation_probe_accuracy.png"
comparison_plot_publication = plot_dir / "augmentation_probe_accuracy_publication.png"
rino_vs_jetclr_plot = plot_dir / "augmentation_probe_accuracy_rino_vs_jetclr.png"
rino_vs_jetclr_plot_publication = plot_dir / "augmentation_probe_accuracy_rino_vs_jetclr_publication.png"
finetune_results_csv = plot_dir / "finetune_accuracy.csv"
finetune_summary_csv = plot_dir / "finetune_accuracy_summary.csv"
finetune_difference_csv = plot_dir / "finetune_spurion_difference.csv"
by_probe_plots = [plot_dir / f"augmentation_probe_accuracy_{probe}.png" for probe in ("linear", "mlp")]
by_probe_plots_publication = [
    plot_dir / f"augmentation_probe_accuracy_{probe}_publication.png" for probe in ("linear", "mlp")
]
by_encoder_plots = [
    plot_dir / f"augmentation_probe_accuracy_{name}_{probe}.png"
    for name in by_encoder_augmentation_sets
    for probe in ("linear", "mlp")
]
by_encoder_plots_publication = [
    plot_dir / f"augmentation_probe_accuracy_{name}_{probe}_publication.png"
    for name in by_encoder_augmentation_sets
    for probe in ("linear", "mlp")
]


rule finetune:
    input:
        lambda wc: str(ssl_confirm_for(wc.aug_point, pretrain_seed)),
    output:
        confirm=str(finetune_out_dir_for("{aug_point}", "{seed}") / "confirm.txt"),
        ckpt=str(finetune_ckpt_for("{aug_point}", "{seed}")),
    resources:
        # The 32-true nospurion arms use the dense attention fallback, which is several times
        # slower than the bf16 varlen kernel.
        runtime=lambda wc: 720 if "nospurion" in wc.aug_point else 180,
    params:
        activate_venv_cmd=activate_venv_cmd,
        train_command=train_command,
        config_flags=lambda wc: config_flags(finetune_config_paths_for(wc.aug_point)),
        lightning_config_flag=finetune_lightning_config,
        recipe_overlay_path=str(finetune_recipe_overlay_path),
        checkpoint_path=lambda wc: str(ssl_ckpt_for(wc.aug_point, pretrain_seed)),
        train_limit_samples=finetune_train_limit_samples,
        val_limit_samples=finetune_val_limit_samples,
        seed=lambda wc: wc.seed,
        wandb_logger_command=lambda wc: add_wandb_logger_command(
            project=project_name,
            name=finetune_run_name_for(wc.aug_point, wc.seed),
            save_dir=finetune_out_dir_for(wc.aug_point, wc.seed) / "logs",
            tags=tags_for("finetune", wc.aug_point, wc.seed),
        ),
        best_checkpoint_command=lambda wc: add_best_checkpoint_command(
            dir_path=finetune_out_dir_for(wc.aug_point, wc.seed) / "ckpts",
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
            finetune_out_dir_for(wc.aug_point, wc.seed) / "confirm.txt",
        ),
    shell:
        """
        {params.activate_venv_cmd}

        {params.train_command} {params.config_flags} \
            --config {params.recipe_overlay_path} \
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
        lambda wc: str(finetune_ckpt_for(wc.aug_point, wc.seed)),
    output:
        str(final_validate_out_dir_for("{aug_point}", "{seed}") / "confirm.txt"),
    resources:
        runtime=90,
    params:
        activate_venv_cmd=activate_venv_cmd,
        validate_command=validate_command,
        config_flags=lambda wc: config_flags(finetune_config_paths_for(wc.aug_point)),
        lightning_config_flag=finetune_lightning_config,
        ssl_checkpoint_path=lambda wc: str(ssl_ckpt_for(wc.aug_point, pretrain_seed)),
        finetune_ckpt_path=lambda wc: str(finetune_ckpt_for(wc.aug_point, wc.seed)),
        seed=lambda wc: wc.seed,
        wandb_logger_command=lambda wc: add_wandb_logger_command(
            project=project_name,
            name=final_validate_run_name_for(wc.aug_point, wc.seed),
            save_dir=final_validate_out_dir_for(wc.aug_point, wc.seed) / "logs",
            tags=tags_for("final_validate", wc.aug_point, wc.seed),
        ),
        snakemake_confirm_command=lambda wc: add_snakemake_confirm_callback_command(
            final_validate_out_dir_for(wc.aug_point, wc.seed) / "confirm.txt",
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


rule finetune_results_csv:
    input:
        confirm_files,
    output:
        csv=str(finetune_results_csv),
        summary=str(finetune_summary_csv),
        difference=str(finetune_difference_csv),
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
        config_path=str(package_dir / "workflow" / "config" / "lejepa_augmentation_sweep.yaml"),
        finetune_name_template=lambda wc: finetune_run_name_for("{variant}", "{seed}"),
        final_validate_name_template=lambda wc: final_validate_run_name_for("{variant}", "{seed}"),
    shell:
        """
        {params.activate_venv_cmd}

        lijepa-collect-augmentation-finetune --config {params.config_path} \
            --finetune-name-template "{params.finetune_name_template}" \
            --final-validate-name-template "{params.final_validate_name_template}" \
            --output {output.csv} \
            --summary-output {output.summary} \
            --difference-output {output.difference}
        """


rule plot_augmentation_comparison:
    input:
        plot_converged_probes(),
    output:
        plot=str(comparison_plot),
        plot_publication=str(comparison_plot_publication),
        pdfs=[str(comparison_plot.with_suffix(".pdf")), str(comparison_plot_publication.with_suffix(".pdf"))],
    resources:
        constraint="",
        gpu=0,
        runtime=20,
        mem_mb=8000,
        cpus_per_task=1,
    params:
        activate_venv_cmd=activate_venv_cmd,
        pretrain_root=str(pretrain_root),
        script_path=str(package_dir / "scripts" / "plot_augmentation_comparison.py"),
        config_path=str(
            package_dir / "workflow" / "config" / "lejepa_augmentation_sweep.yaml"
        ),
    shell:
        """
        {params.activate_venv_cmd}

        python {params.script_path} --config {params.config_path} \
            --pretrain-root {params.pretrain_root} \
            --label-style both \
            --output {output.plot} \
            --publication-output {output.plot_publication}
        """


# Same source data as rule plot_augmentation_comparison, restricted to the
# rino_vs_jetclr_augmentations regimes to isolate that head-to-head contrast.
rule plot_augmentation_comparison_rino_vs_jetclr:
    input:
        plot_converged_probes(rino_vs_jetclr_augmentations),
    output:
        plot=str(rino_vs_jetclr_plot),
        plot_publication=str(rino_vs_jetclr_plot_publication),
        pdfs=[
            str(rino_vs_jetclr_plot.with_suffix(".pdf")),
            str(rino_vs_jetclr_plot_publication.with_suffix(".pdf")),
        ],
    resources:
        constraint="",
        gpu=0,
        runtime=20,
        mem_mb=8000,
        cpus_per_task=1,
    params:
        augmentations=" ".join(rino_vs_jetclr_augmentations),
        activate_venv_cmd=activate_venv_cmd,
        pretrain_root=str(pretrain_root),
        script_path=str(package_dir / "scripts" / "plot_augmentation_comparison.py"),
        config_path=str(
            package_dir / "workflow" / "config" / "lejepa_augmentation_sweep.yaml"
        ),
    shell:
        """
        {params.activate_venv_cmd}

        python {params.script_path} --config {params.config_path} \
            --pretrain-root {params.pretrain_root} \
            --label-style both \
            --augmentations {params.augmentations} \
            --output {output.plot} \
            --publication-output {output.plot_publication}
        """


# Same source data as rule plot_augmentation_comparison, one probe type per
# chart instead of both probe types as groups in one chart.
rule plot_augmentation_comparison_by_probe:
    input:
        plot_converged_probes(),
    output:
        plot=str(base_output_dir / "plots" / "augmentation_probe_accuracy_{probe}.png"),
        plot_publication=str(
            base_output_dir
            / "plots"
            / "augmentation_probe_accuracy_{probe}_publication.png"
        ),
        pdfs=[
            str(base_output_dir / "plots" / "augmentation_probe_accuracy_{probe}.pdf"),
            str(base_output_dir / "plots" / "augmentation_probe_accuracy_{probe}_publication.pdf"),
        ],
    wildcard_constraints:
        probe="linear|mlp",
    resources:
        constraint="",
        gpu=0,
        runtime=20,
        mem_mb=8000,
        cpus_per_task=1,
    params:
        activate_venv_cmd=activate_venv_cmd,
        pretrain_root=str(pretrain_root),
        script_path=str(package_dir / "scripts" / "plot_augmentation_comparison.py"),
        config_path=str(
            package_dir / "workflow" / "config" / "lejepa_augmentation_sweep.yaml"
        ),
        probe=lambda wc: wc.probe,
    shell:
        """
        {params.activate_venv_cmd}

        python {params.script_path} --config {params.config_path} \
            --pretrain-root {params.pretrain_root} \
            --label-style both \
            --probes {params.probe} \
            --output {output.plot} \
            --publication-output {output.plot_publication}
        """


# Same source data as rule plot_augmentation_comparison_by_probe, restricted to the
# by_encoder_augmentation_sets entry named by {encoder_plot}, grouped by augmentation
# regime and coloured by encoder architecture.
rule plot_augmentation_comparison_by_encoder:
    input:
        lambda wc: plot_converged_probes(by_encoder_augmentation_sets[wc.encoder_plot]),
    output:
        plot=str(
            base_output_dir / "plots" / "augmentation_probe_accuracy_{encoder_plot}_{probe}.png"
        ),
        plot_publication=str(
            base_output_dir
            / "plots"
            / "augmentation_probe_accuracy_{encoder_plot}_{probe}_publication.png"
        ),
        pdfs=[
            str(base_output_dir / "plots" / "augmentation_probe_accuracy_{encoder_plot}_{probe}.pdf"),
            str(
                base_output_dir
                / "plots"
                / "augmentation_probe_accuracy_{encoder_plot}_{probe}_publication.pdf"
            ),
        ],
    wildcard_constraints:
        encoder_plot="|".join(by_encoder_augmentation_sets),
        probe="linear|mlp",
    resources:
        constraint="",
        gpu=0,
        runtime=20,
        mem_mb=8000,
        cpus_per_task=1,
    params:
        augmentations=lambda wc: " ".join(by_encoder_augmentation_sets[wc.encoder_plot]),
        activate_venv_cmd=activate_venv_cmd,
        pretrain_root=str(pretrain_root),
        script_path=str(package_dir / "scripts" / "plot_augmentation_comparison.py"),
        config_path=str(
            package_dir / "workflow" / "config" / "lejepa_augmentation_sweep.yaml"
        ),
        probe=lambda wc: wc.probe,
    shell:
        """
        {params.activate_venv_cmd}

        python {params.script_path} --config {params.config_path} \
            --pretrain-root {params.pretrain_root} \
            --label-style both \
            --group-by encoder \
            --augmentations {params.augmentations} \
            --probes {params.probe} \
            --output {output.plot} \
            --publication-output {output.plot_publication}
        """
