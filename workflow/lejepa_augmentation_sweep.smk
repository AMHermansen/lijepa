"""LeJEPA physics-augmentation study: shared pretrain runs, single finetune, final validate per aug_point x seed."""

from pathlib import Path

configfile: str(Path(workflow.basedir) / "config" / "lejepa_augmentation_sweep.yaml")

package_dir = Path(workflow.basedir).parent
config_dir = package_dir / "configs"
activate_venv_cmd = f"source {package_dir}/.venv/bin/activate"


include: "rules/pretrain.smk"
include: "rules/converged_probe.smk"
include: "rules/lejepa_augmentation_sweep.smk"


# Defined here, not in rules/, because Snakemake only takes a default target
# from a rule in the entry-point Snakefile.
rule all:
    input:
        confirm_files,
        str(finetune_results_csv),
        str(finetune_summary_csv),
        str(finetune_difference_csv),
        str(comparison_plot),
        str(comparison_plot_publication),
        str(rino_vs_jetclr_plot),
        str(rino_vs_jetclr_plot_publication),
        [str(path) for path in by_probe_plots],
        [str(path) for path in by_probe_plots_publication],
        [str(path) for path in by_encoder_plots],
        [str(path) for path in by_encoder_plots_publication],
