"""LeJEPA num_views sweep: shared pretrain runs, single finetune, final validate."""

from pathlib import Path

configfile: str(Path(workflow.basedir) / "config" / "lejepa_views_sweep.yaml")

package_dir = Path(workflow.basedir).parent
config_dir = package_dir / "configs"
activate_venv_cmd = f"source {package_dir}/.venv/bin/activate"

sweep_runs = {str(value): run for value, run in config["sweep_runs"].items()}


include: "rules/pretrain.smk"
include: "rules/converged_probe.smk"
include: "rules/lejepa_view_sweeps.smk"


# Snakemake ignores rules from included files when choosing the default
# target, so both aggregate rules live in the entry file. `rule all` is the converged
# probes plus the plot; `rule finetune_all` is the finetunes and final validates.
rule all:
    input:
        plot_files,


rule finetune_all:
    input:
        confirm_files,
