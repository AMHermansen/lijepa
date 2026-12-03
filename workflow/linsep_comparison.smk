"""Linear-separability comparison of SSL pretraining arms on shared registry runs, plus the probe-accuracy plots."""

# Arms are the `methods` keys of workflow/config/linsep_comparison.yaml; each maps to a run of
# workflow/config/pretrain_runs.yaml, trained at the shared pretrain root.

from pathlib import Path
from typing import cast

workflow_config_path = str(Path(workflow.basedir) / "config" / "linsep_comparison.yaml")


configfile: workflow_config_path


include: "rules/pretrain.smk"


package_dir = Path(workflow.basedir).parent
config_dir = package_dir / "configs"
scripts_dir = package_dir / "scripts"
base_output_dir = Path(config["base_output_dir"])
activate_venv_cmd = f"source {package_dir}/.venv/bin/activate"

seeds = config["seeds"]
methods = cast("dict[str, str]", config["methods"])
plot_families = cast("list[str]", config["plot_families"])

for run in methods.values():
    resolve_run(pretrain_registry, run)

probe_files = [str(converged_probe_for(run, seed)) for run in methods.values() for seed in seeds]

plot_output_path = str(base_output_dir / "plots" / "probe_accuracy_by_method.png")
primary_plot_output_path = str(base_output_dir / "plots" / "probe_accuracy_primary.png")
plot_output_path_publication = str(base_output_dir / "plots" / "probe_accuracy_by_method_publication.png")
primary_plot_output_path_publication = str(base_output_dir / "plots" / "probe_accuracy_primary_publication.png")
family_plot_dir = str(base_output_dir / "plots")
family_plot_output_paths = [
    str(base_output_dir / "plots" / f"probe_accuracy_{family}{suffix}.png")
    for family in plot_families
    for suffix in ("", "_publication")
]


include: "rules/converged_probe.smk"
include: "rules/linsep_comparison.smk"


# Defined here, not in rules/, because Snakemake only takes a default target
# from a rule in the entry-point Snakefile.
rule all:
    input:
        probe_files,
        plot_output_path,
        primary_plot_output_path,
        plot_output_path_publication,
        primary_plot_output_path_publication,
        family_plot_output_paths,
