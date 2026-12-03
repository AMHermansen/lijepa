"""SSL-pretrain -> finetune benchmark of the SSL methods across a downstream task suite."""

# Stage 1 (rules/pretrain.smk): each method's registry run (config/pretrain_runs.yaml) at the fixed
# ssl_seed, shared by every task and finetune seed. Stage 2 (rules/finetune.smk, rule
# finetune_grid): task x method x mode x data-size x seed finetune grid; `method` fills the shared
# rule's `checkpoint_variant` wildcard, except in scratch mode where the method's architecture does.
# Frozen-mode cells are not in that grid: rule frozen_fit fits every size and seed of one (task, method) in one job.
# Stage 3 (rules/ssl_finetune_benchmark.smk): one metric-vs-datasize plot per task and plot set.
# Target one task's sweep by name, e.g. `snakemake ... jetclass` (also cwola, toptag).

import functools
import sys
from pathlib import Path

workflow_config_path = str(Path(workflow.basedir) / "config" / "ssl_finetune_benchmark.yaml")


configfile: workflow_config_path


sys.path.insert(0, str(Path(workflow.basedir)))
from helpers import finetune_fragments as ff
from helpers import finetune_grid_studies as grid
from helpers import pretrain_fragments as pf
from helpers import ssl_finetune_benchmark as hooks
from helpers.pretrain_family import finetune_lightning_config_flag


package_dir = Path(workflow.basedir).parent
config_dir = package_dir / "configs"
base_output_dir = Path(config["base_output_dir"])
activate_venv_cmd = f"source {package_dir}/.venv/bin/activate"

# Standing recipe of every mode: scratch and finetune cells share its optimizer, schedule and step
# budget. Scratch drops its StagedUnfreeze and layer-wise LR decay (hooks.scratch_recipe_overrides_for).
finetune_recipe_overlay_path = config_dir / "finetune_recipes/lpft_llrd.yaml"

project_name = config["project_name"]

methods = config["methods"]
method_names = list(methods.keys())

ssl_seed = config["ssl_seed"]
finetune_val_limit_samples = config["finetune_val_limit_samples"]

tasks = config["tasks"]
task_names = config["task_names"]

pretrained_modes = ("finetune", "frozen_backbone_and_pooling")

# Defines pretrain_registry, which the finetune stacks read to derive their pooling head.
include: "rules/pretrain.smk"

config_paths_for_mode = functools.partial(
    hooks.config_paths_for_mode,
    config_dir=config_dir,
    tasks=tasks,
    pretrained_modes=pretrained_modes,
    methods=methods,
    registry=pretrain_registry,
)
# lightning_config is a linked CLI argument; every mode reads this one file.
lightning_config_flag_for_mode = pf.constant_hook(finetune_lightning_config_flag(config_dir))
recipe_overlay_override_for_mode = pf.constant_hook(f"--config {finetune_recipe_overlay_path}")


(
    size_override_for_task,
    batch_size_override_for_task,
    metric_name_for_task,
    metric_mode_for_task,
    train_command_for,
    size_flag_for_task,
    data_sizes_for_task,
) = grid.bind_kwargs(
    ff.size_override_for_task,
    ff.batch_size_override_from_tasks,
    ff.metric_name_for_task,
    ff.metric_mode_for_task,
    ff.train_command_for,
    ff.size_flag_for_task,
    ff.data_sizes_for_task,
    tasks=tasks,
)
val_size_override_for_task = functools.partial(
    hooks.val_size_override_for_task,
    finetune_val_limit_samples=finetune_val_limit_samples,
    tasks=tasks,
)
val_check_override_for = hooks.val_check_override_for
frozen_seeds_for = pf.constant_hook(config["seeds"])
extra_overrides_for_mode = hooks.scratch_recipe_overrides_for
early_stopping_command_for = functools.partial(
    grid.early_stopping_command_for,
    tasks=tasks,
    no_early_stopping_tasks=("cwola",),
    scratch_patience=10,
    pretrained_patience=10,
)

# Scratch runs are keyed by architecture, so their identity tag is "architecture:".
tags_for = functools.partial(
    ff.grid_tags_for,
    study_name="ssl_finetune_benchmark",
    variant_key="method",
    scratch_variant_key="architecture",
)

plot_methods_for_suffix = {entry["suffix"]: entry["methods"] for entry in config["plot_sets"]}
plot_hidden_modes_for_suffix = {entry["suffix"]: entry.get("hidden_modes", []) for entry in config["plot_sets"]}
plot_panels_for_suffix = {entry["suffix"]: entry.get("panels", "split") for entry in config["plot_sets"]}
plot_suffix_pattern = "|".join(plot_methods_for_suffix)


def plot_suffixes_for_task(task: str) -> list[str]:
    """Plot-set suffixes with at least one method that runs on `task` (a set of other methods has nothing to plot)."""
    return [
        suffix
        for suffix, set_methods in plot_methods_for_suffix.items()
        if any(method in tasks[task]["finetune_config_names"] for method in set_methods)
    ]


plot_output_paths = [
    str(base_output_dir / "plots" / f"{task}_vs_datasize{suffix}.png")
    for task in task_names
    for suffix in plot_suffixes_for_task(task)
]
plot_output_paths_publication = [
    str(base_output_dir / "plots" / f"{task}_vs_datasize{suffix}_publication.png")
    for task in task_names
    for suffix in plot_suffixes_for_task(task)
]


include: "rules/ssl_finetune_benchmark.smk"
include: "rules/finetune.smk"

# Bound after the includes: rules/pretrain.smk and rules/finetune.smk define the shared roots these
# hooks read, and the rules only call them inside lambdas.
method_ckpt_for = functools.partial(
    hooks.run_path_for, methods=methods, ssl_seed=ssl_seed, path_for=ssl_ckpt_for
)
method_confirm_for = functools.partial(
    hooks.run_path_for, methods=methods, ssl_seed=ssl_seed, path_for=ssl_confirm_for
)
ssl_input_for = functools.partial(
    hooks.pretrained_input_for_task, pretrained_modes=pretrained_modes, confirm_for=method_confirm_for
)
checkpoint_override_for_mode = functools.partial(
    hooks.checkpoint_override_for_task_mode,
    pretrained_modes=pretrained_modes,
    ckpt_for=method_ckpt_for,
    methods=methods,
)
confirm_files_for_task = functools.partial(
    hooks.confirm_files_for_task,
    method_names=method_names,
    methods=methods,
    tasks=tasks,
    seeds=config["seeds"],
    out_dir_for=finetune_grid_out_dir,
    frozen_out_dir_for=frozen_fit_out_dir,
)


# Defined here, not in an included rules file: Snakemake only picks a default
# target from the main Snakefile.
rule all:
    input:
        plot_output_paths,
        plot_output_paths_publication,
