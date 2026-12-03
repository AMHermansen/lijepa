"""Registry of shared SSL pretrain runs."""

from __future__ import annotations

from pathlib import Path
from typing import NotRequired, TypeAlias, TypedDict

import yaml
from helpers.pretrain_fragments import FAMILY_BASES, build_stack, config_flags, finetune_pooling_fragment_for

OverrideValue: TypeAlias = "bool | int | float | str | list[int] | None"


class PretrainSettings(TypedDict):
    """Settings shared by every registry run."""

    wandb_project: str
    train_command: str
    max_steps: int
    warmup_steps: int
    val_limit_samples: int
    metric_name: str
    metric_mode: str


class PretrainRunSpec(TypedDict):
    """One registry run: a fragment stack (family or explicit config_names) plus dotted CLI overrides.

    Attributes:
        family: FAMILY_BASES key; exclusive with config_names.
        config_names: Explicit fragment stack; exclusive with family.
        fragments: Role overrides on the family base.
        overrides: Dotted CLI path (e.g. `view_augmentation.keep_fraction_min`) to value.
    """

    family: NotRequired[str]
    config_names: NotRequired[list[str]]
    fragments: NotRequired[dict[str, str]]
    overrides: NotRequired[dict[str, OverrideValue]]


class PretrainRegistry(TypedDict):
    """Contents of workflow/config/pretrain_runs.yaml."""

    pretrain_root: str
    settings: PretrainSettings
    runs: dict[str, PretrainRunSpec]


def load_registry(path: Path) -> PretrainRegistry:
    """Loads the pretrain run registry YAML (the `presets` anchor block is dropped).

    Args:
        path: Path to pretrain_runs.yaml.

    Returns:
        The registry with `pretrain_root`, `settings` and `runs`.
    """
    raw = yaml.safe_load(path.read_text())
    return {"pretrain_root": raw["pretrain_root"], "settings": raw["settings"], "runs": raw["runs"]}


def resolve_run(registry: PretrainRegistry, name: str) -> PretrainRunSpec:
    """Returns the spec of a registry run.

    Args:
        registry: Loaded registry.
        name: Registry run name.

    Raises:
        KeyError: If name is not a registry run.
    """
    if name not in registry["runs"]:
        raise KeyError(f"Unknown pretrain run {name!r}; registry runs: {sorted(registry['runs'])}")
    return registry["runs"][name]


def run_config_names(spec: PretrainRunSpec) -> list[str]:
    """Ordered fragment names (relative to configs/) of a run's `--config` stack.

    Raises:
        ValueError: If the spec sets both or neither of `family` and `config_names`, or sets
            `fragments` without `family`.
    """
    if "config_names" in spec and "family" not in spec:
        if spec.get("fragments"):
            raise ValueError(f"fragments requires family: {spec}")
        return spec["config_names"]
    if "family" in spec and "config_names" not in spec:
        return build_stack(FAMILY_BASES[spec["family"]], **spec.get("fragments", {}))
    raise ValueError(f"Run spec needs exactly one of family/config_names: {spec}")


def run_config_paths(spec: PretrainRunSpec, config_dir: Path) -> list[Path]:
    """Ordered `--config` fragment stack of a run, resolved under config_dir."""
    return [config_dir / name for name in run_config_names(spec)]


def run_finetune_pooling_fragment(spec: PretrainRunSpec) -> str:
    """Finetune pooling fragment derived from a run's pretrain pooling definition."""
    return finetune_pooling_fragment_for(run_config_names(spec))


def run_config_flags(spec: PretrainRunSpec, config_dir: Path) -> str:
    """Repeated `--config <path>` flags of a run's fragment stack."""
    return config_flags(run_config_paths(spec, config_dir))


def run_override_flags(spec: PretrainRunSpec) -> str:
    """Dotted CLI override flags of a run, in registry order."""
    return " ".join(f"--{key}={_render_value(value)}" for key, value in spec.get("overrides", {}).items())


def _render_value(value: OverrideValue) -> str:
    """Renders an override value as a jsonargparse CLI literal."""
    if isinstance(value, list):
        return "'[" + ",".join(str(item) for item in value) + "]'"
    if value is None:
        return "null"
    return str(value)
