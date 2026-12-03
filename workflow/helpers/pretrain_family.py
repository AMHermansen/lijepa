"""Shared hooks for SSL pretraining rules."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

from ml_utils.snakemake import add_wandb_logger_command

from helpers.pretrain_fragments import linked_defaults_flags

_LINKED_DEFAULTS_DIR = "fragments/linked_defaults"


class LinkedDefaultPaths(TypedDict):
    """Linked-default fragment path per top-level CLI argument of the LeJEPA-family pretrain CLI."""

    probe: Path
    lightning_config: Path
    view_augmentation: Path


def lejepa_linked_defaults_paths(config_dir: Path) -> LinkedDefaultPaths:
    """Linked-default fragment paths for the LeJEPA-family pretrain CLI."""
    directory = config_dir / _LINKED_DEFAULTS_DIR
    return {
        "probe": directory / "probe_default.yaml",
        "lightning_config": directory / "lightning_config_lejepa_default.yaml",
        "view_augmentation": directory / "view_augmentation_lejepa_default.yaml",
    }


def lejepa_linked_defaults_flags(config_dir: Path) -> str:
    """Linked-default flags for the LeJEPA-family pretrain CLI."""
    paths = lejepa_linked_defaults_paths(config_dir)
    return linked_defaults_flags(paths["probe"], paths["lightning_config"], paths["view_augmentation"])


def finetune_lightning_config_flag(config_dir: Path) -> str:
    """--lightning_config flag for finetuning from a pretrained checkpoint."""
    path = config_dir / _LINKED_DEFAULTS_DIR / "lightning_config_finetune_pretrained.yaml"
    return f"--lightning_config={path}"


def study_tags_for(
    study_name: str,
    variant_key: str,
    variant: str,
    seed: str | int,
) -> list[str]:
    """WandB tags: `lejepa`, study name, `<variant_key>:<variant>`, seed."""
    return ["lejepa", study_name, f"{variant_key}:{variant}", f"seed:{seed}"]


def ssl_logger_command_for(
    project_name: str,
    out_dir_for: Callable[[str, str], Path],
    run_name_for: Callable[[str, str], str],
    tags_for: Callable[[str, str], list[str]],
    variant: str,
    seed: str,
) -> str:
    """Logger CLI command for a pretrain run."""
    return add_wandb_logger_command(
        project=project_name,
        name=run_name_for(variant, seed),
        save_dir=out_dir_for(variant, seed) / "logs",
        tags=tags_for(variant, seed),
    )
