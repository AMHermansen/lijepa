"""Producer hooks for the LeJEPA physics-augmentation sweep."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from helpers.finetune_fragments import finetune_config_paths_for_run
from helpers.pretrain_registry import PretrainRegistry, resolve_run


class AugmentationPoint(TypedDict):
    """One `augmentation_points` entry from `lejepa_augmentation_sweep.yaml`."""

    finetune_config_names: list[str]


def finetune_config_paths_for(
    augmentation_points: dict[str, AugmentationPoint],
    registry: PretrainRegistry,
    config_dir: Path,
    aug_point: str,
) -> list[Path]:
    """Finetune `--config` stack for `aug_point`, with the pooling head derived from its registry run."""
    names = augmentation_points[aug_point]["finetune_config_names"]
    return finetune_config_paths_for_run(names, resolve_run(registry, aug_point), config_dir)
