"""Augmentations for LeJEPA-style self-supervised pretraining."""

from lijepa.ssl.augmentations.config import ViewAugmentationConfig
from lijepa.ssl.augmentations.kinematics import JetAxis
from lijepa.ssl.augmentations.lorentz import apply_lorentz_transform
from lijepa.ssl.augmentations.masking import (
    apply_ibot_particle_masking,
    sample_ibot_particle_masks,
    sample_view_keep_masks,
)
from lijepa.ssl.augmentations.pipeline import apply_physics_augmentations
from lijepa.ssl.augmentations.reclustering import apply_subjet_reclustering
from lijepa.ssl.augmentations.smearing import smear_angular_position
from lijepa.ssl.augmentations.views import construct_augmented_views, sample_keep_masks

__all__ = [
    "JetAxis",
    "ViewAugmentationConfig",
    "apply_ibot_particle_masking",
    "apply_lorentz_transform",
    "apply_physics_augmentations",
    "apply_subjet_reclustering",
    "construct_augmented_views",
    "sample_ibot_particle_masks",
    "sample_keep_masks",
    "sample_view_keep_masks",
    "smear_angular_position",
]
