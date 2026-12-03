"""View construction shared by the SSL pretraining methods."""

from __future__ import annotations

import torch as th
from torch import Tensor

from lijepa.ssl.augmentations.config import ViewAugmentationConfig
from lijepa.ssl.augmentations.kinematics import JetAxis
from lijepa.ssl.augmentations.masking import sample_view_keep_masks
from lijepa.ssl.augmentations.pipeline import apply_physics_augmentations
from lijepa.ssl.augmentations.reclustering import sample_subjet_label_views


def sample_keep_masks(
    mask: Tensor,
    view_augmentation: ViewAugmentationConfig,
    use_masked_views: bool = True,
) -> Tensor:
    """Sample per-view keep-masks, or the single full-sequence view for validation.

    Args:
        mask: Valid-track indicator. Shape (B, N).
        view_augmentation: Controls `num_views`/`include_full_view`.
        use_masked_views: If False, skip random masking entirely and return a
            single view equal to `mask` (used for validation, where the model
            should only see the full-information data, not noisy random
            subsets). If True, sample `num_views` training views, one of
            which is the full sequence instead of a randomly-masked subset
            when `include_full_view` is set.

    Returns:
        Bool tensor of shape (V, B, N): `V` is 1 if `use_masked_views` is
        False, else `num_views` - the full-sequence view (identical to
        `mask`), when present, is always the last slice along dim 0.
    """
    if not use_masked_views:
        return mask.unsqueeze(0)

    num_masked_views = (
        view_augmentation.num_views - 1
        if view_augmentation.include_full_view
        else view_augmentation.num_views
    )
    keep_masks = sample_view_keep_masks(
        mask,
        num_masked_views,
        view_augmentation.keep_fraction_min,
        view_augmentation.keep_fraction_max,
    )
    if view_augmentation.include_full_view:
        keep_masks = th.cat([keep_masks, mask.unsqueeze(0)], dim=0)
    return keep_masks


def construct_augmented_views(
    view_augmentation: ViewAugmentationConfig,
    tracks: Tensor,
    track_ids: Tensor,
    lab_4mom_scaled: Tensor,
    lab_4mom_f32: Tensor,
    mask: Tensor,
    csts_names: list[str],
    jet_axis: JetAxis,
    momentum_scale: float,
    subjet_labels: Tensor | None = None,
    use_masked_views: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, int]:
    """Sample view keep-masks and apply physics augmentations for `view_augmentation.num_views` views.

    Shared view-construction entry point for every SSL pretraining method
    that trains on multiple augmented views of a jet - the augmentation
    recipe (masking fraction, smearing, collinear-fill, Lorentz boost,
    subjet reclustering) is identical regardless of which method consumes
    the resulting views.

    Args:
        view_augmentation: Controls how views are sampled and augmented.
        tracks: Track scalar features. Shape (B, N, num_scalar_features).
        track_ids: Track particle IDs. Shape (B, N).
        lab_4mom_scaled: Track 4-momenta, scaled (bf16). Shape (B, N, 4).
        lab_4mom_f32: Track 4-momenta, scaled (float32). Shape (B, N, 4).
        mask: Valid-track indicator. Shape (B, N).
        csts_names: Column names of `tracks`' last dimension, used to locate
            the columns that augmentation must keep consistent with the
            (possibly augmented) 4-momenta.
        jet_axis: Per-jet lab-frame kinematics, physical units.
        momentum_scale: Divisor applied to physical 4-momenta before storage.
        subjet_labels: Precomputed subjet index per constituent per target
            count. Shape (B, N, num_subjet_counts). None disables reclustering.
        use_masked_views: Forwarded to `sample_keep_masks`; False forces a
            single full-sequence view (validation), True samples `num_views`
            training views.

    Returns:
        Tuple of (tracks_vb, ids_vb, mom_vb, mom_f32_vb, keep_masks, num_views):
        the first five tensors have a leading `(num_views * B)` pseudo-batch
        dimension (`num_views` is 1 when `use_masked_views` is False).
    """
    batch_size, num_tracks = mask.shape
    keep_masks = sample_keep_masks(mask, view_augmentation, use_masked_views)
    num_views = keep_masks.shape[0]
    keep_masks = keep_masks.reshape(num_views * batch_size, num_tracks)

    tracks_vb = (
        tracks.unsqueeze(0)
        .expand(num_views, batch_size, num_tracks, -1)
        .reshape(num_views * batch_size, num_tracks, -1)
    )
    ids_vb = (
        track_ids.unsqueeze(0)
        .expand(num_views, batch_size, num_tracks)
        .reshape(num_views * batch_size, num_tracks)
    )
    mom_vb = (
        lab_4mom_scaled.unsqueeze(0)
        .expand(num_views, batch_size, num_tracks, 4)
        .reshape(num_views * batch_size, num_tracks, 4)
    )
    mom_f32_vb = (
        lab_4mom_f32.unsqueeze(0)
        .expand(num_views, batch_size, num_tracks, 4)
        .reshape(num_views * batch_size, num_tracks, 4)
    )
    jet_axis_vb = jet_axis.repeat_for_views(num_views, batch_size)

    if use_masked_views and (
        view_augmentation.smear_strength > 0
        or view_augmentation.collinear_fill
        or view_augmentation.lorentz_boost_sigma > 0
        or view_augmentation.lorentz_rotation
        or (
            bool(view_augmentation.recluster_subjet_counts)
            and subjet_labels is not None
        )
    ):
        num_masked_views = (
            num_views - 1 if view_augmentation.include_full_view else num_views
        )
        subjet_labels_vb = sample_subjet_label_views(
            subjet_labels, num_views, batch_size, num_tracks, view_augmentation
        )
        tracks_vb, ids_vb, mom_vb, mom_f32_vb, keep_masks = apply_physics_augmentations(
            tracks_vb,
            ids_vb,
            mom_vb,
            mom_f32_vb,
            keep_masks,
            csts_names,
            num_masked_views,
            batch_size,
            jet_axis_vb,
            momentum_scale=momentum_scale,
            include_full_view=view_augmentation.include_full_view,
            subjet_labels_vb=subjet_labels_vb,
            lorentz_boost_sigma=view_augmentation.lorentz_boost_sigma,
            lorentz_rotation=view_augmentation.lorentz_rotation,
            collinear_fill=view_augmentation.collinear_fill,
            collinear_split_count_fraction_min=view_augmentation.collinear_split_count_fraction_min,
            collinear_split_count_fraction_max=view_augmentation.collinear_split_count_fraction_max,
            smear_strength=view_augmentation.smear_strength,
            smear_pt_clip_min=view_augmentation.smear_pt_clip_min,
        )

    return tracks_vb, ids_vb, mom_vb, mom_f32_vb, keep_masks, num_views
