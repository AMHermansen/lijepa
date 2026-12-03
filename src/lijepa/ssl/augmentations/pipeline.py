"""Ordered application of the physics augmentations to a (V*B) pseudo-batch."""

from __future__ import annotations

import torch as th
from torch import Tensor

from lijepa.ssl.augmentations.collinear import grow_via_collinear_split
from lijepa.ssl.augmentations.kinematics import (
    JetAxis,
    patch_track_kinematic_columns,
    rebuild_lab_momentum,
    recompute_kinematics_from_momentum,
    transverse_momentum_from_direction,
)
from lijepa.ssl.augmentations.lorentz import apply_lorentz_transform
from lijepa.ssl.augmentations.reclustering import apply_subjet_reclustering
from lijepa.ssl.augmentations.smearing import smear_angular_position


def apply_physics_augmentations(
    tracks_vb: Tensor,
    ids_vb: Tensor,
    mom_vb: Tensor,
    mom_f32_vb: Tensor,
    keep_masks: Tensor,
    csts_names: list[str],
    num_masked_views: int,
    batch_size: int,
    jet_axis: JetAxis,
    *,
    momentum_scale: float,
    include_full_view: bool,
    subjet_labels_vb: Tensor | None = None,
    lorentz_boost_sigma: float = 0.0,
    lorentz_rotation: bool = False,
    collinear_fill: bool = False,
    collinear_split_count_fraction_min: float,
    collinear_split_count_fraction_max: float,
    smear_strength: float,
    smear_pt_clip_min: float,
    generator: th.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Apply opt-in subjet reclustering, collinear growth, and angular smearing to masked-view tracks.

    Runs, in order and only where enabled: subjet reclustering, collinear
    splitting (`grow_via_collinear_split`, which appends daughter tracks
    beyond the view's original track count), angular-position smearing, and
    the Lorentz transform. The transform is last, so the final view is an exact
    Lorentz transform of the view built without it. Between smearing and the
    transform, `(pt, delta_eta, delta_phi, energy)` are recomputed from the
    4-momenta and `mom_vb` / `mom_f32_vb` rebuilt; after the transform they are
    recomputed against the transformed jet axis. The affected
    scalar columns of `tracks_vb` are patched via `patch_track_kinematic_columns`. The
    `log_track_*` magnitude columns exist only under `scalar_feature_mode: all`;
    for LGATr backbones (`drop_kinematics`) those patch branches are inert.
    The trailing `batch_size` rows (the clean full view, when
    `include_full_view`) are never augmented.

    Args:
        tracks_vb: Track scalar features. Shape (V*B, N, num_scalar_features).
        ids_vb: Track particle IDs. Shape (V*B, N).
        mom_vb: Track 4-momenta, scaled (bf16). Shape (V*B, N, 4).
        mom_f32_vb: Track 4-momenta, scaled (float32). Shape (V*B, N, 4).
        keep_masks: Per-view keep-mask. Shape (V*B, N).
        csts_names: Column names of `tracks_vb`'s last dimension.
        num_masked_views: Number of masked-view blocks (`V` minus one if a clean full
            view is appended, else `V`).
        batch_size: Per-view batch size (so the clean full-view block, if any, can be
            identified as the trailing `batch_size` rows).
        jet_axis: Per-row lab-frame jet kinematics, physical units.
        momentum_scale: Divisor applied to physical 4-momenta before storage
            (`LeJEPABase._4momentum_scale`).
        include_full_view: Whether the trailing `batch_size` rows are a clean,
            never-augmented full view (`ViewAugmentationConfig.include_full_view`).
        subjet_labels_vb: Per-constituent subjet index for each row's sampled target
            count, negative at padding. Shape (V*B, N). None disables reclustering.
        lorentz_boost_sigma: Standard deviation of the Lorentz boost `beta`.
        lorentz_rotation: Whether the Lorentz transform includes a random spatial
            rotation.
        collinear_fill: Whether to grow tracks via collinear splitting.
        collinear_split_count_fraction_min: Minimum fraction of a view's valid tracks
            split when `collinear_fill` is enabled.
        collinear_split_count_fraction_max: Maximum fraction of a view's valid tracks
            split when `collinear_fill` is enabled.
        smear_strength: Standard deviation of the Gaussian angular-position noise;
            `0.0` disables smearing entirely.
        smear_pt_clip_min: Minimum pT used in the smearing's `1/pt` scaling.
        generator: Optional RNG for reproducibility.

    Returns:
        Tuple of (tracks_vb, ids_vb, mom_vb, mom_f32_vb, keep_masks), all with the same
        `N` as the inputs unless `collinear_fill` grew it.
    """
    device = keep_masks.device
    v_times_b = keep_masks.shape[0]

    augmentable_row_mask = th.ones(v_times_b, dtype=th.bool, device=device)
    if include_full_view:
        augmentable_row_mask[num_masked_views * batch_size :] = False

    if subjet_labels_vb is not None:
        tracks_vb, ids_vb, mom_f32_vb, keep_masks = apply_subjet_reclustering(
            tracks_vb,
            ids_vb,
            mom_f32_vb,
            keep_masks,
            subjet_labels_vb,
            augmentable_row_mask,
        )

    num_scalar_features = tracks_vb.shape[-1]
    if collinear_fill:
        tracks_vb, ids_vb, mom_f32_vb, keep_masks = grow_via_collinear_split(
            tracks_vb,
            ids_vb,
            mom_f32_vb,
            keep_masks,
            augmentable_row_mask,
            num_scalar_features,
            collinear_split_count_fraction_min,
            collinear_split_count_fraction_max,
            generator=generator,
        )

    energy, pt, delta_eta, delta_phi = recompute_kinematics_from_momentum(
        mom_f32_vb, jet_axis, momentum_scale
    )

    if smear_strength > 0:
        apply_mask = keep_masks & augmentable_row_mask.unsqueeze(-1)
        # Smearing rotates the direction without re-measuring the momentum.
        # Capture |p| before the angles move so pt can be re-derived against the
        # new direction, leaving energy and invariant mass untouched (holding pt
        # fixed instead would push the constituent off the light cone).
        momentum_magnitude = mom_f32_vb[..., 1:].norm(dim=-1) * momentum_scale
        delta_eta, delta_phi = smear_angular_position(
            delta_eta,
            delta_phi,
            pt,
            apply_mask,
            smear_strength,
            smear_pt_clip_min,
            generator=generator,
        )
        pt = transverse_momentum_from_direction(momentum_magnitude, delta_eta, jet_axis)

    mom_f32_vb, energy = rebuild_lab_momentum(
        energy, pt, delta_eta, delta_phi, jet_axis, momentum_scale
    )
    if lorentz_boost_sigma > 0 or lorentz_rotation:
        # Last, so that the other augmentations draw the same random numbers and
        # build the same view with or without it, and the final view is an exact
        # Lorentz transform of that view.
        mom_f32_vb, jet_axis = apply_lorentz_transform(
            mom_f32_vb,
            jet_axis,
            augmentable_row_mask,
            lorentz_boost_sigma,
            lorentz_rotation,
            momentum_scale,
            generator=generator,
        )
        energy, pt, delta_eta, delta_phi = recompute_kinematics_from_momentum(
            mom_f32_vb, jet_axis, momentum_scale
        )
    mom_vb = mom_f32_vb.to(mom_vb.dtype)

    tracks_vb = patch_track_kinematic_columns(
        tracks_vb,
        csts_names,
        delta_eta,
        delta_phi,
        pt,
        energy,
        jet_axis.pt,
        jet_axis.energy,
    )

    return tracks_vb, ids_vb, mom_vb, mom_f32_vb, keep_masks
