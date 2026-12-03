"""Collinear splitting of constituents."""

from __future__ import annotations

import torch as th
from torch import Tensor


def _collinear_fill_tracks(
    tracks: Tensor,
    valid_mask: Tensor,
    apply_mask: Tensor,
    num_scaled_features: int,
    split_count_fraction_min: float,
    split_count_fraction_max: float,
    generator: th.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Grow each row with collinear splittings of a random subset of its tracks.

    `tracks[..., :num_scaled_features]` are linearly rescaled by the split
    fraction (scaling all four components of a Cartesian 4-momentum by the
    same fraction preserves direction).

    **Sharp point**: The remaining columns are copied
    verbatim from parent to daughter, so any column that is a non-linear
    function of the scaled ones (e.g. a log-pT feature) is left stale for the
    daughter and must be recomputed by the caller; `apply_physics_augmentations`
    does this.

    Args:
        tracks: Per-track feature columns. Shape (VB, N, C).
        valid_mask: Currently-occupied row positions. Shape (VB, N).
        apply_mask: Bool tensor of shape (VB,) - rows eligible to be split
            (e.g. excludes an unmasked view reserved as a clean read-out).
        num_scaled_features: Number of leading columns of `tracks` that are
            linearly rescaled by the split fraction; the remaining columns
            are copied verbatim from parent to daughter.
        split_count_fraction_min: Minimum fraction of a row's valid tracks
            selected as parents.
        split_count_fraction_max: Maximum fraction of a row's valid tracks
            selected as parents.
        generator: Optional RNG for reproducibility.

    Returns:
        Tuple of (new_tracks, new_valid_mask) of shape (VB, N + max_splits,
        C) and (VB, N + max_splits) respectively, where `max_splits` is the
        largest per-row split count in this call (0 if no row is eligible).
    """
    batch_size, num_tracks, num_features = tracks.shape
    device = tracks.device

    num_valid = valid_mask.sum(dim=-1)
    count_fraction = th.empty(batch_size, device=device).uniform_(
        split_count_fraction_min, split_count_fraction_max, generator=generator
    )
    num_splits = (count_fraction * num_valid.float()).round().long().clamp(min=1)
    num_splits = th.minimum(num_splits, num_valid)
    num_splits = th.where(apply_mask, num_splits, th.zeros_like(num_splits))

    max_splits = int(num_splits.max().item())
    if max_splits == 0:
        return tracks, valid_mask

    parent_scores = th.rand(
        (batch_size, num_tracks), device=device, generator=generator
    )
    parent_scores = parent_scores.masked_fill(~valid_mask, float("inf"))
    parent_permutation = parent_scores.argsort(dim=-1)[:, :max_splits]

    rank = th.arange(max_splits, device=device).unsqueeze(0)
    is_selected = rank < num_splits.unsqueeze(-1)
    is_selected_per_feature = is_selected.unsqueeze(-1)

    split_fraction = th.empty(
        (batch_size, max_splits, 1), dtype=tracks.dtype, device=device
    ).uniform_(0.0, 1.0, generator=generator)

    parent_index = parent_permutation.unsqueeze(-1).expand(-1, -1, num_features)
    parent_values = th.gather(tracks, 1, parent_index)

    num_copied_features = num_features - num_scaled_features
    unscaled_ones = th.ones(
        (batch_size, max_splits, num_copied_features), dtype=tracks.dtype, device=device
    )
    remainder_scale = th.cat(
        [(1.0 - split_fraction).expand(-1, -1, num_scaled_features), unscaled_ones],
        dim=-1,
    )
    daughter_scale = th.cat(
        [split_fraction.expand(-1, -1, num_scaled_features), unscaled_ones], dim=-1
    )

    remainder_values = th.where(
        is_selected_per_feature, parent_values * remainder_scale, parent_values
    )
    new_tracks = tracks.clone()
    new_tracks.scatter_(1, parent_index, remainder_values)

    daughter_values = th.where(
        is_selected_per_feature,
        parent_values * daughter_scale,
        th.zeros_like(parent_values),
    )

    new_tracks = th.cat([new_tracks, daughter_values], dim=1)
    new_valid_mask = th.cat([valid_mask, is_selected], dim=1)

    return new_tracks, new_valid_mask


def grow_via_collinear_split(
    tracks_vb: Tensor,
    ids_vb: Tensor,
    mom_f32_vb: Tensor,
    keep_masks: Tensor,
    augmentable_row_mask: Tensor,
    num_scalar_features: int,
    split_count_fraction_min: float,
    split_count_fraction_max: float,
    generator: th.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Grow tracks_vb/ids_vb/mom_f32_vb/keep_masks via `_collinear_fill_tracks`.

    Bundles `mom_f32_vb` (the rescale-eligible columns), `ids_vb`, and
    `tracks_vb` into one tensor so all three grow consistently, then unbundles.
    `tracks_vb`'s columns are copy-only, so any momentum-derived column among
    them is stale in the output and must be recomputed by the caller.

    Args:
        tracks_vb: Track scalar features. Shape (VB, N, num_scalar_features).
        ids_vb: Track particle IDs. Shape (VB, N).
        mom_f32_vb: Track 4-momenta, scaled (float32). Shape (VB, N, 4).
        keep_masks: Currently-occupied row positions. Shape (VB, N).
        augmentable_row_mask: Rows eligible to be split. Shape (VB,).
        num_scalar_features: Number of columns in `tracks_vb`'s last dimension.
        split_count_fraction_min: Minimum fraction of a row's valid tracks split into
            parent/daughter pairs.
        split_count_fraction_max: Maximum fraction of a row's valid tracks split into
            parent/daughter pairs.
        generator: Optional RNG for reproducibility.

    Returns:
        Tuple of (tracks_vb, ids_vb, mom_f32_vb, keep_masks), all grown along dim 1 by
        `_collinear_fill_tracks`'s `max_splits` (0 if no row is eligible).
    """
    bundle = th.cat(
        [
            mom_f32_vb,
            ids_vb.unsqueeze(-1).to(mom_f32_vb.dtype),
            tracks_vb.to(mom_f32_vb.dtype),
        ],
        dim=-1,
    )
    new_bundle, new_keep_masks = _collinear_fill_tracks(
        bundle,
        keep_masks,
        augmentable_row_mask,
        num_scaled_features=4,
        split_count_fraction_min=split_count_fraction_min,
        split_count_fraction_max=split_count_fraction_max,
        generator=generator,
    )
    new_mom_f32_vb = new_bundle[..., :4]
    new_ids_vb = new_bundle[..., 4].round().long()
    new_tracks_vb = new_bundle[..., 5 : 5 + num_scalar_features].to(tracks_vb.dtype)
    return new_tracks_vb, new_ids_vb, new_mom_f32_vb, new_keep_masks
