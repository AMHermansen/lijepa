"""Merging of constituents into precomputed subjets."""

from __future__ import annotations

import torch as th
from torch import Tensor

from lijepa.ssl.augmentations.config import ViewAugmentationConfig


def apply_subjet_reclustering(
    tracks_vb: Tensor,
    ids_vb: Tensor,
    mom_f32_vb: Tensor,
    keep_masks: Tensor,
    subjet_labels_vb: Tensor,
    apply_mask: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Merge each row's constituents into the subjets named by `subjet_labels_vb`.

    Subjet 4-momenta are the exact sum of their constituents'. Scalar features are
    combined as pT-weighted means, and the particle ID is taken from the subjet's
    hardest constituent. Subjets are written into the leading row positions, so the
    track dimension never grows.

    Args:
        tracks_vb: Track scalar features. Shape (V*B, N, num_scalar_features).
        ids_vb: Track particle IDs. Shape (V*B, N).
        mom_f32_vb: Track 4-momenta, scaled (float32). Shape (V*B, N, 4).
        keep_masks: Per-view keep-mask. Shape (V*B, N).
        subjet_labels_vb: Subjet index per constituent for this row's target count,
            negative at padding. Shape (V*B, N).
        apply_mask: Rows eligible for reclustering. Shape (V*B,).

    Returns:
        Tuple of (tracks_vb, ids_vb, mom_f32_vb, keep_masks), with rows outside
        `apply_mask` returned unchanged.
    """
    batch_size, num_tracks, num_features = tracks_vb.shape

    contributes = keep_masks & (subjet_labels_vb >= 0) & apply_mask.unsqueeze(-1)
    labels = subjet_labels_vb.clamp(min=0)

    weight = th.hypot(mom_f32_vb[..., 1], mom_f32_vb[..., 2]) * contributes
    weight_sum = th.zeros_like(weight).scatter_add_(1, labels, weight)
    safe_weight_sum = weight_sum.clamp(min=1e-12)

    momentum = th.zeros_like(mom_f32_vb).scatter_add_(
        1,
        labels.unsqueeze(-1).expand(-1, -1, 4),
        mom_f32_vb * contributes.unsqueeze(-1),
    )
    # Accumulated in float32 because tracks_vb is bf16 under mixed precision
    # while the pT weights come from the float32 momenta.
    weighted_tracks = th.zeros(
        tracks_vb.shape, dtype=weight.dtype, device=tracks_vb.device
    ).scatter_add_(
        1,
        labels.unsqueeze(-1).expand(-1, -1, num_features),
        tracks_vb.to(weight.dtype) * weight.unsqueeze(-1),
    )
    tracks = (weighted_tracks / safe_weight_sum.unsqueeze(-1)).to(tracks_vb.dtype)

    occupancy = th.zeros_like(weight).scatter_add_(1, labels, contributes.float())
    new_keep_masks = occupancy > 0

    ids = _gather_hardest_constituent_ids(
        ids_vb, labels, weight, contributes, num_tracks
    )

    row_selects_subjets = apply_mask.unsqueeze(-1).expand(batch_size, num_tracks)
    return (
        th.where(row_selects_subjets.unsqueeze(-1), tracks, tracks_vb),
        th.where(row_selects_subjets, ids, ids_vb),
        th.where(row_selects_subjets.unsqueeze(-1), momentum, mom_f32_vb),
        th.where(row_selects_subjets, new_keep_masks, keep_masks),
    )


def _gather_hardest_constituent_ids(
    ids_vb: Tensor,
    labels: Tensor,
    weight: Tensor,
    contributes: Tensor,
    num_tracks: int,
) -> Tensor:
    """Particle ID of each subjet's highest-pT constituent."""
    device = ids_vb.device
    peak_weight = th.zeros_like(weight).scatter_reduce_(
        1,
        labels,
        th.where(contributes, weight, th.full_like(weight, -1.0)),
        reduce="amax",
        include_self=False,
    )
    is_hardest = contributes & (weight >= peak_weight.gather(1, labels))

    position = th.arange(num_tracks, device=device).expand_as(labels)
    # Ties on pT resolve to the lowest constituent index, keeping the result
    # independent of scatter ordering.
    candidate = th.where(is_hardest, position, th.full_like(position, num_tracks))
    winner = th.full_like(candidate, num_tracks).scatter_reduce_(
        1, labels, candidate, reduce="amin", include_self=False
    )
    return ids_vb.gather(1, winner.clamp(max=num_tracks - 1))


def sample_subjet_label_views(
    subjet_labels: Tensor | None,
    num_views: int,
    batch_size: int,
    num_tracks: int,
    view_augmentation: ViewAugmentationConfig,
) -> Tensor | None:
    """Draw one target subjet count per view, expanded to the (V*B) pseudo-batch."""
    if subjet_labels is None or not view_augmentation.recluster_subjet_counts:
        return None

    num_counts = subjet_labels.shape[-1]
    # One scale per view rather than per jet, so a view is a single point on
    # the clustering-depth axis the way RINO defines it.
    choice = th.randint(
        num_counts, (num_views, 1, 1, 1), device=subjet_labels.device
    ).expand(num_views, batch_size, num_tracks, 1)
    selected = (
        subjet_labels.unsqueeze(0)
        .expand(num_views, batch_size, num_tracks, num_counts)
        .gather(-1, choice)
        .squeeze(-1)
    )
    return selected.reshape(num_views * batch_size, num_tracks).long()
