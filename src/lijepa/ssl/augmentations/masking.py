"""Random constituent masks for view sampling and iBOT-style masking."""

from __future__ import annotations

import torch as th
from torch import Tensor


def sample_view_keep_masks(
    mask: Tensor,
    num_views: int,
    keep_fraction_min: float,
    keep_fraction_max: float,
    generator: th.Generator | None = None,
) -> Tensor:
    """Independently sample `num_views` random keep-masks per jet.

    Each view is sampled independently: two views for the same jet may
    overlap arbitrarily, including being identical by chance.

    Args:
        mask: Valid-track indicator. Shape (B, N).
        num_views: Number of independently-sampled views per jet (V).
        keep_fraction_min: Minimum fraction of valid tracks to keep per view.
        keep_fraction_max: Maximum fraction of valid tracks to keep per view.
        generator: Optional RNG for reproducibility.

    Returns:
        Bool tensor of shape (num_views, B, N); each view is a subset of
        `mask` (never keeps a position invalid in `mask`).
    """
    batch_size, num_tracks = mask.shape
    device = mask.device

    seq_lens = mask.sum(dim=1).float()  # (B,)
    fracs = th.empty(num_views, batch_size, device=device).uniform_(
        keep_fraction_min, keep_fraction_max, generator=generator
    )
    n_keep = (fracs * seq_lens.unsqueeze(0)).round().long().clamp(min=1)
    n_keep = th.minimum(
        n_keep, seq_lens.long().unsqueeze(0).expand(num_views, batch_size)
    )

    expanded_mask = mask.unsqueeze(0).expand(num_views, batch_size, num_tracks)
    scores = th.rand(
        (num_views, batch_size, num_tracks), device=device, generator=generator
    )
    scores[~expanded_mask] = float("inf")
    perm = scores.argsort(dim=-1)

    rank = th.arange(num_tracks, device=device).view(1, 1, num_tracks)
    is_kept_in_perm = rank < n_keep.unsqueeze(-1)

    keep_masks = th.zeros(
        (num_views, batch_size, num_tracks), dtype=th.bool, device=device
    )
    keep_masks.scatter_(-1, perm, is_kept_in_perm)
    return keep_masks


def sample_ibot_particle_masks(
    valid_mask: Tensor,
    mask_ratio: float,
    generator: th.Generator | None = None,
) -> Tensor:
    """Sample a per-row random subset of `valid_mask`'s True positions to mask.

    Used for iBOT-style masking, where the masked positions are zeroed in
    place (see `apply_ibot_particle_masking`) rather than dropped - unlike
    `sample_view_keep_masks`, which selects a subset of tracks to keep as an
    entire (shorter) view.

    Args:
        valid_mask: Valid-track indicator for the row being masked (e.g. a
            single unclustered view's keep-mask). Shape (rows, N).
        mask_ratio: Target fraction of each row's valid tracks to mask.
        generator: Optional RNG for reproducibility.

    Returns:
        Bool tensor of shape (rows, N): True at masked positions, always a
        subset of `valid_mask`. A row with fewer than 2 valid tracks gets no
        masked positions at all (masking needs at least one masked and one
        unmasked track to be meaningful); otherwise at least one track is
        masked and at least one stays unmasked.
    """
    num_rows, num_tracks = valid_mask.shape
    device = valid_mask.device

    num_valid = valid_mask.sum(dim=1).float()
    num_mask = (mask_ratio * num_valid).round().long().clamp(min=1)
    num_mask = th.minimum(num_mask, (num_valid - 1).round().long().clamp(min=0))

    scores = th.rand((num_rows, num_tracks), device=device, generator=generator)
    scores[~valid_mask] = float("inf")
    perm = scores.argsort(dim=-1)

    rank = th.arange(num_tracks, device=device).view(1, num_tracks)
    is_masked_in_perm = rank < num_mask.unsqueeze(-1)

    particle_mask = th.zeros((num_rows, num_tracks), dtype=th.bool, device=device)
    particle_mask.scatter_(-1, perm, is_masked_in_perm)
    return particle_mask


def apply_ibot_particle_masking(tracks_vb: Tensor, particle_mask: Tensor) -> Tensor:
    """Zero `tracks_vb`'s feature vector at every True position of `particle_mask`.

    Sequence length/position is preserved - this never drops a track, only
    zeroes its continuous feature vector in place, matching an in-place
    masking mechanism rather than a token-removal one.

    Args:
        tracks_vb: Track scalar features. Shape (rows, N, num_scalar_features).
        particle_mask: Positions to zero. Shape (rows, N).

    Returns:
        `tracks_vb` with masked positions' feature vectors zeroed.
    """
    return tracks_vb.masked_fill(particle_mask.unsqueeze(-1), 0.0)
