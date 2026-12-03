"""Lorentz-invariant scalars derived from an encoder's vector-channel output."""

from __future__ import annotations

import torch as th
from torch import Tensor


def compute_minkowski_invariant_squared(packed_h_v: Tensor) -> Tensor:
    """Computes the Minkowski invariant squared of each packed vector channel.

    Args:
        packed_h_v: Packed vector-channel latents with energy-first columns
            (E, px, py, pz). Shape (N, vector_channels, 4).

    Returns:
        Per-channel invariant M^2 = E^2 - |p|^2, same dtype as packed_h_v.
        Shape (N, vector_channels).
    """
    # Upcast unconditionally: E^2 - |p|^2 cancellation happens in the input
    # dtype before any ambient autocast-managed op runs, so autocast alone
    # would not protect this subtraction.
    packed_h_v_f32 = packed_h_v.float()
    energy = packed_h_v_f32[..., 0]
    spatial = packed_h_v_f32[..., 1:]
    invariant = energy.square() - spatial.square().sum(dim=-1)
    return invariant.to(packed_h_v.dtype)


def append_vector_invariants(packed_h_s: Tensor, packed_h_v: Tensor | None) -> Tensor:
    """Concatenates per-channel Minkowski invariants onto packed scalar latents.

    Args:
        packed_h_s: Packed encoder scalar latents. Shape (N, scalar_dim).
        packed_h_v: Packed encoder vector latents with energy-first columns
            (E, px, py, pz), or None. Shape (N, vector_channels, 4) when present.

    Returns:
        Packed latents with per-channel invariants appended along the feature
        dimension, dtype of packed_h_s. Shape (N, scalar_dim + vector_channels).

    Raises:
        ValueError: If packed_h_v is None.
    """
    if packed_h_v is None:
        raise ValueError(
            "use_vector_invariants requires an encoder backbone that returns a "
            "real packed_h_v (e.g. LGATrEncoderBackbone); got packed_h_v=None, "
            "which encoder backbones with no vector channel (e.g. "
            "ScalarTransformerEncoderBackbone) always return."
        )
    invariants = compute_minkowski_invariant_squared(packed_h_v).to(packed_h_s.dtype)
    return th.cat([packed_h_s, invariants], dim=-1)
