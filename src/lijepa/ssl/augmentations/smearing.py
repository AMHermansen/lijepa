"""Angular-position smearing of constituents."""

from __future__ import annotations

import torch as th
from torch import Tensor

from lijepa.data.part_feature_dataset import compute_delta_phi


def smear_angular_position(
    delta_eta: Tensor,
    delta_phi: Tensor,
    pt: Tensor,
    apply_mask: Tensor,
    strength: float,
    pt_clip_min: float,
    generator: th.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Gaussian-smear each constituent's angular position, softer particles more.

    Independent Gaussian noise is added to delta_eta and delta_phi, scaled by
    `strength / pt.clamp(min=pt_clip_min)` so that low-pT constituents (worse
    angular resolution in a real detector) are perturbed more than high-pT
    ones. Only pT and energy are left untouched by this function - callers
    that also need px/py/pz updated must recompute them from the returned
    angles.

    Args:
        delta_eta: Pseudorapidity displacement relative to the jet axis.
            Any shape.
        delta_phi: Azimuthal displacement relative to the jet axis, in
            (-pi, pi]. Same shape as `delta_eta`.
        pt: Constituent transverse momentum, physical units. Same shape.
        apply_mask: Bool tensor, same shape - positions outside this mask
            are returned unperturbed (e.g. padding, or views that must stay
            clean such as an unmasked probe read-out view).
        strength: Standard deviation of the angular noise at pT = 1 (in
            whatever units `pt` is expressed in).
        pt_clip_min: Minimum pT used in the `1/pt` scaling, preventing
            near-zero-pT constituents from getting arbitrarily large noise.
        generator: Optional RNG for reproducibility.

    Returns:
        Tuple of (new_delta_eta, new_delta_phi), same shape and dtype as
        the inputs; `new_delta_phi` is wrapped to (-pi, pi].
    """
    scale = strength / pt.clamp(min=pt_clip_min)
    noise_eta = (
        th.randn(
            delta_eta.shape,
            dtype=delta_eta.dtype,
            device=delta_eta.device,
            generator=generator,
        )
        * scale
    )
    noise_phi = (
        th.randn(
            delta_phi.shape,
            dtype=delta_phi.dtype,
            device=delta_phi.device,
            generator=generator,
        )
        * scale
    )
    new_delta_eta = th.where(apply_mask, delta_eta + noise_eta, delta_eta)
    wrapped_delta_phi = compute_delta_phi(
        delta_phi + noise_phi, th.zeros_like(delta_phi)
    )
    new_delta_phi = th.where(apply_mask, wrapped_delta_phi, delta_phi)
    return new_delta_eta, new_delta_phi
