"""Random restricted Lorentz transforms of constituents and the jet axis."""

from __future__ import annotations

import torch as th
from torch import Tensor

from lijepa.ssl.augmentations.kinematics import JetAxis


def apply_lorentz_transform(
    mom_f32_vb: Tensor,
    jet_axis: JetAxis,
    apply_mask: Tensor,
    boost_sigma: float,
    use_rotation: bool,
    momentum_scale: float,
    generator: th.Generator | None = None,
) -> tuple[Tensor, JetAxis]:
    """Apply one random restricted Lorentz transform per row.

    `mom_f32_vb` holds lab-frame 4-momenta, so the transform is applied directly
    to them, and to the jet 4-momentum, with the same matrix - no change of
    coordinates is required. The transform is a spatial rotation composed with
    a boost along a random direction, with `beta` drawn from
    `boost_sigma * N(0, 1)` and clipped to (-0.99, 0.99).

    Args:
        mom_f32_vb: Track lab-frame 4-momenta, scaled (float32). Shape (V*B, N, 4).
        jet_axis: Per-row lab-frame jet kinematics, physical units.
        apply_mask: Rows eligible for transformation. Shape (V*B,).
        boost_sigma: Standard deviation of the boost `beta`; `0.0` with
            `use_rotation` False leaves every row unchanged.
        use_rotation: Whether to compose the boost with a random spatial rotation.
        momentum_scale: Divisor applied to physical 4-momenta before storage.
        generator: Optional RNG for reproducibility.

    Returns:
        Tuple of (mom_f32_vb, jet_axis), the transformed momenta and the
        correspondingly transformed jet axis.
    """
    dtype = mom_f32_vb.dtype
    device = mom_f32_vb.device
    batch_size = mom_f32_vb.shape[0]

    # float64 matmuls ignore `torch.set_float32_matmul_precision`; a float32 transform
    # composed and applied at reduced (TF32) matmul precision deviates from a Lorentz
    # matrix by ~1e-2 and corrupts the invariant mass of nearly light-like constituents.
    transform = _sample_lorentz_matrices(
        batch_size, boost_sigma, use_rotation, th.float64, device, generator
    )
    identity = th.eye(4, dtype=th.float64, device=device).expand(batch_size, 4, 4)
    transform = th.where(apply_mask.view(-1, 1, 1), transform, identity)

    new_momentum = th.einsum("bij,bnj->bni", transform, mom_f32_vb.to(th.float64)).to(
        dtype
    )

    jet_momentum = jet_axis.to_four_momentum().to(th.float64) / momentum_scale
    new_jet_momentum = (
        th.einsum("bij,bj->bi", transform, jet_momentum) * momentum_scale
    ).to(dtype)
    jet_energy, jet_px, jet_py, jet_pz = new_jet_momentum.unbind(dim=-1)
    jet_pt = th.hypot(jet_px, jet_py)
    new_jet_axis = JetAxis(
        pt=jet_pt,
        energy=jet_energy,
        eta=th.asinh(jet_pz / jet_pt.clamp(min=1e-6)),
        phi=th.atan2(jet_py, jet_px),
    )
    return new_momentum, new_jet_axis


def _sample_lorentz_matrices(
    batch_size: int,
    boost_sigma: float,
    use_rotation: bool,
    dtype: th.dtype,
    device: th.device,
    generator: th.Generator | None,
) -> Tensor:
    """Random proper orthochronous Lorentz matrices, one per row."""
    transform = th.eye(4, dtype=dtype, device=device).expand(batch_size, 4, 4).clone()

    if use_rotation:
        angles = th.empty(batch_size, 3, dtype=dtype, device=device).uniform_(
            -th.pi, th.pi, generator=generator
        )
        transform = _embed_rotation(angles) @ transform

    if boost_sigma > 0:
        beta = (
            th.randn(batch_size, dtype=dtype, device=device, generator=generator)
            * boost_sigma
        ).clamp(-0.99, 0.99)
        direction = th.randn(
            batch_size, 3, dtype=dtype, device=device, generator=generator
        )
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        transform = _boost_matrix(beta, direction) @ transform

    return transform


def _embed_rotation(angles: Tensor) -> Tensor:
    """4x4 Lorentz matrices whose spatial block is Rz @ Ry @ Rx of `angles`."""
    cos_x, cos_y, cos_z = th.cos(angles).unbind(dim=-1)
    sin_x, sin_y, sin_z = th.sin(angles).unbind(dim=-1)
    zero = th.zeros_like(cos_x)
    one = th.ones_like(cos_x)

    def stack_rows(*rows: tuple[Tensor, Tensor, Tensor]) -> Tensor:
        return th.stack([th.stack(row, dim=-1) for row in rows], dim=-2)

    rot_x = stack_rows((one, zero, zero), (zero, cos_x, -sin_x), (zero, sin_x, cos_x))
    rot_y = stack_rows((cos_y, zero, sin_y), (zero, one, zero), (-sin_y, zero, cos_y))
    rot_z = stack_rows((cos_z, -sin_z, zero), (sin_z, cos_z, zero), (zero, zero, one))
    spatial = rot_z @ rot_y @ rot_x

    transform = th.zeros(
        angles.shape[0], 4, 4, dtype=angles.dtype, device=angles.device
    )
    transform[:, 0, 0] = 1.0
    transform[:, 1:, 1:] = spatial
    return transform


def _boost_matrix(beta: Tensor, direction: Tensor) -> Tensor:
    """4x4 boost matrices of speed `beta` along unit vector `direction`."""
    gamma = 1.0 / (1.0 - beta.square()).clamp(min=1e-12).sqrt()
    beta_vector = beta.unsqueeze(-1) * direction

    transform = th.zeros(beta.shape[0], 4, 4, dtype=beta.dtype, device=beta.device)
    transform[:, 0, 0] = gamma
    transform[:, 0, 1:] = -gamma.unsqueeze(-1) * beta_vector
    transform[:, 1:, 0] = -gamma.unsqueeze(-1) * beta_vector
    outer = beta_vector.unsqueeze(-1) * beta_vector.unsqueeze(-2)
    beta_square = beta.square().clamp(min=1e-12).view(-1, 1, 1)
    spatial_identity = th.eye(3, dtype=beta.dtype, device=beta.device)
    transform[:, 1:, 1:] = (
        spatial_identity + (gamma - 1.0).view(-1, 1, 1) * outer / beta_square
    )
    return transform
