"""Jet axis and conversions between lab-frame 4-momenta and jet-relative features."""

from __future__ import annotations

from dataclasses import dataclass

import torch as th
from torch import Tensor

from lijepa.data.part_feature_dataset import (
    compute_delta_phi,
    jet_eta_sign,
    regulate_mass,
)


@dataclass
class JetAxis:
    """Per-jet lab-frame kinematics defining the jet-relative coordinate origin.

    Parameters:
        pt: Jet transverse momentum, physical units. Shape (B,).
        energy: Jet energy, physical units. Shape (B,).
        eta: Jet pseudorapidity in the lab frame. Shape (B,).
        phi: Jet azimuth in the lab frame. Shape (B,).
    """

    pt: Tensor
    energy: Tensor
    eta: Tensor
    phi: Tensor

    def select(self, keep: Tensor) -> JetAxis:
        """Keeps only the jets picked out by a boolean mask."""
        return JetAxis(self.pt[keep], self.energy[keep], self.eta[keep], self.phi[keep])

    def repeat_for_views(self, num_views: int, batch_size: int) -> JetAxis:
        """Expands each per-jet value across the (V*B) pseudo-batch."""

        def expand(values: Tensor) -> Tensor:
            return values.unsqueeze(0).expand(num_views, batch_size).reshape(-1)

        return JetAxis(
            expand(self.pt), expand(self.energy), expand(self.eta), expand(self.phi)
        )

    def to_four_momentum(self) -> Tensor:
        """Lab-frame Cartesian 4-momentum (energy, px, py, pz). Shape (B, 4)."""
        return th.stack(
            [
                self.energy,
                self.pt * th.cos(self.phi),
                self.pt * th.sin(self.phi),
                self.pt * th.sinh(self.eta),
            ],
            dim=-1,
        )


def recompute_kinematics_from_momentum(
    mom_f32_vb: Tensor, jet_axis: JetAxis, momentum_scale: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Recover physical (energy, pt, delta_eta, delta_phi) from scaled lab 4-momenta.

    Args:
        mom_f32_vb: Track lab-frame 4-momenta, scaled by `1 / momentum_scale`.
            Shape (VB, N, 4).
        jet_axis: Per-row lab-frame jet kinematics the angles are measured against.
        momentum_scale: Divisor applied to physical 4-momenta before storage.

    Returns:
        Tuple of (energy, pt, delta_eta, delta_phi), each shape (VB, N), physical units.
        The angles are relative to `jet_axis`, in the stored sign convention.
    """
    momentum = mom_f32_vb * momentum_scale
    energy, px, py, pz = momentum.unbind(dim=-1)
    pt = th.hypot(px, py)
    eta = th.asinh(pz / pt.clamp(min=1e-6))
    sign = jet_eta_sign(jet_axis.eta).unsqueeze(-1)
    delta_eta = (eta - jet_axis.eta.unsqueeze(-1)) * sign
    delta_phi = compute_delta_phi(th.atan2(py, px), jet_axis.phi.unsqueeze(-1))
    return energy, pt, delta_eta, delta_phi


def transverse_momentum_from_direction(
    momentum_magnitude: Tensor, delta_eta: Tensor, jet_axis: JetAxis
) -> Tensor:
    """Transverse momentum of a fixed-magnitude momentum pointing along `delta_eta`.

    Args:
        momentum_magnitude: `|p|` before the direction moved, physical units.
            Shape (VB, N).
        delta_eta: Pseudorapidity displacement after smearing. Shape (VB, N).
        jet_axis: Per-row lab-frame jet kinematics the displacement is measured from.

    Returns:
        Transverse momentum consistent with `|p|` and the new direction. Shape (VB, N).
    """
    sign = jet_eta_sign(jet_axis.eta).unsqueeze(-1)
    eta = jet_axis.eta.unsqueeze(-1) + delta_eta * sign
    return momentum_magnitude / th.cosh(eta).clamp(min=1.0)


def rebuild_lab_momentum(
    energy: Tensor,
    pt: Tensor,
    delta_eta: Tensor,
    delta_phi: Tensor,
    jet_axis: JetAxis,
    momentum_scale: float,
) -> tuple[Tensor, Tensor]:
    """Inverse of `recompute_kinematics_from_momentum`, returning scaled lab 4-momenta.

    Also returns the mass-regulated energy: `regulate_mass` can raise it above
    the input `energy`, and the scalar columns must be patched from this value.
    """
    sign = jet_eta_sign(jet_axis.eta).unsqueeze(-1)
    eta = jet_axis.eta.unsqueeze(-1) + delta_eta * sign
    phi = jet_axis.phi.unsqueeze(-1) + delta_phi
    momentum = regulate_mass(
        th.stack(
            [energy, pt * th.cos(phi), pt * th.sin(phi), pt * th.sinh(eta)], dim=-1
        )
    )
    return momentum / momentum_scale, momentum[..., 0]


def patch_track_kinematic_columns(
    tracks_vb: Tensor,
    csts_names: list[str],
    delta_eta: Tensor,
    delta_phi: Tensor,
    pt: Tensor,
    energy: Tensor,
    jet_pt_vb: Tensor,
    jet_energy_vb: Tensor,
) -> Tensor:
    """Overwrite tracks_vb's momentum-derived scalar columns from recomputed kinematics.

    Args:
        tracks_vb: Track scalar features to patch. Shape (VB, N, num_scalar_features).
        csts_names: Column names of `tracks_vb`'s last dimension.
        delta_eta: Recomputed pseudorapidity displacement. Shape (VB, N).
        delta_phi: Recomputed azimuthal displacement. Shape (VB, N).
        pt: Recomputed transverse momentum, physical units. Shape (VB, N).
        energy: Recomputed energy, physical units. Shape (VB, N).
        jet_pt_vb: Per-row jet transverse momentum, physical units. Shape (VB,).
        jet_energy_vb: Per-row jet energy, physical units. Shape (VB,).

    Returns:
        A clone of `tracks_vb` with any of `delta_eta`, `delta_phi`, `delta_r`,
        `log_track_pt`, `log_track_pt_over_jet_pt`, `log_track_energy`,
        `log_track_energy_over_jet_energy` overwritten wherever `csts_names` has them;
        columns absent from `csts_names` are left untouched.
    """
    tracks_vb = tracks_vb.clone()
    eps = 1e-3
    if "delta_eta" in csts_names:
        tracks_vb[..., csts_names.index("delta_eta")] = delta_eta.to(tracks_vb.dtype)
    if "delta_phi" in csts_names:
        tracks_vb[..., csts_names.index("delta_phi")] = delta_phi.to(tracks_vb.dtype)
    if "delta_r" in csts_names:
        delta_r = (delta_eta**2 + delta_phi**2).sqrt()
        tracks_vb[..., csts_names.index("delta_r")] = delta_r.to(tracks_vb.dtype)
    if "log_track_pt" in csts_names:
        tracks_vb[..., csts_names.index("log_track_pt")] = th.log(pt + eps).to(
            tracks_vb.dtype
        )
    if "log_track_pt_over_jet_pt" in csts_names:
        log_track_pt_over_jet_pt = th.log(
            pt / jet_pt_vb.unsqueeze(-1).clamp(min=eps) + eps
        )
        tracks_vb[..., csts_names.index("log_track_pt_over_jet_pt")] = (
            log_track_pt_over_jet_pt.to(tracks_vb.dtype)
        )
    if "log_track_energy" in csts_names:
        tracks_vb[..., csts_names.index("log_track_energy")] = th.log(energy + eps).to(
            tracks_vb.dtype
        )
    if "log_track_energy_over_jet_energy" in csts_names:
        log_track_energy_over_jet_energy = th.log(
            energy / jet_energy_vb.unsqueeze(-1).clamp(min=eps) + eps
        )
        tracks_vb[..., csts_names.index("log_track_energy_over_jet_energy")] = (
            log_track_energy_over_jet_energy.to(tracks_vb.dtype)
        )
    return tracks_vb
