"""Batch preprocessing shared by the SSL pretraining modules."""

from __future__ import annotations

from dataclasses import dataclass

import torch as th
from torch import Tensor

from lijepa.ssl.augmentations import JetAxis
from lijepa.data.part_feature_dataset import FeatureNames, ParTBatch, require_track_ids


_FEATURE_NAMES = FeatureNames()


@dataclass(frozen=True)
class ScalarBatch:
    """Filtered, dtype-cast tensors pulled out of a `ParTBatch`."""

    tracks: Tensor
    """Scalar track features, bf16. Shape (B, N, num_scalar_features)."""
    track_ids: Tensor
    """Discrete track particle IDs. Shape (B, N)."""
    mask: Tensor
    """Valid-track indicator. Shape (B, N)."""
    labels: Tensor
    """Per-jet class labels. Shape (B,)."""
    feature_names: list[str]
    """Column names of `tracks`."""


def preprocess_scalar_batch(batch: ParTBatch) -> ScalarBatch:
    """Cast float tensors to bfloat16, drop jets with no valid tracks.

    Args:
        batch: A `ParTBatch` from `JetClassDataModule` with
            `scalar_feature_mode: all`.

    Returns:
        The filtered `tracks` / `track_ids` / `mask` / `labels` tensors and the
        `tracks` column names.
    """
    tracks = batch["tracks"].nan_to_num(0.0).to(th.bfloat16)
    track_ids = require_track_ids(batch)
    mask = batch["mask"]
    labels = batch["labels"]

    valid = mask.sum(dim=1) >= 1
    return ScalarBatch(
        tracks=tracks[valid],
        track_ids=track_ids[valid],
        mask=mask[valid],
        labels=labels[valid],
        feature_names=list(batch["csts_names"]),
    )


@dataclass(frozen=True)
class LorentzBatch:
    """Filtered, dtype-cast tensors pulled out of a `ParTBatch`, with lab-frame kinematics."""

    tracks: Tensor
    """Scalar track features, bf16. Shape (B, N, num_scalar_features)."""
    track_ids: Tensor
    """Discrete track particle IDs. Shape (B, N)."""
    lab_4mom_scaled: Tensor
    """Track 4-momenta, scaled by `momentum_scale`, bf16. Shape (B, N, 4)."""
    lab_4mom_f32: Tensor
    """Track 4-momenta, scaled by `momentum_scale`, float32 (preserved before
    the bf16 downcast - `M^2 = E^2 - |p|^2` collapses to zero in bf16 at
    typical constituent momenta). Shape (B, N, 4)."""
    mask: Tensor
    """Valid-track indicator. Shape (B, N)."""
    labels: Tensor
    """Per-jet class labels. Shape (B,)."""
    jet_axis: JetAxis
    """Per-jet lab-frame kinematics, physical units."""


def _read_jet_axis(batch: ParTBatch) -> JetAxis:
    """Read the lab-frame jet kinematics out of a batch's jet feature columns."""

    def column(name: str) -> Tensor:
        index = batch["jets_names"].index(name)
        return batch["jets"][:, index].float().nan_to_num(0.0)

    return JetAxis(
        pt=column(_FEATURE_NAMES.jet_pt_name),
        energy=column(_FEATURE_NAMES.jet_energy_name),
        eta=column(_FEATURE_NAMES.jet_eta_name),
        phi=column(_FEATURE_NAMES.jet_phi_name),
    )


def preprocess_lorentz_batch(batch: ParTBatch, momentum_scale: float) -> LorentzBatch:
    """Cast float tensors to bfloat16, drop jets with no valid tracks.

    The 4-momenta come from `lab_4mom`: lab-frame 4-vectors, as a
    Lorentz-equivariant encoder requires (see
    `lijepa.data.part_feature_dataset.compute_lab_four_momentum`).

    Args:
        batch: A `ParTBatch` from `JetClassDataModule`. Mutated in place:
            every float tensor is cast to bf16 (after `lab_4mom` and the jet
            axis are read out in float32).
        momentum_scale: Divisor applied to `lab_4mom` before casting, both
            in the float32 and bf16 copies.

    Returns:
        The filtered tensors and jet axis.
    """
    lab_4mom_f32 = batch["lab_4mom"].float().nan_to_num(0.0) / momentum_scale
    jet_axis = _read_jet_axis(batch)
    for key, value in batch.items():
        if isinstance(value, Tensor) and value.dtype in {
            th.float16,
            th.float32,
            th.float64,
        }:
            batch[key] = value.nan_to_num(0.0).to(th.bfloat16)
    lab_4mom_scaled = batch["lab_4mom"] / momentum_scale

    valid = batch["mask"].sum(dim=1) >= 1
    return LorentzBatch(
        tracks=batch["tracks"][valid],
        track_ids=require_track_ids(batch)[valid],
        lab_4mom_scaled=lab_4mom_scaled[valid],
        lab_4mom_f32=lab_4mom_f32[valid],
        mask=batch["mask"][valid],
        labels=batch["labels"][valid],
        jet_axis=jet_axis.select(valid),
    )
