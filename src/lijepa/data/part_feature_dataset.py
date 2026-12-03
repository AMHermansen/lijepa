from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NotRequired, TypeAlias, TypedDict

import torch as th
from torch.utils.data import IterableDataset, get_worker_info

from ml_utils.torch_utils import unpack_tensor
from ml_utils.utils import default, exists

from .dataset_engine import (
    JetBatch,
    JetDatasetConfig,
    SequenceBucketJetIterableDatasetEngine,
)
from .subjet_clustering import (
    DEFAULT_RECLUSTER_RADIUS,
    ClusteringAlgorithm,
    compute_subjet_labels,
)


# Minimum constituent mass in GeV. Required to avoid numerical issues.
DEFAULT_MASS_REGULATOR = 5e-3


@dataclass
class FeatureNames:
    jet_energy_name: str = "jet_energy"
    jet_pt_name: str = "jet_pt"
    jet_eta_name: str = "jet_eta"
    jet_phi_name: str = "jet_phi"

    csts_energy_name: str = "energy"
    csts_pt_name: str = "pt"
    csts_delta_phi_name: str = "d_phi"
    csts_delta_eta_name: str = "d_eta"
    csts_d0_val_name: str = "d0_val"
    csts_d0_err_name: str = "d0_err"
    csts_z0_val_name: str = "z0_val"
    csts_z0_err_name: str = "z0_err"


def compute_delta_phi(phi1: th.Tensor, phi2: th.Tensor) -> th.Tensor:
    """Signed azimuthal difference `phi1 - phi2`, wrapped to (-pi, pi]."""
    return (phi1 - phi2 + th.pi) % (2 * th.pi) - th.pi


ScalarFeatureMode: TypeAlias = Literal[
    "all",
    "drop_kinematics",
    "impact_params_only",
    "kinematics_only",
    "angular_only",
]

_SCALAR_FEATURE_ORDER: tuple[str, ...] = (
    "delta_eta",
    "delta_phi",
    "log_track_pt",
    "log_track_pt_over_jet_pt",
    "log_track_energy",
    "log_track_energy_over_jet_energy",
    "delta_r",
    "tanh_d0_val",
    "tanh_z0_val",
    "d0_err",
    "z0_err",
)
_ANGULAR_FEATURES = frozenset({"delta_eta", "delta_phi", "delta_r"})
_IMPACT_PARAMETER_FEATURES = frozenset(
    {"tanh_d0_val", "tanh_z0_val", "d0_err", "z0_err"}
)
_SCALAR_FEATURE_MODE_KEEP: dict[ScalarFeatureMode, frozenset[str] | None] = {
    "all": None,
    "drop_kinematics": _ANGULAR_FEATURES | _IMPACT_PARAMETER_FEATURES,
    "impact_params_only": _IMPACT_PARAMETER_FEATURES,
    "kinematics_only": frozenset(
        {
            "delta_eta",
            "delta_phi",
            "log_track_pt",
            "log_track_pt_over_jet_pt",
            "log_track_energy",
            "log_track_energy_over_jet_energy",
            "delta_r",
        }
    ),
    "angular_only": _ANGULAR_FEATURES,
}


def compute_single_features(
    delta_eta: th.Tensor,
    delta_phi: th.Tensor,
    track_pt: th.Tensor,
    track_energy: th.Tensor,
    jet_pt: th.Tensor,
    jet_energy: th.Tensor,
    d0_val: th.Tensor | None = None,
    d0_err: th.Tensor | None = None,
    z0_val: th.Tensor | None = None,
    z0_err: th.Tensor | None = None,
    eps: float = 1e-3,
    scalar_feature_mode: ScalarFeatureMode = "all",
) -> tuple[th.Tensor, list[str]]:
    """Compute per-track scalar features, as defined in the ParT paper.

    Args:
        delta_eta: Pseudorapidity displacement relative to jet axis.
        delta_phi: Azimuthal displacement relative to jet axis, in (-pi, pi].
        track_pt: Constituent transverse momentum.
        track_energy: Constituent energy.
        jet_pt: Jet transverse momentum, broadcast to constituent shape.
        jet_energy: Jet energy, broadcast to constituent shape.
        d0_val: Transverse impact parameter. None for a dataset without
            impact-parameter measurements.
        d0_err: Transverse impact parameter uncertainty. None as for `d0_val`.
        z0_val: Longitudinal impact parameter. None as for `d0_val`.
        z0_err: Longitudinal impact parameter uncertainty. None as for `d0_val`.
        eps: Small constant for numerical stability in log transforms.
        scalar_feature_mode: Controls which features are returned.
            - "all": all 11 ParT features (default).
            - "drop_kinematics": removes momentum/energy magnitudes (log_track_pt,
              log_track_pt_over_jet_pt, log_track_energy, log_track_energy_over_jet_energy),
              keeping angular positions and impact parameters (7 features).
            - "impact_params_only": only the four impact-parameter features that are
              true Lorentz scalars (tanh_d0_val, tanh_z0_val, d0_err, z0_err).
            - "kinematics_only": the seven features computed from the
              constituent 4-momentum alone (no impact parameters).
            - "angular_only": delta_eta, delta_phi and delta_r (the
              `drop_kinematics` set without impact parameters).

    Returns:
        Tuple of (feature tensor, feature name list). Tensor shape is
        (batch, num_tracks, num_features) where num_features depends on mode.

    Raises:
        ValueError: If the mode keeps an impact-parameter feature whose input
            tensor is None.
    """
    columns = {
        "delta_eta": delta_eta,
        "delta_phi": delta_phi,
        "log_track_pt": th.log(track_pt + eps),
        "log_track_pt_over_jet_pt": th.log((track_pt / jet_pt.clamp(min=eps)) + eps),
        "log_track_energy": th.log(track_energy + eps),
        "log_track_energy_over_jet_energy": th.log(
            (track_energy / jet_energy.clamp(min=eps)) + eps
        ),
        "delta_r": (delta_eta**2 + delta_phi**2) ** 0.5,
    }
    impact_parameters = {
        "tanh_d0_val": None if d0_val is None else th.tanh(d0_val),
        "tanh_z0_val": None if z0_val is None else th.tanh(z0_val),
        "d0_err": d0_err,
        "z0_err": z0_err,
    }

    keep = _SCALAR_FEATURE_MODE_KEEP[scalar_feature_mode]
    for name, column in impact_parameters.items():
        if column is not None:
            columns[name] = column
        elif keep is None or name in keep:
            raise ValueError(
                f"scalar_feature_mode={scalar_feature_mode!r} needs the impact-parameter feature "
                f"{name!r}, but its input tensor is None"
            )

    output_names = [
        name
        for name in _SCALAR_FEATURE_ORDER
        if name in columns and (keep is None or name in keep)
    ]
    return th.stack([columns[name] for name in output_names], dim=-1), output_names


def jet_eta_sign(jet_eta: th.Tensor) -> th.Tensor:
    """Sign relating stored delta_eta to lab-frame pseudorapidity.

    The stored convention is `delta_eta = sign * (eta - jet_eta)`, so the lab-frame
    pseudorapidity is recovered as `jet_eta + delta_eta * sign`. `th.sign` maps 0
    to 0, which would drop delta_eta's contribution entirely for a jet at eta == 0,
    so that case is mapped to +1 here.

    Args:
        jet_eta: Jet pseudorapidity in the lab frame. Any shape.

    Returns:
        Tensor of +1.0 / -1.0 with the same shape as `jet_eta`.
    """
    return th.where(jet_eta >= 0, 1.0, -1.0)


def regulate_mass(
    momentum: th.Tensor, mass_regulator: float = DEFAULT_MASS_REGULATOR
) -> th.Tensor:
    """Raise the energy of any constituent lighter than `mass_regulator`.

    Args:
        momentum: Cartesian 4-momenta (energy, px, py, pz). Shape (..., 4).
        mass_regulator: Minimum invariant mass in GeV. Non-positive disables the
            regulator and returns `momentum` unchanged.

    Returns:
        4-momenta of the same shape whose invariant mass is at least
        `mass_regulator`; entries already heavier than that are untouched.
    """
    if mass_regulator <= 0:
        return momentum
    spatial = momentum[..., 1:]
    floor = (spatial.square().sum(dim=-1) + mass_regulator**2).sqrt()
    energy = th.maximum(momentum[..., 0], floor)
    return th.cat([energy.unsqueeze(-1), spatial], dim=-1)


def compute_lab_four_momentum(
    delta_eta: th.Tensor,
    delta_phi: th.Tensor,
    pt: th.Tensor,
    energy: th.Tensor,
    jet_eta: th.Tensor,
    jet_phi: th.Tensor,
    mass_regulator: float = DEFAULT_MASS_REGULATOR,
) -> th.Tensor:
    """Compute each constituent's lab-frame Cartesian 4-momentum.

    The jet axis is added back to the jet-relative angles. Lorentz-equivariant
    encoders must be given these lab-frame momenta: Cartesian components built
    from jet-relative angles and the lab-frame energy are not a 4-vector in any
    frame.

    Args:
        delta_eta: Pseudorapidity displacement relative to the jet axis.
            Shape (batch_size, num_tracks).
        delta_phi: Azimuthal displacement relative to the jet axis, in (-pi, pi].
            Shape (batch_size, num_tracks).
        pt: Constituent transverse momentum. Shape (batch_size, num_tracks).
        energy: Constituent lab-frame energy. Shape (batch_size, num_tracks).
        jet_eta: Jet pseudorapidity, broadcast to constituent shape.
        jet_phi: Jet azimuth, broadcast to constituent shape.
        mass_regulator: Minimum invariant mass in GeV, see `regulate_mass`.

    Returns:
        Tensor of shape (batch_size, num_tracks, 4) with columns
        [energy, px, py, pz] in the lab frame.
    """
    # Built in float64, for numerical stability.
    dtype = energy.dtype
    eta = (jet_eta + delta_eta * jet_eta_sign(jet_eta)).double()
    phi = (jet_phi + delta_phi).double()
    pt_64 = pt.double()
    momentum = th.stack(
        [
            energy.double(),
            pt_64 * th.cos(phi),
            pt_64 * th.sin(phi),
            pt_64 * th.sinh(eta),
        ],
        dim=-1,
    )
    return regulate_mass(momentum, mass_regulator).to(dtype)


class ParTBatch(TypedDict):
    """Batch of data used for training the ParT model.

    Attributes:
        jets: Tensor of shape (batch_size, jet_feature_dim) containing the jet features.
        tracks: Tensor of shape (batch_size, num_tracks, track_feature_dim) containing the track features.
        lab_4mom: Tensor of shape (batch_size, num_tracks, 4) containing each
            constituent's lab-frame Cartesian 4-momentum (energy, px, py, pz).
            This is the input for Lorentz-equivariant encoders.
        track_ids: Tensor of shape (batch_size, num_tracks) containing the track IDs.
            Absent for datasets without particle identification.
        mask: Tensor of shape (batch_size, num_tracks) containing the mask for valid tracks (1 for valid, 0 for padding).
        labels: Tensor of shape (batch_size,) containing the labels for each jet.
        jets_names: List of strings containing the names of the jet features.
        csts_names: List of strings containing the names of the track features.
        csts_id_names: List of strings containing the names of the track ID features.
            Absent for datasets without particle identification.
        labels_names: List of strings containing the names of the label features.
        subjet_labels: Tensor of shape (batch_size, num_tracks, len(subjet_counts))
            giving each constituent's subjet index per target count, -1 at padding.
            Absent unless subjet reclustering is enabled.
        subjet_counts: Target subjet counts matching `subjet_labels`' last dimension.
            Absent unless subjet reclustering is enabled.
    """

    jets: th.Tensor
    tracks: th.Tensor
    lab_4mom: th.Tensor
    track_ids: NotRequired[th.Tensor]
    mask: th.Tensor
    labels: th.Tensor
    jets_names: list[str]
    csts_names: list[str]
    csts_id_names: NotRequired[list[str]]
    labels_names: list[str]
    subjet_labels: NotRequired[th.Tensor]
    subjet_counts: NotRequired[list[int]]


def require_track_ids(batch: ParTBatch) -> th.Tensor:
    """The batch's particle-ID tensor.

    Args:
        batch: A batch from a dataset that provides particle identification.

    Returns:
        The `track_ids` tensor. Shape (batch_size, num_tracks).

    Raises:
        KeyError: If the batch has no `track_ids` (dataset without particle identification).
    """
    if "track_ids" not in batch:
        raise KeyError(
            "This batch has no track_ids; the dataset provides no particle identification."
        )
    return batch["track_ids"]


def require_track_id_names(batch: ParTBatch) -> list[str]:
    """The batch's particle-ID class names.

    Args:
        batch: A batch from a dataset that provides particle identification.

    Returns:
        The `csts_id_names` list.

    Raises:
        KeyError: If the batch has no `csts_id_names`.
    """
    if "csts_id_names" not in batch:
        raise KeyError(
            "This batch has no csts_id_names; the dataset provides no particle identification."
        )
    return batch["csts_id_names"]


def _expand_jet_to_constituents(
    jet_features: th.Tensor, num_tracks: th.Tensor
) -> th.Tensor:
    return th.repeat_interleave(
        jet_features,
        repeats=num_tracks,
        dim=0,
    )


def compute_part_batch(
    batch: JetBatch,
    feature_names: FeatureNames | None = None,
    max_track_length: int | None = None,
    scalar_feature_mode: ScalarFeatureMode = "all",
    subjet_counts: list[int] | None = None,
    recluster_algorithm: ClusteringAlgorithm = "kt",
    jet_radius: float = DEFAULT_RECLUSTER_RADIUS,
) -> ParTBatch:
    """Computes the features required for the ParT model from a packed JetBatch.

    `ParTFeatureIterableDataset` calls this once per streamed mini-batch.

    Args:
        batch: A packed JetBatch (raw jet/track features, cu_seqlens, labels).
        feature_names: Column-name lookup for the raw jets/csts arrays. None
            uses `FeatureNames()`'s defaults.
        max_track_length: If given, truncates the unpacked track dimension to
            this length.
        scalar_feature_mode: Which per-track scalar features to compute,
            forwarded to `compute_single_features`.
        subjet_counts: Target exclusive-subjet counts to precompute assignments
            for. None or empty skips reclustering entirely.
        recluster_algorithm: Generalized-kT variant used when reclustering.
        jet_radius: Radius passed to the jet definition when reclustering.

    Returns:
        A ParTBatch containing the computed features for the ParT model.
    """
    feature_names = default(feature_names, FeatureNames())

    jet_energy_idx = batch["jets_names"].index(feature_names.jet_energy_name)
    jet_pt_idx = batch["jets_names"].index(feature_names.jet_pt_name)
    jet_eta_idx = batch["jets_names"].index(feature_names.jet_eta_name)
    jet_phi_idx = batch["jets_names"].index(feature_names.jet_phi_name)

    csts_energy_idx = batch["csts_names"].index(feature_names.csts_energy_name)
    csts_pt_idx = batch["csts_names"].index(feature_names.csts_pt_name)
    csts_delta_phi_idx = batch["csts_names"].index(feature_names.csts_delta_phi_name)
    csts_delta_eta_idx = batch["csts_names"].index(feature_names.csts_delta_eta_name)

    csts_d0_val_idx = batch["csts_names"].index(feature_names.csts_d0_val_name)
    csts_d0_err_idx = batch["csts_names"].index(feature_names.csts_d0_err_name)
    csts_z0_val_idx = batch["csts_names"].index(feature_names.csts_z0_val_name)
    csts_z0_err_idx = batch["csts_names"].index(feature_names.csts_z0_err_name)

    cu_seqlens = batch["cu_seqlens"]
    sequence_lengths = cu_seqlens.diff()

    jet_energy = _expand_jet_to_constituents(
        batch["jets"][:, jet_energy_idx], num_tracks=sequence_lengths
    )
    jet_pt = _expand_jet_to_constituents(
        batch["jets"][:, jet_pt_idx], num_tracks=sequence_lengths
    )

    jet_eta = _expand_jet_to_constituents(
        batch["jets"][:, jet_eta_idx], num_tracks=sequence_lengths
    )
    jet_phi = _expand_jet_to_constituents(
        batch["jets"][:, jet_phi_idx], num_tracks=sequence_lengths
    )

    mask, jet_energy = unpack_tensor(cu_seqlens, jet_energy)
    jet_pt = unpack_tensor(cu_seqlens, jet_pt)[1]
    jet_eta = unpack_tensor(cu_seqlens, jet_eta)[1]
    jet_phi = unpack_tensor(cu_seqlens, jet_phi)[1]

    csts_energy = unpack_tensor(cu_seqlens, batch["tracks"][:, csts_energy_idx])[1]
    csts_pt = unpack_tensor(cu_seqlens, batch["tracks"][:, csts_pt_idx])[1]
    csts_delta_phi = unpack_tensor(cu_seqlens, batch["tracks"][:, csts_delta_phi_idx])[
        1
    ]
    csts_delta_eta = unpack_tensor(cu_seqlens, batch["tracks"][:, csts_delta_eta_idx])[
        1
    ]
    csts_d0_val = unpack_tensor(cu_seqlens, batch["tracks"][:, csts_d0_val_idx])[1]
    csts_d0_err = unpack_tensor(cu_seqlens, batch["tracks"][:, csts_d0_err_idx])[1]
    csts_z0_val = unpack_tensor(cu_seqlens, batch["tracks"][:, csts_z0_val_idx])[1]
    csts_z0_err = unpack_tensor(cu_seqlens, batch["tracks"][:, csts_z0_err_idx])[1]

    single_features, single_features_names = compute_single_features(
        delta_eta=csts_delta_eta,
        delta_phi=csts_delta_phi,
        track_pt=csts_pt,
        track_energy=csts_energy,
        jet_pt=jet_pt,
        jet_energy=jet_energy,
        d0_val=csts_d0_val,
        d0_err=csts_d0_err,
        z0_val=csts_z0_val,
        z0_err=csts_z0_err,
        scalar_feature_mode=scalar_feature_mode,
    )
    lab_4mom = compute_lab_four_momentum(
        delta_eta=csts_delta_eta,
        delta_phi=csts_delta_phi,
        pt=csts_pt,
        energy=csts_energy,
        jet_eta=jet_eta,
        jet_phi=jet_phi,
    )
    # The regulator floors the energy of the all-zero padding rows too; restore the
    # convention that padded positions are exactly zero.
    lab_4mom = lab_4mom * mask.unsqueeze(-1)

    batch_out = ParTBatch(
        jets=batch["jets"],
        tracks=single_features,
        lab_4mom=lab_4mom,
        track_ids=unpack_tensor(cu_seqlens, batch["track_ids"])[1],
        mask=mask,
        labels=batch["labels"],
        jets_names=batch["jets_names"],
        csts_names=single_features_names,
        csts_id_names=batch["csts_id_names"],
        labels_names=batch["labels_names"],
    )
    if exists(max_track_length):
        batch_out["tracks"] = batch_out["tracks"][:, :max_track_length]
        batch_out["lab_4mom"] = batch_out["lab_4mom"][:, :max_track_length]
        batch_out["track_ids"] = require_track_ids(batch_out)[:, :max_track_length]
        batch_out["mask"] = batch_out["mask"][:, :max_track_length]

    # Must follow the max_track_length truncation so subjet indices refer to the
    # same constituent positions the model receives.
    if subjet_counts:
        batch_out["subjet_labels"] = compute_subjet_labels(
            four_momentum=batch_out["lab_4mom"],
            mask=batch_out["mask"],
            subjet_counts=subjet_counts,
            algorithm=recluster_algorithm,
            jet_radius=jet_radius,
        )
        batch_out["subjet_counts"] = list(subjet_counts)
    return batch_out


class ParTFeatureIterableDataset(IterableDataset):
    def __init__(
        self,
        folder_paths: list[Path],
        config: JetDatasetConfig | None = None,
        feature_names: FeatureNames | None = None,
        max_track_length: int | None = None,
        scalar_feature_mode: ScalarFeatureMode = "all",
        subjet_counts: list[int] | None = None,
        recluster_algorithm: ClusteringAlgorithm = "kt",
        jet_radius: float = DEFAULT_RECLUSTER_RADIUS,
    ):
        self._data_engine = SequenceBucketJetIterableDatasetEngine(folder_paths, config)
        self._feature_names = default(feature_names, FeatureNames())
        self._max_track_length = max_track_length
        self._scalar_feature_mode: ScalarFeatureMode = scalar_feature_mode
        self._subjet_counts = subjet_counts
        self._recluster_algorithm: ClusteringAlgorithm = recluster_algorithm
        self._jet_radius = jet_radius

    def __iter__(self) -> Generator[ParTBatch, None, None]:
        """Iterate over the dataset and yield batches of data for training the ParT model.

        Yields:
            A ParTBatch containing the features for a batch of data.
        """
        worker_info = get_worker_info()
        if worker_info is None:
            # Single-process data loading
            for batch in self._data_engine:
                yield self._compute_part_feature(batch)
        else:
            # Multi-process data loading
            num_workers = worker_info.num_workers
            worker_id = worker_info.id
            for batch_index, batch in enumerate(self._data_engine):
                if batch_index % num_workers == worker_id:
                    yield self._compute_part_feature(batch)

    def __len__(self):
        return len(self._data_engine)

    def _compute_part_feature(self, batch: JetBatch) -> ParTBatch:
        """Compute the features required for the ParT model from a given batch of data.

        Args:
            batch: A batch of data containing jet features, track features, and labels.

        Returns:
            A ParTBatch containing the computed features for the ParT model.
        """
        return compute_part_batch(
            batch,
            feature_names=self._feature_names,
            max_track_length=self._max_track_length,
            scalar_feature_mode=self._scalar_feature_mode,
            subjet_counts=self._subjet_counts,
            recluster_algorithm=self._recluster_algorithm,
            jet_radius=self._jet_radius,
        )
