"""Reclustering of jet constituents into exclusive subjets via FastJet."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, TypeAlias

import awkward as ak
import fastjet
import numpy as np
import torch as th
from torch import Tensor

ClusteringAlgorithm: TypeAlias = Literal["kt", "antikt", "cambridge"]

_ALGORITHM_LOOKUP: dict[str, int] = {
    "kt": fastjet.kt_algorithm,
    "antikt": fastjet.antikt_algorithm,
    "cambridge": fastjet.cambridge_algorithm,
}

# Matches RINO's reclustering radius.
DEFAULT_RECLUSTER_RADIUS = 0.8


def compute_subjet_labels(
    four_momentum: Tensor,
    mask: Tensor,
    subjet_counts: Sequence[int],
    algorithm: ClusteringAlgorithm = "kt",
    jet_radius: float = DEFAULT_RECLUSTER_RADIUS,
) -> Tensor:
    """Assign every constituent the index of the subjet it belongs to, per target count.

    Args:
        four_momentum: Lab-frame Cartesian 4-momenta with columns
            (energy, px, py, pz). Shape (batch_size, num_tracks, 4). FastJet derives
            rapidity as `0.5 * log((E + pz) / (E - pz))`, so these must be
            4-vectors for the clustering geometry to be the intended one.
        mask: Valid-constituent indicator, left-aligned. Shape (batch_size, num_tracks).
        subjet_counts: Target numbers of exclusive subjets, one view scale each.
        algorithm: Generalized-kT variant used for the reclustering.
        jet_radius: Radius passed to the jet definition.

    Returns:
        Int16 tensor of shape (batch_size, num_tracks, len(subjet_counts)). Entry
        [jet, constituent, k] is the constituent's subjet index for
        `subjet_counts[k]`. It is -1 at padding positions and at constituents the
        clustering merged into the beam rather than a subjet, which are dropped
        from the view. Jets with no more constituents than the target are left
        unclustered, each constituent forming its own subjet.
    """
    if algorithm not in _ALGORITHM_LOOKUP:
        raise ValueError(
            f"Unknown clustering algorithm {algorithm!r}; "
            f"expected one of {sorted(_ALGORITHM_LOOKUP)}."
        )

    batch_size, num_tracks, _ = four_momentum.shape
    num_valid = mask.sum(dim=1)

    labels = th.full((batch_size, num_tracks, len(subjet_counts)), -1, dtype=th.int16)
    identity = th.arange(num_tracks, dtype=th.int16).unsqueeze(0)
    labels[mask] = identity.expand(batch_size, num_tracks)[mask].unsqueeze(-1)

    constituents = _build_constituent_array(four_momentum, mask)
    jet_definition = fastjet.JetDefinition(_ALGORITHM_LOOKUP[algorithm], jet_radius)

    cluster_sequence = None
    previous_selection = None
    row_indices = None
    for count_index in sorted(
        range(len(subjet_counts)), key=lambda index: subjet_counts[index]
    ):
        target_count = subjet_counts[count_index]
        needs_clustering = num_valid > target_count
        if not bool(needs_clustering.any()):
            continue
        if previous_selection is None or not bool(
            th.equal(needs_clustering, previous_selection)
        ):
            row_indices = th.nonzero(needs_clustering, as_tuple=False).squeeze(-1)
            cluster_sequence = fastjet.ClusterSequence(
                constituents[needs_clustering.numpy()], jet_definition
            )
            previous_selection = needs_clustering
        assert cluster_sequence is not None and row_indices is not None
        labels[row_indices, :, count_index] = -1
        subjet_index = cluster_sequence.exclusive_jets_constituent_index(  # pyright: ignore[reportAttributeAccessIssue]
            target_count
        )
        _scatter_subjet_indices(labels, subjet_index, row_indices, count_index)

    return labels


def _build_constituent_array(four_momentum: Tensor, mask: Tensor) -> ak.Array:
    """Convert padded Cartesian 4-momenta into a jagged FastJet input array."""
    counts = mask.sum(dim=1).numpy()
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])

    # four_momentum columns are (energy, px, py, pz); FastJet wants (px, py, pz, E).
    fields = [
        ak.contents.NumpyArray(
            four_momentum[..., column][mask].to(th.float64).numpy()  # pyright: ignore[reportArgumentType]
        )
        for column in (1, 2, 3, 0)
    ]

    # Assembling the layout directly skips ak.zip's per-field broadcast and
    # validation, which dominate runtime at batch sizes of ~1000 jets.
    record = ak.contents.RecordArray(fields, ["px", "py", "pz", "E"])
    return ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(offsets), record))


def _scatter_subjet_indices(
    labels: Tensor, subjet_index: ak.Array, row_indices: Tensor, count_index: int
) -> None:
    """Write one target count's subjet assignments into `labels` in place."""
    constituents_per_subjet = ak.to_numpy(ak.flatten(ak.num(subjet_index, axis=2)))
    subjets_per_jet = ak.to_numpy(ak.num(subjet_index, axis=1))

    flat_constituent = ak.to_numpy(ak.ravel(subjet_index)).astype(np.int64)
    flat_subjet = _local_index_repeated(subjets_per_jet, constituents_per_subjet)
    flat_jet = np.repeat(
        np.arange(len(subjets_per_jet)),
        np.add.reduceat(constituents_per_subjet, _segment_starts(subjets_per_jet)),
    )

    labels[
        row_indices[th.from_numpy(flat_jet)],
        th.from_numpy(flat_constituent),
        count_index,
    ] = th.from_numpy(flat_subjet).to(th.int16)


def _segment_starts(segment_lengths: np.ndarray) -> np.ndarray:
    """Start offset of each segment in a concatenation of variable-length segments."""
    starts = np.zeros(len(segment_lengths), dtype=np.int64)
    np.cumsum(segment_lengths[:-1], out=starts[1:])
    return starts


def _local_index_repeated(
    subjets_per_jet: np.ndarray, constituents_per_subjet: np.ndarray
) -> np.ndarray:
    """Subjet index within its own jet, repeated once per constituent."""
    starts = _segment_starts(subjets_per_jet)
    subjet_local_index = np.arange(len(constituents_per_subjet)) - np.repeat(
        starts, subjets_per_jet
    )
    return np.repeat(subjet_local_index, constituents_per_subjet)
