from collections.abc import Generator
from dataclasses import dataclass
from logging import getLogger

import torch as th
from ml_utils.utils import default, exists
from torch.utils.data import IterableDataset, get_worker_info
import h5py
import numpy as np
import random
from pathlib import Path
from typing import cast, TypedDict


class JetBatch(TypedDict):
    """Batch of jet data.

    Attributes:
        jets: Tensor of shape (batch_size, num_jet_features)
        tracks: Tensor of shape (total_tracks_in_batch, num_track_features)
        track_ids: Tensor of shape (total_tracks_in_batch,) - IDs for each track
        cu_seqlens: Tensor of shape (batch_size+1,) - cumulative track counts for each jet
        labels: Tensor of shape (batch_size,) - labels for each jet
        jets_names: List of jet feature names
        csts_names: List of track feature names
        csts_id_names: List of track ID names
        labels_names: List of label names
    """

    jets: th.Tensor
    tracks: th.Tensor
    track_ids: th.Tensor
    cu_seqlens: th.Tensor
    labels: th.Tensor
    jets_names: list[str]
    csts_names: list[str]
    csts_id_names: list[str]
    labels_names: list[str]


@dataclass
class JetDatasetConfig:
    """Configuration settings for the SequenceBucketJetIterableDatasetEngine.

    Parameters:
        batch_size (int): The number of jets to include in a single batch.
            Defaults to 100.
        shuffle (bool): Whether to shuffle the data. Applies to both file
            reading order and the intra-bucket jet shuffling. Defaults to True.
        infinite (bool): If True, the dataset iterator will loop over the
            data indefinitely. If False, it will stop after one complete
            pass through all files. Defaults to True.
        limit_files (int | None): An optional limit on the maximum number
            of files to load per folder. Useful for debugging or quick testing.
            Defaults to None (loads all available files).
        limit_samples (int | None): An optional cap on the total number of
            jets to load, summed across all class folders. Divided evenly
            per class folder (stratified): e.g. limit_samples=10000 with
            10 class folders keeps 1000 jets from each. Must be evenly
            divisible by the number of folders. Composes with limit_files
            (limit_files is applied first, restricting which files
            limit_samples resolves against). The selected subset is fixed
            across epochs - the same underlying rows are used every pass
            regardless of shuffle. Defaults to None (no limit).
        row_offset (int): Skips this many rows from the front of each class
            folder's sorted file list before limit_files/limit_samples apply
            - e.g. row_offset=1000, limit_samples=500 reads rows [1000, 1500)
            of each folder. Applied identically to every folder. Lets two
            engines over the same folder read disjoint, contiguous row
            ranges (e.g. CWoLa's two fixed background regions) without
            either loading the rows it isn't assigned. Defaults to 0 (read
            from the start, matching every other caller's behavior).
        bin_size (int): The size of the track-length buckets used to group
            jets. Grouping jets with similar numbers of tracks before batching
            optimizes padding and processing efficiency. Defaults to 16.
    """

    batch_size: int = 100
    shuffle: bool = True
    infinite: bool = True
    limit_files: int | None = None
    limit_samples: int | None = None
    row_offset: int = 0
    bin_size: int = 16


class SequenceBucketJetIterableDatasetEngine(IterableDataset):
    """Streams `.h5` jet files as `JetBatch` packed sequences, bucketed by track count to limit padding."""

    def __init__(
        self,
        folder_paths: list[Path],
        config: JetDatasetConfig | None = None,
    ):
        super().__init__()
        self._logger = getLogger(self.__class__.__name__)
        self._config = default(config, JetDatasetConfig())
        self.folder_paths = [Path(path) for path in folder_paths]
        self.batch_size = self._config.batch_size
        self.shuffle = self._config.shuffle
        self.infinite = self._config.infinite
        self.bin_size = self._config.bin_size

        # Collect file lists
        self.files_per_folder = [
            sorted(folder.glob("*.h5")) for folder in self.folder_paths
        ]
        if exists(self._config.limit_files):
            self.files_per_folder = [
                files[: self._config.limit_files] for files in self.files_per_folder
            ]

        self._row_starts: list[int | None] | None = None
        self._row_caps: list[int | None] | None = None
        if exists(self._config.limit_samples):
            (
                self.num_files,
                first_file_indices,
                self._row_starts,
                self._row_caps,
            ) = self._resolve_sample_range(
                self._config.row_offset, self._config.limit_samples
            )
            self.files_per_folder = [
                files[first : first + self.num_files]
                for files, first in zip(self.files_per_folder, first_file_indices)
            ]
        elif self._config.row_offset:
            raise ValueError(
                "row_offset requires limit_samples to also be set - it "
                "defines how many rows past the offset to read."
            )
        else:
            self.num_files = min(len(files) for files in self.files_per_folder)
        self._logger.info(f"Using {self.num_files} files of each decay type")

        # Column-name lists, populated from the first file read.
        self._csts_names: list[str] = []
        self._csts_id_names: list[str] = []
        self._jets_names: list[str] = []
        self._labels_names: list[str] = []

    @staticmethod
    def _peek_num_samples(file_path: Path) -> int:
        """Returns the number of jets in a file from ``cumulative_lengths``'s shape (metadata only, no array read)."""
        with h5py.File(file_path, "r") as h5_file:
            return cast(h5py.Dataset, h5_file["cumulative_lengths"]).shape[0] - 1

    def _resolve_folder_range(
        self, files: list[Path], row_offset: int, quota: int
    ) -> tuple[int, int, int | None, int | None]:
        """Finds which files (and boundary-row bounds) cover a folder's rows
        [row_offset, row_offset + quota).

        Walks `files` in order, peeking each file's jet count, skipping
        whole files that fall entirely before `row_offset`, then continuing
        until `quota` more rows are covered.

        Args:
            files: Ordered file list for one class folder.
            row_offset: Number of rows to skip from the front of `files`
                before counting toward `quota`.
            quota: Number of jets to keep, starting at `row_offset`.

        Returns:
            A tuple of (index of the first file needed, number of files
            needed, start row within the first file - None if it starts
            exactly on a file boundary, stop row within the last file -
            None if `quota` lands exactly on a file boundary).

        Raises:
            ValueError: If `files` contains fewer than `row_offset + quota`
                rows in total.
        """
        cumulative = 0
        first_file_index: int | None = None
        row_start: int | None = None
        for file_index, file_path in enumerate(files):
            file_start_row = cumulative
            num_jets_in_file = self._peek_num_samples(file_path)
            cumulative += num_jets_in_file
            if first_file_index is None:
                if cumulative <= row_offset:
                    continue
                first_file_index = file_index
                local_start = row_offset - file_start_row
                row_start = None if local_start == 0 else local_start
            if cumulative >= row_offset + quota:
                remaining_in_file = num_jets_in_file - (
                    cumulative - (row_offset + quota)
                )
                row_stop = (
                    None if remaining_in_file == num_jets_in_file else remaining_in_file
                )
                return (
                    first_file_index,
                    file_index - first_file_index + 1,
                    row_start,
                    row_stop,
                )
        folder = files[0].parent if files else "<empty>"
        raise ValueError(
            f"requested rows [{row_offset}, {row_offset + quota}) from "
            f"folder '{folder}', but only {cumulative} rows are available "
            f"across {len(files)} files."
        )

    def _resolve_sample_range(
        self, row_offset: int, limit_samples: int
    ) -> tuple[int, list[int], list[int | None], list[int | None]]:
        """Resolves a per-folder row range into a shared file count and per-folder bounds.

        Divides `limit_samples` evenly across the class folders, then finds
        each folder's [row_offset, row_offset + quota) range via
        `_resolve_folder_range`. The engine reads files in lockstep, so
        every folder must need the same number of files to cover its range.

        Args:
            row_offset: Number of rows to skip from the front of every
                folder's file list before counting toward its quota.
            limit_samples: Total number of jets to keep, summed across classes.

        Returns:
            A tuple of (number of files every folder needs, per-folder
            index of the first file needed, per-folder start row within
            that first file - None if it starts exactly on a file boundary,
            per-folder stop row within the last file needed - None if used
            in full).

        Raises:
            ValueError: If `limit_samples` isn't evenly divisible by the
                number of class folders, if any folder lacks enough rows,
                or if folders disagree on the number of files needed.
        """
        num_folders = len(self.folder_paths)
        if limit_samples % num_folders != 0:
            raise ValueError(
                f"limit_samples={limit_samples} must be evenly divisible by "
                f"the number of class folders ({num_folders}); remainder is "
                f"{limit_samples % num_folders}."
            )
        quota_per_folder = limit_samples // num_folders

        resolved = [
            self._resolve_folder_range(files, row_offset, quota_per_folder)
            for files in self.files_per_folder
        ]
        num_files_needed = {num_files for _, num_files, _, _ in resolved}
        if len(num_files_needed) != 1:
            per_folder = {
                str(p): num_files
                for p, (_, num_files, _, _) in zip(self.folder_paths, resolved)
            }
            raise ValueError(
                "limit_samples requires every class folder to need the same "
                f"number of files to cover {quota_per_folder} rows/class "
                f"from row_offset={row_offset} (the engine reads file "
                f"groups in lockstep), but folders disagreed: {per_folder}."
            )
        first_file_indices = [first for first, _, _, _ in resolved]
        row_starts = [start for _, _, start, _ in resolved]
        row_caps = [stop for _, _, _, stop in resolved]
        return num_files_needed.pop(), first_file_indices, row_starts, row_caps

    def _read_file(
        self,
        file_path: Path,
        track_offset: int,
        row_start: int = 0,
        row_stop: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Reads one file's arrays, restricted to jets [row_start, row_stop).

        Args:
            file_path: Path to the .h5 file.
            track_offset: Running total-tracks offset added to this file's
                cumulative_lengths so they compose across a lockstep file
                group.
            row_start: First jet row to read (0-based, inclusive). Defaults
                to 0 (the start of the file).
            row_stop: One past the last jet row to read (exclusive). None
                reads through the end of the file.

        Returns:
            A tuple of (jets, tracks, track_ids, cu_seqlens, labels) for this
            file's [row_start, row_stop) slice. cu_seqlens is re-zeroed to
            the slice's own first jet, then offset by `track_offset`.
        """
        self._logger.info(f"Loading {file_path} rows [{row_start}:{row_stop}]")
        if not (
            self._jets_names
            or self._csts_names
            or self._csts_id_names
            or self._labels_names
        ):
            with h5py.File(file_path, "r") as h5_file:
                jets_names = cast(h5py.Dataset, h5_file["jets_names"])
                csts_names = cast(h5py.Dataset, h5_file["csts_names"])
                csts_id_names = cast(h5py.Dataset, h5_file["csts_id_names"])
                label_names = cast(h5py.Dataset, h5_file["label_names"])
                self._jets_names = [name.decode() for name in jets_names[:]]
                self._csts_names = [name.decode() for name in csts_names[:]]
                self._csts_id_names = [name.decode() for name in csts_id_names[:]]
                self._labels_names = [name.decode() for name in label_names[:]]

        with h5py.File(file_path, "r") as h5_file:
            cumulative_lengths = cast(h5py.Dataset, h5_file["cumulative_lengths"])
            cu_stop = None if row_stop is None else row_stop + 1
            cu_seqlens = cumulative_lengths[row_start:cu_stop]
            # Re-zero to this slice's own first jet, so a nonzero row_start
            # (a mid-file boundary, e.g. one of CWoLa's two background
            # regions) doesn't leak the file's absolute track offset in.
            local_base = int(cu_seqlens[0])
            cu_seqlens = cu_seqlens - local_base

            # The last cu_seqlens value is exactly the flat track-count
            # boundary implied by the slice - reuse it instead of issuing a
            # second read.
            track_start = local_base
            track_stop = local_base + int(cu_seqlens[-1])

            jets = cast(h5py.Dataset, h5_file["jets"])[row_start:row_stop]
            tracks = cast(h5py.Dataset, h5_file["csts"])[track_start:track_stop]
            track_ids = cast(h5py.Dataset, h5_file["csts_id"])[track_start:track_stop]
            labels = cast(h5py.Dataset, h5_file["labels"])[row_start:row_stop]

        cu_seqlens = cu_seqlens + track_offset
        return jets, tracks, track_ids, cu_seqlens, labels

    def _load_file_group(
        self,
        file_group: list[Path],
        row_starts: list[int | None] | None = None,
        row_stops: list[int | None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Loads and concatenates one same-index file per class folder.

        Args:
            file_group: One file path per class folder (same file index).
            row_starts: Optional per-folder start row (aligned positionally
                with `file_group`), applied only to the boundary file
                starting a row_offset-shifted range. None (or a None entry)
                starts that file at row 0.
            row_stops: Optional per-folder stop row (aligned positionally
                with `file_group`), applied only to the boundary file
                satisfying a `limit_samples` quota. None (or a None entry)
                reads that file through its end.
        """
        jets_all = []
        tracks_all = []
        track_ids_all = []
        labels_all = []
        cu_seqlens_all = []

        track_offset = 0

        for folder_idx, file_path in enumerate(file_group):
            row_start = row_starts[folder_idx] if row_starts is not None else None
            row_stop = row_stops[folder_idx] if row_stops is not None else None
            jets, tracks, track_ids, cu_seqlens, labels = self._read_file(
                file_path, track_offset, row_start or 0, row_stop
            )
            jets_all.append(jets)
            tracks_all.append(tracks)
            track_ids_all.append(track_ids)
            labels_all.append(labels)
            # Every file's cu_seqlens starts with its own leading boundary
            # (re-zeroed, then offset to track_offset); concatenating a
            # later file's leading entry would duplicate the previous
            # file's trailing one.
            cu_seqlens_all.append(cu_seqlens if folder_idx == 0 else cu_seqlens[1:])

            track_offset += tracks.shape[0]

        return (
            np.concatenate(jets_all),
            np.concatenate(tracks_all),
            np.concatenate(track_ids_all),
            np.concatenate(cu_seqlens_all),
            np.concatenate(labels_all),
        )

    def _yield_batches_from_loaded(
        self,
        jets: np.ndarray,
        tracks: np.ndarray,
        track_ids: np.ndarray,
        cu_seqlens: np.ndarray,
        labels: np.ndarray,
    ) -> Generator[JetBatch, None, None]:
        num_jets = jets.shape[0]
        cu_seqlens = cu_seqlens.astype(int)
        lengths = np.diff(cu_seqlens).astype(int)
        indices = np.arange(num_jets)

        bin_size = self.bin_size
        bin_indices = lengths // bin_size

        unique_bins = np.unique(bin_indices)
        all_batch_indices = []

        for bin_value in unique_bins:
            # Find all jets belonging to this specific length bucket
            in_bin_mask = bin_indices == bin_value
            in_bin_indices = indices[in_bin_mask]

            # Shuffle WITHIN the bucket to ensure intra-batch label diversity
            if self.shuffle:
                np.random.shuffle(in_bin_indices)

            # Chunk the binned jets into batches of size `self.batch_size`
            for start in range(0, len(in_bin_indices), self.batch_size):
                end = min(start + self.batch_size, len(in_bin_indices))

                # We yield even if the last batch is smaller than batch_size
                # to ensure we don't throw away any data.
                all_batch_indices.append(in_bin_indices[start:end])

        if self.shuffle:
            random.shuffle(all_batch_indices)

        for batch_indices in all_batch_indices:
            batch_jets = th.from_numpy(jets[batch_indices]).float()
            batch_labels = th.from_numpy(labels[batch_indices]).long()

            # Slicing the track-level arrays using the cumulative sequence lengths
            batch_tracks = th.cat(
                [
                    th.from_numpy(
                        tracks[cu_seqlens[jet_index] : cu_seqlens[jet_index + 1]]
                    ).float()
                    for jet_index in batch_indices
                ],
                dim=0,
            )

            batch_track_ids = th.cat(
                [
                    th.from_numpy(
                        track_ids[cu_seqlens[jet_index] : cu_seqlens[jet_index + 1]]
                    ).long()
                    for jet_index in batch_indices
                ],
                dim=0,
            )

            # Reconstruct the cu_seqlens array for the current batch
            batch_cu_seqlens = th.cat(
                [
                    th.zeros(1, dtype=th.long),
                    th.cumsum(th.from_numpy(lengths[batch_indices]), dim=0),
                ]
            )

            yield JetBatch(
                jets=batch_jets,
                tracks=batch_tracks,
                track_ids=batch_track_ids,
                cu_seqlens=batch_cu_seqlens,
                labels=batch_labels,
                jets_names=self._jets_names,
                csts_names=self._csts_names,
                csts_id_names=self._csts_id_names,
                labels_names=self._labels_names,
            )

    def __len__(self) -> int:
        if exists(self._config.limit_samples):
            return self._config.limit_samples // self.batch_size
        return self.num_files * 10 * 100_000 // self.batch_size

    def __iter__(self) -> Generator[JetBatch, None, None]:
        worker_info = get_worker_info()
        if worker_info is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers

        # Fold the DDP rank into the shard index alongside the DataLoader worker id
        if th.distributed.is_available() and th.distributed.is_initialized():
            rank = th.distributed.get_rank()
            world_size = th.distributed.get_world_size()
            worker_id = rank * num_workers + worker_id
            num_workers = num_workers * world_size

        file_indices = list(range(self.num_files))

        while True:
            if self.shuffle:
                random.shuffle(file_indices)

            # Split files across workers
            worker_file_indices = file_indices[worker_id::num_workers]

            for file_idx in worker_file_indices:
                file_group = [files[file_idx] for files in self.files_per_folder]
                is_first_file = file_idx == 0
                is_last_file = file_idx == self.num_files - 1
                row_starts = (
                    self._row_starts if is_first_file and self._row_starts else None
                )
                row_stops = self._row_caps if is_last_file and self._row_caps else None

                jets, tracks, track_ids, cu_seqlens, labels = self._load_file_group(
                    file_group, row_starts, row_stops
                )

                yield from self._yield_batches_from_loaded(
                    jets, tracks, track_ids, cu_seqlens, labels
                )

            if not self.infinite:
                break
