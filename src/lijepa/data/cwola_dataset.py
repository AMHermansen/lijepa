"""CWoLa (Classification Without Labels) dataset and datamodule."""

import copy
from collections.abc import Generator, Iterable
from dataclasses import dataclass
from pathlib import Path

import torch as th
from lightning import LightningDataModule
from ml_utils.utils import default, exists
from torch.utils.data import DataLoader, IterableDataset
from typing_extensions import override

from .part_feature_dataset import (
    FeatureNames,
    JetDatasetConfig,
    ParTBatch,
    ParTFeatureIterableDataset,
    ScalarFeatureMode,
    require_track_id_names,
)

# Evaluation-split defaults, independent of the (swept) training sizes: a
# fixed background count large enough for a stable 1%-FPR operating point,
# and a signal count that tracks the train sweep but is capped so the
# largest points do not dominate validation wall-clock.
_DEFAULT_EVAL_NUM_BACKGROUND = 100_000
_MAX_EVAL_NUM_SIGNAL = 10_000


class CwolaBatch(ParTBatch):
    """Batch of data for CWoLa (Classification Without Labels) training.

    Extends ``ParTBatch`` with the impure CWoLa pseudo-label used for
    training.

    Attributes:
        cwola_labels: Tensor of shape (batch_size,), float - the impure
            CWoLa training target. ``1`` for every jet from the
            signal-process dataset, and for every background-process jet in
            "region A" (the background folder's first half, by row
            position); ``0`` for every background-process jet in "region B"
            (the remaining half). The training task is thereby to separate
            a mixture of signal and background from a background-only
            sample, without per-jet truth labels.
    """

    cwola_labels: th.Tensor


def _proportion_batch_size(total_batch_size: int, quotas: list[int]) -> list[int]:
    """Splits `total_batch_size` across sources proportionally to `quotas`.

    Args:
        total_batch_size: Combined batch size to split.
        quotas: Each source's total row count. A source with quota 0 is
            excluded and gets 0.

    Returns:
        Per-source batch sizes, aligned with `quotas`, summing to
        `total_batch_size`.

    Raises:
        ValueError: If `total_batch_size` is smaller than the number of
            nonzero-quota sources (can't give each at least one slot).
    """
    active = [index for index, quota in enumerate(quotas) if quota > 0]
    if len(active) > total_batch_size:
        raise ValueError(
            f"batch_size={total_batch_size} is too small to include at "
            f"least one jet from each of {len(active)} nonzero-quota sources."
        )
    sizes = [0] * len(quotas)
    for index in active:
        sizes[index] = 1
    remaining = total_batch_size - len(active)
    total_quota = sum(quotas[index] for index in active)
    if remaining == 0 or total_quota == 0:
        return sizes

    exact_shares = {index: remaining * quotas[index] / total_quota for index in active}
    extra = {index: int(share) for index, share in exact_shares.items()}
    for index in active:
        sizes[index] += extra[index]
    leftover = remaining - sum(extra.values())
    largest_remainder_first = sorted(
        active, key=lambda index: exact_shares[index] - extra[index], reverse=True
    )
    for index in largest_remainder_first[:leftover]:
        sizes[index] += 1
    return sizes


def _tag_batch(batch: ParTBatch, cwola_label: float, true_label: int) -> CwolaBatch:
    """Overrides one streamed source batch's labels with the CWoLa true/pseudo label pair."""
    num_jets = batch["labels"].shape[0]
    return CwolaBatch(
        {
            **batch,
            "labels": th.full((num_jets,), true_label, dtype=th.long),
            "cwola_labels": th.full((num_jets,), cwola_label, dtype=th.float32),
        }
    )


def _pad_to_common_track_length(batches: list[CwolaBatch]) -> list[CwolaBatch]:
    """Zero-pads every batch's track dimension up to the widest among them.

    `max_track_length` only truncates - each source buckets jets by track
    count and pads to that bucket's own longest sequence, which can differ
    below the cap between independently-streamed sources at any given step.
    Required before concatenating along the batch dimension.
    """
    target_length = max(batch["tracks"].shape[1] for batch in batches)
    padded: list[CwolaBatch] = []
    for batch in batches:
        current_length = batch["tracks"].shape[1]
        if current_length == target_length:
            padded.append(batch)
            continue
        pad_amount = target_length - current_length
        widened = copy.copy(batch)
        assert "track_ids" in widened, "CWoLa batches must carry track_ids."
        for field in ("tracks", "lab_4mom", "track_ids", "mask"):
            tensor = widened[field]
            pad_shape = (tensor.shape[0], pad_amount, *tensor.shape[2:])
            padding = th.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
            widened[field] = th.cat([tensor, padding], dim=1)
        padded.append(widened)
    return padded


def _concatenate_cwola_batches(batches: list[CwolaBatch]) -> CwolaBatch:
    """Concatenates common-track-length CwolaBatch dicts along the batch dimension.

    Every field a `ParTFeatureIterableDataset` source yields is already
    dense and batch-first (`(batch_size, ...)`, not packed), so every
    tensor field concatenates directly with no cu_seqlens bookkeeping - once
    `_pad_to_common_track_length` has equalized their track dimension.
    """
    out = copy.copy(batches[0])
    for key, value in batches[0].items():
        if isinstance(value, th.Tensor):
            out[key] = th.cat([batch[key] for batch in batches], dim=0)
    return out


class CwolaIterableDataset(IterableDataset):
    """Streams CWoLa batches from three fixed signal/background-region sources.

    Wraps three independent `ParTFeatureIterableDataset` sources over one
    process folder - the signal subfolder in full, and the background
    subfolder split into two disjoint, contiguous row ranges ("region A",
    the first half; "region B", the remaining half) - and combines one
    sub-batch from each into a single `CwolaBatch` per yield, proportioned
    to each source's row count via `_proportion_batch_size`. With
    `finite_epoch=False` every source streams forever and the combined
    dataset's `__len__` (total rows / `batch_size`) bounds a consumer's
    epoch; with `finite_epoch=True` each source is read once and iteration
    stops when the first source is exhausted (a bounded validation/test
    pass).
    """

    def __init__(
        self,
        folder: Path,
        signal_process: str,
        background_process: str,
        num_signal: int,
        num_background: int,
        batch_size: int,
        max_track_length: int,
        feature_names: FeatureNames | None = None,
        scalar_feature_mode: ScalarFeatureMode = "all",
        shuffle: bool = True,
        finite_epoch: bool = False,
    ) -> None:
        super().__init__()
        self._finite_epoch = finite_epoch
        self._num_signal = num_signal
        self._num_background = num_background
        self._batch_size = batch_size
        region_a_quota = num_background // 2
        region_b_quota = num_background - region_a_quota
        signal_batch_size, region_a_batch_size, region_b_batch_size = (
            _proportion_batch_size(
                batch_size, [num_signal, region_a_quota, region_b_quota]
            )
        )

        def _source(
            process: str, quota: int, row_offset: int, source_batch_size: int
        ) -> ParTFeatureIterableDataset:
            return ParTFeatureIterableDataset(
                folder_paths=[folder / process],
                config=JetDatasetConfig(
                    batch_size=source_batch_size,
                    limit_samples=quota,
                    row_offset=row_offset,
                    shuffle=shuffle,
                    infinite=not finite_epoch,
                ),
                feature_names=feature_names,
                max_track_length=max_track_length,
                scalar_feature_mode=scalar_feature_mode,
            )

        self._signal = _source(signal_process, num_signal, 0, signal_batch_size)
        self._region_a = _source(
            background_process, region_a_quota, 0, region_a_batch_size
        )
        self._region_b = _source(
            background_process, region_b_quota, region_a_quota, region_b_batch_size
        )

    def __len__(self) -> int:
        return (self._num_signal + self._num_background) // self._batch_size

    def __iter__(self) -> Generator[CwolaBatch, None, None]:
        for signal_batch, region_a_batch, region_b_batch in zip(
            self._signal, self._region_a, self._region_b
        ):
            tagged = [
                _tag_batch(signal_batch, cwola_label=1.0, true_label=1),
                _tag_batch(region_a_batch, cwola_label=1.0, true_label=0),
                _tag_batch(region_b_batch, cwola_label=0.0, true_label=0),
            ]
            yield _concatenate_cwola_batches(_pad_to_common_track_length(tagged))

    def iter_each_source_once(self) -> Generator[CwolaBatch, None, None]:
        """Yields every jet of every source exactly once, one source after the other.

        `__iter__` stops when the first source runs out, which drops the tail of the others; this
        reads each source to its end. Requires `finite_epoch=True`.

        Returns:
            Generator of single-source `CwolaBatch` objects: signal, region A, then region B.

        Raises:
            ValueError: If the dataset streams forever.
        """
        if not self._finite_epoch:
            raise ValueError("iter_each_source_once needs finite_epoch=True")
        for source, cwola_label, true_label in (
            (self._signal, 1.0, 1),
            (self._region_a, 1.0, 0),
            (self._region_b, 0.0, 0),
        ):
            for batch in source:
                yield _tag_batch(batch, cwola_label=cwola_label, true_label=true_label)


@dataclass
class CwolaDataPaths:
    """Data paths for the CWoLa dataset.

    Parameters:
        train_folder: Path to the parent directory containing the training
            data, with one subfolder per JetClass process.
        val_folder: Path to the parent directory containing the validation
            data.
        test_folder: Path to the parent directory containing the test data.
        predict_folder: Path to the parent directory containing the
            prediction data, if any.
    """

    train_folder: Path
    val_folder: Path
    test_folder: Path
    predict_folder: Path | None = None


class CwolaJetClassDataModule(LightningDataModule):
    """LightningDataModule producing CWoLa (signal-vs-background region) batches.

    Streams each split from its process folders via `CwolaIterableDataset`
    rather than loading it into memory - CWoLa's fixed pseudo-label regions
    are resolved from file/row position, not an in-memory index, so the full
    signal/background subset is never held at once.
    """

    def __init__(
        self,
        data_paths: CwolaDataPaths,
        train_num_signal: int,
        train_num_background: int,
        max_track_length: int,
        signal_process: str = "TTBar",
        background_process: str = "ZJetsToNuNu",
        val_num_signal: int | None = None,
        val_num_background: int | None = None,
        test_num_signal: int | None = None,
        test_num_background: int | None = None,
        batch_size: int = 100,
        num_workers: int = 0,
        scalar_feature_mode: ScalarFeatureMode = "all",
    ):
        """Constructs the CwolaJetClassDataModule.

        Args:
            data_paths: Folders holding the train/val/test/predict splits.
            train_num_signal: Number of signal-process jets to load for
                training.
            train_num_background: Number of background-process jets to load
                for training.
            max_track_length: Upper bound on every jet's track dimension.
                Required, matching the pretrained encoder's expected input.
                The signal and two background-region sources still stream
                independently and can differ below this cap batch to batch;
                `CwolaIterableDataset` pads them to a common width before
                concatenating.
            signal_process: Name of the JetClass class subfolder used as the
                signal process.
            background_process: Name of the JetClass class subfolder used as
                the background process.
            val_num_signal: Number of signal-process jets for validation.
                None defaults to `train_num_signal` capped at 10,000.
            val_num_background: Number of background-process jets for
                validation. None defaults to 100,000, independent of the
                training background count.
            test_num_signal: Same as `val_num_signal` for the test split.
            test_num_background: Same as `val_num_background` for the test
                split.
            batch_size: DataLoader batch size for every split.
            num_workers: Number of DataLoader worker processes.
            scalar_feature_mode: Which scalar per-track features to expose.
        """
        super().__init__()
        self.data_paths = data_paths
        self.train_num_signal = train_num_signal
        self.train_num_background = train_num_background
        self.signal_process = signal_process
        self.background_process = background_process
        self.val_num_signal = default(
            val_num_signal, min(train_num_signal, _MAX_EVAL_NUM_SIGNAL)
        )
        self.val_num_background = default(
            val_num_background, _DEFAULT_EVAL_NUM_BACKGROUND
        )
        self.test_num_signal = default(
            test_num_signal, min(train_num_signal, _MAX_EVAL_NUM_SIGNAL)
        )
        self.test_num_background = default(
            test_num_background, _DEFAULT_EVAL_NUM_BACKGROUND
        )
        self.batch_size = batch_size
        self.num_workers = num_workers
        self._max_track_length = max_track_length
        self._scalar_feature_mode: ScalarFeatureMode = scalar_feature_mode

        # A cheap one-batch probe (a single signal jet) for introspection -
        # not a full split load, which the streaming sources make
        # unnecessary.
        probe_source = ParTFeatureIterableDataset(
            folder_paths=[self.data_paths.val_folder / self.signal_process],
            config=JetDatasetConfig(batch_size=1, limit_samples=1, infinite=False),
            max_track_length=self._max_track_length,
            scalar_feature_mode=self._scalar_feature_mode,
        )
        self._batch = _tag_batch(
            next(iter(probe_source)), cwola_label=1.0, true_label=1
        )

    def _create_dataset(
        self,
        folder: Path,
        num_signal: int,
        num_background: int,
        shuffle: bool,
        finite_epoch: bool,
    ) -> CwolaIterableDataset:
        return CwolaIterableDataset(
            folder=folder,
            signal_process=self.signal_process,
            background_process=self.background_process,
            num_signal=num_signal,
            num_background=num_background,
            batch_size=self.batch_size,
            max_track_length=self._max_track_length,
            scalar_feature_mode=self._scalar_feature_mode,
            shuffle=shuffle,
            finite_epoch=finite_epoch,
        )

    def _dataloader(self, dataset: CwolaIterableDataset) -> DataLoader:
        return DataLoader(dataset, batch_size=None, num_workers=self.num_workers)

    @override
    def train_dataloader(self) -> DataLoader:
        dataset = self._create_dataset(
            self.data_paths.train_folder,
            self.train_num_signal,
            self.train_num_background,
            shuffle=True,
            finite_epoch=False,
        )
        return self._dataloader(dataset)

    def finite_train_batches(self) -> Iterable[CwolaBatch]:
        """Every training jet exactly once: all signal jets, then both background regions.

        Returns:
            Batches of the same signal and background regions as `train_dataloader`,
            read one source at a time so no source is cut short by another.
        """
        dataset = self._create_dataset(
            self.data_paths.train_folder,
            self.train_num_signal,
            self.train_num_background,
            shuffle=True,
            finite_epoch=True,
        )
        return dataset.iter_each_source_once()

    @override
    def val_dataloader(self) -> DataLoader:
        dataset = self._create_dataset(
            self.data_paths.val_folder,
            self.val_num_signal,
            self.val_num_background,
            shuffle=False,
            finite_epoch=True,
        )
        return self._dataloader(dataset)

    @override
    def test_dataloader(self) -> DataLoader:
        dataset = self._create_dataset(
            self.data_paths.test_folder,
            self.test_num_signal,
            self.test_num_background,
            shuffle=False,
            finite_epoch=True,
        )
        return self._dataloader(dataset)

    @override
    def predict_dataloader(self) -> DataLoader:
        assert exists(self.data_paths.predict_folder), (
            "predict_dataloader() requires data_paths.predict_folder to be set."
        )
        dataset = self._create_dataset(
            self.data_paths.predict_folder,
            self.test_num_signal,
            self.test_num_background,
            shuffle=False,
            finite_epoch=True,
        )
        return self._dataloader(dataset)

    @property
    def batch(self) -> CwolaBatch:
        """Returns a batch of data from the validation dataset for inspection."""
        assert exists(self._batch), "Batch is not available."
        return self._batch

    @property
    def single_dimension(self) -> int:
        """Returns the per-track scalar feature dimension for inspection."""
        return len(self.batch["csts_names"])

    @property
    def num_discrete_features(self) -> int:
        """Returns the number of discrete per-track ID features for inspection.

        CWoLa reads the same JetClass constituent schema, restricted to two
        process folders.
        """
        return len(require_track_id_names(self.batch))

    @property
    def num_classes(self) -> int:
        """Number of classes: 2 (signal vs. background), hardcoded.

        The batch's `labels_names` field carries the 10-class JetClass process
        names and does not correspond to `CwolaBatch`'s 2-class `labels`; it is
        unused for this task.
        """
        return 2
