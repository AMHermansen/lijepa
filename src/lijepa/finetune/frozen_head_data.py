"""Finite single-pass data sources for the frozen-head fit."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import replace
from typing import Generic, override

from lightning import LightningDataModule

from lijepa.data.cwola_dataset import CwolaBatch, CwolaJetClassDataModule
from lijepa.data.data_module import JetClassDataModule
from lijepa.data.part_feature_dataset import ParTBatch
from lijepa.data.toptag_dataset import TopTagDataModule
from lijepa.finetune.frozen_head import BatchT

JETCLASS_SIZE_ATTRIBUTE = "train_limit_samples"
CWOLA_SIZE_ATTRIBUTE = "train_num_signal"
TOPTAG_SIZE_ATTRIBUTE = "train_limit_samples"


class JetPassSource(ABC, Generic[BatchT]):
    """Finite loaders for the training sizes of one task and the validation set.

    Every loader yields each of its jets exactly once, so the cached features hold one copy
    of the selected jets.
    """

    @abstractmethod
    def train_loader(self, size: int) -> Iterable[BatchT]:
        """One finite pass over the training set of a data size.

        Args:
            size: Value of the task's size knob (jets, or signal jets for CWoLa).

        Returns:
            Batches covering the training set once.
        """

    @abstractmethod
    def validation_loader(self) -> Iterable[BatchT]:
        """One finite pass over the validation set.

        Returns:
            Batches covering the validation set once.
        """


class JetClassPassSource(JetPassSource[ParTBatch]):
    """Pass source over a `JetClassDataModule`: the size knob is the stratified train sample count.

    Args:
        datamodule: Data module; its dataset config is switched to finite iteration.
    """

    def __init__(self, datamodule: JetClassDataModule) -> None:
        self._datamodule = datamodule
        datamodule.data_config = replace(datamodule.data_config, infinite=False)

    @override
    def train_loader(self, size: int) -> Iterable[ParTBatch]:
        """One finite pass over `size` stratified training jets."""
        self._datamodule.train_limit_samples = size
        return self._datamodule.train_dataloader()

    @override
    def validation_loader(self) -> Iterable[ParTBatch]:
        """One finite pass over the validation set."""
        return self._datamodule.val_dataloader()


class CwolaPassSource(JetPassSource[CwolaBatch]):
    """Pass source over a `CwolaJetClassDataModule`: the size knob is the training signal count.

    Args:
        datamodule: Data module; `train_num_background` stays fixed across sizes.
    """

    def __init__(self, datamodule: CwolaJetClassDataModule) -> None:
        self._datamodule = datamodule

    @override
    def train_loader(self, size: int) -> Iterable[CwolaBatch]:
        """One finite pass over `size` signal jets plus the fixed background jets."""
        self._datamodule.train_num_signal = size
        return self._datamodule.finite_train_batches()

    @override
    def validation_loader(self) -> Iterable[CwolaBatch]:
        """One finite pass over the validation signal and background jets.

        The loader stops at the shortest of its three sources, so it yields fewer jets than the
        configured signal plus background total; it is the set every finetune run validates on.

        Returns:
            The data module's validation loader.
        """
        return self._datamodule.val_dataloader()


class TopTagPassSource(JetPassSource[ParTBatch]):
    """Pass source over a `TopTagDataModule`: the size knob is the number of leading training rows.

    Args:
        datamodule: Data module whose loaders read each row of a split once.
    """

    def __init__(self, datamodule: TopTagDataModule) -> None:
        self._datamodule = datamodule

    @override
    def train_loader(self, size: int) -> Iterable[ParTBatch]:
        """One pass over the first `size` training rows."""
        self._datamodule.train_limit_samples = size
        return self._datamodule.train_dataloader()

    @override
    def validation_loader(self) -> Iterable[ParTBatch]:
        """One pass over the validation split."""
        return self._datamodule.val_dataloader()


def pass_source_for(datamodule: LightningDataModule, size_flag: str) -> JetPassSource:
    """Builds the pass source of a data module after checking that `size_flag` is its size knob.

    Args:
        datamodule: Data module built from the resolved config.
        size_flag: Dotted config key the finetune workflow sweeps, for example
            `data.init_args.train_limit_samples` or `data.train_num_signal`.

    Returns:
        The pass source for the data module's task.

    Raises:
        ValueError: If `size_flag` does not name the size knob of the data module.
        TypeError: If the data module type has no pass source.
    """
    attribute = size_flag.rsplit(".", 1)[-1]
    if isinstance(datamodule, JetClassDataModule):
        _require_size_attribute(attribute, JETCLASS_SIZE_ATTRIBUTE, datamodule)
        return JetClassPassSource(datamodule)
    if isinstance(datamodule, CwolaJetClassDataModule):
        _require_size_attribute(attribute, CWOLA_SIZE_ATTRIBUTE, datamodule)
        return CwolaPassSource(datamodule)
    if isinstance(datamodule, TopTagDataModule):
        _require_size_attribute(attribute, TOPTAG_SIZE_ATTRIBUTE, datamodule)
        return TopTagPassSource(datamodule)
    raise TypeError(f"No frozen-head pass source for {type(datamodule).__name__}")


def _require_size_attribute(attribute: str, expected: str, datamodule: LightningDataModule) -> None:
    """Raises unless the size flag names the data module's size knob."""
    if attribute != expected:
        raise ValueError(f"{type(datamodule).__name__} is sized by {expected!r}, got size flag attribute {attribute!r}")
