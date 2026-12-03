"""Fits every frozen linear head of one model: encode once per data size, fit one head per seed."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, cast

import torch as th
from lightning.fabric.utilities.apply_func import move_data_to_device
from lightning.pytorch.loggers import CSVLogger
from torch import Tensor

from lijepa.finetune.frozen_head import BatchT, FrozenHeadTask
from lijepa.finetune.frozen_head_data import JetPassSource
from lijepa.ssl.converged_probe import HeadFeatures, ProbeLoss, fit_linear_head

_SCORE_CHUNK_JETS = 65536
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class EncodedJets:
    """Pooled features of a pass over a dataset with the labels of both uses.

    Parameters:
        features: Float32 pooled embeddings on the CPU, shape (jets, embedding_dim).
        fit_targets: Targets the head is fitted to, shape (jets,).
        evaluation_labels: True labels the validation metrics score against, shape (jets,).
    """

    features: Tensor
    fit_targets: Tensor
    evaluation_labels: Tensor

    @property
    def num_jets(self) -> int:
        """Number of encoded jets."""
        return int(self.features.shape[0])


class FrozenHeadFitter(Generic[BatchT]):
    """Fits the linear task head of a frozen finetuner to convergence, for every size and seed.

    The finetuner's encoder and pooling are frozen, so each dataset is encoded once and every
    seed reuses its features. Validation metrics come from the finetuner's own metric objects.

    Args:
        task: Finetuner with the checkpoint loaded, in eval mode, on `device`.
        pass_source: Finite loaders of the training sizes and the validation set.
        device: Device the finetuner lives on.
        autocast_dtype: Dtype of the autocast the encoding runs under, None for full precision.
        sizes: Values of the task's size knob.
        seeds: Head initialisation seeds.
        l2: Squared-weight penalty coefficient.
        output_root: Directory receiving `size{N}/seed{s}` cells and `confirm.txt`.
    """

    def __init__(
        self,
        task: FrozenHeadTask[BatchT],
        pass_source: JetPassSource[BatchT],
        device: th.device,
        autocast_dtype: th.dtype | None,
        sizes: Sequence[int],
        seeds: Sequence[int],
        l2: float,
        output_root: Path,
    ) -> None:
        self._task = task
        self._pass_source = pass_source
        self._device = device
        self._autocast_dtype = autocast_dtype
        self._sizes = list(sizes)
        self._seeds = list(seeds)
        self._l2 = l2
        self._output_root = output_root
        self._loss = ProbeLoss(task.fit_loss_kind)

    def cell_directory(self, size: int, seed: int) -> Path:
        """Directory of one (size, seed) cell.

        Args:
            size: Value of the task's size knob.
            seed: Head initialisation seed.

        Returns:
            `<output_root>/size{size}/seed{seed}`.
        """
        return self._output_root / f"size{size}" / f"seed{seed}"

    def run(self) -> None:
        """Encodes the validation set and every training size, then fits, scores and writes every cell."""
        validation = self._encode(self._pass_source.validation_loader())
        for size in self._sizes:
            train = self._encode(self._pass_source.train_loader(size))
            for seed in self._seeds:
                self._fit_cell(size, seed, train, validation)

    def _encode(self, loader: Iterable[BatchT]) -> EncodedJets:
        """Pools every batch of a loader into CPU float32 features with both label sets."""
        features: list[Tensor] = []
        targets: list[Tensor] = []
        labels: list[Tensor] = []
        autocast = th.autocast(
            self._device.type,
            dtype=self._autocast_dtype or th.bfloat16,
            enabled=self._autocast_dtype is not None,
        )
        with th.no_grad(), autocast:
            for batch in loader:
                moved = move_data_to_device(batch, self._device)
                targets.append(self._task.fit_targets(moved).detach().cpu())
                labels.append(self._task.evaluation_labels(moved).detach().cpu())
                features.append(self._task.pooled_features(moved).float().cpu())
        return EncodedJets(
            features=th.cat(features),
            fit_targets=self._cast_targets(th.cat(targets)),
            evaluation_labels=th.cat(labels),
        )

    def _cast_targets(self, targets: Tensor) -> Tensor:
        """Targets in the dtype the fit loss needs: float32 for binary cross-entropy, int64 otherwise."""
        return targets.float() if self._loss is ProbeLoss.BINARY_CROSS_ENTROPY else targets.long()

    def _fit_cell(self, size: int, seed: int, train: EncodedJets, validation: EncodedJets) -> None:
        """Fits one head, scores it with the finetuner's metrics, and writes the cell metrics."""
        task_head = self._task.linear_task_head()
        head, fit = fit_linear_head(
            HeadFeatures(train.features, train.fit_targets),
            HeadFeatures(validation.features, validation.fit_targets),
            num_outputs=task_head.out_features,
            l2=self._l2,
            seed=seed,
            loss=self._loss,
        )
        if not fit.converged:
            _LOGGER.warning(
                "Head fit did not converge: size %d, seed %d, %d iterations", size, seed, fit.iterations
            )
        task_head.load_state_dict(head.state_dict())
        self._write_cell(self.cell_directory(size, seed), self._score(validation))

    def _score(self, validation: EncodedJets) -> dict[str, float]:
        """Runs the head over the cached validation features through the finetuner's metrics."""
        head = self._task.linear_task_head()
        self._task.reset_validation_metrics()
        with th.no_grad():
            for start in range(0, validation.num_jets, _SCORE_CHUNK_JETS):
                chunk = slice(start, start + _SCORE_CHUNK_JETS)
                logits = head(validation.features[chunk].to(self._device))
                if self._loss is ProbeLoss.BINARY_CROSS_ENTROPY:
                    logits = logits.squeeze(-1)
                self._task.update_validation_metrics(logits, validation.evaluation_labels[chunk].to(self._device))
        return dict(cast(Mapping[str, float], self._task.compute_validation_metrics()))

    @staticmethod
    def _write_cell(directory: Path, metrics: dict[str, float]) -> None:
        """Writes the CSVLogger metrics file the benchmark plot reads."""
        logger = CSVLogger(save_dir=str(directory / "logs"), name="csv_logs", version=0)
        values: dict[str, Tensor | float] = {**metrics}
        logger.log_metrics(values, step=0)
        logger.save()
