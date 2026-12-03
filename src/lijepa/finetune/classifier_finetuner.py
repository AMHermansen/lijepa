"""Supervised jet classifier finetuner for a pretrained SSL encoder."""

from __future__ import annotations

from typing import override

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torchmetrics import Accuracy

from lijepa.finetune.encoder_finetuner import (
    CheckpointBranch,
    EncoderFineTunerBase,
    FreezeMode,
    HeadType,
)
from lijepa.finetune.frozen_head import (
    ClassifierValidationMetrics,
    FitLossKind,
    FrozenHeadTask,
    require_linear_head,
)
from lijepa.encoders.lorentz_invariants import append_vector_invariants
from lijepa.data.part_feature_dataset import ParTBatch
from lijepa.encoders.pooling_head import PoolingHead
from lijepa.encoders.pretrained_encoder_backbone import PretrainedEncoderBackbone
from ml_utils.lightning_utils import LightningConfig


class ClassifierFineTuner(EncoderFineTunerBase, FrozenHeadTask[ParTBatch]):
    """Supervised jet classifier fine-tuned on a pretrained SSL encoder.

    Adds a pooling head and a linear (or MLP) classification head on top of
    the encoder built by `EncoderFineTunerBase`; see that class for the
    checkpoint-loading and freeze-mode contract.

    Args:
        encoder_backbone: Architecture of the pretrained encoder. Must match
            the checkpoint's architecture when loading weights.
        pooling_head: Architecture of the pooling head. Must match the
            pretrained checkpoint's pooling config when using
            freeze_mode="backbone_and_pooling".
        num_classes: Number of jet classes. Auto-linked from data.num_classes (= 10).
        momentum_scale: Divisor applied to raw 4-momenta before encoding. Must
            equal the value used during pretraining (30.0 by default).
        checkpoint_path: Path to an SSL-pretrained .ckpt file. If None the
            encoder is randomly initialised (scratch training).
        freeze_mode: Which pretrained parameters to freeze after loading the
            checkpoint. "none" trains everything. "backbone_and_pooling" freezes
            the encoder and the pretrained pooling weights, training only the
            head - requires a checkpoint with a real trained `_pooling_head.*`
            submodule.
        lightning_config: Optimizer and LR-scheduler configuration.
        load_pretrained_pooling: Whether to load the checkpoint's
            `_pooling_head.*` weights into `pooling_head`. True transfers the
            SSL-trained pooling head and places it in `backbone` alongside the
            encoder; False leaves it randomly initialised and trained at the
            full head rate.
        layer_lr_decay: Geometric per-layer learning-rate decay over the
            pretrained modules.
        checkpoint_branch: Branch of a teacher/student SSL checkpoint to load; see
            `EncoderFineTunerBase`.
        use_vector_invariants: If True, each vector-channel Minkowski invariant
            `M^2 = E^2 - |p|^2` is concatenated onto the scalar latents before
            pooling, so `pooling_head` must be built with input width
            `encoder_backbone.scalar_dim + vector_channels` (unvalidated; a
            mismatch raises the usual shape-mismatch `RuntimeError`). Requires
            an encoder backbone that returns a real `packed_h_v` (e.g.
            `LGATrEncoderBackbone`).
        head_type: Architecture of the trainable classification head on top of
            `pooling_head`'s embedding. "linear" is a single `nn.Linear`; "mlp"
            is an `ml_utils` `MLP` with a hidden layer of width `in_features`
            and no activation on the output block. None (default) resolves to
            "linear".
        label_smoothing: Label-smoothing strength for the training
            cross-entropy. Validation loss is always unsmoothed.
    """

    def __init__(
        self,
        encoder_backbone: PretrainedEncoderBackbone,
        pooling_head: PoolingHead,
        num_classes: int = 10,
        momentum_scale: float = 30.0,
        checkpoint_path: str | None = None,
        freeze_mode: FreezeMode = "none",
        lightning_config: LightningConfig | None = None,
        load_pretrained_pooling: bool = True,
        layer_lr_decay: float | None = None,
        use_vector_invariants: bool = False,
        head_type: HeadType | None = None,
        label_smoothing: float = 0.1,
        checkpoint_branch: CheckpointBranch = "teacher",
    ) -> None:
        super().__init__(
            encoder_backbone=encoder_backbone,
            momentum_scale=momentum_scale,
            checkpoint_path=checkpoint_path,
            freeze_mode=freeze_mode,
            lightning_config=lightning_config,
            load_pretrained_pooling=load_pretrained_pooling,
            layer_lr_decay=layer_lr_decay,
            checkpoint_branch=checkpoint_branch,
        )
        self._use_vector_invariants = use_vector_invariants
        self._label_smoothing = label_smoothing

        self._pooling_head = pooling_head
        self._head: nn.Module = self._build_task_head(
            pooling_head.embedding_dim, num_classes, head_type or "linear"
        )

        self._train_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self._val_acc = Accuracy(task="multiclass", num_classes=num_classes)

        if checkpoint_path is not None:
            self._load_pretrained_weights(checkpoint_path, freeze_mode)
        self._apply_freeze_mode(freeze_mode)

    @property
    @override
    def pretrained_pooling(self) -> PoolingHead:
        """The pooling head, transferred from the SSL checkpoint with the encoder."""
        return self._pooling_head

    @property
    @override
    def fit_loss_kind(self) -> FitLossKind:
        """Multiclass cross-entropy."""
        return "cross_entropy"

    @override
    def pooled_features(self, batch: ParTBatch) -> Tensor:
        """Encode and pool a batch into the classification head's input.

        Args:
            batch: A ParTBatch from the data loader.

        Returns:
            Pooled embedding of shape (batch, embedding_dim).
        """
        cu_seqlens, packed_h_s, packed_h_v = self._encode_batch(batch)
        return self._pool(packed_h_s, packed_h_v, cu_seqlens)

    @override
    def fit_targets(self, batch: ParTBatch) -> Tensor:
        """Class indices the head fit trains on: `batch["labels"]`."""
        return batch["labels"]

    @override
    def evaluation_labels(self, batch: ParTBatch) -> Tensor:
        """Class indices the validation metrics score against: `batch["labels"]`."""
        return batch["labels"]

    @override
    def linear_task_head(self) -> nn.Linear:
        """The classification head as an `nn.Linear`; raises ValueError for an MLP head."""
        return require_linear_head(self._head)

    @override
    def reset_validation_metrics(self) -> None:
        """Clear the accumulated validation accuracy."""
        self._val_acc.reset()

    @override
    def update_validation_metrics(self, logits: Tensor, labels: Tensor) -> None:
        """Accumulate validation accuracy for one batch of logits.

        Args:
            logits: Classification logits of shape (batch, num_classes).
            labels: Class indices of shape (batch,).
        """
        self._val_acc(logits, labels)

    @override
    def compute_validation_metrics(self) -> ClassifierValidationMetrics:
        """Validation accuracy over everything accumulated since the last reset.

        Returns:
            Mapping with the logged metric name `val/acc`.
        """
        return {"val/acc": float(self._val_acc.compute())}

    @override
    def training_step(self, batch: ParTBatch, batch_idx: int) -> Tensor:
        """Run a supervised training step with label smoothing.

        Args:
            batch: A ParTBatch from the data loader.
            batch_idx: Batch index (unused).

        Returns:
            Scalar training loss.
        """
        logits, labels = self._shared_step(batch)
        loss = F.cross_entropy(
            logits, labels, label_smoothing=self._label_smoothing
        )
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/logit_std", logits.std(), on_step=True, on_epoch=False)
        self._train_acc(logits, labels)
        self.log(
            "train/acc", self._train_acc, on_step=True, on_epoch=True, prog_bar=True
        )
        return loss

    @override
    def validation_step(self, batch: ParTBatch, batch_idx: int) -> Tensor:
        """Run a supervised validation step.

        Args:
            batch: A ParTBatch from the data loader.
            batch_idx: Batch index (unused).

        Returns:
            Scalar validation loss.
        """
        logits, labels = self._shared_step(batch)
        loss = F.cross_entropy(logits, labels)
        self.log("val/loss", loss, on_step=True, on_epoch=True)
        # A collapsed classifier emits one score for every jet: the logit
        # spread goes to zero and the softmax entropy saturates.
        self.log("val/logit_std", logits.std(), on_step=False, on_epoch=True)
        probs = logits.softmax(dim=-1)
        pred_entropy = -(probs * probs.clamp_min(1e-9).log()).sum(dim=-1).mean()
        self.log("val/pred_entropy", pred_entropy, on_step=False, on_epoch=True)
        self.update_validation_metrics(logits, self.evaluation_labels(batch))
        self.log("val/acc", self._val_acc, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def _shared_step(self, batch: ParTBatch) -> tuple[Tensor, Tensor]:
        """Preprocess, encode all tracks, pool, and classify.

        Args:
            batch: A ParTBatch from the data loader.

        Returns:
            Tuple of (logits, labels) with shapes (B, num_classes) and (B,).
        """
        cu_seqlens, packed_h_s, packed_h_v = self._encode_batch(batch)
        logits = self._pool_and_classify(packed_h_s, packed_h_v, cu_seqlens)
        return logits, batch["labels"]

    def _pool(
        self, packed_h_s: Tensor, packed_h_v: Tensor | None, cu_seqlens: Tensor
    ) -> Tensor:
        """Pool encoded tracks into one embedding per jet.

        Args:
            packed_h_s: Packed encoder scalar outputs. Shape (N_total, encoder_scalar_dim).
            packed_h_v: Packed encoder vector outputs, or None. Only read when
                `use_vector_invariants` is set. Shape (N_total, vector_channels, 4).
            cu_seqlens: Cumulative sequence lengths. Shape (B+1,) int32.

        Returns:
            Pooled embedding. Shape (B, embedding_dim).
        """
        pooling_input = (
            append_vector_invariants(packed_h_s, packed_h_v)
            if self._use_vector_invariants
            else packed_h_s
        )
        return self._pooling_head(pooling_input, cu_seqlens)

    def _pool_and_classify(
        self, packed_h_s: Tensor, packed_h_v: Tensor | None, cu_seqlens: Tensor
    ) -> Tensor:
        """Pool encoded tracks and apply the head; logits of shape (B, num_classes)."""
        return self._head(self._pool(packed_h_s, packed_h_v, cu_seqlens))
