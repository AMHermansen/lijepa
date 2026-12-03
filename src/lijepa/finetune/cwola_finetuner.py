"""CWoLa (Classification Without Labels) binary finetuner for a pretrained SSL encoder."""

from __future__ import annotations

from typing import override

import torch as th
import torch.nn.functional as F
from torch import Tensor, nn
from torchmetrics import Accuracy

from lijepa.data.cwola_dataset import CwolaBatch
from lijepa.finetune.encoder_finetuner import (
    CheckpointBranch,
    EncoderFineTunerBase,
    FreezeMode,
    HeadType,
)
from lijepa.finetune.frozen_head import (
    CwolaValidationMetrics,
    FitLossKind,
    FrozenHeadTask,
    require_linear_head,
)
from lijepa.encoders.lorentz_invariants import append_vector_invariants
from lijepa.encoders.pooling_head import PoolingHead
from lijepa.encoders.pretrained_encoder_backbone import PretrainedEncoderBackbone
from ml_utils.lightning_utils import LightningConfig
from ml_utils.losses import bce_with_randomized_label_smoothing
from ml_utils.metrics import SicAtFixedFPR


class CwolaFineTuner(EncoderFineTunerBase, FrozenHeadTask[CwolaBatch]):
    """Weakly-supervised CWoLa binary classifier fine-tuned on a pretrained SSL encoder.

    Args:
        encoder_backbone: Architecture of the pretrained encoder. Must match
            the checkpoint's architecture when loading weights.
        pooling_head: Architecture of the pooling head. Must match the
            pretrained checkpoint's pooling config when using
            freeze_mode="backbone_and_pooling".
        momentum_scale: Divisor applied to raw 4-momenta before encoding. Must
            equal the value used during pretraining (30.0 by default).
        checkpoint_path: Path to an SSL pretraining .ckpt file. If None the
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
        head_type: Architecture of the trainable single-logit head on top of
            `pooling_head`'s embedding. "mlp" is an `ml_utils` `MLP`; "linear"
            is a single `nn.Linear`.
        label_smoothing: Upper bound on the per-element randomized smoothing
            applied to the CWoLa pseudo-label in the training loss. 0.0 is
            plain binary cross-entropy.
        use_vector_invariants: If True, each vector-channel Minkowski invariant
            `M^2 = E^2 - |p|^2` is concatenated onto the scalar latents before
            pooling, so `pooling_head` must be built with input width
            `encoder_backbone.scalar_dim + vector_channels` (unvalidated; a
            mismatch raises the usual shape-mismatch `RuntimeError`). Requires
            an encoder backbone that returns a real `packed_h_v` (e.g.
            `LGATrEncoderBackbone`).
    """

    def __init__(
        self,
        encoder_backbone: PretrainedEncoderBackbone,
        pooling_head: PoolingHead,
        momentum_scale: float = 30.0,
        checkpoint_path: str | None = None,
        freeze_mode: FreezeMode = "none",
        lightning_config: LightningConfig | None = None,
        load_pretrained_pooling: bool = True,
        layer_lr_decay: float | None = None,
        head_type: HeadType = "mlp",
        label_smoothing: float = 0.0,
        use_vector_invariants: bool = False,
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
        self._head = self._build_task_head(pooling_head.embedding_dim, 1, head_type)

        self._train_acc = Accuracy(task="binary")
        self._val_acc = Accuracy(task="binary")
        # Bridge the single binary logit to the (batch, 2) shape SicAtFixedFPR
        # expects. Stacking [-logit, logit] is strictly monotonic in the logit,
        # and SicAtFixedFPR only rank-thresholds scores, so FPR/TPR/SIC are
        # unchanged.
        self._val_sic = SicAtFixedFPR(
            signal_indices=1, background_indices=0, target_fpr=0.01, from_logits=True
        )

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
        """Binary cross-entropy on a single logit."""
        return "binary_cross_entropy"

    @override
    def pooled_features(self, batch: CwolaBatch) -> Tensor:
        """Encode and pool a batch into the single-logit head's input.

        Args:
            batch: A CwolaBatch from the data loader.

        Returns:
            Pooled embedding of shape (batch, embedding_dim).
        """
        cu_seqlens, packed_h_s, packed_h_v = self._encode_batch(batch)
        return self._pool(packed_h_s, packed_h_v, cu_seqlens)

    @override
    def fit_targets(self, batch: CwolaBatch) -> Tensor:
        """The impure CWoLa pseudo-label the head fit trains on: `batch["cwola_labels"]`."""
        return batch["cwola_labels"]

    @override
    def evaluation_labels(self, batch: CwolaBatch) -> Tensor:
        """The true signal/background label the validation metrics score against."""
        return batch["labels"]

    @override
    def linear_task_head(self) -> nn.Linear:
        """The single-logit head as an `nn.Linear`; raises ValueError for an MLP head."""
        return require_linear_head(self._head)

    @override
    def reset_validation_metrics(self) -> None:
        """Clear the accumulated validation accuracy and SIC."""
        self._val_acc.reset()
        self._val_sic.reset()

    @override
    def update_validation_metrics(self, logits: Tensor, labels: Tensor) -> None:
        """Accumulate validation accuracy and SIC for one batch of logits.

        Args:
            logits: Binary logits of shape (batch,).
            labels: True signal/background labels of shape (batch,).
        """
        self._val_acc(logits, labels.float())
        preds_2class = th.stack([-logits, logits], dim=-1)
        self._val_sic.update(preds_2class, labels.long())

    @override
    def compute_validation_metrics(self) -> CwolaValidationMetrics:
        """Validation accuracy and SIC over everything accumulated since the last reset.

        Returns:
            Mapping with the logged metric names `val/acc` and `val/sic`. SIC is
            computed over the whole accumulated set.
        """
        return {
            "val/acc": float(self._val_acc.compute()),
            "val/sic": float(self._val_sic.compute()),
        }

    @override
    def training_step(self, batch: CwolaBatch, batch_idx: int) -> Tensor:
        """Run a CWoLa training step against the impure pseudo-label.

        Args:
            batch: A CwolaBatch from the data loader.
            batch_idx: Batch index (unused).

        Returns:
            Scalar training loss.
        """
        logit, cwola_target, _true_labels = self._shared_step(batch)
        loss = bce_with_randomized_label_smoothing(
            logit, cwola_target, smoothing=self._label_smoothing
        )
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        # Informational only: this is accuracy against the impure training
        # pseudo-label, not a meaningful CWoLa evaluation metric.
        self._train_acc(logit, cwola_target)
        self.log(
            "train/acc", self._train_acc, on_step=True, on_epoch=True, prog_bar=True
        )
        return loss

    @override
    def validation_step(self, batch: CwolaBatch, batch_idx: int) -> Tensor:
        """Run a CWoLa validation step, evaluated against the true label.

        Args:
            batch: A CwolaBatch from the data loader.
            batch_idx: Batch index (unused).

        Returns:
            Scalar validation loss.
        """
        logit, cwola_target, true_labels = self._shared_step(batch)
        loss = F.binary_cross_entropy_with_logits(logit, cwola_target)
        self.log("val/loss", loss, on_step=True, on_epoch=True)
        # Near-zero across a validation epoch is the signature of a collapsed
        # classifier that emits one score for every jet.
        self.log("val/logit_std", logit.std(), on_step=False, on_epoch=True)

        self.update_validation_metrics(logit, self.evaluation_labels(batch))
        self.log("val/acc", self._val_acc, on_step=True, on_epoch=True, prog_bar=True)
        # SIC is only meaningful computed over the full accumulated
        # validation set (it thresholds at a fixed FPR over the whole
        # distribution), not per-step.
        self.log("val/sic", self._val_sic, on_step=False, on_epoch=True)
        return loss

    def _shared_step(self, batch: CwolaBatch) -> tuple[Tensor, Tensor, Tensor]:
        """Preprocess, encode all tracks, pool, and produce a binary logit.

        Args:
            batch: A CwolaBatch from the data loader.

        Returns:
            Tuple of (logit, cwola_target, true_labels) with shapes (B,),
            (B,) float, and (B,).
        """
        cu_seqlens, packed_h_s, packed_h_v = self._encode_batch(batch)
        logit = self._pool_and_classify(packed_h_s, packed_h_v, cu_seqlens)
        return logit, batch["cwola_labels"], batch["labels"]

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
        """Pool encoded tracks and apply the head; binary logit of shape (B,)."""
        return self._head(self._pool(packed_h_s, packed_h_v, cu_seqlens)).squeeze(-1)
