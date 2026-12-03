"""Finetuning callbacks."""

import logging

from lightning.pytorch.callbacks import Callback
from torch import nn

# override added to typing in 3.12, needs backport for 3.11 target version.
from typing_extensions import override

logger = logging.getLogger(__name__)


class StagedUnfreeze(Callback):
    """Finetuning callback that trains a fresh head alone before releasing the pretrained backbone.

    Freezes `pl_module.backbone` (the encoder, plus the pooling head whenever
    its weights were loaded from the checkpoint) after the optimizer is built
    and unfreezes it at `unfreeze_at_step` without adding or removing optimizer
    parameter groups, so layer-wise learning rates and the LR schedule are left
    intact.
    """

    def __init__(self, unfreeze_at_step: int = 10000) -> None:
        """Constructs the StagedUnfreeze callback.

        Args:
            unfreeze_at_step: Global step at which the backbone starts training.
        """
        super().__init__()
        self.unfreeze_at_step = unfreeze_at_step
        self.frozen = False

    def _backbone_module(self, pl_module) -> nn.Module:
        """Returns `pl_module.backbone`, the module this callback stages.

        Raises:
            ValueError: If the attribute is missing or not an `nn.Module`.
        """
        module = getattr(pl_module, "backbone", None)
        if not isinstance(module, nn.Module):
            raise ValueError(
                "The LightningModule's `backbone` attribute should be an nn.Module"
            )
        return module

    @override
    def on_train_start(self, trainer, pl_module) -> None:
        """Freeze the backbone once the optimizer already holds its parameters."""
        if trainer.global_step >= self.unfreeze_at_step:
            return
        logger.info("Freezing backbone until step %d", self.unfreeze_at_step)
        self._backbone_module(pl_module).requires_grad_(False)
        self.frozen = True

    @override
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        """Release the backbone once the head-only stage is over."""
        del batch, batch_idx
        if not self.frozen or trainer.global_step < self.unfreeze_at_step:
            return
        logger.info("Unfreezing backbone at step %d", trainer.global_step)
        self._backbone_module(pl_module).requires_grad_(True)
        self.frozen = False
