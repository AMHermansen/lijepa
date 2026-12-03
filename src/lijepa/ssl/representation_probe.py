"""Frozen-representation classification probe shared by the non-LeJEPA SSL modules.

`SetToSetFlowMatching` and `JetGPT` use this module so their probe curves
(`val/acc_probe_linear` / `val/acc_probe_mlp`) come from identical heads,
metrics, and logging. `LeJEPABase` carries its own inline copy. `ProbeConfig`
holds the probe hyperparameters shared by every SSL module.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch.nn as nn
import torch.nn.functional as F
from lightning import LightningModule
from torch import Tensor
from torchmetrics import Accuracy, Metric

from ml_utils.components import MLP, MLPBlockConfig, MLPConfig


@dataclass
class ProbeConfig:
    """Classification probe hyperparameters.

    Parameters:
        num_jet_classes: Number of jet classes for the classification
            probe. Set to 0 to disable the probe entirely.
        mlp_hidden_dim: Hidden dimension of the non-linear MLP probe head.
        mlp_num_layers: Number of layers in the non-linear MLP probe head
            (including its output layer).
        loss_weight: Weight for the summed linear + MLP probe
            cross-entropy losses.
        update_every_n: Compute the probe loss only every N training
            steps. The probe is always evaluated on every validation step.
    """

    num_jet_classes: int = 10
    mlp_hidden_dim: int = 128
    mlp_num_layers: int = 2
    loss_weight: float = 1.0
    update_every_n: int = 10


class ProbeResult(dict[str, Tensor]):
    """Dict with keys `loss_linear`, `logits_linear`, `loss_mlp`, `logits_mlp`."""


class RepresentationProbe(nn.Module):
    """LayerNorm+Linear and MLP classification heads on a detached representation.

    Builds a `LayerNorm` + `Linear` linear probe, an `ml_utils` `MLP` with
    `LayerNorm` blocks, and four `torchmetrics.Accuracy` instances (train/val x
    linear/mlp). The caller passes an already-detached per-jet representation so
    only the probe parameters receive gradient.

    Parameters:
        embedding_dim: Width of the representation vector fed to the probe.
        probe: Probe hyperparameters. A `num_jet_classes` of 0 disables the
            probe entirely (all submodules are `None`).
        metric_suffix: Appended to every logged metric name (`val/acc_probe_linear`
            becomes `val/acc_probe_linear<suffix>`), so one module can log several
            probes side by side. Empty keeps the plain names.
    """

    def __init__(
        self, embedding_dim: int, probe: ProbeConfig, metric_suffix: str = ""
    ) -> None:
        super().__init__()
        self._metric_suffix = metric_suffix
        self._loss_weight = probe.loss_weight

        enabled = probe.num_jet_classes > 0
        self._linear_probe: nn.Module | None = (
            nn.Sequential(
                nn.LayerNorm(embedding_dim),
                nn.Linear(embedding_dim, probe.num_jet_classes),
            )
            if enabled
            else None
        )
        self._mlp_probe: MLP | None = (
            MLP(
                in_features=embedding_dim,
                out_features=probe.num_jet_classes,
                config=MLPConfig(
                    num_layers=probe.mlp_num_layers,
                    hidden_features=probe.mlp_hidden_dim,
                    block_config=MLPBlockConfig(norm=nn.LayerNorm),
                ),
            )
            if enabled
            else None
        )

        def accuracy() -> Metric | None:
            if not enabled:
                return None
            return Accuracy(task="multiclass", num_classes=probe.num_jet_classes)

        self._train_acc_linear = accuracy()
        self._train_acc_mlp = accuracy()
        self._val_acc_linear = accuracy()
        self._val_acc_mlp = accuracy()

    @property
    def enabled(self) -> bool:
        """Whether the probe heads were built (`num_jet_classes > 0`)."""
        return self._linear_probe is not None

    @property
    def loss_weight(self) -> float:
        """Weight applied to `loss_linear + loss_mlp` when added to the SSL loss."""
        return self._loss_weight

    def forward(self, representation: Tensor, labels: Tensor) -> ProbeResult:
        """Run both probe heads on a detached representation.

        Args:
            representation: Detached per-jet representation. Shape (B, embedding_dim).
            labels: Per-jet class labels. Shape (B,).

        Returns:
            `loss_linear`, `logits_linear`, `loss_mlp`, `logits_mlp`.
        """
        assert self._linear_probe is not None and self._mlp_probe is not None
        linear_logits = self._linear_probe(representation)
        mlp_logits = self._mlp_probe(representation)
        return ProbeResult(
            loss_linear=F.cross_entropy(linear_logits, labels),
            logits_linear=linear_logits.detach(),
            loss_mlp=F.cross_entropy(mlp_logits, labels),
            logits_mlp=mlp_logits.detach(),
        )

    def log_train(
        self, module: LightningModule, result: ProbeResult, labels: Tensor
    ) -> None:
        """Update train metrics and log them with `LeJEPABase`'s training-step flags."""
        assert self._train_acc_linear is not None and self._train_acc_mlp is not None
        module.log(f"train/loss_probe_linear{self._metric_suffix}", result["loss_linear"], on_step=True)
        self._train_acc_linear(result["logits_linear"], labels)
        module.log(f"train/acc_probe_linear{self._metric_suffix}", self._train_acc_linear, on_step=True)
        module.log(f"train/loss_probe_mlp{self._metric_suffix}", result["loss_mlp"], on_step=True)
        self._train_acc_mlp(result["logits_mlp"], labels)
        module.log(
            f"train/acc_probe_mlp{self._metric_suffix}", self._train_acc_mlp, on_step=True, prog_bar=True
        )

    def log_val(
        self, module: LightningModule, result: ProbeResult, labels: Tensor
    ) -> None:
        """Update val metrics and log them with `LeJEPABase`'s validation-step flags."""
        assert self._val_acc_linear is not None and self._val_acc_mlp is not None
        module.log(f"val/loss_probe_linear{self._metric_suffix}", result["loss_linear"], on_step=True)
        self._val_acc_linear(result["logits_linear"], labels)
        module.log(
            f"val/acc_probe_linear{self._metric_suffix}", self._val_acc_linear, on_step=True, on_epoch=True
        )
        module.log(f"val/loss_probe_mlp{self._metric_suffix}", result["loss_mlp"], on_step=True)
        self._val_acc_mlp(result["logits_mlp"], labels)
        module.log(
            f"val/acc_probe_mlp{self._metric_suffix}",
            self._val_acc_mlp,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
