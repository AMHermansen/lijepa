"""Shared base for the LeJEPA pretraining LightningModules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, override

import torch as th
import torch.nn as nn
import torch.nn.functional as F
from lightning import LightningModule
from torch import Tensor
from torchmetrics import Accuracy, Metric

from lijepa.ssl.augmentations import (
    JetAxis,
    ViewAugmentationConfig,
    construct_augmented_views,
)
from lijepa.data.part_feature_dataset import ParTBatch
from lijepa.ssl.probe_pass import ProbePassSource
from lijepa.ssl.representation_probe import ProbeConfig
from lijepa.ssl.ssl_batch_utils import preprocess_lorentz_batch
from ml_utils.components import MLP, MLPBlockConfig, MLPConfig
from ml_utils.lightning_utils import LightningConfig, configure_optimizer_standard
from ml_utils.regularization import DistributionRegularizer, SlicedEppsPulley
from ml_utils.utils import default


@dataclass
class RegularizerConfig:
    """Hyperparameters of the sliced Epps-Pulley anti-collapse regularizer with a Laplace target.

    Parameters:
        num_slices: Number of random projection directions per step.
        laplace_scale: Scale parameter of the Laplace target.
        lamb: Weight on the regularizer loss; the invariance loss is
            weighted `1 - lamb`.
        projection_dim: Output width of the regularizer projector, which is
            the width the invariance loss and the regularizer operate on.
            `None` uses the pooled embedding dimension.
    """

    num_slices: int = 256
    laplace_scale: float = 1.0
    lamb: float = 0.02
    projection_dim: int | None = None


def _build_regularizer(
    config: RegularizerConfig, in_features: int
) -> DistributionRegularizer:
    """Builds the `DistributionRegularizer` described by `config`."""
    return SlicedEppsPulley.construct_laplace_sigreg(
        in_features, scale=config.laplace_scale, num_slices=config.num_slices
    )


class LeJEPABase(LightningModule, ProbePassSource, ABC):
    """Shared LeJEPA training/probe/loss logic for all encoder/pooling variants.

    Validation always encodes a single full-sequence view, so the
    view-invariance term is zero there and `val/loss` is not comparable to
    `train/loss`; compare `val/loss_ssl` to `train/loss_ssl` and read
    `val/loss_probe_*` separately.

    Subclasses build their own encoder/pooling submodules in `__init__`
    (calling `super().__init__(pooled_embedding_dim=..., ...)` first) and
    implement `_encode_and_pool`; everything else - batching views, physics
    augmentations, loss computation, probe, training/validation steps - is
    shared here.

    Args:
        pooled_embedding_dim: Dimensionality of the per-jet embedding vector
            produced by the subclass's pooling head; used to size
            `_regularizer_proj` and the probe heads.
        view_augmentation: Controls how the `num_views` per-jet training
            views are constructed: masking ratio, whether one view stays
            fully unmasked, and the opt-in physics augmentations (angular
            smearing, collinear filling).
        regularizer: Anti-collapse regularizer hyperparameters, including
            the regularizer/invariance loss combination weight `lamb`.
        probe: Classification probe hyperparameters.
        lightning_config: Optimizer and scheduler configuration.
    """

    def __init__(
        self,
        pooled_embedding_dim: int,
        view_augmentation: ViewAugmentationConfig | None = None,
        regularizer: RegularizerConfig | None = None,
        probe: ProbeConfig | None = None,
        lightning_config: LightningConfig | None = None,
    ) -> None:
        super().__init__()
        view_augmentation = default(
            view_augmentation,
            ViewAugmentationConfig(
                collinear_fill=False, lorentz_boost_sigma=0.3, lorentz_rotation=True
            ),
        )
        regularizer = default(regularizer, RegularizerConfig())
        probe = default(probe, ProbeConfig())
        if view_augmentation.num_views < 2:
            raise ValueError(
                "view_augmentation.num_views must be >= 2 for the "
                "view-invariance loss to be meaningful "
                f"(got {view_augmentation.num_views})."
            )
        self._view_augmentation = view_augmentation
        self._regularizer_config = regularizer
        self._probe_config = probe
        self._lightning_config = default(lightning_config, LightningConfig())
        self._4momentum_scale = 30.0

        projection_dim = default(regularizer.projection_dim, pooled_embedding_dim)
        self._projection_dim = projection_dim
        self._regularizer = _build_regularizer(regularizer, projection_dim)
        self._regularizer_proj = nn.Sequential(
            nn.Linear(pooled_embedding_dim, 4 * pooled_embedding_dim),
            nn.BatchNorm1d(4 * pooled_embedding_dim),
            nn.GELU(),
            nn.Linear(4 * pooled_embedding_dim, 4 * pooled_embedding_dim),
            nn.BatchNorm1d(4 * pooled_embedding_dim),
            nn.GELU(),
            nn.Linear(4 * pooled_embedding_dim, projection_dim),
        )

        self._linear_probe: nn.Module | None = (
            nn.Sequential(
                nn.LayerNorm(pooled_embedding_dim),
                nn.Linear(pooled_embedding_dim, probe.num_jet_classes),
            )
            if probe.num_jet_classes > 0
            else None
        )
        self._mlp_probe: MLP | None = (
            MLP(
                in_features=pooled_embedding_dim,
                out_features=probe.num_jet_classes,
                config=MLPConfig(
                    num_layers=probe.mlp_num_layers,
                    hidden_features=probe.mlp_hidden_dim,
                    block_config=MLPBlockConfig(norm=nn.LayerNorm),
                ),
            )
            if probe.num_jet_classes > 0
            else None
        )
        self._train_acc_linear: Metric | None = (
            Accuracy(task="multiclass", num_classes=probe.num_jet_classes)
            if probe.num_jet_classes > 0
            else None
        )
        self._train_acc_mlp: Metric | None = (
            Accuracy(task="multiclass", num_classes=probe.num_jet_classes)
            if probe.num_jet_classes > 0
            else None
        )
        self._val_acc_linear: Metric | None = (
            Accuracy(task="multiclass", num_classes=probe.num_jet_classes)
            if probe.num_jet_classes > 0
            else None
        )
        self._val_acc_mlp: Metric | None = (
            Accuracy(task="multiclass", num_classes=probe.num_jet_classes)
            if probe.num_jet_classes > 0
            else None
        )

    @abstractmethod
    def _encode_and_pool(
        self,
        tracks_vb: Tensor,
        ids_vb: Tensor,
        mom_vb: Tensor,
        mom_f32_vb: Tensor,
        keep_masks: Tensor,
    ) -> Tensor:
        """Encode one batch of views and pool each into a per-jet embedding.

        Args:
            tracks_vb: Track scalar features. Shape (V*B, N, num_scalar_features).
            ids_vb: Track particle IDs. Shape (V*B, N).
            mom_vb: Track 4-momenta, scaled (bf16). Shape (V*B, N, 4).
            mom_f32_vb: Track 4-momenta, scaled (float32). Shape (V*B, N, 4).
            keep_masks: Valid-track indicator per view-batch row. Shape (V*B, N).

        Returns:
            Pooled per-view, per-jet embeddings. Shape (V*B, embedding_dim).
        """

    @override
    def training_step(self, batch: ParTBatch, batch_idx: int) -> Tensor:
        compute_probe: bool = (
            self._linear_probe is not None
            and int(self.global_step) % self._probe_config.update_every_n == 0
        )
        losses = self._shared_step(batch, compute_probe=compute_probe)
        self.log(
            "train/loss", losses["loss"], on_step=True, on_epoch=True, prog_bar=True
        )
        self.log("train/loss_ssl", losses["loss_ssl"], on_step=True)
        self.log("train/loss_inv", losses["loss_inv"], on_step=True)
        self.log("train/loss_regularizer", losses["loss_regularizer"], on_step=True)
        if "loss_probe_linear" in losses:
            assert self._train_acc_linear is not None
            assert self._train_acc_mlp is not None
            self.log(
                "train/loss_probe_linear", losses["loss_probe_linear"], on_step=True
            )
            self._train_acc_linear(
                losses["probe_logits_linear"], losses["probe_labels"]
            )
            self.log("train/acc_probe_linear", self._train_acc_linear, on_step=True)
            self.log("train/loss_probe_mlp", losses["loss_probe_mlp"], on_step=True)
            self._train_acc_mlp(losses["probe_logits_mlp"], losses["probe_labels"])
            self.log(
                "train/acc_probe_mlp",
                self._train_acc_mlp,
                on_step=True,
                prog_bar=True,
            )
        return losses["loss"]

    @override
    def probe_pass(self, batch: ParTBatch) -> Tensor | None:
        losses = self._shared_step(batch, compute_probe=True, use_masked_views=False)
        return losses.get("probe_labels")

    @override
    def validation_step(self, batch: ParTBatch, batch_idx: int) -> Tensor:
        losses = self._shared_step(
            batch, compute_probe=self._linear_probe is not None, use_masked_views=False
        )
        self.log("val/loss", losses["loss"], on_step=True, on_epoch=True, prog_bar=True)
        self.log("val/loss_ssl", losses["loss_ssl"], on_step=True, on_epoch=True)
        self.log("val/loss_regularizer", losses["loss_regularizer"], on_step=True)
        # Only log invariance, when multiple views.
        # Single view trivially achieves 0 inv-loss
        if losses["num_views"] > 1:
            self.log("val/loss_inv", losses["loss_inv"], on_step=True)
        if "loss_probe_linear" in losses:
            assert self._val_acc_linear is not None
            assert self._val_acc_mlp is not None
            self.log("val/loss_probe_linear", losses["loss_probe_linear"], on_step=True)
            self._val_acc_linear(losses["probe_logits_linear"], losses["probe_labels"])
            self.log(
                "val/acc_probe_linear",
                self._val_acc_linear,
                on_step=True,
                on_epoch=True,
            )
            self.log("val/loss_probe_mlp", losses["loss_probe_mlp"], on_step=True)
            self._val_acc_mlp(losses["probe_logits_mlp"], losses["probe_labels"])
            self.log(
                "val/acc_probe_mlp",
                self._val_acc_mlp,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
            )
        return losses["loss"]

    @override
    def configure_optimizers(self) -> Any:
        return configure_optimizer_standard(self, self._lightning_config)

    def _encode_and_pool_views(
        self,
        tracks: Tensor,
        track_ids: Tensor,
        lab_4mom_scaled: Tensor,
        lab_4mom_f32: Tensor,
        mask: Tensor,
        csts_names: list[str],
        jet_axis: JetAxis,
        subjet_labels: Tensor | None = None,
        use_masked_views: bool = True,
    ) -> Tensor:
        """Sample view keep-masks and run one Siamese forward pass over all views.

        Views are batched along a (V * B) pseudo-batch dimension rather than
        looped in Python for efficiency.
        The actual encode+pool step is delegated to `_encode_and_pool`.

        Args:
            tracks: Track scalar features. Shape (B, N, num_scalar_features).
            track_ids: Track particle IDs. Shape (B, N).
            lab_4mom_scaled: Track 4-momenta, scaled (bf16). Shape (B, N, 4).
            lab_4mom_f32: Track 4-momenta, scaled (float32). Shape (B, N, 4).
            mask: Valid-track indicator. Shape (B, N).
            csts_names: Column names of `tracks`' last dimension, used to
                locate the columns that `apply_physics_augmentations` must
                keep consistent with the (possibly augmented) 4-momenta.
            jet_axis: Per-jet lab-frame kinematics, physical units.
            subjet_labels: Precomputed subjet index per constituent per target
                count. Shape (B, N, num_subjet_counts). None disables
                reclustering.
            use_masked_views: Forwarded to `sample_keep_masks`; False forces
                a single full-sequence view (validation), True samples
                `num_views` training views.

        Returns:
            Per-view, per-jet embeddings. Shape (V, B, embedding_dim), where
            `V` is 1 if `use_masked_views` is False, else `num_views`.
        """
        tracks_vb, ids_vb, mom_vb, mom_f32_vb, keep_masks, num_views = (
            construct_augmented_views(
                self._view_augmentation,
                tracks,
                track_ids,
                lab_4mom_scaled,
                lab_4mom_f32,
                mask,
                csts_names,
                jet_axis,
                self._4momentum_scale,
                subjet_labels,
                use_masked_views,
            )
        )
        batch_size = mask.shape[0]
        pooled = self._encode_and_pool(
            tracks_vb, ids_vb, mom_vb, mom_f32_vb, keep_masks
        )
        return pooled.reshape(num_views, batch_size, -1)

    def _compute_losses(self, embeddings: Tensor) -> dict[str, Tensor]:
        """Compute the combined LeJEPA loss from per-view, per-jet embeddings.

        The raw pooled embeddings are projected through `_regularizer_proj`
        first; the view-invariance loss and the regularizer are both
        computed on this projection, not on the raw embedding.

        Args:
            embeddings: Raw pooled embeddings. Shape (num_views, B, embedding_dim).

        Returns:
            Dict with keys: loss, loss_ssl (equal to loss here, before any probe
            term is added by `_shared_step`), loss_inv, loss_regularizer, and
            num_views. `loss_inv` is zero when there is a single view.
        """
        num_views, batch_size, embedding_dim = embeddings.shape
        proj = self._regularizer_proj(
            embeddings.float().reshape(num_views * batch_size, embedding_dim)
        ).reshape(num_views, batch_size, self._projection_dim)
        loss_inv = (proj.mean(dim=0, keepdim=True) - proj).square().mean()
        loss_regularizer = self._regularizer(proj)
        lamb = self._regularizer_config.lamb
        loss = lamb * loss_regularizer + (1.0 - lamb) * loss_inv
        return {
            "loss": loss,
            "loss_ssl": loss,
            "loss_inv": loss_inv,
            "loss_regularizer": loss_regularizer,
            "num_views": th.tensor(num_views, device=embeddings.device),
        }

    def _compute_probe_loss(
        self, embeddings: Tensor, labels: Tensor, use_masked_views: bool
    ) -> dict[str, Tensor]:
        """Compute probe losses from the raw, pre-projection pooled embeddings.

        Reuses the detached per-view embeddings from the SSL loss, so only the
        probe head parameters receive gradient. When a full-sequence view is
        available (`use_masked_views` False, or `include_full_view` set, in
        which case it is the last view slice) the probe reads only that view;
        otherwise it reads every masked view.

        Args:
            embeddings: Raw pooled per-view, per-jet embeddings (same tensor
                passed to `_compute_losses`, pre-`_regularizer_proj`). Shape
                (num_views, B, embedding_dim).
            labels: Per-jet class labels. Shape (B,).
            use_masked_views: Whether `embeddings` came from masked training
                views (True) or the single full-sequence validation view
                (False); see `_shared_step`.

        Returns:
            Dict with keys: loss_probe_linear, probe_logits_linear,
            loss_probe_mlp, probe_logits_mlp, probe_labels.
        """
        assert self._linear_probe is not None
        assert self._mlp_probe is not None
        num_views, batch_size, embedding_dim = embeddings.shape
        if not use_masked_views or self._view_augmentation.include_full_view:
            emb_detached = embeddings[-1].detach()
            labels_rep = labels
        else:
            emb_detached = embeddings.detach().reshape(
                num_views * batch_size, embedding_dim
            )
            labels_rep = labels.repeat(num_views)

        linear_logits = self._linear_probe(emb_detached)
        mlp_logits = self._mlp_probe(emb_detached)
        return {
            "loss_probe_linear": F.cross_entropy(linear_logits, labels_rep),
            "probe_logits_linear": linear_logits.detach(),
            "loss_probe_mlp": F.cross_entropy(mlp_logits, labels_rep),
            "probe_logits_mlp": mlp_logits.detach(),
            "probe_labels": labels_rep,
        }

    def _shared_step(
        self,
        batch: ParTBatch,
        compute_probe: bool = False,
        use_masked_views: bool = True,
    ) -> dict[str, Tensor]:
        """Run one LeJEPA forward pass and optionally compute the probe loss.

        Args:
            batch: A ParTBatch from the data loader.
            compute_probe: If True and a probe is configured, compute the
                probe loss from the already-encoded per-view embeddings and
                add it to the total loss.
            use_masked_views: If False, skip random view-masking and encode
                only the full, unmasked sequence of valid tracks as a single
                view - used for validation, where the model should only be
                evaluated on the full-information data rather than noisy
                random subsets. If True (training), sample `num_views` views
                per `sample_keep_masks`.

        Returns:
            Dict containing "loss" and component losses. Probe entries
            (loss_probe_linear, probe_logits_linear, loss_probe_mlp,
            probe_logits_mlp, probe_labels) are only present when
            compute_probe=True and a probe is configured.
        """
        lorentz_batch = preprocess_lorentz_batch(batch, self._4momentum_scale)
        tracks = lorentz_batch.tracks
        lab_4mom = lorentz_batch.lab_4mom_scaled
        lab_4mom_f32 = lorentz_batch.lab_4mom_f32
        track_ids = lorentz_batch.track_ids
        mask = lorentz_batch.mask
        labels = lorentz_batch.labels
        jet_axis = lorentz_batch.jet_axis
        if mask.shape[0] == 0:
            zero = th.zeros(1, device=lab_4mom_f32.device, requires_grad=True).squeeze()
            return {
                "loss": zero,
                "loss_ssl": zero,
                "loss_inv": zero,
                "loss_regularizer": zero,
                "num_views": th.tensor(1, device=lab_4mom_f32.device),
            }

        embeddings = self._encode_and_pool_views(
            tracks,
            track_ids,
            lab_4mom,
            lab_4mom_f32,
            mask,
            batch["csts_names"],
            jet_axis,
            batch.get("subjet_labels"),
            use_masked_views,
        )
        losses = self._compute_losses(embeddings)

        if compute_probe and self._linear_probe is not None:
            probe_losses = self._compute_probe_loss(
                embeddings, labels, use_masked_views
            )
            losses["loss_probe_linear"] = probe_losses["loss_probe_linear"]
            losses["probe_logits_linear"] = probe_losses["probe_logits_linear"]
            losses["loss_probe_mlp"] = probe_losses["loss_probe_mlp"]
            losses["probe_logits_mlp"] = probe_losses["probe_logits_mlp"]
            losses["probe_labels"] = probe_losses["probe_labels"]
            losses["loss"] = losses["loss"] + self._probe_config.loss_weight * (
                probe_losses["loss_probe_linear"] + probe_losses["loss_probe_mlp"]
            )

        return losses
