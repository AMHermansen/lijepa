from __future__ import annotations

from dataclasses import dataclass
from typing import Any, override

import torch as th
import torch.nn.functional as F
from lightning import LightningModule
from torch import Tensor

from lijepa.ssl.augmentations import ViewAugmentationConfig, sample_view_keep_masks
from lijepa.ssl.ssfm.flow_matching_decoder import (
    FlowDecoderConfig,
    build_flow_decoder,
)
from lijepa.ssl.representation_probe import ProbeConfig
from lijepa.ssl.module_configs import PoolingConfig, ScalarTransformerEncoderConfig
from lijepa.data.part_feature_dataset import ParTBatch
from lijepa.encoders.scalar_encoder_factory import build_scalar_encoder_and_pooling
from lijepa.ssl.probe_pass import ProbePassSource
from lijepa.ssl.representation_probe import RepresentationProbe
from lijepa.ssl.ssl_batch_utils import preprocess_scalar_batch
from ml_utils.lightning_utils import LightningConfig, configure_optimizer_standard
from ml_utils.torch_utils import get_packed_mean_loss, pack_tensors
from ml_utils.utils import default


@dataclass
class MaskingConfig:
    """Visible/target split fractions for the flow-matching masking.

    Parameters:
        visible_keep_fraction_min: Minimum fraction of valid constituents kept visible.
        visible_keep_fraction_max: Maximum fraction of valid constituents kept visible.
        validation_keep_fraction: Fixed visible fraction used for the validation flow loss.
    """

    visible_keep_fraction_min: float = 0.7
    visible_keep_fraction_max: float = 0.7
    validation_keep_fraction: float = 0.5


@dataclass
class FlowMatchingConfig:
    """Flow-matching loss weighting.

    Parameters:
        id_loss_weight: Weight on the particle-id (one-hot) block of the velocity loss.
    """

    id_loss_weight: float = 1.0


class SetToSetFlowMatching(LightningModule, ProbePassSource):
    """Set-to-Set Flow Matching pretraining with single-token decoder conditioning.

    Args:
        encoder: Architecture of the shared `ScalarTransformer` encoder; also
            carries the CLI-linked `num_scalar_features` / `num_discrete_classes`.
        pooling: Architecture of the condensed-token pooling head.
        decoder: Architecture of the flow-matching decoder.
        masking: Visible/target split fractions.
        flow: Flow-matching loss weighting.
        view_augmentation: Accepted for the shared `SSLPretrainCLI` interface,
            not used by this method - view construction here is controlled by
            `masking` instead.
        probe: Frozen-representation classification probe hyperparameters.
        lightning_config: Optimizer and scheduler configuration.
    """

    def __init__(
        self,
        encoder: ScalarTransformerEncoderConfig | None = None,
        pooling: PoolingConfig | None = None,
        decoder: FlowDecoderConfig | None = None,
        masking: MaskingConfig | None = None,
        flow: FlowMatchingConfig | None = None,
        view_augmentation: ViewAugmentationConfig | None = None,
        probe: ProbeConfig | None = None,
        lightning_config: LightningConfig | None = None,
    ) -> None:
        del view_augmentation
        super().__init__()
        encoder = default(encoder, ScalarTransformerEncoderConfig())
        pooling = default(pooling, PoolingConfig())
        decoder = default(decoder, FlowDecoderConfig())
        self._masking = default(masking, MaskingConfig())
        self._flow = default(flow, FlowMatchingConfig())
        probe = default(probe, ProbeConfig())
        self._probe_config = probe
        self._lightning_config = default(lightning_config, LightningConfig())

        if not encoder.use_particle_id:
            raise ValueError("SetToSetFlowMatching reconstructs particle IDs, so encoder.use_particle_id must be True.")
        self._num_discrete_classes = encoder.num_discrete_classes
        self._flow_dim = encoder.num_scalar_features + encoder.num_discrete_classes

        self._encoder_backbone, self._pooling_head = build_scalar_encoder_and_pooling(
            encoder, pooling
        )
        self._decoder = build_flow_decoder(
            decoder,
            flow_dim=self._flow_dim,
            condition_dim=pooling.embedding_dim,
        )
        self._probe = RepresentationProbe(pooling.embedding_dim, probe)

    @override
    def training_step(self, batch: ParTBatch, batch_idx: int) -> Tensor:
        compute_probe = (
            self._probe.enabled
            and int(self.global_step) % self._probe_config.update_every_n == 0
        )
        outputs = self._shared_step(batch, compute_probe=compute_probe)
        self.log(
            "train/loss", outputs["loss"], on_step=True, on_epoch=True, prog_bar=True
        )
        self.log("train/loss_flow", outputs["loss_flow"], on_step=True)
        if "probe_result" in outputs:
            self._probe.log_train(self, outputs["probe_result"], outputs["labels"])
        return outputs["loss"]

    @override
    def probe_pass(self, batch: ParTBatch) -> Tensor | None:
        outputs = self._shared_step(
            batch,
            compute_probe=True,
            keep_fraction=self._masking.validation_keep_fraction,
        )
        return outputs.get("labels")

    @override
    def validation_step(self, batch: ParTBatch, batch_idx: int) -> Tensor:
        outputs = self._shared_step(
            batch,
            compute_probe=self._probe.enabled,
            keep_fraction=self._masking.validation_keep_fraction,
        )
        self.log(
            "val/loss", outputs["loss"], on_step=True, on_epoch=True, prog_bar=True
        )
        self.log("val/loss_flow", outputs["loss_flow"], on_step=True, on_epoch=True)
        if "probe_result" in outputs:
            self._probe.log_val(self, outputs["probe_result"], outputs["labels"])
        return outputs["loss"]

    @override
    def configure_optimizers(self) -> Any:
        return configure_optimizer_standard(self, self._lightning_config)

    def _shared_step(
        self,
        batch: ParTBatch,
        compute_probe: bool,
        keep_fraction: float | None = None,
    ) -> dict[str, Any]:
        """Split visible/target, run the flow-matching objective, optionally probe."""
        scalar_batch = preprocess_scalar_batch(batch)
        tracks, track_ids, mask, labels = (
            scalar_batch.tracks,
            scalar_batch.track_ids,
            scalar_batch.mask,
            scalar_batch.labels,
        )

        visible_mask, target_mask = self._split_visible_target(mask, keep_fraction)
        keep_jet = (visible_mask.sum(dim=1) >= 1) & (target_mask.sum(dim=1) >= 1)
        if not bool(keep_jet.any()):
            zero = th.zeros((), device=self.device, requires_grad=True)
            return {"loss": zero, "loss_flow": zero.detach()}

        tracks, track_ids, mask, labels = (
            tracks[keep_jet],
            track_ids[keep_jet],
            mask[keep_jet],
            labels[keep_jet],
        )
        visible_mask, target_mask = visible_mask[keep_jet], target_mask[keep_jet]

        condensed = self._encode_and_condense(tracks, track_ids, visible_mask)
        loss_flow = self._flow_matching_loss(tracks, track_ids, target_mask, condensed)

        outputs: dict[str, Any] = {"loss": loss_flow, "loss_flow": loss_flow.detach()}
        if compute_probe:
            with th.no_grad():
                condensed_full = self._encode_and_condense(tracks, track_ids, mask)
            probe_result = self._probe(condensed_full, labels)
            outputs["loss"] = loss_flow + self._probe.loss_weight * (
                probe_result["loss_linear"] + probe_result["loss_mlp"]
            )
            outputs["probe_result"] = probe_result
            outputs["labels"] = labels
        return outputs

    def _split_visible_target(
        self, mask: Tensor, keep_fraction: float | None
    ) -> tuple[Tensor, Tensor]:
        """Sample the visible keep-mask and derive the complementary target mask."""
        keep_min = (
            keep_fraction
            if keep_fraction is not None
            else self._masking.visible_keep_fraction_min
        )
        keep_max = (
            keep_fraction
            if keep_fraction is not None
            else self._masking.visible_keep_fraction_max
        )
        visible_mask = sample_view_keep_masks(mask, 1, keep_min, keep_max)[0]
        target_mask = mask & ~visible_mask
        return visible_mask, target_mask

    def _encode_and_condense(
        self, tracks: Tensor, track_ids: Tensor, keep_mask: Tensor
    ) -> Tensor:
        """Encode the kept constituents and pool them into one per-jet vector."""
        cu_seqlens, (packed_tracks, packed_ids) = pack_tensors(
            keep_mask, tracks, track_ids
        )
        cu_seqlens = cu_seqlens.to(th.int32)
        packed_h_s, _ = self._encoder_backbone(
            packed_tracks, packed_ids, None, cu_seqlens
        )
        return self._pooling_head(packed_h_s, cu_seqlens)

    def _flow_matching_loss(
        self,
        tracks: Tensor,
        track_ids: Tensor,
        target_mask: Tensor,
        condensed: Tensor,
    ) -> Tensor:
        """Conditional-flow-matching velocity MSE over the masked constituents."""
        cu_seqlens_target, (packed_scalars, packed_ids) = pack_tensors(
            target_mask, tracks.float(), track_ids
        )
        cu_seqlens_target = cu_seqlens_target.to(th.int32)
        one_hot_ids = F.one_hot(packed_ids, self._num_discrete_classes).float()
        clean = th.cat([packed_scalars, one_hot_ids], dim=-1)

        noise = th.randn_like(clean)
        time = th.sigmoid(th.randn(clean.shape[0], device=clean.device))
        noised = (1.0 - time[:, None]) * clean + time[:, None] * noise
        velocity_target = noise - clean

        velocity_pred = self._decoder(noised, time, condensed, cu_seqlens_target)

        num_scalars = self._flow_dim - self._num_discrete_classes
        scalar_se = (
            (velocity_pred[:, :num_scalars] - velocity_target[:, :num_scalars])
            .square()
            .mean(dim=-1)
        )
        id_se = (
            (velocity_pred[:, num_scalars:] - velocity_target[:, num_scalars:])
            .square()
            .mean(dim=-1)
        )
        scalar_loss = get_packed_mean_loss(scalar_se, cu_seqlens_target)
        id_loss = get_packed_mean_loss(id_se, cu_seqlens_target)
        return scalar_loss + self._flow.id_loss_weight * id_loss
