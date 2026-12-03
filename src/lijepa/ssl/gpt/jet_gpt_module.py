"""GPT-style pretraining: autoregressive next-token prediction over VQ-VAE tokens."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, override

import torch as th
import torch.nn.functional as F
from lightning import LightningModule
from torch import Tensor
from torchmetrics import Accuracy, Metric

from lijepa.ssl.augmentations import ViewAugmentationConfig
from lijepa.ssl.gpt.gpt_backbone import ContinuousGPTBackbone
from lijepa.ssl.representation_probe import ProbeConfig
from lijepa.ssl.gpt.omnijet_tokenizer import (
    OmniJetTokenizerConfig,
    load_omnijet_tokenizer,
)
from lijepa.data.part_feature_dataset import ParTBatch
from lijepa.ssl.probe_pass import ProbePassSource
from lijepa.ssl.representation_probe import RepresentationProbe
from lijepa.ssl.ssl_batch_utils import preprocess_scalar_batch
from ml_utils.lightning_utils import LightningConfig, configure_optimizer_standard
from ml_utils.utils import default


_PT_FEATURE = "log_track_pt"
_ETA_FEATURE = "delta_eta"
_PHI_FEATURE = "delta_phi"
_IMPACT_PARAMETER_FEATURES: tuple[str, ...] = (
    "tanh_d0_val",
    "tanh_z0_val",
    "d0_err",
    "z0_err",
)


@dataclass
class GPTEncoderConfig:
    """Architecture of the causal `ScalarTransformer` GPT body.

    Parameters:
        scalar_dim: Model width.
        num_blocks: Number of transformer blocks.
        num_heads: Number of attention heads.
        max_sequence_length: Constituent cap plus two (start and end tokens).
        num_scalar_features: Continuous per-constituent input width; linked from
            `data.single_dimension` by `SSLPretrainCLI`.
        num_discrete_classes: Particle-ID embedding size; linked from
            `data.num_discrete_features` by `SSLPretrainCLI`.
    """

    scalar_dim: int = 128
    num_blocks: int = 6
    num_heads: int = 4
    max_sequence_length: int = 130
    num_scalar_features: int = 11
    num_discrete_classes: int = 8


@dataclass
class GPTObjectiveConfig:
    """Prediction targets of `JetGPT` beyond the always-on VQ-VAE next-token loss.

    Parameters:
        predict_particle_id: Add a cross-entropy head predicting each constituent's particle ID.
        predict_impact_parameters: Add an L2 regression head predicting each constituent's
            `tanh_d0_val`, `tanh_z0_val`, `d0_err` and `z0_err`.
        id_loss_weight: Weight of the particle-ID loss in the total loss.
        impact_parameter_loss_weight: Weight of the impact-parameter loss in the total loss.
    """

    predict_particle_id: bool = False
    predict_impact_parameters: bool = False
    id_loss_weight: float = 1.0
    impact_parameter_loss_weight: float = 1.0


@dataclass(frozen=True)
class GPTSequences:
    """pt-ordered constituent inputs and next-token targets for one batch."""

    token_ids: Tensor
    """Target token ids `[start, codes + 1, end]`, zero padded. Shape (B, N + 2)."""
    seq_mask: Tensor
    """Valid-position indicator over `token_ids`. Shape (B, N + 2)."""
    num_constituents: Tensor
    """Constituents kept per jet. Shape (B,)."""
    tracks: Tensor
    """Continuous features in the same order as the codes. Shape (B, N, num_scalar_features)."""
    track_ids: Tensor
    """Particle IDs in the same order as the codes. Shape (B, N)."""


class JetGPT(LightningModule, ProbePassSource):
    """Autoregressive next-token pretraining on continuous constituent inputs, with VQ-VAE token targets.

    Args:
        tokenizer: Location of the converted OmniJet-alpha VQ-VAE tokenizer state dict.
        encoder: Architecture of the GPT body, including the CLI-linked input widths.
        view_augmentation: Accepted for the shared `SSLPretrainCLI` interface,
            not used by this method - it has no notion of multiple augmented
            views.
        probe: Frozen last-token classification probe hyperparameters.
        lightning_config: Optimizer and scheduler configuration.
        objective: Auxiliary prediction targets; the default predicts VQ-VAE tokens only.
    """

    def __init__(
        self,
        tokenizer: OmniJetTokenizerConfig,
        encoder: GPTEncoderConfig | None = None,
        view_augmentation: ViewAugmentationConfig | None = None,
        probe: ProbeConfig | None = None,
        lightning_config: LightningConfig | None = None,
        objective: GPTObjectiveConfig | None = None,
    ) -> None:
        del view_augmentation
        super().__init__()
        encoder = default(encoder, GPTEncoderConfig())
        self._objective = default(objective, GPTObjectiveConfig())
        probe = default(probe, ProbeConfig())
        self._probe_config = probe
        self._lightning_config = default(lightning_config, LightningConfig())

        self._tokenizer = load_omnijet_tokenizer(tokenizer)
        self._start_token_id = 0
        self._end_token_id = self._tokenizer.num_codes + 1
        vocab_size = self._tokenizer.num_codes + 2

        self._backbone = ContinuousGPTBackbone(
            num_scalar_features=encoder.num_scalar_features,
            num_discrete_classes=encoder.num_discrete_classes,
            dim=encoder.scalar_dim,
            num_blocks=encoder.num_blocks,
            num_heads=encoder.num_heads,
            max_sequence_length=encoder.max_sequence_length,
        )
        self._next_token_head = th.nn.Linear(encoder.scalar_dim, vocab_size)
        self._probe = RepresentationProbe(encoder.scalar_dim, probe)

        self._particle_id_head: th.nn.Linear | None = None
        self._train_id_accuracy: Metric | None = None
        self._val_id_accuracy: Metric | None = None
        if self._objective.predict_particle_id:
            self._particle_id_head = th.nn.Linear(
                encoder.scalar_dim, encoder.num_discrete_classes
            )
            self._train_id_accuracy = Accuracy(
                task="multiclass", num_classes=encoder.num_discrete_classes
            )
            self._val_id_accuracy = Accuracy(
                task="multiclass", num_classes=encoder.num_discrete_classes
            )
        self._impact_parameter_head: th.nn.Linear | None = None
        if self._objective.predict_impact_parameters:
            self._impact_parameter_head = th.nn.Linear(
                encoder.scalar_dim, len(_IMPACT_PARAMETER_FEATURES)
            )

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
        self.log("train/loss_next_token", outputs["loss_next_token"], on_step=True)
        self._log_auxiliary("train", outputs, self._train_id_accuracy, on_epoch=False)
        if "probe_result" in outputs:
            self._probe.log_train(self, outputs["probe_result"], outputs["labels"])
        return outputs["loss"]

    @override
    def probe_pass(self, batch: ParTBatch) -> Tensor | None:
        return self._shared_step(batch, compute_probe=True).get("labels")

    @override
    def validation_step(self, batch: ParTBatch, batch_idx: int) -> Tensor:
        outputs = self._shared_step(batch, compute_probe=self._probe.enabled)
        self.log(
            "val/loss", outputs["loss"], on_step=True, on_epoch=True, prog_bar=True
        )
        self.log(
            "val/loss_next_token",
            outputs["loss_next_token"],
            on_step=True,
            on_epoch=True,
        )
        self._log_auxiliary("val", outputs, self._val_id_accuracy, on_epoch=True)
        if "probe_result" in outputs:
            self._probe.log_val(self, outputs["probe_result"], outputs["labels"])
        return outputs["loss"]

    @override
    def configure_optimizers(self) -> Any:
        return configure_optimizer_standard(self, self._lightning_config)

    def _shared_step(self, batch: ParTBatch, compute_probe: bool) -> dict[str, Any]:
        """Tokenize, run the causal model, compute next-token CE and the probe loss."""
        scalar_batch = preprocess_scalar_batch(batch)
        if scalar_batch.mask.shape[0] == 0:
            zero = th.zeros((), device=self.device, requires_grad=True)
            return {"loss": zero, "loss_next_token": zero.detach()}

        if self._impact_parameter_head is not None:
            _impact_parameter_columns(scalar_batch.feature_names)

        sequences = self._build_token_sequences(
            scalar_batch.tracks.float(),
            scalar_batch.track_ids,
            scalar_batch.mask,
            scalar_batch.feature_names,
        )
        hidden = self._backbone(
            sequences.tracks,
            sequences.track_ids,
            sequences.seq_mask,
            sequences.num_constituents,
        )
        logits = self._next_token_head(hidden)

        loss_next_token = self._next_token_loss(
            logits, sequences.token_ids, sequences.seq_mask
        )
        outputs: dict[str, Any] = {
            "loss": loss_next_token,
            "loss_next_token": loss_next_token.detach(),
        }
        outputs.update(
            self._auxiliary_outputs(hidden, sequences, scalar_batch.feature_names)
        )
        outputs["loss"] = loss_next_token + self._weighted_auxiliary_loss(outputs)

        if compute_probe:
            representation = ContinuousGPTBackbone.gather_positions(
                hidden, sequences.num_constituents
            ).detach()
            probe_result = self._probe(representation, scalar_batch.labels)
            outputs["loss"] = outputs["loss"] + self._probe.loss_weight * (
                probe_result["loss_linear"] + probe_result["loss_mlp"]
            )
            outputs["probe_result"] = probe_result
            outputs["labels"] = scalar_batch.labels
        return outputs

    def _auxiliary_outputs(
        self, hidden: Tensor, sequences: GPTSequences, feature_names: list[str]
    ) -> dict[str, Tensor]:
        """Particle-ID and impact-parameter losses (and ID logits/targets) for the enabled heads."""
        num_slots = sequences.tracks.shape[1]
        # Position i has attended to constituent slots < i, so hidden[:, i] predicts slot i.
        slot_hidden = hidden[:, :num_slots]
        slot_valid = th.arange(num_slots, device=hidden.device).unsqueeze(
            0
        ) < sequences.num_constituents.unsqueeze(1)
        outputs: dict[str, Tensor] = {}
        if self._particle_id_head is not None:
            id_logits = self._particle_id_head(slot_hidden[slot_valid]).float()
            id_targets = sequences.track_ids[slot_valid]
            outputs["id_logits"] = id_logits.detach()
            outputs["id_targets"] = id_targets
            outputs["loss_particle_id"] = F.cross_entropy(id_logits, id_targets)
        if self._impact_parameter_head is not None:
            columns = _impact_parameter_columns(feature_names)
            prediction = self._impact_parameter_head(slot_hidden[slot_valid]).float()
            target = sequences.tracks[..., columns][slot_valid].float()
            outputs["loss_impact_parameters"] = F.mse_loss(prediction, target)
        return outputs

    def _weighted_auxiliary_loss(self, outputs: dict[str, Any]) -> Tensor | float:
        """Weighted sum of the auxiliary losses present in `outputs`."""
        total: Tensor | float = 0.0
        if "loss_particle_id" in outputs:
            total = total + self._objective.id_loss_weight * outputs["loss_particle_id"]
        if "loss_impact_parameters" in outputs:
            total = (
                total
                + self._objective.impact_parameter_loss_weight
                * outputs["loss_impact_parameters"]
            )
        return total

    def _log_auxiliary(
        self,
        stage: str,
        outputs: dict[str, Any],
        id_accuracy: Metric | None,
        on_epoch: bool,
    ) -> None:
        """Log the auxiliary losses and the particle-ID accuracy present in `outputs`."""
        for name in ("loss_particle_id", "loss_impact_parameters"):
            if name in outputs:
                self.log(
                    f"{stage}/{name}",
                    outputs[name].detach(),
                    on_step=True,
                    on_epoch=on_epoch,
                )
        if id_accuracy is not None and "id_logits" in outputs:
            id_accuracy.update(outputs["id_logits"], outputs["id_targets"])
            self.log(
                f"{stage}/acc_particle_id", id_accuracy, on_step=False, on_epoch=True
            )

    def _build_token_sequences(
        self,
        tracks: Tensor,
        track_ids: Tensor,
        mask: Tensor,
        feature_names: list[str],
    ) -> GPTSequences:
        """Sort constituents by pt and build target tokens plus the aligned model inputs.

        The tokenizer sees only pt/eta/phi; `tracks` and `track_ids` are permuted with the
        same order and validity mask so every input position lines up with its code.
        """
        part_pt = tracks[..., feature_names.index(_PT_FEATURE)].exp()
        part_etarel = tracks[..., feature_names.index(_ETA_FEATURE)]
        part_phirel = tracks[..., feature_names.index(_PHI_FEATURE)]

        # OmniJet-alpha's tokenizer drops constituents outside its etarel/phirel
        # range cut before tokenizing; fold that into the validity mask so the
        # dropped constituents sink to the back on the pt sort and never enter
        # the token sequence.
        keep = mask & self._tokenizer.selection_mask(part_pt, part_etarel, part_phirel)
        sort_key = th.where(keep, part_pt, th.full_like(part_pt, float("-inf")))
        order = sort_key.argsort(dim=1, descending=True)
        part_pt = part_pt.gather(1, order)
        part_etarel = part_etarel.gather(1, order)
        part_phirel = part_phirel.gather(1, order)
        sorted_mask = keep.gather(1, order)
        sorted_tracks = tracks.gather(
            1, order.unsqueeze(-1).expand(-1, -1, tracks.shape[-1])
        )
        sorted_ids = track_ids.gather(1, order)

        codes = self._tokenizer.encode(part_pt, part_etarel, part_phirel, sorted_mask)
        token_ids, seq_mask, num_constituents = self._assemble_token_sequences(
            codes, sorted_mask, self._start_token_id, self._end_token_id
        )
        return GPTSequences(
            token_ids=token_ids,
            seq_mask=seq_mask,
            num_constituents=num_constituents,
            tracks=sorted_tracks,
            track_ids=sorted_ids,
        )

    @staticmethod
    def _assemble_token_sequences(
        codes: Tensor, sorted_mask: Tensor, start_token_id: int, end_token_id: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Wrap pt-ordered per-constituent codes in start/end tokens and pad.

        Args:
            codes: Codebook indices for every constituent slot (valid slots
                first, per `sorted_mask`). Shape (B, N).
            sorted_mask: Valid-constituent indicator, valid slots first. Shape (B, N).
            start_token_id: Id written at position 0 of every sequence.
            end_token_id: Id written right after each jet's last constituent.

        Returns:
            `(token_ids, seq_mask, num_constituents)` with shapes
            `(B, N + 2)`, `(B, N + 2)`, `(B,)`.
        """
        batch_size, num_slots = codes.shape
        num_constituents = sorted_mask.sum(dim=1)
        seq_len = num_slots + 2
        batch_index = th.arange(batch_size, device=codes.device)

        token_ids = th.zeros((batch_size, seq_len), dtype=th.long, device=codes.device)
        token_ids[:, 0] = start_token_id
        token_ids[:, 1 : num_slots + 1] = codes + 1
        token_ids[batch_index, num_constituents + 1] = end_token_id

        positions = th.arange(seq_len, device=codes.device)
        seq_mask = positions.unsqueeze(0) <= (num_constituents + 1).unsqueeze(1)
        token_ids = th.where(seq_mask, token_ids, th.zeros_like(token_ids))
        return token_ids, seq_mask, num_constituents

    @staticmethod
    def _next_token_loss(logits: Tensor, token_ids: Tensor, seq_mask: Tensor) -> Tensor:
        """Cross-entropy of position i predicting token i+1, over valid next-token positions."""
        predicted = logits[:, :-1]
        target = token_ids[:, 1:]
        valid = seq_mask[:, 1:]
        return F.cross_entropy(predicted[valid], target[valid])


def _impact_parameter_columns(feature_names: list[str]) -> list[int]:
    """Column indices of the impact-parameter regression targets in `tracks`."""
    missing = [name for name in _IMPACT_PARAMETER_FEATURES if name not in feature_names]
    if missing:
        raise ValueError(
            f"predict_impact_parameters needs track features {missing}; "
            "use scalar_feature_mode 'all'."
        )
    return [feature_names.index(name) for name in _IMPACT_PARAMETER_FEATURES]
