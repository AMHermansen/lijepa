"""RINO self-supervised pretraining with a `ScalarTransformer` encoder."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, override

import torch as th
from lightning import LightningModule
from lightning.pytorch.utilities.types import STEP_OUTPUT
from torch import Tensor

from lijepa.ssl.augmentations import (
    ViewAugmentationConfig,
    apply_ibot_particle_masking,
    construct_augmented_views,
    sample_ibot_particle_masks,
)
from lijepa.ssl.rino.dino_losses import DINOLoss, DINOLossConfig
from lijepa.ssl.probe_pass import ProbePassSource
from lijepa.ssl.representation_probe import ProbeConfig, RepresentationProbe
from lijepa.ssl.module_configs import PoolingConfig, ScalarTransformerEncoderConfig
from lijepa.data.part_feature_dataset import ParTBatch
from lijepa.encoders.pooling_head import PoolingHead
from lijepa.encoders.pretrained_encoder_backbone import PretrainedEncoderBackbone
from lijepa.encoders.scalar_encoder_factory import build_scalar_encoder_and_pooling
from lijepa.ssl.rino.dino_head import DINOHead, DINOHeadConfig
from lijepa.ssl.ssl_batch_utils import preprocess_lorentz_batch
from ml_utils.lightning_utils import LightningConfig, configure_optimizer_standard
from ml_utils.torch_utils import (
    cosine_schedule_value,
    ema_update_,
    get_masked_cu_seqlens,
    get_packed_mean_loss,
    koleo_loss,
    pack_tensors,
)
from ml_utils.utils import default


_STUDENT_PROBE_SUFFIX = "_student"


@dataclass
class IBOTMaskingConfig:
    """iBOT particle-masking hyperparameters.

    Parameters:
        mask_ratio: Fraction of the original (unclustered) view's valid
            particles zeroed in place for the student's copy only.
    """

    mask_ratio: float = 0.3


@dataclass
class RINOLossConfig:
    """DINO/iBOT/KoLeo loss combination and teacher-temperature schedule.

    Parameters:
        dino_weight: Weight on the pooled/CLS-level DINO loss.
        ibot_weight: Weight on the per-particle iBOT loss.
        koleo_weight: Weight on the KoLeo anti-collapse regularizer.
        student_temp: Fixed temperature scaling the student's logits, shared
            by the DINO and iBOT losses.
        teacher_temp_start: Teacher temperature at `step=0`.
        teacher_temp_end: Teacher temperature from `step=teacher_temp_warmup_steps`
            onward.
        teacher_temp_warmup_steps: Length, in steps, of the cosine warmup
            from `teacher_temp_start` to `teacher_temp_end`.
        sinkhorn_iters: Number of Sinkhorn-Knopp normalization iterations
            used to center the teacher's logits, shared by the DINO and
            iBOT losses.
        collapse_check_step: Training step at which training raises if the DINO
            loss sits at the uniform-prediction value `ln(output_dim)`, which a
            collapsed teacher produces. None disables the check.
        collapse_tolerance: Absolute distance to `ln(output_dim)` below which
            the DINO loss counts as collapsed.
    """

    dino_weight: float = 1.0
    ibot_weight: float = 1.0
    koleo_weight: float = 1.0
    student_temp: float = 0.10
    teacher_temp_start: float = 0.04
    teacher_temp_end: float = 0.07
    teacher_temp_warmup_steps: int = 80000
    sinkhorn_iters: int = 3
    collapse_check_step: int | None = 5000
    collapse_tolerance: float = 0.05


@dataclass
class TeacherMomentumConfig:
    """EMA teacher-momentum cosine schedule.

    Parameters:
        start: Momentum at `step=0`.
        end: Momentum from `step=total_steps` onward.
        total_steps: Length, in steps, of the cosine ramp from `start` to
            `end` - matches `LightningConfig`'s `scheduler_kwargs.total_steps`
            convention: passed explicitly via config, never read from
            `self.trainer.max_steps` (which can be `-1`/unset).
    """

    start: float = 0.992
    end: float = 1.0
    total_steps: int = 400000


def dino_view_pairs(
    num_teacher_views: int, num_student_views: int
) -> list[tuple[int, int]]:
    """Lists the (teacher view, student view) pairs the DINO loss sums over.

    Teacher views are ordered [global views..., original view] and student
    views [global views..., local views..., original view]. The global views
    and the original view are shared between the two sets (same input,
    different network weights), so each teacher view is excluded from the pair
    with its own student counterpart.

    Args:
        num_teacher_views: Number of teacher views (global views plus the original).
        num_student_views: Number of student views (global, local and the original).

    Returns:
        Ordered (teacher_index, student_index) pairs with the self-pairs removed.
    """
    self_pair_student_index = [*range(num_teacher_views - 1), num_student_views - 1]
    return [
        (teacher_index, student_index)
        for teacher_index in range(num_teacher_views)
        for student_index in range(num_student_views)
        if student_index != self_pair_student_index[teacher_index]
    ]


class RINO(LightningModule, ProbePassSource):
    """RINO: DINO/iBOT/KoLeo teacher-student pretraining on a `ScalarTransformer` encoder.

    Uses the same encoder and pooling construction as
    `lijepa.ssl.lejepa.lejepa_scalar_transformer_module.ScalarTransformerLeJEPA`
    (both go through `build_scalar_encoder_and_pooling`), so LeJEPA and RINO can
    be compared with the encoder architecture held fixed. The student is trained;
    the teacher is a frozen EMA copy of the student's encoder, pooling head and
    DINO/iBOT heads.

    Args:
        encoder: Architecture of the `ScalarTransformer` encoder; also controls
            the `num_scalar_features`/`num_discrete_classes` input dimensions
            (auto-linked from the data module by the CLI).
        pooling: Architecture of the class-attention pooling head and the
            resulting per-jet embedding dimensionality.
        view_augmentation: Controls how the `num_views` sampled views are
            constructed - same type and semantics as the LeJEPA family (see
            `lijepa.ssl.augmentations.ViewAugmentationConfig`), so an SSL-method
            comparison can hold the augmentation recipe fixed. The last view
            is always the "original" view (see `num_global_views`).
        num_global_views: How many of `view_augmentation.num_views` sampled
            views are also shown to the teacher ("global" views); the
            remaining views up to the last are student-only ("local"). Must
            leave room for at least one local view and the trailing
            "original" view (`num_global_views + 2 <= view_augmentation.num_views`).
        ibot_masking: iBOT particle-masking hyperparameters.
        dino_head: Architecture of the pooled/CLS-level DINO head.
        ibot_head: Architecture of the per-particle iBOT head.
        loss: DINO/iBOT/KoLeo loss weights and the teacher-temperature
            schedule.
        teacher_momentum: EMA teacher-momentum schedule.
        probe: Classification probe hyperparameters; one probe pair (linear and
            MLP) is trained on the teacher's pooled embedding (metric names
            `*/acc_probe_{linear,mlp}`) and one on the student's
            (`*/acc_probe_{linear,mlp}_student`).
        lightning_config: Optimizer and scheduler configuration.
    """

    # The teacher is deep-copied from the student by `_setup_teacher`; declared
    # here so type checking sees concrete types rather than nn.Module's generic
    # Tensor|Module attribute-access type.
    _student_backbone: PretrainedEncoderBackbone
    _student_pooling_head: PoolingHead
    _encoder_backbone: PretrainedEncoderBackbone
    _pooling_head: PoolingHead
    _teacher_dino_head: DINOHead
    _teacher_ibot_head: DINOHead

    def __init__(
        self,
        encoder: ScalarTransformerEncoderConfig | None = None,
        pooling: PoolingConfig | None = None,
        view_augmentation: ViewAugmentationConfig | None = None,
        num_global_views: int = 4,
        ibot_masking: IBOTMaskingConfig | None = None,
        dino_head: DINOHeadConfig | None = None,
        ibot_head: DINOHeadConfig | None = None,
        loss: RINOLossConfig | None = None,
        teacher_momentum: TeacherMomentumConfig | None = None,
        probe: ProbeConfig | None = None,
        lightning_config: LightningConfig | None = None,
    ) -> None:
        super().__init__()
        encoder = default(encoder, ScalarTransformerEncoderConfig())
        pooling = default(pooling, PoolingConfig())
        view_augmentation = default(
            view_augmentation,
            ViewAugmentationConfig(
                collinear_fill=False, lorentz_boost_sigma=0.3, lorentz_rotation=True
            ),
        )
        ibot_masking = default(ibot_masking, IBOTMaskingConfig())
        loss = default(loss, RINOLossConfig())
        teacher_momentum = default(teacher_momentum, TeacherMomentumConfig())
        probe = default(probe, ProbeConfig())
        if num_global_views + 2 > view_augmentation.num_views:
            raise ValueError(
                "num_global_views must leave room for at least one local view and "
                f"the trailing original view (got num_global_views={num_global_views}, "
                f"view_augmentation.num_views={view_augmentation.num_views})."
            )
        self._encoder_config = encoder
        self._pooling_config = pooling
        self._view_augmentation = view_augmentation
        self._num_global_views = num_global_views
        self._ibot_masking = ibot_masking
        self._loss_config = loss
        self._teacher_momentum_config = teacher_momentum
        self._probe_config = probe
        self._lightning_config = default(lightning_config, LightningConfig())
        self._4momentum_scale = 30.0

        pooled_embedding_dim = pooling.embedding_dim
        self._dino_output_dim = default(dino_head, DINOHeadConfig()).output_dim
        self._student_dino_head = DINOHead(pooled_embedding_dim, dino_head)
        self._student_ibot_head = DINOHead(encoder.scalar_dim, ibot_head)
        self._dino_loss = DINOLoss(
            DINOLossConfig(
                student_temp=loss.student_temp, sinkhorn_iters=loss.sinkhorn_iters
            )
        )
        self._ibot_loss = DINOLoss(
            DINOLossConfig(
                student_temp=loss.student_temp, sinkhorn_iters=loss.sinkhorn_iters
            )
        )

        self._teacher_probe = RepresentationProbe(pooled_embedding_dim, probe)
        self._student_probe = RepresentationProbe(
            pooled_embedding_dim, probe, metric_suffix=_STUDENT_PROBE_SUFFIX
        )

        self._student_backbone, self._student_pooling_head = (
            self._build_encoder_and_pooling()
        )
        self._setup_teacher()

    def _build_encoder_and_pooling(
        self,
    ) -> tuple[PretrainedEncoderBackbone, PoolingHead]:
        """Construct one (backbone, pooling_head) pair for the trainable student."""
        return build_scalar_encoder_and_pooling(
            self._encoder_config, self._pooling_config
        )

    def _setup_teacher(self) -> None:
        """Deep-copy the student's submodules into a frozen EMA teacher.

        Builds `self._encoder_backbone`/`self._pooling_head` (named to match
        `encoder_finetuner.py`'s checkpoint-loading prefixes) and
        `self._teacher_dino_head`/`self._teacher_ibot_head`, all frozen.
        """
        self._encoder_backbone = copy.deepcopy(self._student_backbone)
        self._pooling_head = copy.deepcopy(self._student_pooling_head)
        self._teacher_dino_head = copy.deepcopy(self._student_dino_head)
        self._teacher_ibot_head = copy.deepcopy(self._student_ibot_head)
        for module in (
            self._encoder_backbone,
            self._pooling_head,
            self._teacher_dino_head,
            self._teacher_ibot_head,
        ):
            module.requires_grad_(False)

    @override
    def on_train_batch_end(
        self, outputs: STEP_OUTPUT, batch: Any, batch_idx: int
    ) -> None:
        """EMA-update the teacher's submodules from the student's, after the optimizer step."""
        momentum = cosine_schedule_value(
            self.global_step,
            self._teacher_momentum_config.total_steps,
            self._teacher_momentum_config.start,
            self._teacher_momentum_config.end,
        )
        ema_update_(self._encoder_backbone, self._student_backbone, momentum)
        ema_update_(self._pooling_head, self._student_pooling_head, momentum)
        ema_update_(self._teacher_dino_head, self._student_dino_head, momentum)
        ema_update_(self._teacher_ibot_head, self._student_ibot_head, momentum)
        self.log("train/teacher_momentum", momentum, on_step=True)

    def _current_teacher_temp(self) -> float:
        return cosine_schedule_value(
            self.global_step,
            self._loss_config.teacher_temp_warmup_steps,
            self._loss_config.teacher_temp_start,
            self._loss_config.teacher_temp_end,
        )

    @staticmethod
    def _validate_subjet_precompute(
        subjet_labels: Tensor | None,
        subjet_counts: list[int] | None,
        wanted_counts: list[int],
    ) -> None:
        """Raises unless the data module precomputed every count `recluster_subjet_counts` needs."""
        if subjet_labels is None or subjet_counts is None:
            raise ValueError(
                "view_augmentation.recluster_subjet_counts is set, which requires "
                "the data module to precompute subjet_labels (set "
                "data.subjet_counts to include every count it lists)."
            )
        missing = set(wanted_counts) - set(subjet_counts)
        if missing:
            raise ValueError(
                f"data.subjet_counts is missing {sorted(missing)}, required by "
                "view_augmentation.recluster_subjet_counts."
            )

    @staticmethod
    def _pack_view_group(
        tracks_vb: Tensor,
        ids_vb: Tensor,
        keep_masks: Tensor,
        batch_size: int,
        start_view: int,
        end_view: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Packs views `[start_view, end_view)` of a `(num_views * B, N, ...)` view-batch.

        Returns:
            Tuple of (cu_seqlens, packed_tracks, packed_ids) over the
            `((end_view - start_view) * B)` pseudo-batch of views.
        """
        rows = slice(start_view * batch_size, end_view * batch_size)
        cu_seqlens, (packed_tracks, packed_ids) = pack_tensors(
            keep_masks[rows], tracks_vb[rows], ids_vb[rows]
        )
        return cu_seqlens.to(th.int32), packed_tracks, packed_ids

    @staticmethod
    def _run_backbone_and_pool(
        backbone: PretrainedEncoderBackbone,
        pooling_head: PoolingHead,
        packed_tracks: Tensor,
        packed_ids: Tensor,
        cu_seqlens: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Run one encoder + pooling forward pass.

        Returns:
            Tuple of (packed_h_s, pooled): encoder per-particle scalar
            output, shape (total_valid, scalar_dim), and the pooled per-jet
            embedding, shape (B, embedding_dim).
        """
        packed_h_s, _packed_h_v = backbone(packed_tracks, packed_ids, None, cu_seqlens)
        pooled = pooling_head(packed_h_s, cu_seqlens)
        return packed_h_s, pooled

    def _compute_dino_loss(
        self, teacher_dino_all: Tensor, student_dino_all: Tensor, teacher_temp: float
    ) -> Tensor:
        """Cross-entropy over every (teacher view, student view) pair, excluding self-pairs.

        `teacher_dino_all` is ordered [global views..., original view];
        `student_dino_all` is ordered [global views..., local views...,
        original view] - the global views and the original view are shared
        between the two sets (same input, different network weights), and
        those matching pairs are excluded from the sum.

        Args:
            teacher_dino_all: Teacher DINO-head logits per view. Shape
                (num_teacher_views, B, output_dim).
            student_dino_all: Student DINO-head logits per view. Shape
                (num_student_views, B, output_dim).
            teacher_temp: Current teacher temperature.

        Returns:
            Scalar loss: mean cross-entropy over all valid pairs and the batch.
        """
        num_teacher_views = teacher_dino_all.shape[0]
        num_student_views = student_dino_all.shape[0]
        teacher_targets = [
            self._dino_loss.teacher_targets(teacher_dino_all[teacher_index], teacher_temp)
            for teacher_index in range(num_teacher_views)
        ]
        pair_losses: list[Tensor] = [
            self._dino_loss(
                student_dino_all[student_index], teacher_targets[teacher_index]
            ).mean()
            for teacher_index, student_index in dino_view_pairs(
                num_teacher_views, num_student_views
            )
        ]
        return th.stack(pair_losses).mean()

    def _compute_ibot_loss(
        self,
        teacher_ibot_logits: Tensor,
        student_ibot_logits: Tensor,
        cu_seqlens: Tensor,
        packed_particle_mask: Tensor,
        teacher_temp: float,
    ) -> Tensor:
        """Per-jet-mean, then batch-mean, cross-entropy over masked-particle positions.

        Args:
            teacher_ibot_logits: Teacher iBOT-head logits at masked
                positions. Shape (num_masked_total, output_dim).
            student_ibot_logits: Student iBOT-head logits at the same
                positions. Shape (num_masked_total, output_dim).
            cu_seqlens: Cumulative sequence lengths of the (unmasked) packed
                original view. Shape (B+1,).
            packed_particle_mask: Bool mask marking the masked positions
                within that same packed original view. Shape (total_valid,).
            teacher_temp: Current teacher temperature.

        Returns:
            Scalar loss.
        """
        teacher_targets = self._ibot_loss.teacher_targets(
            teacher_ibot_logits, teacher_temp
        )
        per_token_ce = self._ibot_loss(student_ibot_logits, teacher_targets)
        masked_cu_seqlens = get_masked_cu_seqlens(cu_seqlens, packed_particle_mask)
        return get_packed_mean_loss(per_token_ce, masked_cu_seqlens)

    def _probe_both_branches(
        self,
        teacher_pooled: Tensor,
        student_pooled: Tensor,
        labels: Tensor,
    ) -> dict[str, Any]:
        """Run the teacher and student probes on detached pooled embeddings.

        Args:
            teacher_pooled: Teacher pooled embedding of the clean view. Shape (B, embedding_dim).
            student_pooled: Student pooled embedding of the same clean view. Shape (B, embedding_dim).
            labels: Per-jet class labels. Shape (B,).

        Returns:
            Dict with the teacher `ProbeResult` under `teacher_probe`, the student one under
            `student_probe`, the labels under `probe_labels` and the weighted summed probe loss
            of both branches under `loss_probe`.
        """
        teacher_result = self._teacher_probe(teacher_pooled.detach(), labels)
        student_result = self._student_probe(student_pooled.detach(), labels)
        loss_probe = self._probe_config.loss_weight * sum(
            result["loss_linear"] + result["loss_mlp"]
            for result in (teacher_result, student_result)
        )
        return {
            "teacher_probe": teacher_result,
            "student_probe": student_result,
            "probe_labels": labels,
            "loss_probe": loss_probe,
        }

    def _shared_train_step(
        self, batch: ParTBatch, compute_probe: bool
    ) -> dict[str, Any]:
        """Run one RINO training forward pass: build views, run teacher/student, compute losses."""
        lorentz_batch = preprocess_lorentz_batch(batch, self._4momentum_scale)
        tracks = lorentz_batch.tracks
        track_ids = lorentz_batch.track_ids
        lab_4mom = lorentz_batch.lab_4mom_scaled
        lab_4mom_f32 = lorentz_batch.lab_4mom_f32
        mask = lorentz_batch.mask
        labels = lorentz_batch.labels
        jet_axis = lorentz_batch.jet_axis

        if mask.shape[0] == 0:
            zero = th.zeros(1, device=tracks.device, requires_grad=True).squeeze()
            return {
                "loss": zero,
                "loss_ssl": zero,
                "loss_dino": zero,
                "loss_ibot": zero,
                "loss_koleo": zero,
            }

        subjet_labels = batch.get("subjet_labels")
        if self._view_augmentation.recluster_subjet_counts:
            self._validate_subjet_precompute(
                subjet_labels,
                batch.get("subjet_counts"),
                self._view_augmentation.recluster_subjet_counts,
            )

        batch_size = mask.shape[0]
        tracks_vb, ids_vb, _mom_vb, _mom_f32_vb, keep_masks, num_views = (
            construct_augmented_views(
                self._view_augmentation,
                tracks,
                track_ids,
                lab_4mom,
                lab_4mom_f32,
                mask,
                batch["csts_names"],
                jet_axis,
                self._4momentum_scale,
                subjet_labels,
                use_masked_views=True,
            )
        )
        num_global_views = self._num_global_views
        original_view = num_views - 1
        num_local_views = original_view - num_global_views

        cu_seqlens_global, packed_tracks_global, packed_ids_global = (
            self._pack_view_group(
                tracks_vb, ids_vb, keep_masks, batch_size, 0, num_global_views
            )
        )
        cu_seqlens_local, packed_tracks_local, packed_ids_local = self._pack_view_group(
            tracks_vb, ids_vb, keep_masks, batch_size, num_global_views, original_view
        )

        original_rows = slice(original_view * batch_size, num_views * batch_size)
        original_tracks = tracks_vb[original_rows]
        original_ids = ids_vb[original_rows]
        original_mask = keep_masks[original_rows]
        particle_mask = sample_ibot_particle_masks(
            original_mask, self._ibot_masking.mask_ratio
        )
        masked_tracks = apply_ibot_particle_masking(original_tracks, particle_mask)

        cu_seqlens_original, (packed_tracks_clean, packed_ids_original) = pack_tensors(
            original_mask, original_tracks, original_ids
        )
        _, (packed_tracks_masked,) = pack_tensors(original_mask, masked_tracks)
        _, (packed_particle_mask,) = pack_tensors(
            original_mask, particle_mask.unsqueeze(-1)
        )
        packed_particle_mask = packed_particle_mask.squeeze(-1)
        cu_seqlens_original = cu_seqlens_original.to(th.int32)

        teacher_temp = self._current_teacher_temp()

        with th.no_grad():
            teacher_pooled_global = self._run_backbone_and_pool(
                self._encoder_backbone,
                self._pooling_head,
                packed_tracks_global,
                packed_ids_global,
                cu_seqlens_global,
            )[1]
            teacher_dino_logits_global = self._teacher_dino_head(
                teacher_pooled_global
            ).reshape(num_global_views, batch_size, -1)
            teacher_h_s_original, teacher_pooled_original = self._run_backbone_and_pool(
                self._encoder_backbone,
                self._pooling_head,
                packed_tracks_clean,
                packed_ids_original,
                cu_seqlens_original,
            )
            teacher_dino_logits_original = self._teacher_dino_head(
                teacher_pooled_original
            )
            teacher_ibot_logits = self._teacher_ibot_head(
                teacher_h_s_original[packed_particle_mask]
            )

        teacher_dino_all = th.cat(
            [teacher_dino_logits_global, teacher_dino_logits_original.unsqueeze(0)],
            dim=0,
        )

        _student_h_s_global, student_pooled_global = self._run_backbone_and_pool(
            self._student_backbone,
            self._student_pooling_head,
            packed_tracks_global,
            packed_ids_global,
            cu_seqlens_global,
        )
        student_dino_logits_global = self._student_dino_head(
            student_pooled_global
        ).reshape(num_global_views, batch_size, -1)
        _student_h_s_local, student_pooled_local = self._run_backbone_and_pool(
            self._student_backbone,
            self._student_pooling_head,
            packed_tracks_local,
            packed_ids_local,
            cu_seqlens_local,
        )
        student_dino_logits_local = self._student_dino_head(
            student_pooled_local
        ).reshape(num_local_views, batch_size, -1)
        student_h_s_original, student_pooled_original = self._run_backbone_and_pool(
            self._student_backbone,
            self._student_pooling_head,
            packed_tracks_masked,
            packed_ids_original,
            cu_seqlens_original,
        )
        student_dino_logits_original = self._student_dino_head(student_pooled_original)
        student_ibot_logits = self._student_ibot_head(
            student_h_s_original[packed_particle_mask]
        )

        student_dino_all = th.cat(
            [
                student_dino_logits_global,
                student_dino_logits_local,
                student_dino_logits_original.unsqueeze(0),
            ],
            dim=0,
        )

        loss_dino = self._compute_dino_loss(
            teacher_dino_all, student_dino_all, teacher_temp
        )
        loss_ibot = self._compute_ibot_loss(
            teacher_ibot_logits,
            student_ibot_logits,
            cu_seqlens_original,
            packed_particle_mask,
            teacher_temp,
        )
        loss_koleo = koleo_loss(student_pooled_global)

        loss = (
            self._loss_config.dino_weight * loss_dino
            + self._loss_config.ibot_weight * loss_ibot
            + self._loss_config.koleo_weight * loss_koleo
        )
        losses: dict[str, Any] = {
            "loss": loss,
            "loss_ssl": loss,
            "loss_dino": loss_dino,
            "loss_ibot": loss_ibot,
            "loss_koleo": loss_koleo,
        }

        if compute_probe and self._teacher_probe.enabled:
            with th.no_grad():
                _student_h_s_clean, student_pooled_clean = self._run_backbone_and_pool(
                    self._student_backbone,
                    self._student_pooling_head,
                    packed_tracks_clean,
                    packed_ids_original,
                    cu_seqlens_original,
                )
            probe_outputs = self._probe_both_branches(
                teacher_pooled_original, student_pooled_clean, labels
            )
            losses.update(probe_outputs)
            losses["loss"] = losses["loss"] + probe_outputs["loss_probe"]

        return losses

    def _shared_validation_step(self, batch: ParTBatch) -> dict[str, Any]:
        """Run teacher and student on a single clean full-sequence view; probe-only, no SSL loss."""
        lorentz_batch = preprocess_lorentz_batch(batch, self._4momentum_scale)
        tracks, track_ids, mask, labels = (
            lorentz_batch.tracks,
            lorentz_batch.track_ids,
            lorentz_batch.mask,
            lorentz_batch.labels,
        )
        if mask.shape[0] == 0 or not self._teacher_probe.enabled:
            zero = th.zeros(1, device=tracks.device, requires_grad=True).squeeze()
            return {"loss": zero}

        cu_seqlens, (packed_tracks, packed_ids) = pack_tensors(mask, tracks, track_ids)
        with th.no_grad():
            _teacher_h_s, teacher_pooled = self._run_backbone_and_pool(
                self._encoder_backbone,
                self._pooling_head,
                packed_tracks,
                packed_ids,
                cu_seqlens.to(th.int32),
            )
            _student_h_s, student_pooled = self._run_backbone_and_pool(
                self._student_backbone,
                self._student_pooling_head,
                packed_tracks,
                packed_ids,
                cu_seqlens.to(th.int32),
            )
        probe_outputs = self._probe_both_branches(
            teacher_pooled, student_pooled, labels
        )
        return {"loss": probe_outputs["loss_probe"], **probe_outputs}

    @override
    def training_step(self, batch: ParTBatch, batch_idx: int) -> Tensor:
        compute_probe: bool = (
            self._teacher_probe.enabled
            and int(self.global_step) % self._probe_config.update_every_n == 0
        )
        losses = self._shared_train_step(batch, compute_probe=compute_probe)
        self._raise_on_dino_collapse(losses["loss_dino"])
        self.log(
            "train/loss", losses["loss"], on_step=True, on_epoch=True, prog_bar=True
        )
        self.log("train/loss_ssl", losses["loss_ssl"], on_step=True)
        self.log("train/loss_dino", losses["loss_dino"], on_step=True)
        self.log("train/loss_ibot", losses["loss_ibot"], on_step=True)
        self.log("train/loss_koleo", losses["loss_koleo"], on_step=True)
        if "teacher_probe" in losses:
            self._teacher_probe.log_train(
                self, losses["teacher_probe"], losses["probe_labels"]
            )
            self._student_probe.log_train(
                self, losses["student_probe"], losses["probe_labels"]
            )
        return losses["loss"]

    @override
    def probe_pass(self, batch: ParTBatch) -> Tensor | None:
        return self._shared_validation_step(batch).get("probe_labels")

    @override
    def validation_step(self, batch: ParTBatch, batch_idx: int) -> Tensor:
        losses = self._shared_validation_step(batch)
        self.log("val/loss", losses["loss"], on_step=True, on_epoch=True, prog_bar=True)
        if "teacher_probe" in losses:
            self._teacher_probe.log_val(
                self, losses["teacher_probe"], losses["probe_labels"]
            )
            self._student_probe.log_val(
                self, losses["student_probe"], losses["probe_labels"]
            )
        return losses["loss"]

    def _raise_on_dino_collapse(self, loss_dino: Tensor) -> None:
        """Raises at `collapse_check_step` if the DINO loss equals the uniform-prediction value `ln(output_dim)`."""
        check_step = self._loss_config.collapse_check_step
        if check_step is None or int(self.global_step) != check_step:
            return
        uniform_loss = math.log(self._dino_output_dim)
        if abs(float(loss_dino) - uniform_loss) < self._loss_config.collapse_tolerance:
            raise RuntimeError(
                f"DINO loss {float(loss_dino):.4f} is at the uniform-prediction value "
                f"ln({self._dino_output_dim}) = {uniform_loss:.4f} at step {check_step}: "
                "the teacher output is collapsed to a constant. Stopping instead of training on."
            )

    @override
    def configure_optimizers(self) -> Any:
        return configure_optimizer_standard(self, self._lightning_config)
