"""Shared encoder base for supervised finetuners built on a pretrained SSL encoder."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import Any, Literal, TypeAlias, override

import torch as th
from lightning import LightningModule
from torch import Tensor, nn

from lijepa.data.part_feature_dataset import ParTBatch
from lijepa.encoders.pretrained_encoder_backbone import (
    LayerGroups,
    PretrainedEncoderBackbone,
)
from ml_utils.components import MLP
from ml_utils.components.mlp import MLPBlockConfig, MLPConfig
from ml_utils.lightning_utils import LightningConfig, configure_optimizer_standard
from ml_utils.torch_utils import pack_tensors
from ml_utils.utils import default

logger = logging.getLogger(__name__)

FreezeMode: TypeAlias = Literal["none", "backbone_and_pooling"]
CheckpointBranch: TypeAlias = Literal["teacher", "student"]
HeadType: TypeAlias = Literal["mlp", "linear"]

_TEACHER_BACKBONE_PREFIX = "_encoder_backbone."
_STUDENT_BACKBONE_PREFIX = "_student_backbone."
_TEACHER_POOLING_PREFIX = "_pooling_head."
_STUDENT_POOLING_PREFIX = "_student_pooling_head."


class EncoderFineTunerBase(LightningModule):
    """Shared encoder and SSL-checkpoint loading for downstream finetuners.

    A subclass must call `_load_pretrained_weights` and `_apply_freeze_mode` at the
    end of its own `__init__`, after building any submodule they touch (e.g.
    `_pooling_head`); this base `__init__` does not call them.

    Args:
        encoder_backbone: Pretrained encoder; must match the checkpoint's architecture.
        momentum_scale: Divisor applied to raw 4-momenta; must equal the
            pretraining value.
        checkpoint_path: SSL pretraining .ckpt file. If None the encoder is
            randomly initialised.
        freeze_mode: "none" freezes nothing; "backbone_and_pooling" freezes the
            encoder and also loads and freezes the pretrained `_pooling_head.*`
            weights (needs a checkpoint that trained them and a subclass defining
            `_pooling_head`; a pooling head without parameters, such as
            `LastTokenPoolingHead`, needs none).
        lightning_config: Optimizer and LR-scheduler configuration.
        load_pretrained_pooling: Whether to load `_pooling_head.*` weights, for
            subclasses with a pooling stage; loaded weights join `backbone`.
        layer_lr_decay: Factor applied to the learning rate per pretrained layer
            group, counting down from the group nearest the task head. The task
            head keeps the unscaled rate. None uses one group.
        checkpoint_branch: Used to specify student/teacher parameters in RINO.
    """

    def __init__(
        self,
        encoder_backbone: PretrainedEncoderBackbone,
        momentum_scale: float = 30.0,
        checkpoint_path: str | None = None,
        freeze_mode: FreezeMode = "none",
        lightning_config: LightningConfig | None = None,
        load_pretrained_pooling: bool = True,
        layer_lr_decay: float | None = None,
        checkpoint_branch: CheckpointBranch = "teacher",
    ) -> None:
        super().__init__()
        if checkpoint_branch == "student" and (
            encoder_backbone.checkpoint_source_prefix != _TEACHER_BACKBONE_PREFIX
        ):
            raise ValueError(
                f"checkpoint_branch='student' needs a teacher/student checkpoint layout, "
                f"but {type(encoder_backbone).__name__} reads its weights from "
                f"{encoder_backbone.checkpoint_source_prefix!r}."
            )
        # Don't try to save nn.Modules.
        self.save_hyperparameters(ignore=["encoder_backbone", "pooling_head"])

        self._lightning_config = default(lightning_config, LightningConfig())
        self._4momentum_scale = momentum_scale
        self._encoder_backbone = encoder_backbone
        self._layer_lr_decay = layer_lr_decay
        self._load_pretrained_pooling = load_pretrained_pooling
        self._checkpoint_branch = checkpoint_branch
        self._pooling_weights_loaded = False

    # Named `backbone` for the `StagedUnfreeze` callback.
    # Rebuilt per access, never registered as a submodule, so state_dict does not
    # double-count its parameters.
    @property
    def backbone(self) -> nn.Module:
        """The pretrained modules, grouped as one unit for freezing.

        Holds the encoder, plus the pooling head when that head's weights came
        from the SSL checkpoint.

        Returns:
            An `nn.ModuleList` over the pretrained modules.
        """
        modules: list[nn.Module] = [self._encoder_backbone]
        pooling = self.pretrained_pooling
        if pooling is not None and self._pooling_weights_loaded:
            modules.append(pooling)
        return nn.ModuleList(modules)

    @property
    def pretrained_pooling(self) -> nn.Module | None:
        """The pooling module an SSL checkpoint can supply weights for.

        None for tasks with no pooling stage, which makes `load_pretrained_pooling`
        a no-op for them.

        Returns:
            The pooling module, or None when the task has none.
        """
        return None

    @property
    def pretrained_layer_groups(self) -> LayerGroups:
        """The pretrained modules as ordered parameter groups, input to output.

        The encoder's own `layer_groups()` prefixed with `encoder.`, followed by
        the pooling head as a single trailing group whenever its weights came
        from the SSL checkpoint. Together the groups hold exactly the parameters
        of `backbone`.

        Returns:
            List of (group name, parameters) in input-to-output order.
        """
        groups: LayerGroups = [
            (f"encoder.{name}", parameters)
            for name, parameters in self._encoder_backbone.layer_groups()
        ]
        pooling = self.pretrained_pooling
        if pooling is not None and self._pooling_weights_loaded:
            groups.append(("pooling", list(pooling.parameters())))
        return groups

    @override
    def configure_optimizers(self) -> Any:
        """Configure optimizer and LR scheduler.

        Returns:
            Optimizer (and optional scheduler) dict. With layer_lr_decay the
            pretrained unit forms one group per layer at geometrically decaying
            rates; otherwise every trainable parameter shares one group.
        """
        if self._layer_lr_decay is not None:
            return self._build_optimizer(self._layer_decay_param_groups())
        return configure_optimizer_standard(self, self._lightning_config)

    def _layer_decay_param_groups(self) -> list[dict[str, Any]]:
        """Applies LLRD"""
        assert self._layer_lr_decay is not None
        learning_rate = self._lightning_config.optimizer_kwargs["lr"]
        groups = self.pretrained_layer_groups

        param_groups: list[dict[str, Any]] = []
        for position, (name, parameters) in enumerate(groups):
            trainable = self._trainable(parameters)
            if not trainable:
                continue
            depth_from_head = len(groups) - position
            param_groups.append(
                {
                    "params": trainable,
                    "lr": learning_rate * self._layer_lr_decay**depth_from_head,
                    "name": name,
                }
            )
        param_groups.append(
            {
                "params": self._trainable_outside_pretrained(),
                "lr": learning_rate,
                "name": "head",
            }
        )
        return param_groups

    def _build_optimizer(self, param_groups: list[dict[str, Any]]) -> Any:
        """Instantiates the configured optimizer and scheduler over given param groups."""
        lightning_config = self._lightning_config
        optimizer_kwargs = dict(lightning_config.optimizer_kwargs)
        optimizer_kwargs.pop("lr")
        optimizer = lightning_config.optimizer_class(param_groups, **optimizer_kwargs)

        config: dict[str, Any] = {"optimizer": optimizer}
        if lightning_config.scheduler_class is not None:
            config["lr_scheduler"] = {
                "scheduler": lightning_config.scheduler_class(
                    optimizer, **lightning_config.scheduler_kwargs
                ),
                **lightning_config.scheduler_config,
            }
        return config

    def _trainable_outside_pretrained(self) -> list[nn.Parameter]:
        """Every trainable parameter that is not part of the pretrained unit."""
        pretrained_ids = {id(parameter) for parameter in self.backbone.parameters()}
        return [
            parameter
            for parameter in self.parameters()
            if parameter.requires_grad and id(parameter) not in pretrained_ids
        ]

    @staticmethod
    def _trainable(parameters: Iterable[nn.Parameter]) -> list[nn.Parameter]:
        """Filters an iterable of parameters down to the trainable ones."""
        return [parameter for parameter in parameters if parameter.requires_grad]

    @staticmethod
    def _build_task_head(
        in_features: int, out_features: int, head_type: HeadType
    ) -> nn.Module:
        """Trainable task head on the pooled embedding: an `ml_utils` `MLP` or an `nn.Linear`."""
        if head_type == "mlp":
            return MLP(
                in_features=in_features,
                out_features=out_features,
                config=MLPConfig(
                    hidden_features=in_features,
                    final_block_config=MLPBlockConfig(activation="Identity", norm=None),
                ),
            )
        return nn.Linear(in_features, out_features)

    def _preprocess_batch(
        self, batch: ParTBatch
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor]:
        """Cast float tensors to the trainer's compute dtype and scale 4-momenta.

        The compute dtype is float32 under `32-true` and bfloat16 otherwise.

        Args:
            batch: Input batch, modified in-place for float tensors.

        Returns:
            Tuple of (tracks, lab_4mom_scaled, track_ids, mask); `track_ids` is
            None for a batch without particle identification.
        """
        compute_dtype = (
            th.float32 if self.trainer.precision == "32-true" else th.bfloat16
        )
        for k, v in batch.items():
            if isinstance(v, Tensor) and v.dtype in {
                th.float16,
                th.float32,
                th.float64,
            }:
                batch[k] = v.nan_to_num(0.0).to(compute_dtype)
        lab_4mom_scaled = batch["lab_4mom"] / self._4momentum_scale
        return batch["tracks"], lab_4mom_scaled, batch.get("track_ids"), batch["mask"]

    def _project_and_pack(
        self,
        tracks: Tensor,
        track_ids: Tensor | None,
        lab_4mom: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor]:
        """Pack raw scalar/discrete/4-momentum inputs into flat sequences.

        Projection and embedding happen inside the encoder backbone; this only
        packs the raw per-track tensors.

        Args:
            tracks: Continuous track features. Shape (B, N, in_features).
            track_ids: Discrete particle-ID indices. Shape (B, N). None for a batch
                without particle identification.
            lab_4mom: Scaled lab-frame Cartesian 4-momenta. Shape (B, N, 4).
            mask: Valid-track boolean mask. Shape (B, N).

        Returns:
            Tuple of (cu_seqlens, packed_tracks, packed_ids, packed_4mom).
        """
        packed_4mom_input = lab_4mom.float()
        if track_ids is None:
            cu_seqlens, (packed_tracks, packed_4mom) = pack_tensors(
                mask, tracks, packed_4mom_input
            )
            return cu_seqlens.to(th.int32), packed_tracks, None, packed_4mom
        cu_seqlens, (packed_tracks, packed_ids, packed_4mom) = pack_tensors(
            mask, tracks, track_ids, packed_4mom_input
        )
        return cu_seqlens.to(th.int32), packed_tracks, packed_ids, packed_4mom

    def _encode_packed(
        self,
        packed_tracks: Tensor,
        packed_ids: Tensor | None,
        packed_4mom: Tensor,
        cu_seqlens: Tensor,
    ) -> tuple[Tensor, Tensor | None]:
        """Run the encoder backbone on a packed sequence.

        Args:
            packed_tracks: Packed continuous track features. Shape (N_total, in_features).
            packed_ids: Packed discrete particle-ID indices. Shape (N_total,). None for
                data without particle identification.
            packed_4mom: Packed float32 4-momenta. Shape (N_total, 4).
            cu_seqlens: Cumulative sequence lengths. Shape (B+1,) int32.

        Returns:
            Tuple of (packed_h_s, packed_h_v_or_None) from the encoder backbone.
        """
        return self._encoder_backbone(
            packed_tracks, packed_ids, packed_4mom, cu_seqlens
        )

    def _encode_batch(self, batch: ParTBatch) -> tuple[Tensor, Tensor, Tensor | None]:
        """Preprocess, pack and encode a batch into packed encoder outputs.

        Args:
            batch: Input batch, modified in-place for float tensors.

        Returns:
            Tuple of (cu_seqlens, packed_h_s, packed_h_v_or_None).
        """
        tracks, lab_4mom_scaled, track_ids, mask = self._preprocess_batch(batch)
        cu_seqlens, packed_tracks, packed_ids, packed_4mom = self._project_and_pack(
            tracks, track_ids, lab_4mom_scaled, mask
        )
        packed_h_s, packed_h_v = self._encode_packed(
            packed_tracks, packed_ids, packed_4mom, cu_seqlens
        )
        return cu_seqlens, packed_h_s, packed_h_v

    def _source_backbone_prefix(self) -> str:
        """Checkpoint key prefix of the encoder weights of the selected branch."""
        if self._checkpoint_branch == "student":
            return _STUDENT_BACKBONE_PREFIX
        return self._encoder_backbone.checkpoint_source_prefix

    def _source_pooling_prefix(self) -> str:
        """Checkpoint key prefix of the pooling weights of the selected branch."""
        if self._checkpoint_branch == "student":
            return _STUDENT_POOLING_PREFIX
        return _TEACHER_POOLING_PREFIX

    def _encoder_checkpoint_entries(
        self, source_state_dict: Mapping[str, Tensor]
    ) -> dict[str, Tensor]:
        """Encoder weights of a checkpoint, renamed to this module's `_encoder_backbone.` keys."""
        backbone = self._encoder_backbone
        source_prefix = self._source_backbone_prefix()
        return {
            f"_encoder_backbone.{key.removeprefix(source_prefix)}": value
            for key, value in source_state_dict.items()
            if key.startswith(source_prefix)
            and not key.endswith(backbone.checkpoint_ignored_suffixes)
        }

    def _load_pretrained_weights(
        self, checkpoint_path: str, freeze_mode: FreezeMode
    ) -> None:
        """Load `_encoder_backbone.*` (and, if wanted, `_pooling_head.*`) weights from an SSL checkpoint.

        Args:
            checkpoint_path: Path to the .ckpt file produced by an SSL pretraining run.
            freeze_mode: "backbone_and_pooling" forces pooling weights to be loaded.

        Raises:
            ValueError: If unexpected keys are found, if pooling weights are
                wanted but the checkpoint has no `_pooling_head.*` keys, or if a
                key this call should load is missing.
        """
        ckpt = th.load(checkpoint_path, map_location="cpu", weights_only=False)
        src_sd = ckpt["state_dict"]

        prefixes = ["_encoder_backbone."]
        wants_pooling = self._pooling_has_weights() and (
            freeze_mode == "backbone_and_pooling" or self._load_pretrained_pooling
        )
        pooling_source = self._source_pooling_prefix()
        if wants_pooling:
            if not any(key.startswith(pooling_source) for key in src_sd):
                raise ValueError(
                    f"Loading pooling weights was requested (freeze_mode="
                    f"{freeze_mode!r}, load_pretrained_pooling="
                    f"{self._load_pretrained_pooling}) but no trained "
                    f"{pooling_source}* weights were found in {checkpoint_path}. "
                    f"This checkpoint likely came from a trainer whose pooling "
                    f"module, if present, is only a detached probe and was never "
                    f"part of the SSL training objective. Set "
                    f"load_pretrained_pooling=False (and do not use "
                    f"freeze_mode='backbone_and_pooling'), or use a checkpoint "
                    f"from a trainer that trains pooling end-to-end."
                )
            prefixes.append("_pooling_head.")

        filtered = self._encoder_checkpoint_entries(src_sd)
        if wants_pooling:
            pooling_entries = {
                key.removeprefix(pooling_source): value
                for key, value in src_sd.items()
                if key.startswith(pooling_source)
            }
            filtered.update(
                (f"_pooling_head.{key}", value)
                for key, value in pooling_entries.items()
            )

        missing, unexpected = self.load_state_dict(filtered, strict=False)
        if unexpected:
            raise ValueError(
                f"Unexpected keys when loading pretrained weights from "
                f"{checkpoint_path}: {unexpected}"
            )
        # `missing` also lists the task head, which is expected; only keys under
        # `prefixes` matter, since a missing one would stay at random init.
        missing_pretrained = [
            key for key in missing if any(key.startswith(p) for p in prefixes)
        ]
        if missing_pretrained:
            raise ValueError(
                f"Checkpoint {checkpoint_path} is missing weights for "
                f"{len(missing_pretrained)} parameter(s) that freeze_mode="
                f"{freeze_mode!r} loads, so they would stay randomly initialised: "
                f"{missing_pretrained}"
            )
        self._pooling_weights_loaded = wants_pooling
        logger.info(
            "Loaded %d pretrained tensors from %s", len(filtered), checkpoint_path
        )

    def _pooling_has_weights(self) -> bool:
        """Whether the task has a pooling module holding parameters (a weight-free head needs no checkpoint entries)."""
        pooling = self.pretrained_pooling
        return pooling is not None and any(True for _ in pooling.parameters())

    def _apply_freeze_mode(self, freeze_mode: FreezeMode) -> None:
        """Freeze backbone and pooling parameters if freeze_mode is "backbone_and_pooling"."""
        if freeze_mode == "backbone_and_pooling":
            self._freeze_backbone()
            self._freeze_pooling()

    def _freeze_backbone(self) -> None:
        """Freeze all encoder parameters so only downstream modules can train."""
        self._encoder_backbone.requires_grad_(False)

    def _freeze_pooling(self) -> None:
        """Freeze the pretrained pooling head so only the task head trains."""
        self._pooling_head.requires_grad_(False)
