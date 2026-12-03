"""LeJEPA with the scalar-only `ScalarTransformer` encoder (no Lorentz-vector channel)."""

from __future__ import annotations

from typing import override

import torch as th
from torch import Tensor

from lijepa.ssl.augmentations import ViewAugmentationConfig
from lijepa.ssl.lejepa.lejepa_base_module import LeJEPABase, RegularizerConfig
from lijepa.ssl.representation_probe import ProbeConfig
from lijepa.encoders.scalar_encoder_factory import build_scalar_encoder_and_pooling
from lijepa.ssl.module_configs import PoolingConfig, ScalarTransformerEncoderConfig
from ml_utils.lightning_utils import LightningConfig
from ml_utils.torch_utils import pack_tensors
from ml_utils.utils import default


class ScalarTransformerLeJEPA(LeJEPABase):
    """Self-supervised model using LeJEPA with a scalar-only LGATr-block encoder.

    Counterpart of `LGATrScalarPoolLeJEPA` that isolates the effect of the
    Lorentz-equivariant vector channel.

    Args:
        encoder: Architecture of the shared `ScalarTransformer` encoder -
            also controls the `num_scalar_features`/`num_discrete_classes`
            input dimensions (auto-linked from the data module by the CLI)
            and the register-token toggle.
        pooling: Architecture of the class-attention pooling head and the
            resulting per-jet embedding dimensionality.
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
        encoder: ScalarTransformerEncoderConfig | None = None,
        pooling: PoolingConfig | None = None,
        view_augmentation: ViewAugmentationConfig | None = None,
        regularizer: RegularizerConfig | None = None,
        probe: ProbeConfig | None = None,
        lightning_config: LightningConfig | None = None,
    ) -> None:
        encoder = default(encoder, ScalarTransformerEncoderConfig())
        pooling = default(pooling, PoolingConfig())
        super().__init__(
            pooled_embedding_dim=pooling.embedding_dim,
            view_augmentation=view_augmentation,
            regularizer=regularizer,
            probe=probe,
            lightning_config=lightning_config,
        )
        self._encoder_backbone, self._pooling_head = build_scalar_encoder_and_pooling(
            encoder, pooling
        )

    @override
    def _encode_and_pool(
        self,
        tracks_vb: Tensor,
        ids_vb: Tensor,
        mom_vb: Tensor,
        mom_f32_vb: Tensor,
        keep_masks: Tensor,
    ) -> Tensor:
        del (
            mom_vb,
            mom_f32_vb,
        )  # kinematics already live in tracks_vb (scalar_feature_mode: all)
        cu_seqlens, (packed_tracks, packed_ids) = pack_tensors(
            keep_masks, tracks_vb, ids_vb
        )
        cu_seqlens = cu_seqlens.to(th.int32)

        packed_h_s, _packed_h_v = self._encoder_backbone(
            packed_tracks, packed_ids, None, cu_seqlens
        )
        return self._pooling_head(packed_h_s, cu_seqlens)
