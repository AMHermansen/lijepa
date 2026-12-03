"""LeJEPA with an LGATr encoder and a class-attention pooling head over its scalar outputs."""

from __future__ import annotations

from typing import override

import torch as th
from torch import Tensor

from lijepa.ssl.augmentations import ViewAugmentationConfig
from lijepa.ssl.lejepa.lejepa_base_module import LeJEPABase, RegularizerConfig
from lijepa.ssl.representation_probe import ProbeConfig
from lijepa.encoders.lorentz_invariants import append_vector_invariants
from lijepa.ssl.module_configs import EncoderConfig, PoolingConfig
from lijepa.encoders.pooling_head import build_pooling_head
from lijepa.encoders.pretrained_encoder_backbone import LGATrEncoderBackbone
from ml_utils.lightning_utils import LightningConfig
from ml_utils.torch_utils import pack_tensors


from ml_utils.utils import default


class LGATrScalarPoolLeJEPA(LeJEPABase):
    """Self-supervised model using LeJEPA with an LGATr encoder, pooled over scalar channels.

    Args:
        encoder: Architecture of the shared LGATrSlim encoder.
        pooling: Architecture of the class-attention pooling head and the
            resulting per-jet embedding dimensionality.
        view_augmentation: Controls how the `num_views` per-jet training
            views are constructed.
        regularizer: Anti-collapse regularizer hyperparameters, including
            the regularizer/invariance loss combination weight `lamb`.
        probe: Classification probe hyperparameters.
        lightning_config: Optimizer and scheduler configuration.
        use_vector_invariants: If True, appends each of the encoder's
            `vector_channels` Minkowski invariants (`M^2 = E^2 - |p|^2`) to the
            scalar latents before pooling, widening the pooling head's input
            from `scalar_dim` to `scalar_dim + vector_channels` automatically.
            If False, pools the scalar latents only.
    """

    def __init__(
        self,
        encoder: EncoderConfig | None = None,
        pooling: PoolingConfig | None = None,
        view_augmentation: ViewAugmentationConfig | None = None,
        regularizer: RegularizerConfig | None = None,
        probe: ProbeConfig | None = None,
        lightning_config: LightningConfig | None = None,
        *,
        use_vector_invariants: bool,
    ) -> None:
        encoder = default(encoder, EncoderConfig(use_spurion=True))
        pooling = default(pooling, PoolingConfig())
        super().__init__(
            pooled_embedding_dim=pooling.embedding_dim,
            view_augmentation=view_augmentation,
            regularizer=regularizer,
            probe=probe,
            lightning_config=lightning_config,
        )
        self._use_vector_invariants = use_vector_invariants
        self._encoder_backbone = LGATrEncoderBackbone(
            num_scalar_features=encoder.num_scalar_features,
            num_discrete_classes=encoder.particle_id_classes,
            scalar_dim=encoder.scalar_dim,
            vector_channels=encoder.vector_channels,
            num_blocks=encoder.num_blocks,
            num_heads=encoder.num_heads,
            use_spurion=encoder.use_spurion,
            beam_spurion=encoder.beam_spurion,
            beam_mirror=encoder.beam_mirror,
            add_time_spurion=encoder.add_time_spurion,
        )
        pooling_in_features = encoder.scalar_dim + (
            encoder.vector_channels if use_vector_invariants else 0
        )
        self._pooling_head = build_pooling_head(pooling, in_s_channels=pooling_in_features)

    @override
    def _encode_and_pool(
        self,
        tracks_vb: Tensor,
        ids_vb: Tensor,
        mom_vb: Tensor,
        mom_f32_vb: Tensor,
        keep_masks: Tensor,
    ) -> Tensor:
        # Outside autocast (full-precision training) the encoder takes the float32 momenta;
        # the bf16 copies would round the Lorentz-vector components before the first layer.
        full_precision = not th.is_autocast_enabled("cuda")
        cu_seqlens, (packed_tracks, packed_ids, packed_mom) = pack_tensors(
            keep_masks, tracks_vb, ids_vb, mom_f32_vb if full_precision else mom_vb
        )
        if full_precision:
            packed_tracks = packed_tracks.float()
        cu_seqlens = cu_seqlens.to(th.int32)

        packed_h_s, packed_h_v = self._encoder_backbone(
            packed_tracks, packed_ids, packed_mom, cu_seqlens
        )
        pooling_input = (
            append_vector_invariants(packed_h_s, packed_h_v)
            if self._use_vector_invariants
            else packed_h_s
        )
        return self._pooling_head(pooling_input, cu_seqlens)
