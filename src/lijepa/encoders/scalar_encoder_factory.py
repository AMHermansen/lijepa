"""Single construction path for the `ScalarTransformer` encoder and its pooling head."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lijepa.encoders.pooling_head import PoolingHead, build_pooling_head
from lijepa.encoders.pretrained_encoder_backbone import ScalarTransformerEncoderBackbone

if TYPE_CHECKING:
    from lijepa.ssl.module_configs import PoolingConfig, ScalarTransformerEncoderConfig


def build_scalar_encoder_and_pooling(
    encoder: ScalarTransformerEncoderConfig,
    pooling: PoolingConfig,
) -> tuple[ScalarTransformerEncoderBackbone, PoolingHead]:
    """Build the scalar-transformer backbone and its class-attention pooling head.

    The configs are only read for their fields, so this module needs them only for type checking
    and `encoders` has no runtime dependency on `ssl`.

    Args:
        encoder: Architecture of the `ScalarTransformer` backbone.
        pooling: Architecture of the pooling head; its input width is
            `encoder.scalar_dim`.

    Returns:
        The backbone and the pooling head.
    """
    backbone = ScalarTransformerEncoderBackbone(
        num_scalar_features=encoder.num_scalar_features,
        num_discrete_classes=encoder.particle_id_classes,
        scalar_dim=encoder.scalar_dim,
        num_blocks=encoder.num_blocks,
        num_heads=encoder.num_heads,
        use_register_token=encoder.use_register_token,
    )
    pooling_head = build_pooling_head(pooling, in_s_channels=encoder.scalar_dim)
    return backbone, pooling_head
