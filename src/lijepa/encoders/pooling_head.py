"""Per-jet pooling heads for both SSL pretraining and downstream finetuning.

Companion to `pretrained_encoder_backbone.PretrainedEncoderBackbone`: pools a
backbone's packed scalar output into a per-jet embedding. `ClassAttentionPoolingHead`
is trained end-to-end by the SSL objective and loads/freezes as one unit;
`LastTokenPoolingHead` holds no weights.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch as th
import torch.nn as nn
from torch import Tensor
from typing_extensions import override

from ml_utils.components import (
    ClassAttentionPooling,
    ResidualConfig,
    TransformerEncoderBlockConfig,
)
from ml_utils.components.attention import SelfAttentionConfig

if TYPE_CHECKING:
    from lijepa.ssl.module_configs import PoolingConfig


class PoolingHead(nn.Module, ABC):
    """Abstract per-jet pooling head over a `PretrainedEncoderBackbone`'s scalar output."""

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Dimensionality of the pooled per-jet embedding."""

    @abstractmethod
    def forward(self, packed_h_s: Tensor, cu_seqlens: Tensor) -> Tensor:
        """Pool encoder scalar latents into per-jet output features.

        Args:
            packed_h_s: Packed encoder scalar latents. Shape (N, in_features).
            cu_seqlens: Cumulative sequence lengths. Shape (B+1,) int32.

        Returns:
            Pooled output features. Shape (B, embedding_dim).
        """


class LastTokenPoolingHead(PoolingHead):
    """Parameter-free pooling that returns each jet's last constituent latent.

    Matches the representation the JetGPT pretraining probe reads: with a causal encoder the last
    constituent's latent has attended to every earlier constituent. It holds no weights, so it has
    nothing to load from a checkpoint and nothing to train.

    Args:
        in_s_channels: Encoder scalar output dimension; also the embedding dimension.
    """

    def __init__(self, in_s_channels: int) -> None:
        super().__init__()
        self._embedding_dim = in_s_channels

    @property
    @override
    def embedding_dim(self) -> int:
        """Dimensionality of the pooled per-jet embedding (the encoder's scalar width)."""
        return self._embedding_dim

    @override
    def forward(self, packed_h_s: Tensor, cu_seqlens: Tensor) -> Tensor:
        """Select the last constituent latent of every jet.

        Args:
            packed_h_s: Packed encoder scalar latents. Shape (N, in_s_channels).
            cu_seqlens: Cumulative sequence lengths of non-empty jets. Shape (B+1,) int32.

        Returns:
            The last latent of each jet. Shape (B, in_s_channels).
        """
        return packed_h_s[cu_seqlens[1:].long() - 1]


class ClassAttentionPoolingHead(PoolingHead):
    """`ml_utils` `ClassAttentionPooling` head without layer scale, class-token output only.

    Args:
        in_s_channels: Encoder scalar output dimension feeding the pooling head.
        out_features: Dimensionality of the pooled per-jet embedding.
        num_blocks: Number of pooling transformer blocks.
        num_heads: Number of attention heads.
    """

    def __init__(
        self,
        in_s_channels: int,
        out_features: int,
        num_blocks: int,
        num_heads: int,
    ) -> None:
        super().__init__()
        self._embedding_dim = out_features
        self._pooling = ClassAttentionPooling(
            in_features=in_s_channels,
            out_features=out_features,
            num_layers=num_blocks,
            block_config=TransformerEncoderBlockConfig(
                attention_config=SelfAttentionConfig(nheads=num_heads),
                residual_config=ResidualConfig(use_layer_scale=False),
            ),
        )

    @property
    @override
    def embedding_dim(self) -> int:
        """Dimensionality of the pooled per-jet embedding."""
        return self._embedding_dim

    @override
    def forward(self, packed_h_s: Tensor, cu_seqlens: Tensor) -> Tensor:
        """Pool encoder scalar latents via ClassAttentionPooling."""
        return self._pooling(packed_h_s, cu_seqlens.to(th.int32))


def build_pooling_head(
    pooling: PoolingConfig, in_s_channels: int
) -> ClassAttentionPoolingHead:
    """Construct the SSL pooling head described by `pooling`.

    Args:
        pooling: Architecture of the pooling head.
        in_s_channels: Encoder scalar output dimension feeding the pooling head.

    Returns:
        The constructed pooling head.
    """
    return ClassAttentionPoolingHead(
        in_s_channels=in_s_channels,
        out_features=pooling.embedding_dim,
        num_blocks=pooling.num_layers,
        num_heads=pooling.num_heads,
    )
