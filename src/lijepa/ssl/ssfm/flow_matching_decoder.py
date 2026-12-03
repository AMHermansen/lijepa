"""Flow-matching decoders for `SetToSetFlowMatching`, conditioned on one condensed token.

`FlowDecoderConfig.style` selects one of three ways to inject the single pooled
visible-set token into the velocity prediction:

- `CrossAttentionFlowDecoder` is the Set-to-Set Flow Matching decoder
  (arXiv:2409.12589): a decoder-transformer whose queries - the noised masked
  constituents - self-attend among themselves and cross-attend to the
  conditioning, here the single condensed token instead of the full visible
  latent set. Diffusion time is added to the query embedding.
- `MemoryTokenFlowDecoder` prepends that same token as an extra element of the
  packed query sequence and runs a plain self-attention transformer.
- `AdaLNFlowDecoder` conditions only through adaptive LayerNorm, following the
  Diffusion Transformer (DiT, arXiv:2212.09748): a self-attention transformer
  whose every residual branch is modulated by scale/shift/gate regressed from
  the conditioning vector (condensed token plus the diffusion-time embedding).
  No cross-attention, no memory token.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal, TypeAlias

import torch as th
import torch.nn as nn
from torch import Tensor

from lijepa.encoders.scalar_transformer import (
    ScalarTransformer,
    validate_scalar_transformer_head_dim,
)
from ml_utils.components import MLP, FourierEmbedding, MLPConfig
from ml_utils.components.attention import CrossAttentionConfig, SelfAttentionConfig
from ml_utils.components.transformer import (
    TransformerDecoder,
    TransformerDecoderBlockConfig,
    TransformerDecoderConfig,
    TransformerEncoder,
    TransformerEncoderBlockConfig,
    TransformerEncoderConfig,
)
from ml_utils.torch_utils.packing import pack_tensor, unpack_tensor


FlowDecoderStyle: TypeAlias = Literal["cross_attention", "memory_token", "adaln"]


@dataclass
class FlowDecoderConfig:
    """Architecture of the flow-matching decoder.

    Parameters:
        style: `"cross_attention"` for the decoder-transformer whose queries
            cross-attend to the condensed conditioning token; `"memory_token"`
            for the self-attention transformer that prepends the token to the
            query sequence; or `"adaln"` for the Diffusion-Transformer decoder
            that conditions only through adaptive LayerNorm regressed from the
            token plus the time embedding.
        dim: Decoder model width.
        num_blocks: Number of decoder transformer blocks.
        num_heads: Number of attention heads.
        time_num_frequencies: Fourier-feature count for the diffusion-time embedding.
    """

    style: FlowDecoderStyle = "cross_attention"
    dim: int = 128
    num_blocks: int = 3
    num_heads: int = 4
    time_num_frequencies: int = 16


class FlowDecoder(nn.Module, ABC):
    """Predict the flow-matching velocity for the masked constituents.

    Args:
        flow_dim: Width of the flow-matching target (scalar features plus the
            one-hot particle-id block).
        condition_dim: Width of the condensed conditioning vector.
        config: Decoder architecture.
    """

    def __init__(
        self, flow_dim: int, condition_dim: int, config: FlowDecoderConfig
    ) -> None:
        super().__init__()
        self._in_proj = nn.Linear(flow_dim, config.dim)
        self._condition_proj = nn.Linear(condition_dim, config.dim)
        self._out_proj = nn.Linear(config.dim, flow_dim)
        self._time_embedding = nn.Sequential(
            FourierEmbedding(num_frequencies=config.time_num_frequencies),
            MLP(
                in_features=config.time_num_frequencies,
                out_features=config.dim,
                config=MLPConfig(num_layers=2, hidden_features=config.dim),
            ),
        )

    @abstractmethod
    def forward(
        self,
        noised_targets: Tensor,
        time: Tensor,
        condensed: Tensor,
        cu_seqlens_target: Tensor,
    ) -> Tensor:
        """Predict the packed per-constituent velocity.

        Args:
            noised_targets: Packed interpolated targets. Shape (M, flow_dim).
            time: Packed per-constituent diffusion time in [0, 1]. Shape (M,).
            condensed: Per-jet conditioning vector. Shape (B, condition_dim).
            cu_seqlens_target: Cumulative masked-constituent counts. Shape (B+1,).

        Returns:
            Packed predicted velocity. Shape (M, flow_dim).
        """


class CrossAttentionFlowDecoder(FlowDecoder):
    """Decoder-transformer whose queries cross-attend to the single condensed token."""

    def __init__(
        self, flow_dim: int, condition_dim: int, config: FlowDecoderConfig
    ) -> None:
        super().__init__(flow_dim, condition_dim, config)
        self._decoder = TransformerDecoder(
            in_features=config.dim,
            config=TransformerDecoderConfig(
                num_layers=config.num_blocks,
                transformer_config=TransformerDecoderBlockConfig(
                    self_attention_config=SelfAttentionConfig(nheads=config.num_heads),
                    cross_attention_config=CrossAttentionConfig(
                        nheads=config.num_heads
                    ),
                ),
            ),
        )

    def forward(
        self,
        noised_targets: Tensor,
        time: Tensor,
        condensed: Tensor,
        cu_seqlens_target: Tensor,
    ) -> Tensor:
        queries = self._in_proj(noised_targets) + self._time_embedding(time)
        condition_tokens = self._condition_proj(condensed)
        batch_size = condensed.shape[0]
        cu_seqlens_kv = th.arange(
            batch_size + 1, device=condensed.device, dtype=th.int32
        )
        decoded, _, _ = self._decoder(
            queries,
            condition_tokens,
            cu_seqlens_target.to(th.int32),
            cu_seqlens_kv,
            max_seqlen_kv=1,
        )
        return self._out_proj(decoded)


class MemoryTokenFlowDecoder(FlowDecoder):
    """Self-attention transformer over `[condensed_token, noised_targets]`."""

    def __init__(
        self, flow_dim: int, condition_dim: int, config: FlowDecoderConfig
    ) -> None:
        super().__init__(flow_dim, condition_dim, config)
        validate_scalar_transformer_head_dim(
            config.dim, config.num_heads, label="flow_decoder"
        )
        self._transformer = ScalarTransformer(
            in_s_channels=config.dim,
            out_s_channels=config.dim,
            hidden_s_channels=config.dim,
            num_blocks=config.num_blocks,
            num_heads=config.num_heads,
        )

    def forward(
        self,
        noised_targets: Tensor,
        time: Tensor,
        condensed: Tensor,
        cu_seqlens_target: Tensor,
    ) -> Tensor:
        tokens = self._in_proj(noised_targets) + self._time_embedding(time)
        memory = self._condition_proj(condensed).unsqueeze(1)

        mask, unpacked = unpack_tensor(cu_seqlens_target, tokens)
        extended = th.cat([memory, unpacked], dim=1)
        extended_mask = th.cat(
            [th.ones(memory.shape[:2], dtype=th.bool, device=mask.device), mask], dim=1
        )
        cu_seqlens_ext, packed_ext = pack_tensor(extended_mask, extended)
        cu_seqlens_ext = cu_seqlens_ext.to(th.int32)

        max_ext = int(cu_seqlens_ext.diff().max())
        encoded = self._transformer(
            packed_ext.unsqueeze(0),
            cu_seq_q=cu_seqlens_ext,
            cu_seq_k=cu_seqlens_ext,
            max_q=max_ext,
            max_k=max_ext,
        ).squeeze(0)

        target_rows = th.ones(encoded.shape[0], dtype=th.bool, device=encoded.device)
        target_rows[cu_seqlens_ext[:-1].long()] = False
        return self._out_proj(encoded[target_rows])


class AdaLNFlowDecoder(FlowDecoder):
    """Self-attention transformer conditioned only through adaptive LayerNorm (DiT).

    Every residual branch of `ml_utils`' `TransformerEncoder` is modulated by a
    scale/shift/gate regressed from the conditioning vector - the condensed
    visible-set token plus the per-constituent diffusion-time embedding. The
    noised targets enter as plain queries with no time added and no extra tokens.
    """

    def __init__(
        self, flow_dim: int, condition_dim: int, config: FlowDecoderConfig
    ) -> None:
        super().__init__(flow_dim, condition_dim, config)
        self._encoder = TransformerEncoder(
            in_features=config.dim,
            config=TransformerEncoderConfig(
                num_layers=config.num_blocks,
                transformer_config=TransformerEncoderBlockConfig(
                    attention_config=SelfAttentionConfig(nheads=config.num_heads),
                ),
            ),
            context_dim=config.dim,
        )

    def forward(
        self,
        noised_targets: Tensor,
        time: Tensor,
        condensed: Tensor,
        cu_seqlens_target: Tensor,
    ) -> Tensor:
        queries = self._in_proj(noised_targets)
        counts = cu_seqlens_target.to(th.long).diff()
        per_token_condition = th.repeat_interleave(
            self._condition_proj(condensed), counts, dim=0
        )
        context = per_token_condition + self._time_embedding(time)
        encoded, _, _ = self._encoder(
            queries, cu_seqlens_target.to(th.int32), context=context
        )
        return self._out_proj(encoded)


# Factory to select correct class.
def build_flow_decoder(
    config: FlowDecoderConfig, flow_dim: int, condition_dim: int
) -> FlowDecoder:
    """Instantiate the flow-matching decoder selected by `config.style`.

    Args:
        config: Decoder architecture, including the `style` selector.
        flow_dim: Width of the flow-matching target.
        condition_dim: Width of the condensed conditioning vector.

    Returns:
        The configured `FlowDecoder`.
    """
    if config.style == "cross_attention":
        return CrossAttentionFlowDecoder(flow_dim, condition_dim, config)
    if config.style == "adaln":
        return AdaLNFlowDecoder(flow_dim, condition_dim, config)
    return MemoryTokenFlowDecoder(flow_dim, condition_dim, config)
