"""Causal GPT backbone over continuous constituent features, built on the shared `ScalarTransformer`.

Every constituent enters as `Linear(tracks) + Embedding(track_ids)`, the same input lift as
`ScalarTransformerEncoderBackbone`, between learned start and end vectors, and is encoded by a causal
`ScalarTransformer` over a dense padded sequence. Used by `JetGPT`, whose next-token targets are
OmniJet-alpha VQ-VAE codes; the codes are targets only and never model inputs.
"""

from __future__ import annotations

import torch as th
import torch.nn as nn
from torch import Tensor

from lijepa.encoders.scalar_transformer import (
    ScalarTransformer,
    validate_scalar_transformer_head_dim,
)


class ContinuousGPTBackbone(nn.Module):
    """Continuous-feature input lift + causal `ScalarTransformer` producing per-position hidden states.

    Args:
        num_scalar_features: Number of continuous per-constituent input features.
        num_discrete_classes: Number of discrete particle-ID classes.
        dim: Model width.
        num_blocks: Number of transformer blocks.
        num_heads: Number of attention heads.
        max_sequence_length: Upper bound on sequence length (constituent slots plus start and
            end); sizes the causal mask buffer.
    """

    _causal_mask: Tensor

    def __init__(
        self,
        num_scalar_features: int,
        num_discrete_classes: int,
        dim: int,
        num_blocks: int,
        num_heads: int,
        max_sequence_length: int,
    ) -> None:
        super().__init__()
        validate_scalar_transformer_head_dim(dim, num_heads, label="jet_gpt")
        self._encoder_in_proj = nn.Linear(num_scalar_features, dim)
        self._encoder_in_embed = nn.Embedding(num_discrete_classes, dim)
        self._start_vector = nn.Parameter(th.empty(dim))
        self._end_vector = nn.Parameter(th.empty(dim))
        nn.init.normal_(self._start_vector, std=0.02)
        nn.init.normal_(self._end_vector, std=0.02)
        self._transformer = ScalarTransformer(
            in_s_channels=dim,
            out_s_channels=dim,
            hidden_s_channels=dim,
            num_blocks=num_blocks,
            num_heads=num_heads,
        )
        self.register_buffer(
            "_causal_mask",
            th.ones(max_sequence_length, max_sequence_length, dtype=th.bool).tril(),
            persistent=False,
        )

    def forward(
        self,
        tracks: Tensor,
        track_ids: Tensor,
        seq_mask: Tensor,
        num_constituents: Tensor,
    ) -> Tensor:
        """Embed and causally encode a `[start, constituents..., end]` padded sequence.

        Position `i >= 1` holds constituent slot `i - 1`, so the hidden state at position `i`
        depends only on constituents up to and including slot `i - 1`.

        Args:
            tracks: Continuous features, valid constituents first. Shape (B, N, num_scalar_features).
            track_ids: Discrete particle IDs, aligned with `tracks`. Shape (B, N).
            seq_mask: Valid-position indicator over the `N + 2` sequence positions. Shape (B, N + 2) bool.
            num_constituents: Valid constituent count per jet. Shape (B,).

        Returns:
            Per-position hidden states. Shape (B, N + 2, dim).
        """
        embedded = self._embed_sequence(tracks, track_ids, seq_mask, num_constituents)
        seq_len = embedded.shape[1]
        causal = self._causal_mask[:seq_len, :seq_len]
        attn_mask = (causal.unsqueeze(0) & seq_mask.unsqueeze(1)).unsqueeze(1)
        return self._transformer(embedded, attn_mask=attn_mask)

    @staticmethod
    def gather_positions(hidden: Tensor, positions: Tensor) -> Tensor:
        """Select one hidden state per sequence.

        Args:
            hidden: Per-position hidden states. Shape (B, T, dim).
            positions: Position index per sequence. Shape (B,).

        Returns:
            The selected hidden states. Shape (B, dim).
        """
        batch_index = th.arange(hidden.shape[0], device=hidden.device)
        return hidden[batch_index, positions]

    def _embed_sequence(
        self,
        tracks: Tensor,
        track_ids: Tensor,
        seq_mask: Tensor,
        num_constituents: Tensor,
    ) -> Tensor:
        """Lift constituents and place the start and end vectors; padded positions are zero."""
        batch_size = tracks.shape[0]
        constituent_s = self._encoder_in_proj(tracks) + self._encoder_in_embed(
            track_ids
        )
        start = self._start_vector.to(constituent_s.dtype).expand(batch_size, 1, -1)
        tail = th.zeros_like(start)
        embedded = th.cat([start, constituent_s, tail], dim=1)

        positions = th.arange(embedded.shape[1], device=embedded.device).unsqueeze(0)
        is_end = (positions == (num_constituents + 1).unsqueeze(1)).unsqueeze(-1)
        embedded = th.where(is_end, self._end_vector.to(embedded.dtype), embedded)
        return th.where(seq_mask.unsqueeze(-1), embedded, th.zeros_like(embedded))
