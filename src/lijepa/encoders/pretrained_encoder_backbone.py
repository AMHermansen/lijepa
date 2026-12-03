"""Pluggable SSL-pretrained encoder backbones for both SSL pretraining and downstream finetuning.

A `PretrainedEncoderBackbone` owns its input projection, embedding, transformer
body and any special token in one submodule, so an SSL checkpoint's shared
`state_dict` keys load and freeze as one atomic unit.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, TypeAlias

import torch as th
import torch.nn as nn
from lgatr.nets import LGATrSlim
from torch import Tensor

from lijepa.encoders.lgatr_attention_padding import (
    enable_lgatr_head_dim_padding,
    validate_lgatr_head_dim,
)
from lijepa.encoders.scalar_transformer import (
    ScalarTransformer,
    validate_scalar_transformer_head_dim,
)
from lijepa.encoders.spurion_utils import BeamSpurion, SpurionEmbedding
from ml_utils.torch_utils.packing import (
    pack_tensor,
    prepend_tokens_to_packed_tensor,
    remove_tokens_from_packed_tensor,
    unpack_tensor,
)


LayerGroups: TypeAlias = list[tuple[str, list[nn.Parameter]]]


def _validate_layer_group_partition(module: nn.Module, groups: LayerGroups) -> None:
    """Raises unless the groups hold every parameter of `module` exactly once."""
    grouped_ids = [
        id(parameter) for _name, parameters in groups for parameter in parameters
    ]
    expected_ids = {id(parameter) for parameter in module.parameters()}
    if len(grouped_ids) != len(set(grouped_ids)):
        raise ValueError("A parameter appears in more than one layer group.")
    if set(grouped_ids) != expected_ids:
        raise ValueError(
            f"Layer groups cover {len(set(grouped_ids))} parameters but "
            f"{type(module).__name__} has {len(expected_ids)}."
        )


class PretrainedEncoderBackbone(nn.Module, ABC):
    """Abstract SSL-pretrained encoder: input projection/embedding + transformer body.

    Owns everything a checkpoint's encoder weights cover as one atomic
    load/freeze unit: `_encoder_in_proj`/`_encoder_in_embed` plus the
    transformer body and any special token (spurion/register token).
    Concrete subclasses provide the architecture-specific transformer body
    and special-token handling.

    Args:
        num_scalar_features: Number of continuous scalar track input features.
        num_discrete_classes: Number of discrete track ID input classes, or None
            for an encoder with no particle-ID input (no embedding table is
            built and any IDs passed to `forward` are ignored).
        scalar_dim: Scalar embedding dimension.
    """

    # Prefix under which an SSL checkpoint stores this encoder's weights, and the checkpoint keys
    # (matched by suffix) that have no counterpart here and are skipped when loading.
    checkpoint_source_prefix: ClassVar[str] = "_encoder_backbone."
    checkpoint_ignored_suffixes: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        num_scalar_features: int,
        num_discrete_classes: int | None,
        scalar_dim: int,
    ) -> None:
        super().__init__()
        self._encoder_in_proj = nn.Linear(num_scalar_features, scalar_dim)
        self._encoder_in_embed = (
            None
            if num_discrete_classes is None
            else nn.Embedding(num_discrete_classes, scalar_dim)
        )
        self._scalar_dim = scalar_dim

    @property
    def scalar_dim(self) -> int:
        """Dimensionality of the encoder's scalar output."""
        return self._scalar_dim

    def _lift_inputs(self, packed_tracks: Tensor, packed_ids: Tensor | None) -> Tensor:
        """Linear lift of the continuous features plus the ID embedding when the backbone has one.

        Raises:
            ValueError: If the backbone has an ID embedding but `packed_ids` is None.
        """
        packed_s = self._encoder_in_proj(packed_tracks)
        if self._encoder_in_embed is None:
            return packed_s
        if packed_ids is None:
            raise ValueError(
                "This encoder embeds particle IDs but the batch has none; "
                "build it with num_discrete_classes=None for data without particle identification."
            )
        return packed_s + self._encoder_in_embed(packed_ids)

    def layer_groups(self) -> LayerGroups:
        """Named parameter groups ordered from the encoder input to its output.

        Consumed by layer-wise learning-rate schedules. Every parameter of this
        backbone appears in exactly one group.

        Returns:
            List of (group name, parameters) in input-to-output order.

        Raises:
            ValueError: If the concrete backbone's groups do not partition its
                parameters.
        """
        embed_parameters = list(self._encoder_in_proj.parameters())
        if self._encoder_in_embed is not None:
            embed_parameters += list(self._encoder_in_embed.parameters())
        groups: LayerGroups = [("embed", embed_parameters)]
        groups.extend(self._body_layer_groups())
        _validate_layer_group_partition(self, groups)
        return groups

    @abstractmethod
    def _body_layer_groups(self) -> LayerGroups:
        """Ordered parameter groups of everything after the input projection."""

    @abstractmethod
    def forward(
        self,
        packed_tracks: Tensor,
        packed_ids: Tensor | None,
        packed_4mom: Tensor | None,
        cu_seqlens: Tensor,
    ) -> tuple[Tensor, Tensor | None]:
        """Project, embed, and encode a packed sequence of tracks.

        The returned latents share `cu_seqlens` with the input - any special
        token inserted internally is stripped back out before returning.

        Args:
            packed_tracks: Packed continuous track scalar features. Shape (N, num_scalar_features).
            packed_ids: Packed discrete track particle IDs. Shape (N,). None for
                data without particle identification; only valid for a backbone
                built with `num_discrete_classes=None`.
            packed_4mom: Packed track 4-momenta (scaled). Shape (N, 4). None for
                encoders whose kinematics already enter via `packed_tracks` and
                have no vector channel to consume it.
            cu_seqlens: Cumulative sequence lengths. Shape (B+1,) int32.

        Returns:
            Tuple of (packed_h_s, packed_h_v_or_None):
            - packed_h_s: Encoder scalar latents. Shape (N, scalar_dim).
            - packed_h_v: Encoder vector latents, or None for encoders with no
              vector channel. Shape (N, vector_channels, 4) when present.
        """


class LGATrEncoderBackbone(PretrainedEncoderBackbone):
    """Lorentz-equivariant `LGATrSlim` encoder backbone with optional spurion tokens.

    Constructing this backbone enables `lgatr`'s head-dimension padding
    (`enable_lgatr_head_dim_padding`), a process-wide registry patch, so any
    `scalar_dim` / `vector_channels` / `num_heads` combination is runnable.

    Args:
        num_scalar_features: Number of continuous scalar track input features.
        num_discrete_classes: Number of discrete track ID input classes, or None for no particle-ID input.
        scalar_dim: Scalar embedding dimension.
        vector_channels: Number of Lorentz-vector channels.
        num_blocks: Number of LGATrSlim transformer blocks.
        num_heads: Number of attention heads.
        use_spurion: If True, spurion tokens (see `SpurionEmbedding`) are
            prepended to each jet before every encoder forward pass and
            stripped back out afterward.
        beam_spurion: Beam reference-vector type. Only used when `use_spurion`.
        beam_mirror: If True, includes both beam directions. Only used when
            `use_spurion`.
        add_time_spurion: If True, adds the rest-frame time-like reference
            vector. Only used when `use_spurion`.
    """

    def __init__(
        self,
        num_scalar_features: int = 11,
        num_discrete_classes: int | None = 8,
        scalar_dim: int = 96,
        vector_channels: int = 8,
        num_blocks: int = 6,
        num_heads: int = 4,
        use_spurion: bool = True,
        beam_spurion: BeamSpurion | None = "lightlike",
        beam_mirror: bool = True,
        add_time_spurion: bool = True,
    ) -> None:
        super().__init__(num_scalar_features, num_discrete_classes, scalar_dim)
        enable_lgatr_head_dim_padding()
        validate_lgatr_head_dim(scalar_dim, vector_channels, num_heads, "encoder")
        self._encoder_lgatr = LGATrSlim(
            in_v_channels=1,
            out_v_channels=vector_channels,
            hidden_v_channels=vector_channels,
            in_s_channels=scalar_dim,
            out_s_channels=scalar_dim,
            hidden_s_channels=scalar_dim,
            num_blocks=num_blocks,
            num_heads=num_heads,
        )
        self._spurion = (
            SpurionEmbedding(beam_spurion, beam_mirror, add_time_spurion, scalar_dim)
            if use_spurion
            else None
        )

    def _body_layer_groups(self) -> LayerGroups:
        """Spurion and input lift, then one group per LGATrSlim block, then the output lift."""
        linear_in_parameters = list(self._encoder_lgatr.linear_in.parameters())
        if self._spurion is not None:
            linear_in_parameters.append(self._spurion.scalar)
        groups: LayerGroups = [("linear_in", linear_in_parameters)]
        groups.extend(
            (f"block_{index}", list(block.parameters()))
            for index, block in enumerate(self._encoder_lgatr.blocks)
        )
        groups.append(("linear_out", list(self._encoder_lgatr.linear_out.parameters())))
        return groups

    def forward(
        self,
        packed_tracks: Tensor,
        packed_ids: Tensor | None,
        packed_4mom: Tensor | None,
        cu_seqlens: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Embed packed tracks, optionally insert spurion tokens, run LGATrSlim.

        Args:
            packed_4mom: Required (non-None) - feeds the vector channel.

        Returns:
            Tuple of (packed_h_s, packed_h_v) with shapes (N, scalar_dim) and
            (N, vector_channels, 4).
        """
        assert packed_4mom is not None, "LGATrEncoderBackbone requires packed_4mom."
        packed_s = self._lift_inputs(packed_tracks, packed_ids)
        if self._spurion is None:
            max_seqlen = int(cu_seqlens.diff().max())
            out_v, out_s = self._encoder_lgatr(
                packed_4mom.unsqueeze(-2).unsqueeze(0),
                packed_s.unsqueeze(0),
                cu_seq_q=cu_seqlens,
                cu_seq_k=cu_seqlens,
                max_q=max_seqlen,
                max_k=max_seqlen,
            )
            return out_s.squeeze(0), out_v.squeeze(0)

        packed_enc_s, packed_enc_v, cu_seqlens_enc = self._spurion.prepend(
            packed_s, packed_4mom.unsqueeze(-2), cu_seqlens
        )
        max_enc = int(cu_seqlens_enc.diff().max())
        out_v, out_s = self._encoder_lgatr(
            packed_enc_v.unsqueeze(0),
            packed_enc_s.unsqueeze(0),
            cu_seq_q=cu_seqlens_enc.to(th.int32),
            cu_seq_k=cu_seqlens_enc.to(th.int32),
            max_q=max_enc,
            max_k=max_enc,
        )
        out_s_stripped, out_v_stripped, _ = self._spurion.strip(
            out_s.squeeze(0), out_v.squeeze(0), cu_seqlens_enc
        )
        return out_s_stripped, out_v_stripped


class ScalarTransformerEncoderBackbone(PretrainedEncoderBackbone):
    """Scalar-only-LGATr-block-family encoder backbone with an optional register token.

    Args:
        num_scalar_features: Number of continuous scalar track input features
            (kinematics enter here - this encoder has no vector channel).
        num_discrete_classes: Number of discrete track ID input classes, or None for no particle-ID input.
        scalar_dim: Scalar embedding dimension.
        num_blocks: Number of `ScalarTransformer` blocks.
        num_heads: Number of attention heads.
        use_register_token: If True, a learnable scalar register token is
            prepended to each jet before every encoder forward pass and
            stripped back out afterward.
    """

    def __init__(
        self,
        num_scalar_features: int = 11,
        num_discrete_classes: int | None = 8,
        scalar_dim: int = 128,
        num_blocks: int = 6,
        num_heads: int = 4,
        use_register_token: bool = True,
    ) -> None:
        super().__init__(num_scalar_features, num_discrete_classes, scalar_dim)
        validate_scalar_transformer_head_dim(scalar_dim, num_heads, label="encoder")
        self._use_register_token = use_register_token
        self._encoder = ScalarTransformer(
            in_s_channels=scalar_dim,
            out_s_channels=scalar_dim,
            hidden_s_channels=scalar_dim,
            num_blocks=num_blocks,
            num_heads=num_heads,
        )
        if use_register_token:
            self._register_token = nn.Parameter(th.empty(scalar_dim))
            nn.init.normal_(self._register_token, std=0.02)

    def _body_layer_groups(self) -> LayerGroups:
        """Register token and input lift, then one group per block, then the output lift."""
        linear_in_parameters = list(self._encoder.linear_in.parameters())
        if self._use_register_token:
            linear_in_parameters.append(self._register_token)
        groups: LayerGroups = [("linear_in", linear_in_parameters)]
        groups.extend(
            (f"block_{index}", list(block.parameters()))
            for index, block in enumerate(self._encoder.blocks)
        )
        groups.append(("linear_out", list(self._encoder.linear_out.parameters())))
        return groups

    def forward(
        self,
        packed_tracks: Tensor,
        packed_ids: Tensor | None,
        packed_4mom: Tensor | None,
        cu_seqlens: Tensor,
    ) -> tuple[Tensor, None]:
        """Embed packed tracks, optionally insert a register token, run the encoder.

        `packed_4mom` is ignored - kinematics already enter via `packed_tracks`.

        Returns:
            Tuple of (packed_h_s, None) - no vector output for this encoder.
        """
        del packed_4mom
        packed_s = self._lift_inputs(packed_tracks, packed_ids)
        if not self._use_register_token:
            max_seqlen = int(cu_seqlens.diff().max())
            out_s = self._encoder(
                packed_s.unsqueeze(0),
                cu_seq_q=cu_seqlens,
                cu_seq_k=cu_seqlens,
                max_q=max_seqlen,
                max_k=max_seqlen,
            )
            return out_s.squeeze(0), None

        packed_enc_s, cu_seqlens_enc = prepend_tokens_to_packed_tensor(
            packed_s,
            cu_seqlens,
            self._register_token.to(packed_s.dtype).unsqueeze(0),
        )
        max_enc = int(cu_seqlens_enc.diff().max())
        out_s = self._encoder(
            packed_enc_s.unsqueeze(0),
            cu_seq_q=cu_seqlens_enc.to(th.int32),
            cu_seq_k=cu_seqlens_enc.to(th.int32),
            max_q=max_enc,
            max_k=max_enc,
        )
        out_s_stripped, _ = remove_tokens_from_packed_tensor(
            out_s.squeeze(0), cu_seqlens_enc, n_tokens=1
        )
        return out_s_stripped, None


class GPTEncoderBackbone(PretrainedEncoderBackbone):
    """Causal encoder backbone loading the weights of a `JetGPT` checkpoint.

    Mirrors `ContinuousGPTBackbone`: a learned start vector precedes the constituents and attention
    is causal, so the latent of constituent `i` depends only on constituents `0..i`. The end
    vector of the pretrained model sits after every constituent and cannot influence their latents,
    so it is not instantiated and its checkpoint entry is skipped. Parameter names match the
    pretrained model's, so loading is a prefix swap from `_backbone.` to `_encoder_backbone.`.

    Args:
        num_scalar_features: Number of continuous scalar track input features.
        num_discrete_classes: Number of discrete track ID input classes, or None for no particle-ID input.
        scalar_dim: Scalar embedding dimension.
        num_blocks: Number of `ScalarTransformer` blocks.
        num_heads: Number of attention heads.
    """

    checkpoint_source_prefix: ClassVar[str] = "_backbone."
    checkpoint_ignored_suffixes: ClassVar[tuple[str, ...]] = ("._end_vector",)

    def __init__(
        self,
        num_scalar_features: int = 11,
        num_discrete_classes: int | None = 8,
        scalar_dim: int = 128,
        num_blocks: int = 6,
        num_heads: int = 8,
    ) -> None:
        super().__init__(num_scalar_features, num_discrete_classes, scalar_dim)
        validate_scalar_transformer_head_dim(scalar_dim, num_heads, label="encoder")
        self._start_vector = nn.Parameter(th.empty(scalar_dim))
        nn.init.normal_(self._start_vector, std=0.02)
        self._transformer = ScalarTransformer(
            in_s_channels=scalar_dim,
            out_s_channels=scalar_dim,
            hidden_s_channels=scalar_dim,
            num_blocks=num_blocks,
            num_heads=num_heads,
        )

    def _body_layer_groups(self) -> LayerGroups:
        """Start vector and input lift, then one group per block, then the output lift."""
        linear_in_parameters = [
            self._start_vector,
            *self._transformer.linear_in.parameters(),
        ]
        groups: LayerGroups = [("linear_in", linear_in_parameters)]
        groups.extend(
            (f"block_{index}", list(block.parameters()))
            for index, block in enumerate(self._transformer.blocks)
        )
        groups.append(("linear_out", list(self._transformer.linear_out.parameters())))
        return groups

    def forward(
        self,
        packed_tracks: Tensor,
        packed_ids: Tensor | None,
        packed_4mom: Tensor | None,
        cu_seqlens: Tensor,
    ) -> tuple[Tensor, None]:
        """Embed packed tracks behind a start vector and run the causal encoder.

        `packed_4mom` is ignored - kinematics already enter via `packed_tracks`.

        Returns:
            Tuple of (packed_h_s, None) - no vector output for this encoder.
        """
        del packed_4mom
        packed_s = self._lift_inputs(packed_tracks, packed_ids)
        mask, padded_s = unpack_tensor(cu_seqlens, packed_s)
        batch_size = padded_s.shape[0]
        start = self._start_vector.to(padded_s.dtype).expand(batch_size, 1, -1)
        sequence = th.cat([start, padded_s], dim=1)
        seq_mask = th.cat([th.ones_like(mask[:, :1]), mask], dim=1)
        seq_len = sequence.shape[1]
        causal = th.ones(seq_len, seq_len, dtype=th.bool, device=sequence.device).tril()
        attn_mask = (causal.unsqueeze(0) & seq_mask.unsqueeze(1)).unsqueeze(1)
        hidden = self._transformer(sequence, attn_mask=attn_mask)
        _, packed_out = pack_tensor(mask, hidden[:, 1:])
        return packed_out, None
