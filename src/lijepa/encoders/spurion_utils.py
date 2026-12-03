"""Beam and time reference vectors (spurions) for the `LGATrSlim` encoder."""

from __future__ import annotations

from typing import Literal, TypeAlias

import lgatr
import torch as th
import torch.nn as nn
from torch import Tensor

from ml_utils.torch_utils.packing import (
    prepend_tokens_to_packed_tensor,
    remove_tokens_from_packed_tensor,
)


BeamSpurion: TypeAlias = Literal["xyplane", "lightlike", "spacelike", "timelike"]


class SpurionEmbedding(nn.Module):
    """Reference tokens prepended to each jet's packed sequence before `LGATrSlim`.

    Wraps `lgatr.get_spurions`/`lgatr.get_num_spurions` to build the fixed
    reference 4-vectors that break `LGATrSlim`'s full Lorentz equivariance
    down to the residual symmetry of the beam, pairing each reference vector
    with its own independently learned scalar embedding.

    Args:
        beam_spurion: Beam reference type, or None to omit the beam reference
            entirely. See `lgatr.get_spurions`.
        beam_mirror: If True, includes both beam directions - (E,0,0,+1) and
            (E,0,0,-1) - instead of only the forward one.
        add_time_spurion: If True, adds the rest-frame time-like reference
            vector (1,0,0,0).
        scalar_dim: Dimensionality of each spurion token's learned scalar
            embedding.
    """

    _vector: Tensor

    def __init__(
        self,
        beam_spurion: BeamSpurion | None,
        beam_mirror: bool,
        add_time_spurion: bool,
        scalar_dim: int,
    ) -> None:
        super().__init__()
        # lgatr's signatures are unannotated; pyright infers `str` from the
        # `beam_spurion="xyplane"` default alone, missing the documented
        # None option.
        self._num_tokens = lgatr.get_num_spurions(
            beam_spurion=beam_spurion,  # type: ignore[arg-type]
            add_time_spurion=add_time_spurion,
            beam_mirror=beam_mirror,
        )
        self._scalar = nn.Parameter(th.empty(self._num_tokens, scalar_dim))
        nn.init.normal_(self._scalar, std=0.02)
        self.register_buffer(
            "_vector",
            lgatr.extract_vector(
                lgatr.get_spurions(
                    beam_spurion=beam_spurion,  # type: ignore[arg-type]
                    add_time_spurion=add_time_spurion,
                    beam_mirror=beam_mirror,
                )
            ),
        )

    @property
    def num_tokens(self) -> int:
        """Number of spurion tokens prepended per jet."""
        return self._num_tokens

    @property
    def scalar(self) -> nn.Parameter:
        """Learned per-token scalar embedding. Shape (num_tokens, scalar_dim)."""
        return self._scalar

    @property
    def vector(self) -> Tensor:
        """Fixed per-token reference 4-vector. Shape (num_tokens, 4)."""
        return self._vector

    def prepend(
        self,
        packed_s: Tensor,
        packed_v: Tensor,
        cu_seqlens: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Prepends the spurion tokens to a jet's packed scalar and vector streams.

        Args:
            packed_s: Packed scalar features. Shape (N, scalar_dim).
            packed_v: Packed vector features. Shape (N, 1, 4).
            cu_seqlens: Cumulative sequence lengths. Shape (B+1,).

        Returns:
            Tuple of (packed_enc_s, packed_enc_v, cu_seqlens_enc), each with
            `num_tokens` extra rows prepended per jet.
        """
        packed_enc_s, cu_seqlens_enc = prepend_tokens_to_packed_tensor(
            packed_s, cu_seqlens, self._scalar.to(packed_s.dtype)
        )
        packed_enc_v, _ = prepend_tokens_to_packed_tensor(
            packed_v, cu_seqlens, self._vector.to(packed_v.dtype).unsqueeze(1)
        )
        return packed_enc_s, packed_enc_v, cu_seqlens_enc

    def strip(
        self,
        out_s: Tensor,
        out_v: Tensor,
        cu_seqlens_enc: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Removes the spurion tokens from the encoder's output.

        Args:
            out_s: Encoder scalar output, spurion tokens included. Shape (N, scalar_dim).
            out_v: Encoder vector output, spurion tokens included. Shape (N, vector_channels, 4).
            cu_seqlens_enc: Cumulative sequence lengths including the spurion tokens.

        Returns:
            Tuple of (out_s, out_v, cu_seqlens) with the spurion tokens
            stripped back out and `cu_seqlens` matching the pre-prepend input.
        """
        out_s_stripped, cu_seqlens = remove_tokens_from_packed_tensor(
            out_s, cu_seqlens_enc, n_tokens=self._num_tokens
        )
        out_v_stripped, _ = remove_tokens_from_packed_tensor(
            out_v, cu_seqlens_enc, n_tokens=self._num_tokens
        )
        return out_s_stripped, out_v_stripped, cu_seqlens
