"""Scalar-only version of `lgatr`'s `LGATrSlim` block family."""

from __future__ import annotations

import math

import torch as th
import torch.nn as nn
from lgatr.nets.lgatr_slim import get_nonlinearity
from lgatr.primitives.attention import scaled_dot_product_attention
from lgatr.utils.misc import minimum_autocast_precision
from torch import Tensor


def validate_scalar_transformer_head_dim(
    scalar_channels: int,
    num_heads: int,
    attn_ratio: int = 1,
    label: str = "",
) -> None:
    """Assert that the scalar-only attention head dimension is a multiple of 8.

    Scalar analog of `lgatr_attention_padding.validate_lgatr_head_dim` - there is
    no vector component in q/k/v here, so the constraint is just on the
    scalar hidden-channel-per-head count.

    Args:
        scalar_channels: Hidden scalar channel count.
        num_heads: Number of attention heads.
        attn_ratio: Attention hidden-dimension expansion ratio.
        label: Optional prefix for the error message (e.g. "encoder").

    Raises:
        ValueError: If the effective head dimension is not a multiple of 8.
    """
    head_dim = max(attn_ratio * scalar_channels // num_heads, 4)
    if head_dim % 8 != 0:
        prefix = f"{label}: " if label else ""
        raise ValueError(
            f"{prefix}effective attention head dimension must be a multiple of 8 "
            f"for flash-attention, got {head_dim} (scalar_channels={scalar_channels}, "
            f"num_heads={num_heads}, attn_ratio={attn_ratio})."
        )


# Force forward in fp32 to match lgatr's RMSNorm.
class ScalarRMSNorm(nn.Module):
    """Scalar-only reduction of `lgatr`'s `RMSNorm`: the `v_channels -> 0` limit, normalizing by `mean(s_squared_norm)`."""

    def __init__(self, epsilon: float = 0.01) -> None:
        super().__init__()
        self._epsilon = epsilon

    def forward(self, scalars: Tensor) -> Tensor:
        """Normalize scalar features.

        Args:
            scalars: Scalar features. Shape (..., s_channels).

        Returns:
            Normalized scalars, same shape as input.
        """
        result = self._normalize(scalars)
        # minimum_autocast_precision's decorator is typed loosely (its output
        # type also covers the tuple-return case it supports); narrow back to
        # Tensor for the type checker - this function only ever passes it one.
        assert isinstance(result, Tensor)
        return result

    @minimum_autocast_precision(th.float32)
    def _normalize(self, scalars: Tensor) -> Tensor:
        """Compute the actual RMS normalization, at minimum float32 precision."""
        mean_squared_norm = scalars.square().mean(dim=-1)
        norm = th.rsqrt(mean_squared_norm + self._epsilon)
        return scalars * norm[..., None]


def _reset_scalar_linear_(linear: nn.Linear, factor: float = 1.0) -> None:
    """Reproduce `lgatr.nets.lgatr_slim.Linear.reset_parameters`'s scalar branch.

    Bias is left at `nn.Linear`'s own default init, matching `lgatr`'s
    `Linear`, which only overrides `.weight`.
    """
    fan_in = max(linear.in_features, 1)
    bound = factor / math.sqrt(fan_in)
    nn.init.uniform_(linear.weight, a=-bound, b=bound)


class ScalarGatedLinearUnit(nn.Module):
    """Scalar-only reduction of `lgatr`'s `GatedLinearUnit`."""

    def __init__(
        self, in_s_channels: int, out_s_channels: int, nonlinearity: str = "gelu"
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_s_channels, 2 * out_s_channels)
        _reset_scalar_linear_(self.linear, factor=1.0)
        self.nonlinearity = get_nonlinearity(nonlinearity)

    def forward(self, scalars: Tensor) -> Tensor:
        """Apply the gated linear unit.

        Args:
            scalars: Scalar features. Shape (..., in_s_channels).

        Returns:
            Gated output. Shape (..., out_s_channels).
        """
        pre, gates = self.linear(scalars).chunk(2, dim=-1)
        return self.nonlinearity(gates) * pre


class ScalarMLP(nn.Module):
    """Scalar-only reduction of `lgatr`'s `MLP`."""

    def __init__(
        self,
        s_channels: int,
        nonlinearity: str = "gelu",
        mlp_ratio: int = 2,
        num_layers: int = 2,
        dropout_prob: float | None = None,
    ) -> None:
        super().__init__()
        assert num_layers >= 2
        s_channels_list = (
            [s_channels] + [mlp_ratio * s_channels] * (num_layers - 1) + [s_channels]
        )

        layers: list[nn.Module] = []
        for i in range(num_layers - 1):
            layers.append(
                ScalarGatedLinearUnit(
                    in_s_channels=s_channels_list[i],
                    out_s_channels=s_channels_list[i + 1],
                    nonlinearity=nonlinearity,
                )
            )
            if dropout_prob is not None:
                layers.append(nn.Dropout(dropout_prob))
        final_linear = nn.Linear(s_channels_list[-2], s_channels_list[-1])
        _reset_scalar_linear_(final_linear, factor=1.0)
        layers.append(final_linear)

        self.layers = nn.ModuleList(layers)

    def forward(self, scalars: Tensor) -> Tensor:
        """Apply the MLP.

        Args:
            scalars: Scalar features. Shape (..., s_channels).

        Returns:
            Output scalars, same shape as input.
        """
        out = scalars
        for layer in self.layers:
            out = layer(out)
        return out


class ScalarSelfAttention(nn.Module):
    """Scalar-only reduction of `lgatr`'s `SelfAttention`."""

    def __init__(
        self,
        s_channels: int,
        num_heads: int,
        attn_ratio: int = 1,
        dropout_prob: float | None = None,
    ) -> None:
        super().__init__()
        self.hidden_s_channels = max(attn_ratio * s_channels // num_heads, 4)
        self.num_heads = num_heads

        self.linear_in = nn.Linear(s_channels, 3 * self.hidden_s_channels * num_heads)
        _reset_scalar_linear_(self.linear_in, factor=0.1)
        self.linear_out = nn.Linear(self.hidden_s_channels * num_heads, s_channels)
        _reset_scalar_linear_(self.linear_out, factor=0.1)
        self.norm = ScalarRMSNorm()
        self.dropout = nn.Dropout(dropout_prob) if dropout_prob is not None else None

    def _pre_attention_reshape(self, qkv_s: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        qkv_s = (
            qkv_s.unflatten(-1, (3, self.hidden_s_channels, self.num_heads))
            .movedim(-3, 0)
            .movedim(-1, -3)
        )
        # normalize for stability, matching lgatr's SelfAttention
        qkv_s = self.norm(qkv_s)
        q_s, k_s, v_s = qkv_s.unbind(0)
        return q_s, k_s, v_s

    def forward(self, scalars: Tensor, **attn_kwargs) -> Tensor:
        """Apply scalar-only self-attention.

        Args:
            scalars: Scalar features. Shape (..., s_channels).
            **attn_kwargs: Forwarded to `lgatr.primitives.attention.scaled_dot_product_attention`
                (e.g. `cu_seq_q`/`cu_seq_k`/`max_q`/`max_k` for the varlen backend).

        Returns:
            Output scalars, same shape as input.
        """
        qkv_s = self.linear_in(scalars)
        q, k, v = self._pre_attention_reshape(qkv_s)
        out = scaled_dot_product_attention(q, k, v, **attn_kwargs)
        h_s = out.movedim(-3, -2).flatten(-2, -1)
        out_s = self.linear_out(h_s)
        if self.dropout is not None:
            out_s = self.dropout(out_s)
        return out_s


class ScalarTransformerBlock(nn.Module):
    """Scalar-only reduction of `lgatr`'s `LGATrSlimBlock`.

    Pre-norm, 2 residual branches (self-attention then MLP) - identical
    structure to `LGATrSlimBlock.forward`, scalars only.
    """

    def __init__(
        self,
        s_channels: int,
        num_heads: int,
        nonlinearity: str = "gelu",
        mlp_ratio: int = 2,
        attn_ratio: int = 1,
        num_layers_mlp: int = 2,
        dropout_prob: float | None = None,
    ) -> None:
        super().__init__()
        self.norm = ScalarRMSNorm()
        self.attention = ScalarSelfAttention(
            s_channels=s_channels,
            num_heads=num_heads,
            attn_ratio=attn_ratio,
            dropout_prob=dropout_prob,
        )
        self.mlp = ScalarMLP(
            s_channels=s_channels,
            nonlinearity=nonlinearity,
            mlp_ratio=mlp_ratio,
            num_layers=num_layers_mlp,
            dropout_prob=dropout_prob,
        )

    def forward(self, scalars: Tensor, **attn_kwargs) -> Tensor:
        """Apply one pre-norm attention-then-MLP block.

        Args:
            scalars: Scalar features. Shape (..., s_channels).
            **attn_kwargs: Forwarded to the attention sub-layer.

        Returns:
            Output scalars, same shape as input.
        """
        h_s = self.norm(scalars)
        h_s = self.attention(h_s, **attn_kwargs)
        outputs_s = scalars + h_s

        h_s = self.norm(outputs_s)
        h_s = self.mlp(h_s)
        outputs_s = outputs_s + h_s
        return outputs_s


class ScalarTransformer(nn.Module):
    """Scalar-only reduction of `lgatr`'s `LGATrSlim`.

    `linear_in` -> `num_blocks` x `ScalarTransformerBlock` -> `linear_out`.
    """

    def __init__(
        self,
        in_s_channels: int,
        out_s_channels: int,
        hidden_s_channels: int,
        num_blocks: int,
        num_heads: int,
        nonlinearity: str = "gelu",
        mlp_ratio: int = 2,
        attn_ratio: int = 1,
        num_layers_mlp: int = 2,
        dropout_prob: float | None = None,
    ) -> None:
        super().__init__()
        self.linear_in = nn.Linear(in_s_channels, hidden_s_channels)
        _reset_scalar_linear_(self.linear_in, factor=1.0)

        self.blocks = nn.ModuleList(
            [
                ScalarTransformerBlock(
                    s_channels=hidden_s_channels,
                    num_heads=num_heads,
                    nonlinearity=nonlinearity,
                    mlp_ratio=mlp_ratio,
                    attn_ratio=attn_ratio,
                    num_layers_mlp=num_layers_mlp,
                    dropout_prob=dropout_prob,
                )
                for _ in range(num_blocks)
            ]
        )

        self.linear_out = nn.Linear(hidden_s_channels, out_s_channels)
        _reset_scalar_linear_(self.linear_out, factor=1.0)

    def forward(self, scalars: Tensor, **attn_kwargs) -> Tensor:
        """Apply the full scalar-only LGATr-block-family transformer.

        Args:
            scalars: Scalar features. Shape (..., in_s_channels).
            **attn_kwargs: Forwarded to every block's attention sub-layer.

        Returns:
            Output scalars. Shape (..., out_s_channels).
        """
        h_s = self.linear_in(scalars)
        for block in self.blocks:
            h_s = block(h_s, **attn_kwargs)
        return self.linear_out(h_s)
