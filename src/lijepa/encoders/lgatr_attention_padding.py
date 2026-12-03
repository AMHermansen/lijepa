"""Head-dimension padding for the varlen attention backend `lgatr` dispatches to.

`LGATrSlim` forms each attention head by concatenating `hidden_v * 4` vector components
with `hidden_s` scalar components, so its head dimension is
`vector_channels // num_heads * 4 + scalar_channels // num_heads`. That expression is
frequently not a multiple of 8, which flash-attention-style kernels require - the
reference tagger's 96 scalar / 32 vector channels over 8 heads lands on 28.

This project always passes `cu_seq_q`/`cu_seq_k`, so `lgatr`'s backend selection resolves
to `varlen`.

The flash-style `varlen` kernel only runs in fp16 or bf16 and casts float32 inputs to
`torch.get_autocast_gpu_dtype()`, which is bf16 even outside autocast. Float32 queries
therefore take `packed_attention_in_input_dtype` instead.

WARNING: the float32 path is for ablations only (the exactly SO(1,3)-invariant
`lgatr_nospurion_impact_*` arms). It is several times slower than the bf16 varlen path and
is not recommended for final runs.
"""

from __future__ import annotations

import functools
import logging
import math
from typing import TYPE_CHECKING, Any, Protocol

import torch as th
from lgatr.primitives import attention_backends
from torch import Tensor
from torch.utils.checkpoint import checkpoint

if TYPE_CHECKING:
    from collections.abc import Callable


HEAD_DIM_MULTIPLE = 8
SEQUENCES_PER_ATTENTION_CHUNK = 512
_PATCHED_BACKEND = "varlen"

logger = logging.getLogger(__name__)


class AttentionBackend(Protocol):
    """The shape `lgatr`'s backend registry expects of each of its entries."""

    attention: Callable[..., Tensor]


class _PaddedVarlenBackend:
    """Registry entry wrapping the real varlen backend with head-dimension padding.

    Substituted for the `varlen` entry of `lgatr`'s backend registry; the
    underlying `lgatr` module is left untouched, so the override reverses by
    restoring the registry key.
    """

    def __init__(self, wrapped: AttentionBackend) -> None:
        self.wrapped = wrapped
        padded_attention = with_padded_head_dim(wrapped.attention)

        def attention(
            query: Tensor, key: Tensor, value: Tensor, *args: Any, **kwargs: Any
        ) -> Tensor:
            if query.dtype == th.float32:
                _warn_float32_attention_is_slow()
                return packed_attention_in_input_dtype(
                    query, key, value, *args, **kwargs
                )
            return padded_attention(query, key, value, *args, **kwargs)

        self.attention = attention


def packed_attention_in_input_dtype(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    cu_seq_q: Tensor,
    cu_seq_k: Tensor,
    scale: float | None = None,
    **_: Any,
) -> Tensor:
    """Self-attention within each packed sequence, computed in the dtype of the inputs.

    ABLATION ONLY: several times slower than the bf16 varlen kernel; never use it for final
    runs.

    Chunks of `SEQUENCES_PER_ATTENTION_CHUNK` sequences are scattered into a zero-padded
    dense batch, attended with a key mask and gathered back, so no sequence attends across a
    boundary. Each chunk is gradient-checkpointed: the dense copies are recomputed in the
    backward pass instead of being kept for every layer.

    Args:
        query: Packed queries. Shape (1, heads, items, channels).
        key: Packed keys, same shape as `query`.
        value: Packed values, same shape as `query`.
        cu_seq_q: Cumulative sequence lengths of the queries. Shape (num_sequences + 1,).
        cu_seq_k: Cumulative sequence lengths of the keys; must equal `cu_seq_q`.
        scale: Softmax scale; `None` means `1/sqrt(channels)`.

    Returns:
        Attention output with the shape of `query`.
    """
    if not th.equal(cu_seq_q, cu_seq_k):
        raise ValueError("packed_attention_in_input_dtype supports self-attention only")
    boundaries = cu_seq_q.tolist()
    outputs = []
    for first in range(0, len(boundaries) - 1, SEQUENCES_PER_ATTENTION_CHUNK):
        last = min(first + SEQUENCES_PER_ATTENTION_CHUNK, len(boundaries) - 1)
        start, end = boundaries[first], boundaries[last]
        lengths = cu_seq_q[first + 1 : last + 1] - cu_seq_q[first:last]
        outputs.append(
            checkpoint(
                _dense_block_attention,
                query[:, :, start:end],
                key[:, :, start:end],
                value[:, :, start:end],
                lengths,
                scale,
                use_reentrant=False,
            )
        )
    return th.cat(outputs, dim=2)


@functools.cache
def _warn_float32_attention_is_slow() -> None:
    """Logs, once per process, that float32 attention is an ablation-only slow path."""
    logger.warning(
        "Float32 attention is running through the dense fallback, which is several times "
        "slower than the bf16 varlen kernel. It exists only for ablations (exactly "
        "SO(1,3)-invariant arms)."
    )


def _dense_block_attention(
    query: Tensor, key: Tensor, value: Tensor, lengths: Tensor, scale: float | None
) -> Tensor:
    """Attention within the consecutive packed sequences of the given lengths."""
    device = query.device
    lengths = lengths.long()
    max_length = int(lengths.max())
    sequence_index = th.repeat_interleave(
        th.arange(lengths.numel(), device=device), lengths
    )
    starts = lengths.cumsum(0) - lengths
    position = th.arange(query.shape[2], device=device) - starts[sequence_index]

    def to_dense(packed: Tensor) -> Tensor:
        _, heads, _, channels = packed.shape
        dense = packed.new_zeros(lengths.numel(), heads, max_length, channels)
        dense[sequence_index, :, position] = packed[0].transpose(0, 1)
        return dense

    key_valid = (
        th.arange(max_length, device=device)[None, :] < lengths.clamp(min=1)[:, None]
    )
    dense_output = th.nn.functional.scaled_dot_product_attention(
        to_dense(query),
        to_dense(key),
        to_dense(value),
        attn_mask=key_valid[:, None, None, :],
        scale=scale,
    )
    return dense_output[sequence_index, :, position].transpose(0, 1).unsqueeze(0)


def pad_head_dim_to_multiple(
    tensor: Tensor, multiple: int = HEAD_DIM_MULTIPLE
) -> Tensor:
    """Zero-pad a tensor's trailing head dimension up to a multiple of `multiple`.

    Args:
        tensor: Attention query, key or value, with the head dimension last.
        multiple: Alignment the head dimension must satisfy.

    Returns:
        The tensor unchanged when its head dimension is already aligned, otherwise a
        zero-padded copy whose head dimension is the next multiple of `multiple`.
    """
    head_dim = tensor.shape[-1]
    padded_head_dim = _padded_head_dim(head_dim, multiple)
    if padded_head_dim == head_dim:
        return tensor
    return th.nn.functional.pad(tensor, (0, padded_head_dim - head_dim))


def with_padded_head_dim(
    attention: Callable[..., Tensor], multiple: int = HEAD_DIM_MULTIPLE
) -> Callable[..., Tensor]:
    """Wrap an attention function so unaligned head dimensions are zero-padded.

    Args:
        attention: Attention callable taking `(query, key, value, ...)` with the head
            dimension last and accepting a `scale` keyword.
        multiple: Alignment the wrapped kernel requires of the head dimension.

    Returns:
        A callable with the same signature that pads on the way in, restores the original
        head dimension on the way out, and is a pass-through when the head dimension is
        already aligned. A caller-supplied `scale` is forwarded untouched; otherwise it is
        pinned to the unpadded `1/sqrt(head_dim)` so padding cannot change the softmax
        temperature.
    """

    def padded_attention(
        query: Tensor, key: Tensor, value: Tensor, *args: Any, **kwargs: Any
    ) -> Tensor:
        head_dim = query.shape[-1]
        if _padded_head_dim(head_dim, multiple) == head_dim:
            return attention(query, key, value, *args, **kwargs)
        if kwargs.get("scale") is None:
            kwargs["scale"] = 1.0 / math.sqrt(head_dim)
        out = attention(
            pad_head_dim_to_multiple(query, multiple),
            pad_head_dim_to_multiple(key, multiple),
            pad_head_dim_to_multiple(value, multiple),
            *args,
            **kwargs,
        )
        return out[..., :head_dim]

    return padded_attention


def enable_lgatr_head_dim_padding() -> bool:
    """Point `lgatr`'s `varlen` backend registry entry at the padded wrapper.

    `lgatr.primitives.attention.scaled_dot_product_attention` resolves the backend through
    `attention_backends.get_attention_backend`, which reads
    `attention_backends._REGISTRY`, so overriding that entry reaches both `LGATrSlim` and
    `lijepa.encoders.scalar_transformer`. Repeated calls are a no-op, so the wrapper
    is never applied twice.

    Returns:
        True if the `varlen` entry is now padded, False if the registry has no `varlen`
        entry to override (the backend needs a CUDA build of torch).
    """
    registry = attention_backends._REGISTRY
    backend = registry.get(_PATCHED_BACKEND)
    if backend is None:
        logger.warning(
            "lgatr has no %r attention backend registered; head-dimension padding was "
            "not enabled.",
            _PATCHED_BACKEND,
        )
        return False
    if isinstance(backend, _PaddedVarlenBackend):
        return True
    registry[_PATCHED_BACKEND] = _PaddedVarlenBackend(backend)
    logger.info(
        "Overrode lgatr attention backend %r with head-dimension padding to a multiple "
        "of %d.",
        _PATCHED_BACKEND,
        HEAD_DIM_MULTIPLE,
    )
    return True


def lgatr_head_dim_padding_enabled() -> bool:
    """Whether `lgatr`'s `varlen` backend entry is currently the padded wrapper."""
    return isinstance(
        attention_backends._REGISTRY.get(_PATCHED_BACKEND), _PaddedVarlenBackend
    )


def compute_lgatr_head_dim(
    scalar_channels: int, vector_channels: int, num_heads: int
) -> int:
    """The attention head dimension LGATrSlim builds from these channel counts.

    Mirrors `lgatr.nets.lgatr_slim.SelfAttention.__init__`, which sets
    `hidden_v_channels = max(attn_ratio * v_channels // num_heads, 1)` and
    `hidden_s_channels = max(attn_ratio * s_channels // num_heads, 4)` and then
    concatenates the flattened 4-component vectors with the scalars.

    Args:
        scalar_channels: Hidden scalar channel count.
        vector_channels: Hidden Lorentz vector channel count.
        num_heads: Number of attention heads.

    Returns:
        The per-head query/key/value width.
    """
    hidden_v = max(vector_channels // num_heads, 1)
    hidden_s = max(scalar_channels // num_heads, 4)
    return hidden_v * 4 + hidden_s


def validate_lgatr_head_dim(
    scalar_channels: int,
    vector_channels: int,
    num_heads: int,
    label: str = "",
) -> None:
    """Assert the attention head dimension is one the active backend can serve.

    LGATrSlim concatenates vector (4-component) and scalar
    features per head to form the Q/K/V tensors. Flash-attention-style kernels
    require that combined head dimension to be a multiple of 8. When
    `lijepa.encoders.lgatr_attention_padding.enable_lgatr_head_dim_padding`
    has wrapped the backends, any head dimension is served exactly by zero-padding
    up to that alignment, and this check passes unconditionally.

    Args:
        scalar_channels: Hidden scalar channel count.
        vector_channels: Hidden Lorentz vector channel count.
        num_heads: Number of attention heads.
        label: Optional prefix for the error message.

    Raises:
        ValueError: If the head dimension is not a multiple of 8 and head-dimension
            padding has not been enabled.
    """
    head_dim = compute_lgatr_head_dim(scalar_channels, vector_channels, num_heads)
    if head_dim % HEAD_DIM_MULTIPLE == 0 or lgatr_head_dim_padding_enabled():
        return
    hidden_v = max(vector_channels // num_heads, 1)
    hidden_s = max(scalar_channels // num_heads, 4)
    prefix = f"{label}: " if label else ""
    raise ValueError(
        f"{prefix}flash-attention head_dim = hidden_v*4 + hidden_s "
        f"= {hidden_v}*4 + {hidden_s} = {head_dim} must be divisible by 8. "
        f"Adjust scalar_channels={scalar_channels}, "
        f"vector_channels={vector_channels}, or num_heads={num_heads}, or call "
        f"lijepa.encoders.lgatr_attention_padding."
        f"enable_lgatr_head_dim_padding() to zero-pad it."
    )


def _padded_head_dim(head_dim: int, multiple: int) -> int:
    """The next multiple of `multiple` at or above `head_dim`."""
    return ((head_dim + multiple - 1) // multiple) * multiple
