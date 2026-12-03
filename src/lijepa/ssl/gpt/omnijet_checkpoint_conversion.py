"""One-off conversion of an OmniJet-alpha VQ-VAE Lightning checkpoint to a tensor state dict.

The original checkpoint pickles `gabbro` classes in its hyperparameters, and its
codebook is stored as a raw embedding plus a learned per-group affine transform
(`vqtorch.nn.VectorQuant`). The converted file holds the `OmniJetTokenizer`
state dict with the affine transform applied to the codebook, so loading it needs
neither `gabbro` nor `vqtorch`.

Usage:
    python -m lijepa.ssl.gpt.omnijet_checkpoint_conversion ORIGINAL.ckpt OUTPUT.pt
"""

from __future__ import annotations

import argparse
import sys
import types
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch as th
import yaml
from torch import Tensor

from lijepa.ssl.gpt.omnijet_tokenizer import (
    OmniJetTokenizer,
    build_omnijet_tokenizer,
    resolve_config_path,
)

_ENCODER_PREFIXES = (
    "input_projection.",
    "encoder_normformer.",
    "latent_projection_in.",
)
_GABBRO_MODULES = (
    "gabbro",
    "gabbro.models",
    "gabbro.models.vqvae",
    "gabbro.schedulers",
    "gabbro.schedulers.lr_scheduler",
)


class _MissingModuleStub:
    """Stand-in for any `gabbro` class referenced by the checkpoint's pickled hyperparameters."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def __call__(self, *args: object, **kwargs: object) -> _MissingModuleStub:
        return self


class _StubModule(types.ModuleType):
    """Module whose every attribute resolves to `_MissingModuleStub`."""

    def __getattr__(self, name: str) -> type[_MissingModuleStub]:
        return _MissingModuleStub


@contextmanager
def _stub_gabbro_modules() -> Iterator[None]:
    """Register dummy `gabbro` modules for the duration of an unpickle."""
    installed: list[str] = []
    try:
        for name in _GABBRO_MODULES:
            if name not in sys.modules:
                sys.modules[name] = _StubModule(name)
                installed.append(name)
        yield
    finally:
        for name in installed:
            sys.modules.pop(name, None)


def _load_original_state_dict(checkpoint_path: Path) -> dict[str, Tensor]:
    """Read the `state_dict` of a Lightning checkpoint that pickles `gabbro` classes."""
    with _stub_gabbro_modules():
        checkpoint = th.load(checkpoint_path, map_location="cpu", weights_only=False)
    return checkpoint["state_dict"]


def _effective_codebook(
    state_dict: dict[str, Tensor], affine_lr: float, affine_groups: int
) -> Tensor:
    """Codebook with the learned affine reparameterization applied. Shape (num_codes, latent_dim)."""
    codebook = state_dict["model.vqlayer.codebook.weight"]
    if affine_lr <= 0:
        return codebook
    num_codes, channels = codebook.shape
    scale = (
        1.0 + affine_lr * state_dict["model.vqlayer.affine_transform.scale"]
    ).unsqueeze(1)
    bias = (affine_lr * state_dict["model.vqlayer.affine_transform.bias"]).unsqueeze(1)
    grouped = codebook.view(affine_groups, -1, channels)
    return (scale * grouped + bias).reshape(num_codes, channels)


def _load_encoder_weights(
    tokenizer: OmniJetTokenizer, original: dict[str, Tensor]
) -> None:
    """Copy the encoder-side tensors of the original checkpoint into the tokenizer."""
    encoder_state = {
        key.removeprefix("model."): value
        for key, value in original.items()
        if key.removeprefix("model.").startswith(_ENCODER_PREFIXES)
    }
    result = tokenizer.load_state_dict(encoder_state, strict=False)
    missing = [key for key in result.missing_keys if not key.startswith("quantizer.")]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"Encoder weights do not match: missing={missing}, "
            f"unexpected={result.unexpected_keys}"
        )


def convert_omnijet_checkpoint(
    checkpoint_path: Path, output_path: Path, config_path: str | None = None
) -> None:
    """Write the tensor state dict of an OmniJet-alpha tokenizer.

    Args:
        checkpoint_path: Original OmniJet-alpha VQ-VAE Lightning checkpoint.
        output_path: Destination of the converted state dict.
        config_path: OmniJet-alpha `config.yaml`; located next to the checkpoint when omitted.
    """
    yaml_config: dict[str, Any] = yaml.safe_load(
        resolve_config_path(checkpoint_path, config_path).read_text()
    )
    vq_kwargs = yaml_config["model"]["model_kwargs"]["vq_kwargs"]
    original = _load_original_state_dict(checkpoint_path)

    tokenizer = build_omnijet_tokenizer(yaml_config)
    _load_encoder_weights(tokenizer, original)
    codebook = _effective_codebook(
        original,
        affine_lr=float(vq_kwargs.get("affine_lr", 0.0)),
        affine_groups=int(vq_kwargs.get("affine_groups", 1)),
    )
    # The library keeps its codebook in `_codebook.embed` with a leading codebook-head axis.
    tokenizer.quantizer._codebook.embed.data.copy_(codebook.unsqueeze(0))
    th.save(tokenizer.state_dict(), output_path)


def main() -> None:
    """Command-line entry point of the conversion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_path", type=Path)
    parser.add_argument("output_path", type=Path)
    parser.add_argument("--config_path", default=None)
    args = parser.parse_args()
    convert_omnijet_checkpoint(args.checkpoint_path, args.output_path, args.config_path)


if __name__ == "__main__":
    main()
