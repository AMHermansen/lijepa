"""Frozen OmniJet-alpha VQ-VAE constituent tokenizer (encoder + codebook only).

Rebuilds the NormFormer encoder half of the OmniJet-alpha VQ-VAE
(`github.com/uhh-pd-ml/omnijet_alpha`) and assigns codebook indices with
`vector_quantize_pytorch.VectorQuantize`. Maps `(part_pt, part_etarel,
part_phirel)` constituents to integer codebook indices, matching
`VQVAELightning.tokenize_ak_array`.

The tokenizer loads a plain tensor state dict; `omnijet_checkpoint_conversion`
produces it from the original Lightning checkpoint.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch as th
import torch.nn as nn
import yaml
from torch import Tensor
from vector_quantize_pytorch import VectorQuantize

_OMNIJET_FEATURES = ("part_pt", "part_etarel", "part_phirel")

_PP_FUNCS: dict[str, Callable[[Tensor], Tensor]] = {
    "np.log": th.log,
    "np.log1p": th.log1p,
    "np.arctanh": th.arctanh,
}


@dataclass
class OmniJetTokenizerConfig:
    """Locates a converted OmniJet-alpha tokenizer state dict and the training config.

    Parameters:
        checkpoint_path: Path to the tensor state dict written by
            `omnijet_checkpoint_conversion`.
        config_path: Path to the OmniJet-alpha `config.yaml` holding the model
            architecture (`model.model_kwargs`) and feature preprocessing
            (`data.dataset_kwargs_common.feature_dict`). Defaults to `config.yaml`
            next to the checkpoint, then the grandparent directory.
    """

    checkpoint_path: str
    config_path: str | None = None


class _NormformerBlock(nn.Module):
    """Reimplementation of `gabbro.models.vqvae.NormformerBlock` (NormFormer-style pre-norm block)."""

    def __init__(self, input_dim: int, mlp_dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(input_dim)
        self.attn = nn.MultiheadAttention(
            input_dim, num_heads, batch_first=True, dropout=0.1
        )
        self.norm2 = nn.LayerNorm(input_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, mlp_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_dim, input_dim),
        )

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        """Apply the block; `mask` is a float (B, N) valid-token indicator."""
        x = x * mask.unsqueeze(-1)
        x_norm = self.norm1(x)
        attn_output, _ = self.attn(
            x_norm, x_norm, x_norm, key_padding_mask=mask != 1, need_weights=False
        )
        attn_res = self.norm2(attn_output) + x
        return self.mlp(attn_res) + attn_res


class _NormformerStack(nn.Module):
    """Reimplementation of `gabbro.models.vqvae.NormformerStack`."""

    def __init__(self, hidden_dim: int, num_heads: int, num_blocks: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            _NormformerBlock(hidden_dim, hidden_dim, num_heads)
            for _ in range(num_blocks)
        )

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        """Run every block, then zero padded tokens."""
        for block in self.blocks:
            x = block(x, mask=mask)
        return x * mask.unsqueeze(-1)


class OmniJetTokenizer(nn.Module):
    """Frozen OmniJet-alpha VQ-VAE encoder that maps constituents to codebook indices.

    Construct via `load_omnijet_tokenizer`. All parameters are frozen and the
    module runs in eval mode; `encode` runs under `torch.no_grad()`.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        num_heads: int,
        num_blocks: int,
        num_codes: int,
        feature_dict: dict[str, dict[str, Any]],
    ) -> None:
        super().__init__()
        self._feature_dict = feature_dict
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.encoder_normformer = _NormformerStack(hidden_dim, num_heads, num_blocks)
        self.latent_projection_in = nn.Linear(hidden_dim, latent_dim)
        self.quantizer = VectorQuantize(dim=latent_dim, codebook_size=num_codes)

    @property
    def num_codes(self) -> int:
        """Codebook size (number of distinct constituent tokens)."""
        return self.quantizer.codebook_size

    def preprocess(
        self, part_pt: Tensor, part_etarel: Tensor, part_phirel: Tensor
    ) -> Tensor:
        """Apply the checkpoint's `feature_dict` value transform to raw constituent features.

        Reproduces `gabbro.utils.arrays.ak_select_and_preprocess`'s per-feature
        value path (`func`, then optional clip, then `- subtract_by`, then
        `* multiply_by`) for the three OmniJet-alpha input features. The
        `larger_than` / `smaller_than` entries are constituent *selection* cuts,
        not value transforms - see `selection_mask`.

        Args:
            part_pt: Constituent transverse momentum (GeV). Shape (B, N).
            part_etarel: Constituent pseudorapidity relative to the jet. Shape (B, N).
            part_phirel: Constituent azimuth relative to the jet. Shape (B, N).

        Returns:
            Stacked preprocessed features. Shape (B, N, 3).
        """
        raw = {
            "part_pt": part_pt,
            "part_etarel": part_etarel,
            "part_phirel": part_phirel,
        }
        columns = [
            self._apply_feature_pp(name, raw[name]) for name in _OMNIJET_FEATURES
        ]
        return th.stack(columns, dim=-1)

    def selection_mask(
        self, part_pt: Tensor, part_etarel: Tensor, part_phirel: Tensor
    ) -> Tensor:
        """Constituents kept by the `feature_dict`'s `larger_than` / `smaller_than` cuts.

        `ak_select_and_preprocess` drops constituents failing any feature's range
        cut before tokenizing (OmniJet-alpha uses `-0.8 < etarel, phirel < 0.8`).

        Args:
            part_pt: Constituent pt (GeV). Shape (B, N).
            part_etarel: Constituent eta relative to the jet. Shape (B, N).
            part_phirel: Constituent phi relative to the jet. Shape (B, N).

        Returns:
            Bool tensor, True where the constituent passes every cut. Shape (B, N).
        """
        raw = {
            "part_pt": part_pt,
            "part_etarel": part_etarel,
            "part_phirel": part_phirel,
        }
        keep = th.ones_like(part_pt, dtype=th.bool)
        for name in _OMNIJET_FEATURES:
            params = self._feature_dict.get(name) or {}
            lower = params.get("larger_than")
            upper = params.get("smaller_than")
            if lower is not None:
                keep = keep & (raw[name] > lower)
            if upper is not None:
                keep = keep & (raw[name] < upper)
        return keep

    @th.no_grad()
    def encode(
        self, part_pt: Tensor, part_etarel: Tensor, part_phirel: Tensor, mask: Tensor
    ) -> Tensor:
        """Tokenize a padded batch of constituents into codebook indices.

        Args:
            part_pt: Constituent pt (GeV). Shape (B, N).
            part_etarel: Constituent eta relative to the jet. Shape (B, N).
            part_phirel: Constituent phi relative to the jet. Shape (B, N).
            mask: Valid-constituent indicator. Shape (B, N).

        Returns:
            Codebook indices for every constituent slot (padded slots hold
            arbitrary indices). Shape (B, N), long.
        """
        # Run exactly as the tokenizer was trained (float32), regardless of any
        # outer bf16 autocast the SSL training loop has active.
        with th.autocast(device_type=mask.device.type, enabled=False):
            features = self.preprocess(part_pt, part_etarel, part_phirel).float()
            float_mask = mask.float()
            hidden = self.input_projection(features)
            hidden = self.encoder_normformer(hidden, mask=float_mask)
            latents = self.latent_projection_in(hidden) * float_mask.unsqueeze(-1)
            _, indices, _ = self.quantizer(latents)
            return indices

    def _apply_feature_pp(self, name: str, values: Tensor) -> Tensor:
        """Apply one feature's `feature_dict` entry (func -> clip -> subtract -> multiply)."""
        params = self._feature_dict.get(name) or {}
        func_name = params.get("func")
        if func_name is not None:
            if func_name not in _PP_FUNCS:
                raise ValueError(
                    f"Unsupported OmniJet preprocessing func {func_name!r} for {name!r}; "
                    f"known: {sorted(_PP_FUNCS)}"
                )
            values = _PP_FUNCS[func_name](values)
        clip_min = params.get("clip_min")
        clip_max = params.get("clip_max")
        if clip_min is not None or clip_max is not None:
            values = values.clamp(min=clip_min, max=clip_max)
        values = values - float(params.get("subtract_by", 0.0))
        return values * float(params.get("multiply_by", 1.0))


def resolve_config_path(checkpoint_path: Path, config_path: str | None) -> Path:
    """Locate the OmniJet-alpha `config.yaml` belonging to a checkpoint.

    Args:
        checkpoint_path: Path to the checkpoint file.
        config_path: Explicit config location; returned unchanged when given.

    Returns:
        Path to the config file.

    Raises:
        FileNotFoundError: If no `config.yaml` sits next to the checkpoint or its parent.
    """
    if config_path is not None:
        return Path(config_path)
    for candidate in (
        checkpoint_path.parent / "config.yaml",
        checkpoint_path.parent.parent / "config.yaml",
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No config.yaml found next to {checkpoint_path} or its parent; "
        "pass config_path explicitly."
    )


def build_omnijet_tokenizer(yaml_config: dict[str, Any]) -> OmniJetTokenizer:
    """Construct a randomly initialised tokenizer with the architecture a config describes.

    Args:
        yaml_config: Parsed OmniJet-alpha `config.yaml`.

    Returns:
        An `OmniJetTokenizer` in training mode with fresh weights.
    """
    model_kwargs = yaml_config["model"]["model_kwargs"]
    return OmniJetTokenizer(
        input_dim=model_kwargs["input_dim"],
        hidden_dim=model_kwargs["hidden_dim"],
        latent_dim=model_kwargs["latent_dim"],
        num_heads=model_kwargs["num_heads"],
        num_blocks=model_kwargs["num_blocks"],
        num_codes=model_kwargs["vq_kwargs"]["num_codes"],
        feature_dict=yaml_config["data"]["dataset_kwargs_common"]["feature_dict"],
    )


def load_omnijet_tokenizer(config: OmniJetTokenizerConfig) -> OmniJetTokenizer:
    """Build an `OmniJetTokenizer` from a converted state dict.

    Args:
        config: State dict and config locations.

    Returns:
        A frozen tokenizer in eval mode.
    """
    checkpoint_path = Path(config.checkpoint_path)
    yaml_config = yaml.safe_load(
        resolve_config_path(checkpoint_path, config.config_path).read_text()
    )
    tokenizer = build_omnijet_tokenizer(yaml_config)
    tokenizer.load_state_dict(
        th.load(checkpoint_path, map_location="cpu", weights_only=True)
    )
    tokenizer.eval()
    tokenizer.requires_grad_(False)
    return tokenizer
