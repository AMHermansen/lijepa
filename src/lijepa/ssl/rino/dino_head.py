"""DINO-style projection head: MLP trunk, L2-norm bottleneck, weight-normed output."""

from dataclasses import dataclass

import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class DINOHeadConfig:
    """Architecture of a `DINOHead`.

    Parameters:
        hidden_dim: Width of the trunk's hidden layers.
        bottleneck_dim: Width of the L2-normalized bottleneck feeding the final
            projection.
        num_layers: Number of trunk layers before the bottleneck, including the
            bottleneck projection itself. Must be at least 1: with `num_layers=1`
            the trunk is a single bare linear layer straight into the bottleneck.
        output_dim: Dimensionality of the final projection (the number of
            prototypes, for a DINO/iBOT head).
        use_bn: Whether trunk hidden layers include `BatchNorm1d`.
        dropout: Dropout probability applied after each trunk hidden layer's
            activation. `0.0` disables dropout.
    """

    hidden_dim: int = 2048
    bottleneck_dim: int = 256
    num_layers: int = 3
    output_dim: int = 4096
    use_bn: bool = False
    dropout: float = 0.0


class DINOHead(nn.Module):
    """MLP trunk -> L2-normalize bottleneck -> weight-normalized linear output.

    Matches the projection head architecture from DINO/DINOv2/iBOT: a plain MLP
    trunk (the final trunk layer is a bare linear, no activation/norm) feeding an
    L2-normalized bottleneck, followed by a weight-normalized linear layer
    producing logits over `config.output_dim` prototypes.

    Args:
        in_features: Dimensionality of the input embedding.
        config: Head architecture. Defaults to `DINOHeadConfig()`.
    """

    def __init__(self, in_features: int, config: DINOHeadConfig | None = None) -> None:
        """Build the trunk and weight-normalized output layer for `config`."""
        super().__init__()
        config = config if config is not None else DINOHeadConfig()
        if config.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {config.num_layers}.")
        self._trunk = self._build_trunk(in_features, config)
        self._output_layer = nn.utils.parametrizations.weight_norm(
            nn.Linear(config.bottleneck_dim, config.output_dim, bias=False)
        )

    @staticmethod
    def _build_trunk(in_features: int, config: DINOHeadConfig) -> nn.Sequential:
        """`num_layers - 1` Linear->[BN]->GELU->[Dropout] blocks, then a bare Linear."""
        # Not built from ml_utils.components.MLP: MLP applies its block config
        # (activation/norm/dropout) to the output layer too, so it cannot end on
        # a bare linear.
        layers: list[nn.Module] = []
        current_features = in_features
        for _ in range(config.num_layers - 1):
            layers.append(nn.Linear(current_features, config.hidden_dim))
            if config.use_bn:
                layers.append(nn.BatchNorm1d(config.hidden_dim))
            layers.append(nn.GELU())
            if config.dropout > 0.0:
                layers.append(nn.Dropout(config.dropout))
            current_features = config.hidden_dim
        layers.append(nn.Linear(current_features, config.bottleneck_dim))
        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Project `x` (..., in_features) to (..., output_dim) prototype logits."""
        bottleneck = F.normalize(self._trunk(x), dim=-1)
        return self._output_layer(bottleneck)
