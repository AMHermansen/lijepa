"""Config dataclasses shared across the SSL pretraining LightningModules.

`LGATrScalarPoolLeJEPA` nests `EncoderConfig` at the attribute name `encoder`; the
scalar-transformer SSL classes nest `ScalarTransformerEncoderConfig` there. `SSLPretrainCLI`'s
argument links to `model.init_args.encoder.*` resolve whichever class `model.class_path` selects.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lijepa.encoders.spurion_utils import BeamSpurion


@dataclass
class EncoderConfig:
    """Architecture of the `LGATrSlim` encoder of `LGATrScalarPoolLeJEPA`.

    Parameters:
        scalar_dim: Scalar embedding dimension.
        vector_channels: Number of Lorentz-vector channels.
        num_blocks: Number of transformer blocks.
        num_heads: Number of attention heads. Must satisfy the LGATr
            flash-attention head-dim constraint jointly with `scalar_dim` and
            `vector_channels` (see `validate_lgatr_head_dim`).
        num_scalar_features: Number of continuous scalar track input features.
        num_discrete_classes: Number of discrete track ID input classes.
        use_particle_id: If False, the encoder has no particle-ID embedding and ignores
            the batch's IDs (see `particle_id_classes`).
        use_spurion: If True, spurion tokens are prepended to each jet before
            every encoder forward pass (see `beam_spurion`, `beam_mirror`,
            `add_time_spurion`). If False, none of those three fields have
            any effect.
        beam_spurion: Beam reference-vector type, or None to omit the beam
            reference entirely. See `lgatr.get_spurions`.
        beam_mirror: If True, includes both beam directions - (E,0,0,+1) and
            (E,0,0,-1) - instead of only the forward one.
        add_time_spurion: If True, adds the rest-frame time-like reference
            vector (1,0,0,0).
    """

    scalar_dim: int = 96
    vector_channels: int = 32
    num_blocks: int = 6
    num_heads: int = 8
    num_scalar_features: int = 11
    num_discrete_classes: int = 8
    use_particle_id: bool = True
    use_spurion: bool = field(kw_only=True)
    beam_spurion: BeamSpurion | None = "lightlike"
    beam_mirror: bool = True
    add_time_spurion: bool = True

    @property
    def particle_id_classes(self) -> int | None:
        """ID-embedding table width the encoder is built with, None when particle IDs are not an input."""
        return self.num_discrete_classes if self.use_particle_id else None


@dataclass
class ScalarTransformerEncoderConfig:
    """Architecture of the shared `ScalarTransformer` encoder.

    Parameters:
        scalar_dim: Scalar embedding dimension. Defaults to 128, matching the
            combined per-token width of `EncoderConfig`'s LGATr defaults
            (96 scalars + 4 * 8 vector components); this encoder has no vector
            channel, so all capacity is scalar.
        num_blocks: Number of transformer blocks. Matches `EncoderConfig`'s
            LGATr default (6); this encoder uses the same block family minus
            the vector channel.
        num_heads: Number of attention heads.
        num_scalar_features: Number of continuous scalar track input
            features. Auto-linked from the data module by `SSLPretrainCLI`.
        num_discrete_classes: Number of discrete track ID input classes.
            Auto-linked from the data module by `SSLPretrainCLI`.
        use_particle_id: If False, the encoder has no particle-ID embedding and ignores
            the batch's IDs (see `particle_id_classes`).
        use_register_token: If True, a learnable scalar register token (no
            physical meaning) is prepended to each jet and stripped afterward,
            giving the attention extra workspace. Mirrors
            `EncoderConfig.use_spurion`'s toggle shape.
    """

    scalar_dim: int = 128
    num_blocks: int = 6
    num_heads: int = 4
    num_scalar_features: int = 11
    num_discrete_classes: int = 8
    use_particle_id: bool = True
    use_register_token: bool = True

    @property
    def particle_id_classes(self) -> int | None:
        """ID-embedding table width the encoder is built with, None when particle IDs are not an input."""
        return self.num_discrete_classes if self.use_particle_id else None


@dataclass
class PoolingConfig:
    """Architecture of the class-attention pooling head shared by the SSL modules.

    Parameters:
        num_layers: Number of self-attention blocks inside the pooling head
            (mirrors `ml_utils`'s `ClassAttentionPooling`).
        num_heads: Number of attention heads inside the pooling head.
        embedding_dim: Dimensionality of the per-jet embedding vector used
            by the SSL losses.
    """

    num_layers: int = 2
    num_heads: int = 8
    embedding_dim: int = 128
