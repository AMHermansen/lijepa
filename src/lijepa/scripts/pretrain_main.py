"""Entry point for self-supervised pretraining (any SSL LightningModule).

`subclass_mode_model=True` lets the config's `model.class_path` select the
concrete trainer, so a new SSL method needs a new config, not a new entry
point, as long as its constructor exposes an `encoder: EncoderConfig` field
(from `lijepa.ssl.module_configs`) at that attribute name for the
argument links below to resolve.
"""

import sys
import os
from collections.abc import Sequence

from lightning import LightningModule
from lightning.pytorch.cli import LightningCLI
from ml_utils.lightning_utils import (
    LightningConfig,
    WandBSaveConfigCallback,
    allow_lightning_config_in_checkpoints,
)
import logging

from lijepa.data.data_module import JetClassDataModule
from lijepa.ssl.augmentations import ViewAugmentationConfig
from lijepa.ssl.representation_probe import ProbeConfig
from lijepa.utils.matmul_precision import set_matmul_precision, set_matmul_precision_for_trainer

set_matmul_precision()
os.environ["WANDB_CONSOLE"] = "off"
# Triton's default kernel cache (~/.triton/cache, on shared network storage) is
# not safe for concurrent DDP ranks compiling the same kernel signature, so
# give each process its own node-local cache. Must be set before the first
# Triton-jitted kernel call, hence at CLI entrypoint import time.
os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/triton_cache_{os.getpid()}")


class SSLPretrainCLI(LightningCLI):
    """CLI for any SSL pretraining trainer (selected via the config's model.class_path).

    Links data-module properties to model constructor arguments so that
    feature dimensions never need to be set manually in the config.
    """

    def __init__(self, args: Sequence[str] | None = None, run: bool = True) -> None:
        """Build the parser and parse the arguments.

        Args:
            args: Command-line arguments; `None` reads `sys.argv`.
            run: Whether to run the selected subcommand after parsing.
        """
        super().__init__(
            model_class=LightningModule,
            datamodule_class=JetClassDataModule,
            save_config_callback=WandBSaveConfigCallback,
            save_config_kwargs={"overwrite": True},
            parser_kwargs={"parser_mode": "omegaconf"},
            subclass_mode_model=True,
            args=args,
            run=run,
        )

    def before_fit(self) -> None:
        """Uses `highest` matmul precision when the trainer runs in full float32."""
        set_matmul_precision_for_trainer(str(self.trainer.precision))

    def add_arguments_to_parser(self, parser) -> None:  # type: ignore[override]
        """Link data-module dimension properties and shared blocks to model init_args."""
        parser.link_arguments(
            "data.single_dimension",
            "model.init_args.encoder.num_scalar_features",
            apply_on="instantiate",
        )
        parser.link_arguments(
            "data.num_discrete_features",
            "model.init_args.encoder.num_discrete_classes",
            apply_on="instantiate",
        )
        # probe/lightning_config/view_augmentation are identically named and
        # typed across every SSL pretrain class, so they are exposed as
        # top-level arguments here instead of duplicated inside each config's
        # model.init_args block.
        parser.add_class_arguments(ProbeConfig, "probe", sub_configs=True)
        parser.add_class_arguments(LightningConfig, "lightning_config", sub_configs=True)
        parser.add_class_arguments(
            ViewAugmentationConfig, "view_augmentation", sub_configs=True
        )
        parser.link_arguments(
            "probe", "model.init_args.probe", apply_on="instantiate"
        )
        parser.link_arguments(
            "lightning_config",
            "model.init_args.lightning_config",
            apply_on="instantiate",
        )
        parser.link_arguments(
            "view_augmentation",
            "model.init_args.view_augmentation",
            apply_on="instantiate",
        )


def main():
    """Launch SSL pretraining."""
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)
    allow_lightning_config_in_checkpoints()
    SSLPretrainCLI()


if __name__ == "__main__":
    main()
