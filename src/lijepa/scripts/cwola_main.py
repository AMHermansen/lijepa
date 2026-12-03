import logging
from collections.abc import Sequence
import sys

from lightning import LightningModule
from lightning.pytorch.cli import LightningArgumentParser, LightningCLI
from typing_extensions import override

from lijepa.data.cwola_dataset import CwolaJetClassDataModule
from ml_utils.lightning_utils import (
    LightningConfig,
    WandBSaveConfigCallback,
    allow_lightning_config_in_checkpoints,
)
from lijepa.utils.matmul_precision import set_matmul_precision

set_matmul_precision()


class CwolaFineTuneCLI(LightningCLI):
    def __init__(self, args: Sequence[str] | None = None, run: bool = True) -> None:
        super().__init__(
            model_class=LightningModule,
            datamodule_class=CwolaJetClassDataModule,
            save_config_callback=WandBSaveConfigCallback,
            save_config_kwargs={"overwrite": True},
            parser_kwargs={"parser_mode": "omegaconf"},
            subclass_mode_model=True,
            args=None if args is None else list(args),
            run=run,
        )

    @override
    def add_arguments_to_parser(self, parser: LightningArgumentParser):
        parser.link_arguments(
            "data.single_dimension",
            "model.init_args.encoder_backbone.init_args.num_scalar_features",
            apply_on="instantiate",
        )
        parser.link_arguments(
            "data.num_discrete_features",
            "model.init_args.encoder_backbone.init_args.num_discrete_classes",
            apply_on="instantiate",
        )
        # No num_classes link: CwolaFineTuner's head width (1) is fixed, not
        # data-derived - see CwolaJetClassDataModule.num_classes docstring.
        parser.add_class_arguments(LightningConfig, "lightning_config", sub_configs=True)
        parser.link_arguments(
            "lightning_config",
            "model.init_args.lightning_config",
            apply_on="instantiate",
        )


def main():
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)
    allow_lightning_config_in_checkpoints()
    CwolaFineTuneCLI()


if __name__ == "__main__":
    main()
