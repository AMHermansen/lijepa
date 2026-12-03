"""Entry point for supervised jet-tagging training and SSL-checkpoint finetuning."""

import importlib
from collections.abc import Sequence
import inspect
import sys
from pathlib import Path

import torch as th
from lightning import LightningDataModule, LightningModule
from lightning.pytorch.cli import LightningArgumentParser, LightningCLI
from ml_utils.lightning_utils import (
    LightningConfig,
    WandBSaveConfigCallback,
    allow_lightning_config_in_checkpoints,
)
from typing_extensions import override
import logging

from lijepa.utils.matmul_precision import set_matmul_precision

set_matmul_precision()


class FineTuneCLI(LightningCLI):
    """LightningCLI linking data-module dimensions to the selected model or finetuner."""

    def __init__(self, args: Sequence[str] | None = None, run: bool = True) -> None:
        super().__init__(
            model_class=LightningModule,
            datamodule_class=LightningDataModule,
            save_config_callback=WandBSaveConfigCallback,
            save_config_kwargs={"overwrite": True},
            parser_kwargs={"parser_mode": "omegaconf"},
            subclass_mode_model=True,
            subclass_mode_data=True,
            args=None if args is None else list(args),
            run=run,
        )

    @override
    def add_arguments_to_parser(self, parser: LightningArgumentParser):
        """Link data-module dimensions to the finetuner's encoder and head arguments."""
        parser.link_arguments(
            "data.single_dimension",
            "model.init_args.encoder_backbone.init_args.num_scalar_features",
            apply_on="instantiate",
        )
        parser.link_arguments(
            "data.num_classes",
            "model.init_args.num_classes",
            apply_on="instantiate",
        )
        parser.link_arguments(
            "data.num_discrete_features",
            "model.init_args.encoder_backbone.init_args.num_discrete_classes",
            apply_on="instantiate",
        )
        # lightning_config is identically named and typed across every
        # finetuner class, so it is exposed as a top-level argument here
        # instead of duplicated inside each config's model.init_args block.
        parser.add_class_arguments(LightningConfig, "lightning_config", sub_configs=True)
        parser.link_arguments(
            "lightning_config",
            "model.init_args.lightning_config",
            apply_on="instantiate",
        )

    @override
    def _parse_ckpt_path(self) -> None:
        """Merge the checkpoint's hyperparameters into the config, keeping only arguments its model class accepts.

        The saved hyperparameters can hold keys the model's `__init__` does not accept, which the
        model class would reject.
        """
        subcommand = self.config.get("subcommand")
        ckpt_path = self.config[subcommand].get("ckpt_path") if subcommand else None
        if not (ckpt_path and Path(ckpt_path).is_file()):
            return
        hparams = dict(th.load(ckpt_path, weights_only=True, map_location="cpu").get("hyper_parameters", {}))
        hparams.pop("_instantiator", None)
        class_path = hparams.pop("_class_path", None)
        if not hparams or class_path is None:
            return
        module_name, class_name = class_path.rsplit(".", 1)
        model_class = getattr(importlib.import_module(module_name), class_name)
        accepted = set(inspect.signature(model_class.__init__).parameters)
        kwargs = {key: value for key, value in hparams.items() if key in accepted}
        self.config = self.parser.parse_object(
            {subcommand: {"model": {"class_path": class_path, "dict_kwargs": kwargs}}}, self.config
        )


def main():
    """Launch supervised / finetuning training."""
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)
    allow_lightning_config_in_checkpoints()
    FineTuneCLI()


if __name__ == "__main__":
    main()
