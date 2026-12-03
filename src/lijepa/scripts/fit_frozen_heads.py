"""Fits every frozen linear head of one model (all data sizes and seeds) in one job.

Model and data come from the same config stack and overrides the finetune workflow passes to
`lijepa-finetune fit` or `lijepa-cwola fit`; any argument not listed below is forwarded to that CLI.
The model class of the stack selects the CLI. The size knob is not part of the forwarded arguments (the first size seeds the data module):
`--size-flag` names it and `--sizes` sweeps it.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import torch as th
import yaml
from lightning import LightningDataModule, LightningModule
from lightning.pytorch.cli import LightningCLI
from ml_utils.lightning_utils import allow_lightning_config_in_checkpoints
from ml_utils.snakemake import SnakemakeConfirmFinish

from lijepa.finetune.classifier_finetuner import ClassifierFineTuner
from lijepa.finetune.cwola_finetuner import CwolaFineTuner
from lijepa.finetune.frozen_head import FrozenHeadTask
from lijepa.finetune.frozen_head_data import pass_source_for
from lijepa.finetune.frozen_head_fit import FrozenHeadFitter
from lijepa.scripts.cwola_main import CwolaFineTuneCLI
from lijepa.scripts.finetune_main import FineTuneCLI

_CWOLA_CLASS_PATH = "lijepa.finetune.cwola_finetuner.CwolaFineTuner"
_FROZEN_FREEZE_MODE = "backbone_and_pooling"


def model_class_path(cli_args: Sequence[str]) -> str:
    """Resolves the model class of a config stack the way the CLI will: the last declaration wins.

    Args:
        cli_args: Forwarded CLI arguments; `--config` files and `--model.class_path`/`--model` overrides
            are read.

    Returns:
        The model class path.

    Raises:
        ValueError: If no argument declares a model class.
    """
    class_path: str | None = None
    tokens = list(cli_args)
    for index, token in enumerate(tokens):
        if token == "--config" and index + 1 < len(tokens):
            class_path = _config_class_path(Path(tokens[index + 1])) or class_path
        elif token.startswith("--config="):
            class_path = (
                _config_class_path(Path(token.removeprefix("--config="))) or class_path
            )
        elif token.startswith(("--model.class_path=", "--model=")):
            class_path = token.split("=", 1)[1]
    if class_path is None:
        raise ValueError("No model class_path found in the --config stack or overrides")
    return class_path


def build_cli(cli_args: Sequence[str]) -> LightningCLI:
    """Builds the finetune CLI that matches the model class of the stack, without running a subcommand.

    Args:
        cli_args: Forwarded CLI arguments.

    Returns:
        The CLI with its model and data module instantiated.
    """
    forwarded = [*cli_args, "--trainer.logger=false"]
    if model_class_path(cli_args) == _CWOLA_CLASS_PATH:
        return CwolaFineTuneCLI(args=forwarded, run=False)
    return FineTuneCLI(args=forwarded, run=False)


def autocast_dtype_for(precision: str) -> th.dtype | None:
    """Autocast dtype that reproduces the trainer precision of the finetune runs.

    Args:
        precision: The `trainer.precision` of the resolved config.

    Returns:
        bfloat16 for `bf16-mixed`, None for `32-true`.

    Raises:
        ValueError: For any other precision.
    """
    if precision == "bf16-mixed":
        return th.bfloat16
    if precision == "32-true":
        return None
    raise ValueError(
        f"Unsupported trainer.precision {precision!r}; expected 'bf16-mixed' or '32-true'"
    )


def main() -> None:
    """CLI entry point: builds the frozen finetuner once, fits all sizes and seeds, writes the cells."""
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)
    allow_lightning_config_in_checkpoints()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--size-flag", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--l2", type=float, default=1e-5)
    parser.add_argument("--output-root", type=Path, required=True)
    args, cli_args = parser.parse_known_args()

    cli = build_cli([*cli_args, f"--{args.size_flag}={args.sizes[0]}"])
    task = _frozen_task(cli.model)
    init_args = cli.config.model.init_args
    if init_args.freeze_mode != _FROZEN_FREEZE_MODE:
        raise ValueError(
            f"model.init_args.freeze_mode must be {_FROZEN_FREEZE_MODE!r}, got {init_args.freeze_mode!r}"
        )
    if init_args.checkpoint_path is None:
        raise ValueError("model.init_args.checkpoint_path is required")
    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    cli.model.to(device).eval()
    cli.model.trainer = cli.trainer
    datamodule: LightningDataModule = cli.datamodule
    datamodule.setup("fit")

    fitter = FrozenHeadFitter(
        task=task,
        pass_source=pass_source_for(datamodule, args.size_flag),
        device=device,
        autocast_dtype=autocast_dtype_for(str(cli.config.trainer.precision)),
        sizes=args.sizes,
        seeds=args.seeds,
        l2=args.l2,
        output_root=args.output_root,
    )
    fitter.run()
    # Hacky way to create snakemake confirm file
    SnakemakeConfirmFinish(args.output_root / "confirm.txt").teardown(
        cli.trainer, cli.model, "fit"
    )


def _frozen_task(module: LightningModule) -> FrozenHeadTask:
    """The module as a frozen-head task, or raises if its class does not support the fit."""
    if not isinstance(module, ClassifierFineTuner | CwolaFineTuner):
        raise TypeError(f"{type(module).__name__} does not implement FrozenHeadTask")
    return module


def _config_class_path(config_path: Path) -> str | None:
    """The `model.class_path` a YAML fragment declares, or None."""
    content = yaml.safe_load(config_path.read_text())
    model = content.get("model") if isinstance(content, dict) else None
    return model.get("class_path") if isinstance(model, dict) else None


if __name__ == "__main__":
    main()
